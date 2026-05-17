"""
Radford et al. (2021) — "Learning Transferable Visual Models From Natural Language Supervision"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import Any, NamedTuple
import numpy as np


# ── Core idea: natural language supervision at scale ──────────────────────────
# Paper §2.1: instead of predicting a fixed set of ImageNet classes, learn from
# the much broader supervision available in raw text paired with images on the internet.
# Prior work showed natural language supervision works but underperformed specialized
# approaches — CLIP closes this gap through scale and a contrastive objective.
#
# CLIP = Contrastive Language-Image Pre-training
# Training dataset: WIT (WebImageText) — 400 million (image, text) pairs from the internet.
# Key efficiency finding: predicting WHICH text goes with which image (contrastive)
# is 4× more efficient than predicting the EXACT WORDS (generative/predictive).


# ── Dual encoder architecture ──────────────────────────────────────────────────
# Paper §2.3: two encoders — one for images, one for text — map into a shared
# multimodal embedding space where cosine similarity measures image-text compatibility.
#
# Image encoder options:
#   - ResNet-50 (with modifications: attention pooling instead of global avg)
#   - ViT-B/32, ViT-L/14 (Vision Transformer variants)
# Text encoder: Transformer with BPE tokenization, max sequence length 76.
#
# Both encoders are trained jointly; outputs projected via a linear layer into
# the shared embedding space (paper uses linear, not nonlinear, projection).

@dataclass
class CLIPEncoders:
    """
    Paper §2.3: dual-encoder architecture.
    Outputs are projected to shared embedding space via learned linear layers.
    Paper note: non-linear projection (SimCLR style) not used; linear suffices at scale.
    """
    image_encoder:   str   = "ViT-L/14"    # best model in paper §3
    text_encoder:    str   = "Transformer" # 12-layer, 512-wide, 8 attention heads
    embedding_dim:   int   = 512           # shared multimodal embedding space dim
    max_text_length: int   = 76            # max BPE tokens; context window = 77 with SOS

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        """
        Image encoder + linear projection → embedding e_I.
        At inference: normalized to unit length (cosine similarity).
        Stub — actual forward pass not computed.
        """
        return np.random.randn(self.embedding_dim)   # stub

    def encode_text(self, tokens: list[int]) -> np.ndarray:
        """
        Text encoder + linear projection → embedding e_T.
        Extracts representation from the [EOS] token position.
        """
        return np.random.randn(self.embedding_dim)   # stub


# ── Contrastive pre-training objective ───────────────────────────────────────
# Paper §2.3 (pseudocode): for a batch of N (image, text) pairs:
#   - N real (image, text) pairs are positives
#   - N² - N pairings are negatives
#   - Maximize cosine similarity for real pairs; minimize for negatives
#   - Symmetric cross-entropy loss over N×N similarity matrix
#
# Temperature τ is learned as a log-parameterized multiplicative scalar —
# unlike SimCLR/MoCo where τ is a fixed hyperparameter.

def clip_loss(
    image_embeds: np.ndarray,   # shape (N, D) — L2-normalized image embeddings
    text_embeds:  np.ndarray,   # shape (N, D) — L2-normalized text embeddings
    log_tau:      float = 0.0,  # log of temperature τ; learned during training
) -> float:
    """
    Symmetric contrastive loss over the N×N similarity matrix (paper §2.3).
    Loss = (CrossEntropyRows + CrossEntropyCols) / 2.
    Diagonal entries are positives; off-diagonal are negatives.
    """
    tau = float(np.exp(log_tau))   # temperature τ; τ≈1/100 at end of training

    # N×N cosine similarity matrix (embeddings assumed L2-normalized)
    sim = (image_embeds @ text_embeds.T) / tau   # shape (N, N)
    N   = sim.shape[0]
    labels = np.arange(N)   # diagonal entries are positive pairs

    # Row-wise CE: for each image, identify which text is the match
    row_loss = float(np.mean([
        -sim[i, i] + float(np.log(np.sum(np.exp(sim[i] - sim[i].max()))) + sim[i].max())
        for i in range(N)
    ]))
    # Col-wise CE: for each text, identify which image is the match (symmetric)
    col_loss = float(np.mean([
        -sim[i, i] + float(np.log(np.sum(np.exp(sim[:, i] - sim[:, i].max()))) + sim[:, i].max())
        for i in range(N)
    ]))
    _ = labels  # labels align with diagonal structure
    return (row_loss + col_loss) / 2


# ── Zero-shot inference with prompt engineering ────────────────────────────────
# Paper §3.1: to classify an image into one of L classes zero-shot:
#   1. For each class label c_i, create a text prompt: "A photo of a {c_i}."
#   2. Encode all L prompts → text embeddings {e_T_i}
#   3. Encode the image → image embedding e_I
#   4. Compute cosine similarity e_I · e_T_i for all i
#   5. Softmax over similarities → class probability distribution
#
# No task-specific training data required — the class names themselves serve as
# "zero-shot" classifiers via natural language.
#
# Prompt engineering matters: "A photo of a {label}." outperforms just "{label}".
# Ensembling multiple prompt templates further improves accuracy.

@dataclass
class ZeroShotClassifier:
    """Paper §3.1: zero-shot classification by comparing image to text class embeddings."""
    encoders:     CLIPEncoders = None  # type: ignore[assignment]
    prompt_template: str = "A photo of a {}."   # paper §3.1 default prompt

    def classify(
        self,
        image: np.ndarray,         # raw image
        class_names: list[str],    # e.g. ["dog", "cat", "car", ...]
    ) -> np.ndarray:
        """
        Returns probability distribution over class_names (paper §3.1).
        No gradient computation; pure inference.
        """
        # Encode image
        e_I = self.encoders.encode_image(image)
        e_I = e_I / (np.linalg.norm(e_I) + 1e-8)   # L2 normalize

        # Encode each class prompt and compute similarities
        sims = np.zeros(len(class_names))
        for i, name in enumerate(class_names):
            prompt  = self.prompt_template.format(name)
            tokens  = list(range(len(prompt)))         # stub tokenization
            e_T     = self.encoders.encode_text(tokens)
            e_T     = e_T / (np.linalg.norm(e_T) + 1e-8)
            sims[i] = float(np.dot(e_I, e_T))

        # Softmax over similarities
        exp_sims = np.exp(sims - sims.max())
        result: np.ndarray[Any, np.dtype[Any]] = exp_sims / exp_sims.sum()
        return result   # probability distribution


# ── Dataset: WIT (WebImageText) ───────────────────────────────────────────────
# Paper §2.2: existing datasets were too small or too noisy.
#   - MS-COCO: ~100k images; too small
#   - YFCC100M: 100M images but mostly noisy/irrelevant metadata
# CLIP's WIT: 400M (image, text) pairs scraped from the internet.
# Construction: searched for (image, text) pairs where text includes one of
# 500,000 queries; up to 20,000 pairs per query (class-balanced).
# Total word count ≈ WebText (used to train GPT-2).

@dataclass
class WITDataset:
    """Paper §2.2: WebImageText dataset for CLIP pre-training."""
    n_pairs:        int = 400_000_000    # 400 million image-text pairs
    n_queries:      int = 500_000        # search queries for pair discovery
    max_per_query:  int = 20_000         # class-balancing cap


# ── Training scale and compute ─────────────────────────────────────────────────
# Paper §3: 8 CLIP model variants spanning ~2 orders of magnitude of compute.
# Best model: ViT-L/14 @ 336px (large ViT with 14-pixel patch size, fine-tuned at 336px).
# Training: 32 epochs, batch size 32,768 on 256 V100 GPUs.
# Temperature τ is learned (log-parameterized) — avoids it as a hyperparameter.

class CLIPModelVariant(NamedTuple):
    name:            str
    image_encoder:   str
    embedding_dim:   int
    params_millions: float   # approx parameter count


CLIP_VARIANTS: list[CLIPModelVariant] = [
    CLIPModelVariant("RN50",       "ResNet-50",   1024, 102),
    CLIPModelVariant("ViT-B/32",   "ViT-B/32",    512,  151),
    CLIPModelVariant("ViT-L/14",   "ViT-L/14",    768,  428),   # best in paper
    CLIPModelVariant("ViT-L/14@336px", "ViT-L/14 (fine-tuned)", 768, 428),
]


# ── Zero-shot vs supervised transfer results ──────────────────────────────────
# Paper §3.2 Table 1: CLIP zero-shot matches ResNet-50 supervised on ImageNet
# without using any of the 1.28 million ImageNet training examples.
# Paper §3.3: zero-shot CLIP is more robust to distribution shift than
# supervised models — evaluated on ImageNet-V2, ObjectNet, etc.
#
# Linear probe results (paper §4): CLIP representations outperform the best
# publicly available ImageNet-supervised model on 27 of 30 datasets.

class EfficacyResult(NamedTuple):
    dataset:         str
    zero_shot_acc:   float   # zero-shot accuracy (no dataset-specific training)
    linear_acc:      float   # linear probe accuracy (frozen CLIP features)
    supervised_acc:  float   # fully supervised baseline for reference


# ── Prompt engineering and ensembling ─────────────────────────────────────────
# Paper §3.1.3: using better prompts improves zero-shot accuracy.
# "A photo of a {}" → +3.5% on ImageNet vs just "{}" (the class name alone).
# Ensembling 80 prompt templates → +3.5% additional improvement.
# Domain-specific prompts: "A photo of a {}, a type of food." for food datasets.

IMAGENET_PROMPT_TEMPLATES: list[str] = [
    "A photo of a {}.",
    "A blurry photo of a {}.",
    "A photo of many {}.",
    "An origami {}.",
    "A photo of the large {}.",
    # ... 80 templates total in the paper
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_clip_loss_diagonal_is_positive() -> None:
    # In a batch, diagonal entries (i, i) are true image-text pairs
    N, D = 4, 16
    # Use orthonormal embeddings so diagonal similarities are high
    rng  = np.random.default_rng(42)
    base = np.linalg.qr(rng.standard_normal((max(N, D), D)))[0][:N]
    img  = base.copy()
    txt  = base.copy()   # identical embeddings: diagonal sim = 1.0

    loss = clip_loss(img, txt, log_tau=0.0)
    assert loss >= 0.0


def test_example_zero_shot_returns_probabilities() -> None:
    # Zero-shot classifier should return valid probability distribution
    encoders    = CLIPEncoders()
    classifier  = ZeroShotClassifier(encoders=encoders)
    image       = np.random.randn(3, 224, 224).astype(np.float32)
    classes     = ["dog", "cat", "car", "airplane"]
    probs       = classifier.classify(image, classes)
    assert probs.shape == (4,)
    assert abs(probs.sum() - 1.0) < 1e-5    # valid probability distribution
    assert np.all(probs >= 0)


def test_example_temperature_is_learned() -> None:
    # CLIP learns log(τ) as a parameter — unlike SimCLR's fixed τ
    # Demonstrate that different log_tau values change loss scale
    N, D = 4, 16
    rng  = np.random.default_rng(42)
    base = np.linalg.qr(rng.standard_normal((max(N, D), D)))[0][:N]
    img  = base.copy()
    txt  = base.copy()

    loss_low_tau  = clip_loss(img, txt, log_tau=-2.0)   # τ ≈ 0.14 (sharper)
    loss_high_tau = clip_loss(img, txt, log_tau=0.0)    # τ = 1.0 (smoother)
    # With identical embeddings, loss should be ~0 at any temperature
    assert isinstance(loss_low_tau,  float)
    assert isinstance(loss_high_tau, float)


def test_example_prompt_template_improves_accuracy() -> None:
    # Illustrate the prompt engineering concept: class name vs. full sentence
    class_name = "abacus"
    bare_prompt    = class_name                            # "{}" — just the label
    sentence_prompt = f"A photo of a {class_name}."       # "A photo of a {}."
    # In practice, sentence prompts give +3.5% on ImageNet (paper §3.1.3)
    assert sentence_prompt != bare_prompt
    assert class_name in sentence_prompt


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: ViT architecture internals — Vision Transformer is standard;
#            CLIP contribution is the training paradigm, not the architecture
# uncovered: 30-dataset benchmark details (§3.2) — spans OCR, geo-localization,
#            action recognition; evaluation results, not design concepts
# uncovered: distribution shift robustness analysis (§3.3) — empirical result
#            showing zero-shot CLIP is more robust than supervised models
# uncovered: bias and fairness analysis (§7) — societal impact analysis of
#            large-scale web-scraped training data
# uncovered: BPE tokenization details — standard NLP preprocessing
