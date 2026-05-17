"""
Radford et al. (2021) — "Learning Transferable Visual Models From Natural Language Supervision"
(CLIP — Contrastive Language-Image Pre-Training)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass


# ── Dual Encoder Architecture ─────────────────────────────────────────────────
# §2.4: CLIP has two independent encoders — one for images, one for text.
# Each maps its input to a shared embedding space of dim D_e.

@dataclass
class ImageEncoder:
    """
    §2.4: maps an image to a D_e-dimensional embedding.
    Two families studied: modified ResNet (ResNet-D + anti-alias blur + attention pooling)
    and Vision Transformer (ViT-B/32, ViT-L/14, ViT-L/14@336).
    Output: L2-normalized embedding e_I = W_I · f(image) / ||W_I · f(image)||.
    """
    backbone:   str  # e.g., "ViT-L/14", "RN50x64", "RN101"
    embed_dim:  int  # paper: D_e — shared embedding dimension


@dataclass
class TextEncoder:
    """
    §2.4: maps a text string to a D_e-dimensional embedding.
    Architecture: 63M-param Transformer (12L, 512H, 8A, 77-token context).
    Special [EOS] token at end of text; that position's activation is the text embedding.
    Output: L2-normalized embedding e_T = W_T · g(text) / ||W_T · g(text)||.
    """
    vocab_size:   int  # paper: 49,152 BPE tokens (lower-cased)
    context_len:  int  # paper: 77 tokens max
    hidden_dim:   int  # paper: 512
    num_layers:   int  # paper: 12
    num_heads:    int  # paper: 8
    embed_dim:    int  # paper: D_e — shared embedding dimension


# ── WIT Dataset ───────────────────────────────────────────────────────────────
# §2.2: WebImageText — 400M (image, text) pairs collected from the internet.

@dataclass
class WITDataset:
    """
    §2.2: WebImageText — the key scaling ingredient.
    400M (image, text) pairs from the internet.
    Quality filter: image must be accompanied by natural language text (not alt-text
    that just repeats the filename). 500,000 search queries, ~20K pairs per query.
    Paper: natural language supervision provides richer signal than fixed label sets.
    """
    num_pairs:       int   # paper: 400M
    num_queries:     int   # paper: ~500,000 seed queries
    max_pairs_query: int   # paper: ~20,000 pairs per query
    # Contrast with ImageNet (1.28M images, 1000 classes) — much larger and richer.


# ── Contrastive Loss ──────────────────────────────────────────────────────────
# §2.4: the training objective — symmetric cross-entropy on an N×N similarity matrix.

@dataclass
class ContrastiveLoss:
    """
    §2.4: given a batch of N (image, text) pairs, CLIP maximizes similarity of
    the N correct pairs and minimizes similarity of the N²-N incorrect pairs.

    Similarity matrix S ∈ ℝ^{N×N}: S_{i,j} = e_I_i · e_T_j · exp(τ)
    where τ is a learned log-temperature (initialized to 0.07).

    Loss:
        L_image = cross_entropy(S, diag_labels)   # predict correct text for each image
        L_text  = cross_entropy(S^T, diag_labels) # predict correct image for each text
        L       = (L_image + L_text) / 2
    """
    temperature_init: float  # paper: 0.07 — initial value of exp(log_tau)
    # τ is log-parameterized to keep it positive: actual τ = exp(log_tau)


def clip_similarity_matrix(
    image_embeds: list[list[float]],   # [N, D_e] L2-normalized image embeddings
    text_embeds:  list[list[float]],   # [N, D_e] L2-normalized text embeddings
    log_tau:      float,               # paper: learned log temperature
) -> list[list[float]]:
    """
    §2.4: S = (e_I @ e_T^T) * exp(log_tau) — cosine similarities scaled by temperature.
    Since embeddings are L2-normalized, dot product = cosine similarity.
    """
    tau = math.exp(log_tau)
    N = len(image_embeds)
    D = len(image_embeds[0])
    S: list[list[float]] = []
    for i in range(N):
        row: list[float] = []
        for j in range(N):
            dot = sum(image_embeds[i][k] * text_embeds[j][k] for k in range(D))
            row.append(dot * tau)
        S.append(row)
    return S


def symmetric_cross_entropy(S: list[list[float]]) -> float:
    """
    §2.4: L = (L_image + L_text) / 2 where labels are the diagonal (i == j is correct).
    """
    N = len(S)
    # labels = range(N) — diagonal; label for row i is i

    def row_cross_entropy(matrix: list[list[float]], label_idx: int, row: int) -> float:
        logits = matrix[row]
        max_l = max(logits)
        log_sum_exp = math.log(sum(math.exp(x - max_l) for x in logits)) + max_l
        return -(logits[label_idx] - log_sum_exp)

    L_image = sum(row_cross_entropy(S, i, i) for i in range(N)) / N
    S_T = [[S[j][i] for j in range(N)] for i in range(N)]  # transpose
    L_text  = sum(row_cross_entropy(S_T, i, i) for i in range(N)) / N
    return (L_image + L_text) / 2


# ── Zero-Shot Transfer ────────────────────────────────────────────────────────
# §3: no task-specific fine-tuning — encode all class names, compare to image.

def zero_shot_predict(
    image_embed:   list[float],         # [D_e] L2-normalized image embedding
    class_names:   list[str],           # e.g., ["cat", "dog", "airplane"]
    text_embeds:   list[list[float]],   # [C, D_e] embeddings of class name prompts
) -> int:
    """
    §3.1: zero-shot prediction — find class whose text embedding is most similar.
    argmax_c  cosine_similarity(image_embed, text_embeds[c])
    Both embeddings are L2-normalized, so dot product = cosine similarity.
    """
    similarities = [
        sum(image_embed[d] * text_embeds[c][d] for d in range(len(image_embed)))
        for c in range(len(class_names))
    ]
    return similarities.index(max(similarities))


# ── Prompt Engineering ────────────────────────────────────────────────────────
# §3.3.1: wrapping class labels in natural language templates improves zero-shot accuracy.

IMAGENET_PROMPT_TEMPLATE = "A photo of a {label}."  # §3.3.1: default single prompt

IMAGENET_ENSEMBLE_PROMPTS: list[str] = [
    "A photo of a {label}.",
    "A blurry photo of a {label}.",
    "A photo of many {label}.",
    "A photo of the large {label}.",
    "A photo of the small {label}.",
    # §3.3.1: full list is 80 prompts; ensemble adds +3.5% over single prompt on ImageNet
]

def ensemble_text_embed(
    label:    str,
    prompts:  list[str],
    encode_fn: object,    # callable: str → list[float], placeholder
) -> list[float]:
    """
    §3.3.1: average L2-normalized embeddings over all prompt templates.
    Reduces prompt sensitivity; +3.5% on ImageNet vs single template.
    """
    raise NotImplementedError  # requires calling text encoder on each filled template then averaging + re-normalizing


# ── Few-Shot vs Zero-Shot Comparison ─────────────────────────────────────────
# §3.2: key finding — CLIP zero-shot matches 4-shot logistic regression on CLIP features.

@dataclass
class FewShotComparison:
    """
    §3.2: zero-shot CLIP is compared to k-shot linear probes trained on CLIP features.
    Finding: zero-shot ≈ 4-shot; 16-shot outperforms zero-shot; 32-shot >> zero-shot.
    This quantifies the "cost" of zero-shot: equivalent to seeing 4 labeled examples.
    Paper: zero-shot adapts to unseen tasks without any task-specific examples.
    """
    zero_shot_imagenet_top1:   float  # paper: 76.2% (ViT-L/14@336)
    linear_probe_imagenet_top1: float  # paper: 85.4% (full train set, same model)
    # Gap exists because zero-shot uses only class name text; linear probe sees real images.


# ── Natural Language Distribution Shift Robustness ───────────────────────────
# §4: CLIP's zero-shot is more robust to distribution shift than supervised baselines.

@dataclass
class RobustnessAnalysis:
    """
    §4: compare effective robustness — accuracy on ImageNet vs accuracy on shifted datasets.
    CLIP zero-shot maintains performance better than ResNet trained on ImageNet.
    Shifted datasets: ImageNet-V2, ImageNet-Sketch, ImageNet-A, ImageNet-R, ObjectNet.
    Explanation: CLIP never overfits ImageNet-specific features; text supervision is broader.
    """
    model:            str
    imagenet_acc:     float
    shifted_accs:     dict[str, float]   # dataset_name → accuracy
    # "Effective robustness" = accuracy on shifted set at fixed imagenet_acc


# ── Examples ──────────────────────────────────────────────────────────────────

def test_example_contrastive_loss_diagonal() -> None:
    # §2.4: for a batch of 2 perfectly matched pairs, loss should be low
    # Use toy normalized embeddings
    import math
    e_I = [[1.0, 0.0], [0.0, 1.0]]   # two image embeddings
    e_T = [[1.0, 0.0], [0.0, 1.0]]   # matching text embeddings
    log_tau = math.log(0.07)
    S = clip_similarity_matrix(e_I, e_T, log_tau)
    # Diagonal entries should be larger than off-diagonal
    assert S[0][0] > S[0][1]
    assert S[1][1] > S[1][0]


def test_example_zero_shot_argmax() -> None:
    # §3.1: image embedding closest to class "cat" should be predicted
    img = [1.0, 0.0, 0.0]   # toy unit vector
    text_embeds = [
        [1.0, 0.0, 0.0],    # "cat" — same direction as image
        [0.0, 1.0, 0.0],    # "dog"
        [0.0, 0.0, 1.0],    # "airplane"
    ]
    pred = zero_shot_predict(img, ["cat", "dog", "airplane"], text_embeds)
    assert pred == 0   # "cat" has highest cosine similarity


def test_example_symmetric_loss_value() -> None:
    # §2.4: 2×2 case with high diagonal — verify loss is low
    S = [
        [10.0, -10.0],
        [-10.0, 10.0],
    ]
    loss = symmetric_cross_entropy(S)
    # Both classes are clearly predicted; loss ≈ 0
    assert loss < 0.1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: modified ResNet with anti-aliased blur and attention pooling (§2.4) —
#            CNN architecture changes; not CLIP-specific; depth detail not illuminating
# uncovered: full 80-prompt ImageNet ensemble — list of prompt strings; illustrates
#            prompt engineering but adds no new computational concept beyond the example above
# uncovered: linear probe fine-tuning protocol — L-BFGS on frozen CLIP features;
#            standard procedure, not CLIP-specific
# uncovered: CLIP's training compute details — 592 V100-days for ViT-L/14; hardware
#            specifics, not a learning concept
# uncovered: bias analysis (§7) — CLIP inherits web-scale biases in gender, race;
#            societal finding, not a computational mechanism
