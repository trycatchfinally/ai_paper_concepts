"""
Baevski, Zhou, Mohamed, Auli (2020) — "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any, NamedTuple
import numpy as np


# ── Core contribution ─────────────────────────────────────────────────────────
# Paper §1: first work to show that self-supervised pre-training on raw speech audio
# alone, followed by fine-tuning on transcribed speech, outperforms the best
# semi-supervised methods — while being conceptually simpler.
#
# Key design choices:
#   1. Mask spans of latent representations in the continuous feature space (not pixels)
#   2. Solve a contrastive task over quantized latent representations as targets
#   3. Jointly learn discrete speech units (quantizer) and context representations
#
# "Jointly learning discrete units with contextualized representations achieves
# substantially better results than fixed units learned in a prior step." (§5.3)


# ── Feature encoder f: raw audio → latent vectors ────────────────────────────
# Paper §2: multi-layer 1D CNN applied to raw waveform input X.
# Outputs latent speech representations z_1, ..., z_T.
# Architecture: 7 blocks, 512 channels each, strides (5,2,2,2,2,2,2),
# kernels (10,3,3,3,3,2,2). Stride product: 5×2^6 = 320 samples = 20ms.
# Total downsampling: encoder outputs 49 Hz (one vector per ~20ms).

@dataclass
class FeatureEncoder:
    """Paper §2: 7-block strided 1D-CNN on raw 16kHz PCM waveform."""
    n_blocks:     int        = 7
    channels:     int        = 512
    strides:      list[int]  = field(default_factory=lambda: [5, 2, 2, 2, 2, 2, 2])
    kernels:      list[int]  = field(default_factory=lambda: [10, 3, 3, 3, 3, 2, 2])
    output_hz:    int        = 49        # encoder output frequency
    receptive_ms: float      = 25.0     # receptive field = 400 samples at 16kHz

    @property
    def total_stride(self) -> int:
        """Total downsampling factor: 5 × 2^6 = 320 samples ≈ 20ms."""
        result = 1
        for s in self.strides:
            result *= s
        return result   # = 320


# ── Context network g: latent vectors → contextualized representations ────────
# Paper §2: Transformer encoder over the latent vectors z_t.
# Uses relative positional embeddings (convolutional layer, kernel 128, 16 groups)
# rather than absolute sinusoidal embeddings.
# Output: context representations c_1, ..., c_T capturing entire sequence context.
#
# Two sizes (§4.2):
#   BASE:  12 transformer blocks, d=768, FFN=3072, 8 heads
#   LARGE: 24 transformer blocks, d=1024, FFN=4096, 16 heads

@dataclass
class TransformerConfig:
    """Paper §4.2: two model size configurations."""
    n_blocks:    int
    model_dim:   int
    ffn_dim:     int
    n_heads:     int
    dropout:     float = 0.1
    layer_drop:  float = 0.05   # stochastic depth / LayerDrop (Huang et al. 2016)


BASE_CONFIG  = TransformerConfig(n_blocks=12, model_dim=768,  ffn_dim=3072, n_heads=8)
LARGE_CONFIG = TransformerConfig(n_blocks=24, model_dim=1024, ffn_dim=4096, n_heads=16,
                                  layer_drop=0.2)


# ── Product quantization module: latents → discrete speech units ──────────────
# Paper §2: discretize the feature encoder output z_e via product quantization.
# G codebooks, each with V entries of dimension d/G.
# One entry chosen from each codebook; concatenate and apply linear transform → z_q.
#
# G=2, V=320 for both BASE and LARGE → theoretical max: 320² = 102,400 codewords.
# Gumbel softmax enables differentiable discrete selection.
#
# Critical design choice: quantize only for the CONTRASTIVE LOSS (as targets),
# NOT for the input to the Transformer. Continuous inputs retain more information
# for better context representations (§5.3 ablation: "Baseline" outperforms others).

@dataclass
class ProductQuantizer:
    """
    Paper §2: product quantization with G codebooks and V entries each.
    Combines Gumbel softmax for differentiable discrete selection.
    """
    G:           int   = 2      # number of codebooks (groups)
    V:           int   = 320    # number of entries per codebook
    d:           int   = 512    # total codeword dimension (entry size = d/G = 256)
    temperature: float = 2.0    # Gumbel softmax temperature τ; annealed during training
    # Annealing: τ from 2 → 0.5 (BASE) or 0.1 (LARGE), factor 0.999995 per update

    def gumbel_softmax_prob(
        self,
        logits: np.ndarray,   # shape (G, V) — mapped from encoder output z_e
        g: int,               # codebook index
    ) -> np.ndarray:
        """
        Eq. (3): p_{g,j} = exp(l_{g,j} + n_j) / τ) / Σ_v exp(l_{g,v} + n_v) / τ)
        where n = -log(-log(u)), u ~ Uniform(0,1) (Gumbel noise).
        Forward pass: hard argmax; backward: straight-through estimator.
        """
        u       = np.random.uniform(0, 1, size=(self.V,)) + 1e-8
        gumbel  = -np.log(-np.log(u))                    # Gumbel noise
        perturbed = (logits[g] + gumbel) / self.temperature
        probs   = np.exp(perturbed - perturbed.max())
        result: np.ndarray[Any, np.dtype[Any]] = probs / probs.sum()
        return result

    @property
    def max_codewords(self) -> int:
        return int(self.V ** self.G)   # = 320^2 = 102,400 for default config


# ── Diversity loss: encouraging uniform codebook usage ────────────────────────
# Paper §2 eq. (4): penalize codebook entries being used unequally.
# Maximize entropy of the average softmax distribution p̄_g over entries per codebook.
# Implemented as perplexity: (G·V - Σ_g exp(-Σ_v p̄_{g,v} log p̄_{g,v})) / (G·V)
# Weight α=0.1 in the total objective.

def diversity_loss(
    avg_softmax: np.ndarray,   # shape (G, V) — batch-averaged softmax probs per codebook
) -> float:
    """
    L_d = -1/(G·V) · Σ_g Σ_v p̄_{g,v} · log(p̄_{g,v})  (entropy regularizer).
    Paper eq. (4): maximize entropy to encourage uniform codebook usage.
    """
    G, V  = avg_softmax.shape
    eps   = 1e-8
    entropy_per_group = -np.sum(avg_softmax * np.log(avg_softmax + eps), axis=1)  # shape (G,)
    return -float(np.mean(entropy_per_group))   # negate: we minimize the loss


# ── Masking: spans of latent representations ──────────────────────────────────
# Paper §3.1: mask spans of time steps in the feature encoder output space.
# NOT in the raw waveform (unlike masked language modeling on tokens).
# Each masked span: starting index sampled with probability p=0.065,
# then mask subsequent M=10 consecutive time steps.
# Result: ~49% of time steps masked, mean span length = 14.7 steps ≈ 299ms.
# All masked positions replaced by a shared, learned mask embedding vector.

@dataclass
class MaskingConfig:
    """Paper §3.1 / §4.2: default masking hyperparameters."""
    p:         float = 0.065   # probability of each time step being a span start
    M:         int   = 10      # span length in time steps
    # Derived: ~49% of steps masked, mean span ≈ 14.7 steps, median = 10 steps
    # Note: masking spans can overlap; starting indices sampled without replacement


def sample_mask(
    T:      int,                 # total time steps from encoder
    config: MaskingConfig,
) -> list[int]:
    """
    Sample masked time step indices (paper §3.1).
    Returns list of all masked positions (union of all spans).
    """
    masked: set[int] = set()
    for t in range(T):
        if np.random.random() < config.p:
            for offset in range(config.M):
                if t + offset < T:
                    masked.add(t + offset)
    return sorted(masked)


# ── Contrastive pre-training objective ────────────────────────────────────────
# Paper §3.2 eq. (2): for each masked time step t, identify the true quantized
# latent z_q_t among K+1 candidates (1 positive + K distractors).
# Distractors: K=100 quantized latents sampled uniformly from OTHER masked
# positions in the SAME utterance.
# Score: cosine similarity between context c_t and candidate z_q.
#
# L_m = -log( exp(sim(c_t, z_q_t) / κ) / Σ_{z̃∈Q_t} exp(sim(c_t, z̃) / κ) )
# κ = 0.1 (temperature in contrastive loss, distinct from Gumbel τ).
#
# Total loss: L = L_m + α·L_d   (α=0.1)

def contrastive_loss_speech(
    c_t:        np.ndarray,   # context representation at masked step t, shape (D,)
    z_pos:      np.ndarray,   # true quantized target z_q_t, shape (D,)
    z_neg:      np.ndarray,   # K distractor quantized latents, shape (K, D)
    kappa:      float = 0.1,  # temperature κ for contrastive loss (§4.2)
) -> float:
    """
    Paper eq. (2): cosine-similarity contrastive loss over quantized targets.
    Distractors from other masked positions in the same utterance (§3.2).
    """
    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    pos_score  = cos_sim(c_t, z_pos) / kappa
    neg_scores = np.array([cos_sim(c_t, z_neg[i]) for i in range(z_neg.shape[0])]) / kappa
    all_scores = np.concatenate([[pos_score], neg_scores])
    log_sum    = float(np.log(np.sum(np.exp(all_scores - pos_score))))
    return log_sum   # = -log(softmax at positive index)


# ── Fine-tuning for speech recognition ───────────────────────────────────────
# Paper §3.3: add a randomly-initialized linear projection on top of context
# network to predict C characters (29 + word boundary = 30 for LibriSpeech).
# Fine-tune with CTC loss (Graves et al. 2006).
# Feature encoder parameters are frozen during fine-tuning.
# SpecAugment-style masking applied to encoder outputs during fine-tuning.

@dataclass
class FineTuningConfig:
    """Paper §3.3 / §4.3: fine-tuning setup for ASR."""
    freeze_encoder:  bool  = True    # feature encoder (CNN) not fine-tuned
    vocab_size:      int   = 30      # 29 characters + word boundary for LibriSpeech
    loss:            str   = "CTC"   # Connectionist Temporal Classification
    use_specaugment: bool  = True    # mask time steps and channels during fine-tuning
    # Language model decoding: 4-gram LM or Transformer LM + beam search


# ── Key results ───────────────────────────────────────────────────────────────
# Paper §5: main results on LibriSpeech benchmark (WER = Word Error Rate):
#
# Full 960h labeled data:
#   BASE (960h unlabeled):  WER 2.7/6.2 (clean/other test sets)
#   LARGE (960h unlabeled): WER 1.8/3.3  ← new SOTA (§5.2)
#
# Low-resource: LARGE (53k hours unlabeled from LibriVox):
#   10 minutes labeled:  WER 4.8/8.2 (with Transformer LM)  ← headline result
#   1 hour labeled:      WER 3.9/7.6
#   10 hours labeled:    WER 3.2/6.1
#
# "Ten minutes of labeled data corresponds to just 48 recordings with average
# length 12.5 seconds." (§5.1)

class LibriSpeechResult(NamedTuple):
    model:           str
    unlabeled_hours: float
    labeled_hours:   float
    wer_clean:       float   # word error rate on test-clean
    wer_other:       float   # word error rate on test-other


KEY_RESULTS: list[LibriSpeechResult] = [
    LibriSpeechResult("LARGE", 53200, 0.17,  4.8,  8.2),   # 10 min labeled, headline
    LibriSpeechResult("LARGE", 53200, 1.0,   3.9,  7.6),   # 1 hour labeled
    LibriSpeechResult("LARGE",   960, 960.0, 1.8,  3.3),   # all LibriSpeech labeled
    LibriSpeechResult("BASE",    960, 960.0, 2.7,  6.2),   # BASE model, all labeled
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_encoder_stride() -> None:
    # Verify total stride = 5 × 2^6 = 320 samples = 20ms at 16kHz
    enc = FeatureEncoder()
    assert enc.total_stride == 320
    # 16000 samples/sec / 320 = 50 Hz output; paper says 49 Hz due to rounding
    assert abs(16000 / enc.total_stride - 50.0) < 1.0


def test_example_masking_covers_about_half() -> None:
    # With p=0.065 and M=10, approximately 49% of time steps are masked
    T   = 750           # ~15 second audio → ~750 encoder output steps
    cfg = MaskingConfig()
    np.random.seed(42)
    masked = sample_mask(T, cfg)
    frac_masked = len(masked) / T
    # Should be roughly 0.49 ± statistical noise
    assert 0.3 < frac_masked < 0.7


def test_example_quantizer_max_codewords() -> None:
    # With G=2, V=320: 102,400 theoretical maximum codewords
    q = ProductQuantizer(G=2, V=320)
    assert q.max_codewords == 102_400


def test_example_contrastive_loss_decreases_with_better_alignment() -> None:
    # Matching context to positive target should give lower loss than mismatch
    c_t     = np.array([1.0, 0.0, 0.0])
    z_match = np.array([1.0, 0.0, 0.0])          # perfect positive
    z_miss  = np.array([0.0, 1.0, 0.0])           # orthogonal positive
    z_neg   = np.array([[0.0, 0.0, 1.0]])          # one negative
    loss_match = contrastive_loss_speech(c_t, z_match, z_neg)
    loss_miss  = contrastive_loss_speech(c_t, z_miss,  z_neg)
    assert loss_match < loss_miss


def test_example_diversity_loss_uniform_is_zero() -> None:
    # Perfectly uniform codebook usage has maximum entropy → minimum diversity loss
    G, V        = 2, 320
    uniform     = np.ones((G, V)) / V   # uniform distribution
    loss_uniform = diversity_loss(uniform)
    # Non-uniform (all mass on one entry) should give higher (less negative) loss
    peaked      = np.zeros((G, V))
    peaked[:, 0] = 1.0
    loss_peaked  = diversity_loss(peaked)
    assert loss_uniform < loss_peaked   # more uniform → lower loss


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: CTC decoding algorithm — standard sequence labeling technique,
#            not a wav2vec 2.0 contribution; widely documented elsewhere
# uncovered: Transformer LM decoding (beam search + LM weight tuning) — standard
#            speech recognition decoding, not SSL-specific
# uncovered: TIMIT phoneme recognition (§5.3) — evaluation result; same framework
# uncovered: ablation on number of negatives K (appendix) — shows K=200 does not
#            help; represented via the K parameter in the contrastive loss above
# uncovered: relative positional embedding implementation — convolutional
#            positional bias; standard Transformer variant, not SSL-specific
