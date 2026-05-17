"""
van den Oord, Li, Vinyals (2018) — "Representation Learning with Contrastive Predictive Coding"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Protocol
import numpy as np


# ── Core insight ──────────────────────────────────────────────────────────────
# Paper §2 motivation: instead of predicting high-dimensional future observations
# x_{t+k} directly (expensive generative model), predict in latent space.
# Key: encode both context c_t and target z_{t+k}, then train via density ratio
# that preserves mutual information between x_{t+k} and c_t.
#
# "Slow features" argument: predicting k steps ahead forces the model to capture
# global structure (phonemes, objects) that spans many timesteps — not just local
# smoothness exploited by next-step prediction.


# ── Encoder: g_enc ────────────────────────────────────────────────────────────
# §2: non-linear encoder maps raw input x_t → latent z_t
# "potentially with lower temporal resolution" — e.g. stride-5 conv collapses
# 160 audio samples to a single 512-d vector (§3.1 audio experiment)

class Encoder(Protocol):
    def encode(self, x: np.ndarray) -> np.ndarray:
        """Map a raw input frame to a latent vector z_t."""
        ...


@dataclass
class ConvEncoder:
    """Paper §3.1: 5-layer strided CNN for audio, runs directly on 16KHz PCM."""
    strides: list[int] = field(default_factory=lambda: [5, 4, 2, 2, 2])   # total stride = 160
    latent_dim: int    = 512                                                # size of z_t


# ── Autoregressive model: g_ar ────────────────────────────────────────────────
# §2: g_ar summarizes z_{<=t} → context vector c_t
# Paper uses GRU with 256-d hidden state for audio, PixelCNN-style for images.
# c_t is the representation used for downstream tasks when extra context helps.

@dataclass
class AutoregressiveModel:
    """GRU (§3.1) or PixelCNN-style (§3.2) model that produces c_t from z_{<=t}."""
    context_dim: int = 256   # dimensionality of c_t (paper: 256 for audio GRU)

    def step(self, z_t: np.ndarray, hidden: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One GRU step: c_t, h_new = g_ar(z_t, h_prev). Pseudocode — not computed."""
        c_t = hidden   # stub: actual GRU computation omitted
        h_new = hidden
        return c_t, h_new


# ── Linear prediction heads: W_k ─────────────────────────────────────────────
# §2 eq. (2): density ratio f_k(x_{t+k}, c_t) = exp(z_{t+k}^T W_k c_t)
# One weight matrix W_k per prediction step k; paper predicts up to k=12 (audio)
# or k=5 rows (images). The log-bilinear form avoids learning a full generative model.

@dataclass
class PredictionHeads:
    """One linear mapping W_k per future timestep k (paper §2)."""
    context_dim: int   = 256
    latent_dim:  int   = 512
    k_steps:     int   = 12    # paper §3.1: predict 12 future steps for audio

    def score(
        self,
        z_future: np.ndarray,   # shape (latent_dim,)  — the "positive" z_{t+k}
        c_current: np.ndarray,  # shape (context_dim,) — the context c_t
        k: int,
    ) -> float:
        """
        f_k(x_{t+k}, c_t) = z_{t+k}^T W_k c_t   (paper §2, eq. 2).
        Proportional to p(x_{t+k}|c_t) / p(x_{t+k}).
        """
        # W_k would be a (latent_dim x context_dim) weight matrix per head
        _ = z_future, c_current, k  # pseudocode — actual matmul omitted
        return 0.0


# ── InfoNCE loss ──────────────────────────────────────────────────────────────
# §2 eq. (3): given a set X of N samples (1 positive + N-1 negatives drawn from
# p(x_{t+k})), classify which sample is the positive one.
# Optimizing this loss → f_k estimates the density ratio p(x_{t+k}|c_t) / p(x_{t+k}).
# Lower bound on mutual information: I(x_{t+k}; c_t) >= log(N) - L_N  (appendix).
#
# "InfoNCE" = Information Noise-Contrastive Estimation; extends NCE to multi-class.

def infonce_loss(
    scores: np.ndarray,   # shape (N,) — f_k(x_i, c_t) for i=0..N-1; x_0 is positive
) -> float:
    """
    L_N = -E[ log( f_k(x_{t+k}, c_t) / sum_{X} f_k(x_j, c_t) ) ]  (eq. 3).
    Categorical cross-entropy over N candidates; the positive sample is always index 0.
    """
    # softmax denominator
    exp_scores = np.exp(scores - scores.max())          # numerical stability
    log_prob_positive = scores[0] - np.log(exp_scores.sum())
    return -float(log_prob_positive)


# ── Negative sampling strategies ─────────────────────────────────────────────
# §3.1 ablation: negatives can be drawn from:
#   - mixed speakers (best for phone classification)
#   - same speaker only (isolates speech content)
#   - other examples in the minibatch (standard strategy)
# Negative sampling from within the same sequence captures speaker info but
# leaks low-level correlations.

@dataclass
class NegativeSamplingStrategy:
    within_sequence:   bool = False   # sample negatives from same utterance
    mixed_speaker:     bool = True    # mix speakers in the negative set (paper default)
    batch_size:        int  = 8       # paper: 8 GPUs × batch 8 → 64 negatives available


# ── CPC model combining all pieces ────────────────────────────────────────────
# Paper §2 Figure 1: z_t = g_enc(x_t), c_t = g_ar(z_{<=t}), score via W_k

@dataclass
class CPC:
    """
    Contrastive Predictive Coding model (paper §2).
    Encoder g_enc + autoregressive g_ar + k prediction heads W_k.
    Either z_t or c_t can be used as representation for downstream tasks.
    """
    encoder:       ConvEncoder          = field(default_factory=ConvEncoder)
    ar_model:      AutoregressiveModel  = field(default_factory=AutoregressiveModel)
    heads:         PredictionHeads      = field(default_factory=PredictionHeads)
    negatives:     NegativeSamplingStrategy = field(default_factory=NegativeSamplingStrategy)

    def representation(
        self,
        z_t:  np.ndarray,   # latent from encoder — use when no extra context needed
        c_t:  np.ndarray,   # context from GRU — use for speech recognition, RL
        use_context: bool = True,
    ) -> np.ndarray:
        """
        Paper §2: "either of z_t and c_t could be used as representation".
        c_t recommended when downstream task benefits from history (e.g. ASR).
        z_t may be better when no additional context is required.
        """
        return c_t if use_context else z_t


# ── Mutual information lower bound ────────────────────────────────────────────
# Appendix: minimizing InfoNCE loss L_N maximizes a lower bound on MI:
#   I(x_{t+k}; c_t) >= log(N) - L_N
# Bound tightens as N (number of negatives) grows — motivation for large batch / queue.

def mi_lower_bound(n_negatives: int, loss_value: float) -> float:
    """
    I(x_{t+k}; c_t) >= log(N) - L_N   (paper appendix).
    Larger N → tighter bound and higher max achievable MI estimate.
    """
    return float(np.log(n_negatives)) - loss_value


# ── Multi-modal application: four domains ─────────────────────────────────────
# Paper §3: same CPC mechanism applied to four domains, validating universality.
#
# Audio (§3.1): 16KHz PCM → 5-layer conv encoder → GRU → predict 12 future steps.
#   Probe: linear phone classifier on c_t; also captures speaker identity.
#
# Vision (§3.2): 7×7 grid of 64×64 crops → ResNet-v2-101 → PixelCNN autoregressive.
#   Predict representations of rows below current row (top-to-bottom).
#
# Text (§3.3): 1D-conv sentence encoder → GRU → predict 3 future sentences.
#   Trained on BookCorpus; evaluated on 5 NLP transfer tasks.
#
# RL (§3.4): CPC as auxiliary loss on top of A2C agent in DeepMind Lab 3D envs.
#   Agent predicts 30 future latents. Improves score on 4/5 games.

@dataclass
class ModalityConfig:
    name:             str
    encoder_type:     str   # "conv1d", "resnet", "conv1d_sentence", "conv_rl"
    ar_type:          str   # "gru", "pixelcnn", "gru_sentence", "lstm"
    k_steps_ahead:    int   # how many future steps to predict
    latent_dim:       int
    context_dim:      int


AUDIO_CONFIG = ModalityConfig(
    name="audio",
    encoder_type="conv1d",    # 5 strided-conv layers on 16KHz PCM
    ar_type="gru",
    k_steps_ahead=12,
    latent_dim=512,
    context_dim=256,
)

VISION_CONFIG = ModalityConfig(
    name="vision",
    encoder_type="resnet",    # ResNet-v2-101; outputs 7×7×1024
    ar_type="pixelcnn",       # row-GRU predicts next rows of 7×7 grid
    k_steps_ahead=5,          # 5 rows ahead in the 7×7 spatial grid
    latent_dim=1024,
    context_dim=1024,
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_infonce_with_negatives() -> None:
    # Illustrate InfoNCE: positive at index 0, 7 negatives
    # When all scores are equal, loss → log(N) (chance level)
    n = 8
    equal_scores = np.zeros(n)
    loss = infonce_loss(equal_scores)
    assert abs(loss - np.log(n)) < 1e-6   # L_N = log(N) at chance

    # When positive score is much higher, loss → 0
    high_scores = np.zeros(n)
    high_scores[0] = 10.0
    low_loss = infonce_loss(high_scores)
    assert low_loss < 0.01


def test_example_mi_bound_grows_with_n() -> None:
    # Larger N gives a higher MI lower bound for the same loss value
    loss = 1.5
    bound_64  = mi_lower_bound(64, loss)
    bound_256 = mi_lower_bound(256, loss)
    assert bound_256 > bound_64   # paper: "useful to use large values of N"


def test_example_representation_selection() -> None:
    # Illustrate the z_t vs c_t choice for downstream tasks
    z_t = np.ones(512)
    c_t = np.ones(256)
    model = CPC()
    rep_with_context = model.representation(z_t, c_t, use_context=True)
    rep_no_context   = model.representation(z_t, c_t, use_context=False)
    assert rep_with_context.shape == (256,)   # c_t for ASR / RL
    assert rep_no_context.shape   == (512,)   # z_t for classification with pooling


def test_example_audio_cpc_config() -> None:
    # Verify the audio modality config matches paper §3.1
    cfg = AUDIO_CONFIG
    assert cfg.k_steps_ahead == 12     # predict 12 future 10ms steps = 120ms
    assert cfg.context_dim == 256      # GRU hidden size
    # Total downsampling: 5 × 4 × 2 × 2 × 2 = 160 samples → 10ms at 16kHz
    total_stride = 5 * 4 * 2 * 2 * 2
    assert total_stride == 160


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: actual GRU / PixelCNN forward pass — implementation detail, not the
#            paper's conceptual contribution; pseudocode stub suffices
# uncovered: MINE equivalence (appendix) — f(x,c)=exp(F(x,c)) connects InfoNCE
#            to MINE estimator; primarily a theoretical observation, not a design choice
# uncovered: ImageNet top-1/top-5 accuracy tables (§3.2) — empirical benchmarks,
#            not conceptual structures
# uncovered: A2C RL setup details (§3.4) — RL infrastructure is ancillary;
#            the CPC auxiliary loss concept is covered in the main model above
# uncovered: t-SNE speaker visualization (§3.1) — qualitative result, no code insight
