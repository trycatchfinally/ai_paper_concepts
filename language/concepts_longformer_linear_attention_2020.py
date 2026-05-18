"""
Beltagy, Peters, Cohan (2020) — "Longformer: The Long-Document Transformer"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from typing import ClassVar, cast

import numpy as np


# --- Attention pattern types (Sec. 3.1, Fig. 2) ---

def sliding_window_mask(n: int, w: int) -> np.ndarray:
    """
    Sliding window attention (Fig. 2b): each token i attends to w//2 tokens
    on each side.  Complexity: O(n * w).

    Multiple stacked layers give a receptive field of l * w at the top layer,
    analogous to dilated CNNs — top layers see the whole sequence without
    paying quadratic cost.
    """
    mask = np.zeros((n, n), dtype=bool)
    half = w // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        mask[i, lo:hi] = True
    return mask


def dilated_sliding_window_mask(n: int, w: int, dilation: int) -> np.ndarray:
    """
    Dilated sliding window attention (Fig. 2c): sliding window with gaps of
    size `dilation` between attended positions.  Analogous to dilated CNNs
    (van den Oord et al., 2016).

    Receptive field: l * dilation * w.  Used in autoregressive LM experiments
    (Sec. 4.1) to reach sequences of up to 32K characters.
    Paper uses dilation only on 2 heads in higher layers (Sec. 4.1).
    """
    mask = np.zeros((n, n), dtype=bool)
    half = w // 2
    for i in range(n):
        for k in range(-half, half + 1):
            j = i + k * dilation
            if 0 <= j < n:
                mask[i, j] = True
    return mask


def global_attention_mask(n: int, global_indices: list[int]) -> np.ndarray:
    """
    Global attention (Fig. 2d): selected tokens attend to ALL tokens and all tokens
    attend to them.  Symmetric by design (Sec. 3.1).

    Task-specific:
    - Classification: [CLS] token gets global attention.
    - QA: all question tokens get global attention.

    The number of global tokens is small and independent of n, so combined
    complexity remains O(n).
    """
    mask = np.zeros((n, n), dtype=bool)
    for g in global_indices:
        mask[g, :] = True    # global token attends to all
        mask[:, g] = True    # all tokens attend to global token
    return mask


def longformer_attention_mask(
    n: int,
    w: int,
    global_indices: list[int],
    dilation: int = 1,
) -> np.ndarray:
    """
    Full Longformer attention mask: sliding window (possibly dilated) + global.
    Drop-in replacement for full self-attention (Sec. 3).
    """
    local_mask = (
        dilated_sliding_window_mask(n, w, dilation)
        if dilation > 1
        else sliding_window_mask(n, w)
    )
    global_mask = global_attention_mask(n, global_indices)
    return cast(np.ndarray, local_mask | global_mask)


def complexity_ratio(n: int, w: int) -> float:
    """
    Ratio of Longformer attention operations to full attention.
    Approaches 0 as n grows — demonstrates linear vs. quadratic scaling.
    """
    longformer_ops = float(n * w)
    full_ops = float(n * n)
    return longformer_ops / full_ops


# --- Separate projection matrices for global attention (Sec. 3.1) ---

@dataclass
class DualProjectionAttention:
    """
    Longformer uses two sets of Q, K, V projections (Sec. 3.1):
      - Qs, Ks, Vs: for sliding window (local) attention
      - Qg, Kg, Vg: for global attention

    Both sets are initialized identically; the model learns to differentiate.
    Ablation on WikiHop shows removing separate projections drops 1.6 points (Tab. 10).
    """
    d_model: int

    # sliding window projections
    Qs: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    Ks: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    Vs: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    # global projections — initialized to match Qs, Ks, Vs
    Qg: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    Kg: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    Vg: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def __post_init__(self) -> None:
        d = self.d_model
        if self.Qs.size == 0:
            self.Qs = np.eye(d)
            self.Ks = np.eye(d)
            self.Vs = np.eye(d)
            # Initialized to match sliding projections (Sec. 3.1)
            self.Qg = self.Qs.copy()
            self.Kg = self.Ks.copy()
            self.Vg = self.Vs.copy()


# --- Position embedding extension (Sec. 5) ---

def extend_position_embeddings(
    roberta_embeds: np.ndarray,   # shape (512, d_model) — RoBERTa's pretrained embeddings
    target_length: int,           # e.g., 4096
) -> np.ndarray:
    """
    Extend RoBERTa's 512-position embeddings to target_length by repeatedly copying.
    Preserves the learned local structure at every 512-token boundary (Sec. 5).

    Rationale from Clark et al. (2019): BERT attention has strong local bias (next/prev
    token), so copying preserves this pattern everywhere except partition boundaries.
    Table 5 shows copy initialization vastly outperforms random initialization.
    """
    d = roberta_embeds.shape[1]
    n_copies = (target_length + 511) // 512  # ceiling division
    tiled = np.tile(roberta_embeds, (n_copies, 1))[:target_length]
    return tiled


# --- Staged training procedure for autoregressive LM (Sec. 4.2) ---

@dataclass
class TrainingPhase:
    """
    One phase of staged training (Sec. 4.2).  Longformer doubles window size and
    sequence length each phase, halving the learning rate.
    This lets the model learn local context first (fast, short sequences) before
    learning long-range dependencies (slow, long sequences).
    """
    phase: int
    seq_length: int    # doubles each phase; starts at 2,048
    window_size: int   # doubles each phase
    learning_rate: float  # halves each phase


def build_training_schedule(
    n_phases: int = 5,
    initial_seq_len: int = 2048,
    initial_window: int = 32,
    initial_lr: float = 2.5e-4,
) -> list[TrainingPhase]:
    """
    Staged training: 5 phases, each doubling seq_len and window, halving LR.
    Final phase: seq_len = 2048 * 2^4 = 32,768 (approx 23,040 used in practice).
    """
    phases = []
    sl, w, lr = initial_seq_len, initial_window, initial_lr
    for i in range(n_phases):
        phases.append(TrainingPhase(phase=i + 1, seq_length=sl, window_size=w, learning_rate=lr))
        sl = sl * 2
        w = w * 2
        lr = lr / 2.0
    return phases


# --- Longformer-Encoder-Decoder (LED) for seq2seq (Sec. 7) ---

@dataclass
class LEDConfig:
    """
    LED variant: encoder uses Longformer's local+global attention (linear in input length).
    Decoder uses full attention to all encoder positions and previous decoder positions.
    Initialized from BART with position embeddings extended to 16K (Sec. 7).

    On arXiv summarization, LED-large with 16K input matches/exceeds BigBird at 4K.
    """
    encoder_max_len: int = 16384    # extended from BART's 1K
    encoder_window_size: int = 1024
    decoder_max_len: int = 1024     # decoder uses full attention; shorter output
    n_encoder_layers: int = 12      # LED-large
    n_decoder_layers: int = 12


# --- Tests ---

def test_example_sliding_window_self_attention() -> None:
    """Every token attends to itself in sliding window (diagonal is all True)."""
    mask = sliding_window_mask(n=16, w=4)
    assert mask.diagonal().all()


def test_example_global_attention_symmetric() -> None:
    """Global token at index 0 makes mask symmetric for that row/column."""
    mask = global_attention_mask(n=8, global_indices=[0])
    assert mask[0, :].all()
    assert mask[:, 0].all()


def test_example_complexity_ratio_decreases() -> None:
    """Longformer becomes relatively cheaper as sequence grows."""
    r1 = complexity_ratio(n=512, w=64)
    r2 = complexity_ratio(n=4096, w=64)
    assert r2 < r1


def test_example_extend_position_embeddings_shape() -> None:
    """Extended embeddings have shape (target_length, d_model)."""
    roberta_embeds = np.random.randn(512, 768)
    extended = extend_position_embeddings(roberta_embeds, target_length=4096)
    assert extended.shape == (4096, 768)


def test_example_extend_position_embeddings_copies() -> None:
    """First 512 positions of extended embeddings match RoBERTa's."""
    roberta_embeds = np.random.randn(512, 768)
    extended = extend_position_embeddings(roberta_embeds, target_length=1024)
    assert np.allclose(extended[:512], roberta_embeds)
    assert np.allclose(extended[512:1024], roberta_embeds)


def test_example_training_schedule_length() -> None:
    """Schedule has the requested number of phases."""
    schedule = build_training_schedule(n_phases=5)
    assert len(schedule) == 5


def test_example_training_schedule_doubling() -> None:
    """Each phase doubles seq_length."""
    schedule = build_training_schedule(n_phases=3, initial_seq_len=2048)
    assert schedule[1].seq_length == 4096
    assert schedule[2].seq_length == 8192


def test_example_dilated_window_reaches_farther() -> None:
    """With dilation=2 and w=3 (half=1), token 10 reaches position 12 (k=1, step=2)."""
    n = 20
    no_dilation = sliding_window_mask(n=n, w=3)   # half=1: reaches only ±1
    with_dilation = dilated_sliding_window_mask(n=n, w=3, dilation=2)  # half=1, step=2: reaches ±2
    # token 10 with dilation=2: attends to 10+1*2=12 (beyond the window-1 reach of 11)
    assert with_dilation[10, 12]
    assert not no_dilation[10, 12]


# uncovered: CUDA TVM kernel implementation (App. A) — GPU engineering; not conceptual
# uncovered: chunk-based vectorized attention (Longformer-chunks) — implementation optimization
# uncovered: full ablation table (Tab. 10) — empirical, model already illustrated
# uncovered: coreference TF+PyTorch interop hack (App. D) — implementation detail
