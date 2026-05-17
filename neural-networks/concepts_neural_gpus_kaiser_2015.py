"""
Kaiser & Sutskever (2015) — Neural GPUs Learn Algorithms
ICLR 2016. arXiv:1511.07275

NOTE: Learning artifact. Models the paper's core ideas in typed, runnable
Python (stdlib + numpy only). Not a reproduction of training results.

Key contributions:
1. Convolutional Gated Recurrent Unit (CGRU) — replaces sequential GRU with
   spatially-parallel convolutions over a 2-D "mental image" tensor.
2. Neural GPU architecture — applies l CGRU layers for n time steps (n =
   input length), achieving O(n) parallel computation analogous to a cellular
   automaton.
3. Parameter sharing relaxation — trains with r independent parameter sets,
   gradually pulls them toward a shared set; essential for learning
   multiplication.
4. Length generalisation — trained on ≤20-bit numbers, zero errors on 2000-bit
   inputs (first neural net to learn a superlinear-time algorithm this way).
5. Training tricks — curriculum learning, gradient noise, small recurrent
   dropout, gate cutoff sigmoid.
"""
# fmt: off
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CGRUKernelBank:
    """
    Weight tensors for one Convolutional Gated Recurrent Unit layer.

    Shapes follow the paper:  kernel bank U has shape [kw, kh, m, m].
    Three kernel banks (update gate, reset gate, candidate) plus biases.
    """
    m: int                      # number of feature maps
    kw: int = 3                 # kernel width
    kh: int = 3                 # kernel height
    # update gate
    U_update: np.ndarray = field(default_factory=lambda: np.array([]))
    B_update: np.ndarray = field(default_factory=lambda: np.array([]))
    # reset gate
    U_reset:  np.ndarray = field(default_factory=lambda: np.array([]))
    B_reset:  np.ndarray = field(default_factory=lambda: np.array([]))
    # candidate
    U_cand:   np.ndarray = field(default_factory=lambda: np.array([]))
    B_cand:   np.ndarray = field(default_factory=lambda: np.array([]))

    def __post_init__(self) -> None:
        shape = (self.kw, self.kh, self.m, self.m)
        rng = np.random.default_rng(0)
        scale = 0.01
        for attr in ("U_update", "U_reset", "U_cand"):
            if getattr(self, attr).size == 0:
                object.__setattr__(self, attr, rng.normal(0, scale, shape))
        for attr in ("B_update", "B_reset", "B_cand"):
            if getattr(self, attr).size == 0:
                object.__setattr__(self, attr, np.zeros(self.m))


@dataclass
class NeuralGPUConfig:
    """Hyperparameters from the paper (Section 2 + Section 3.3)."""
    num_layers: int   = 2    # l in the paper
    width: int        = 4    # w (spatial width of mental image)
    m: int            = 24   # feature maps per mental image cell
    kw: int           = 3    # convolution kernel width
    kh: int           = 3    # convolution kernel height
    vocab_size: int   = 4    # symbols: {0, 1, +/*, PAD}
    relaxation_r: int = 6    # number of relaxed parameter sets


class BinaryTask(NamedTuple):
    """One example for binary addition or multiplication."""
    input_symbols: list[int]   # encoded token ids, length n = 2d+1
    target_symbols: list[int]  # output token ids, length n (right-padded)
    d: int                     # number of bits per operand


# ---------------------------------------------------------------------------
# 1. GRU — baseline sequential unit (for contrast with CGRU)
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-x)))


def gate_cutoff_sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Modified sigmoid from Section 3.3: 1.2 * sigma(x) - 0.1, clipped to [0,1].
    Slightly harder saturation than standard sigmoid.
    """
    return np.asarray(np.clip(1.2 * sigmoid(x) - 0.1, 0.0, 1.0))


def gru_step(
    x: np.ndarray,  # [input_dim]
    s: np.ndarray,  # [state_dim]
    W:  np.ndarray, W_u: np.ndarray, W_r: np.ndarray,
    U:  np.ndarray, U_u: np.ndarray, U_r: np.ndarray,
    B:  np.ndarray, B_u: np.ndarray, B_r: np.ndarray,
) -> np.ndarray:
    """Standard GRU step (equation 1 in paper). Returns new state [state_dim]."""
    u = sigmoid(np.asarray(W_u @ x + U_u @ s + B_u))
    r = sigmoid(np.asarray(W_r @ x + U_r @ s + B_r))
    h = np.tanh(np.asarray(W @ x + U @ (r * s) + B))
    return np.asarray(u * s + (1.0 - u) * h)


def _rand_matrix(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    return np.asarray(rng.normal(0, 0.1, (rows, cols)))


def test_example_gru_gates() -> None:
    """GRU update gate near 1 preserves state; near 0 replaces it."""
    rng = np.random.default_rng(42)
    dim = 8
    W,  Wu, Wr = _rand_matrix(rng, dim, dim), _rand_matrix(rng, dim, dim), _rand_matrix(rng, dim, dim)
    U,  Uu, Ur = _rand_matrix(rng, dim, dim), _rand_matrix(rng, dim, dim), _rand_matrix(rng, dim, dim)
    B, Br = np.zeros(dim), np.zeros(dim)

    s0 = np.ones(dim)
    x  = np.zeros(dim)

    # force update gate to ~1 → state barely changes
    Bu = np.full(dim, 10.0)
    s1 = gru_step(x, s0, W, Wu, Wr, U, Uu, Ur, B, Bu, Br)
    assert np.allclose(s1, s0, atol=1e-3), "high update gate should preserve state"

    # force update gate to ~0 → state replaced by candidate
    Bu = np.full(dim, -10.0)
    s2 = gru_step(x, s0, W, Wu, Wr, U, Uu, Ur, B, Bu, Br)
    assert not np.allclose(s2, s0, atol=0.1), "low update gate should change state"


# ---------------------------------------------------------------------------
# 2. CGRU — convolutional generalisation of GRU
# ---------------------------------------------------------------------------

def conv2d(s: np.ndarray, U: np.ndarray) -> np.ndarray:
    """
    Minimal 2-D convolution with zero padding, stride 1.
    s: [w, h, m_in]    U: [kw, kh, m_in, m_out]  → [w, h, m_out]

    Matches the formula in Section 2:
        (U * s)[x, y, i] = sum_{u,v,c}  s[x+u, y+v, c] * U[u, v, c, i]
    with zero padding for out-of-bounds indices.
    """
    w, h, m_in = s.shape
    kw, kh, _, m_out = U.shape
    pad_w, pad_h = kw // 2, kh // 2
    s_pad = np.pad(s, ((pad_w, pad_w), (pad_h, pad_h), (0, 0)))
    out = np.zeros((w, h, m_out))
    for u in range(kw):
        for v in range(kh):
            # s_pad[u:u+w, v:v+h, :] is [w, h, m_in]
            patch = s_pad[u:u + w, v:v + h, :]          # [w, h, m_in]
            out += np.asarray(patch @ U[u, v, :, :])    # broadcast [w,h,m_in]@[m_in,m_out]
    return out


def cgru_step(s: np.ndarray, kb: CGRUKernelBank) -> np.ndarray:
    """
    One CGRU step (equation 2 in paper).
    s: [w, h, m]  →  s_new: [w, h, m]
    """
    u = gate_cutoff_sigmoid(conv2d(s, kb.U_update) + kb.B_update)
    r = gate_cutoff_sigmoid(conv2d(s, kb.U_reset)  + kb.B_reset)
    h = np.tanh(np.asarray(conv2d(r * s, kb.U_cand) + kb.B_cand))
    return np.asarray(u * s + (1.0 - u) * h)


def test_example_cgru_shape_preservation() -> None:
    """CGRU output must have same spatial shape as input mental image."""
    cfg = NeuralGPUConfig()
    kb = CGRUKernelBank(m=cfg.m, kw=cfg.kw, kh=cfg.kh)
    n = 9   # sequence length
    s = np.random.default_rng(1).normal(0, 0.01, (cfg.width, n, cfg.m))
    s_new = cgru_step(s, kb)
    assert s_new.shape == s.shape, f"expected {s.shape}, got {s_new.shape}"


def test_example_gate_cutoff_sigmoid() -> None:
    """Gate cutoff clips to [0, 1] and is strictly inside for moderate inputs."""
    x = np.array([-100.0, -1.0, 0.0, 1.0, 100.0])
    y = gate_cutoff_sigmoid(x)
    assert float(y[0]) == 0.0,  "large negative should clip to 0"
    assert float(y[-1]) == 1.0, "large positive should clip to 1"
    assert 0.0 < float(y[2]) < 1.0, "zero input should be strictly between 0 and 1"


# ---------------------------------------------------------------------------
# 3. Neural GPU forward pass
# ---------------------------------------------------------------------------

def neural_gpu_forward(
    input_ids: list[int],
    embedding: np.ndarray,           # [vocab, m]
    kernel_banks: list[CGRUKernelBank],   # length = num_layers
    output_matrix: np.ndarray,       # [m, vocab]
    width: int = 4,
) -> list[int]:
    """
    Full Neural GPU forward pass (Section 2).

    1. Embed input into first column of mental image s0  [w, n, m].
    2. Apply l CGRU layers for n time steps.
    3. Read output from first column of s_n via output_matrix.

    Returns predicted token ids.
    """
    n = len(input_ids)
    m = embedding.shape[1]

    # --- build initial mental image s0 ---
    s = np.zeros((width, n, m))
    for k, tok in enumerate(input_ids):
        s[0, k, :] = embedding[tok]

    # --- iterate n steps (each step applies all layers) ---
    for _t in range(n):
        for kb in kernel_banks:
            s = cgru_step(s, kb)

    # --- read output from first column ---
    logits = s[0, :, :] @ output_matrix    # [n, vocab]
    return list(np.argmax(logits, axis=-1).tolist())


def test_example_neural_gpu_output_shape() -> None:
    """Forward pass returns one predicted token per input position."""
    cfg = NeuralGPUConfig()
    rng = np.random.default_rng(7)
    embedding = rng.normal(0, 0.01, (cfg.vocab_size, cfg.m))
    kernel_banks = [CGRUKernelBank(m=cfg.m) for _ in range(cfg.num_layers)]
    output_matrix = rng.normal(0, 0.01, (cfg.m, cfg.vocab_size))

    n = 9   # 2*4+1 for 4-bit addition
    input_ids = [0, 1, 0, 1, 2, 1, 0, 1, 0]   # two 4-bit numbers + '+' symbol
    preds = neural_gpu_forward(input_ids, embedding, kernel_banks, output_matrix,
                               width=cfg.width)
    assert len(preds) == n, f"expected {n} predictions, got {len(preds)}"
    assert all(0 <= p < cfg.vocab_size for p in preds)


# ---------------------------------------------------------------------------
# 4. Binary arithmetic encoding / decoding
# ---------------------------------------------------------------------------

# Token vocabulary for binary addition: {0: '0', 1: '1', 2: '+', 3: PAD}
# Token vocabulary for binary multiplication: {0: '0', 1: '1', 2: '*', 3: PAD}
OP_ADD = 2
OP_MUL = 2   # same position, different tasks
PAD    = 3


def encode_binary_addition(a: int, b: int, d: int) -> BinaryTask:
    """
    Encode integers a, b into a lower-endian binary addition task of width d.
    Input sequence: a_bits (d) + ['+'] + b_bits (d)  → length 2d+1.
    Output sequence: (a+b)_bits (d+1) padded to 2d+1.
    """
    def to_bits(x: int, width: int) -> list[int]:
        return [(x >> i) & 1 for i in range(width)]

    a_bits = to_bits(a, d)
    b_bits = to_bits(b, d)
    c_bits = to_bits(a + b, d + 1)

    inp = a_bits + [OP_ADD] + b_bits                        # length 2d+1
    tgt = c_bits + [PAD] * (2 * d + 1 - len(c_bits))       # pad to 2d+1
    return BinaryTask(inp, tgt, d)


def decode_lower_endian(bits: list[int]) -> int:
    """Recover integer from lower-endian bit list (LSB first)."""
    return sum(b * (2 ** i) for i, b in enumerate(bits))


def test_example_binary_encoding_roundtrip() -> None:
    """Encoding and decoding should be consistent for small examples."""
    a, b, d = 5, 14, 4           # paper example: 5 + 14 = 19
    task = encode_binary_addition(a, b, d)
    assert len(task.input_symbols) == 2 * d + 1
    assert task.input_symbols[d] == OP_ADD   # operator in the middle

    # Recover a from first d bits
    a_bits = task.input_symbols[:d]
    assert decode_lower_endian(a_bits) == a

    # Recover a+b from target (drop PAD)
    result_bits = [t for t in task.target_symbols if t != PAD]
    assert decode_lower_endian(result_bits) == a + b


def test_example_binary_multiplication_manual() -> None:
    """Paper example: 6 * 10 = 60 in lower-endian binary."""
    # 6  = 0b000110  → lower-endian 6-bit: [0, 1, 1, 0, 0, 0]
    # 10 = 0b001010  → lower-endian 6-bit: [0, 1, 0, 1, 0, 0]
    # 60 = 0b111100  → lower-endian 6-bit: [0, 0, 1, 1, 1, 1]

    def to_bits(x: int, w: int) -> list[int]:
        return [(x >> i) & 1 for i in range(w)]

    assert to_bits(6, 6)  == [0, 1, 1, 0, 0, 0]
    assert to_bits(10, 6) == [0, 1, 0, 1, 0, 0]
    assert to_bits(60, 6) == [0, 0, 1, 1, 1, 1]
    assert decode_lower_endian([0, 0, 1, 1, 1, 1]) == 60


# ---------------------------------------------------------------------------
# 5. Parameter sharing relaxation
# ---------------------------------------------------------------------------

@dataclass
class RelaxedParams:
    """
    r independent copies of a parameter vector, with a pull toward their mean.

    During training, each time step t uses copy t % r.  A regularisation term
    sum_i || theta_i - mean(theta) ||^2 * pull_factor is added to the loss.
    When curriculum finishes, the copies are averaged into one shared set.
    """
    r: int
    param_shape: tuple[int, ...]
    pull_factor: float = 0.0

    def __post_init__(self) -> None:
        rng = np.random.default_rng(99)
        self.copies: list[np.ndarray] = [
            rng.normal(0, 0.01, self.param_shape) for _ in range(self.r)
        ]

    def get(self, t: int) -> np.ndarray:
        """Return the parameter copy for time step t."""
        return self.copies[t % self.r]

    def mean(self) -> np.ndarray:
        return np.asarray(np.mean(np.stack(self.copies), axis=0))

    def regularisation_loss(self) -> float:
        """Pull penalty: sum of squared distances from the shared mean."""
        mu = self.mean()
        total = sum(float(np.sum(np.asarray((c - mu) ** 2))) for c in self.copies)
        return float(self.pull_factor * total)

    def consolidate(self) -> np.ndarray:
        """Average all copies into one shared parameter set (end of curriculum)."""
        return self.mean()


def test_example_relaxed_params_consolidation() -> None:
    """After consolidation, result equals the mean of all copies."""
    rp = RelaxedParams(r=6, param_shape=(8,))
    consolidated = rp.consolidate()
    expected = rp.mean()
    assert np.allclose(consolidated, expected)


def test_example_relaxed_params_pull_loss_zero_when_identical() -> None:
    """If all copies are identical, the pull loss is zero."""
    rp = RelaxedParams(r=3, param_shape=(4,), pull_factor=1.0)
    shared = np.ones(4)
    for i in range(rp.r):
        rp.copies[i] = shared.copy()
    assert math.isclose(rp.regularisation_loss(), 0.0, abs_tol=1e-12)


def test_example_relaxed_params_pull_loss_positive_when_diverged() -> None:
    """If copies differ, the pull loss is positive."""
    rp = RelaxedParams(r=2, param_shape=(4,), pull_factor=1.0)
    rp.copies[0] = np.zeros(4)
    rp.copies[1] = np.ones(4)
    assert rp.regularisation_loss() > 0.0


# ---------------------------------------------------------------------------
# 6. Curriculum learning schedule
# ---------------------------------------------------------------------------

@dataclass
class CurriculumScheduler:
    """
    Curriculum as described in Section 3.3.

    Advance digit count d when fully-correct rate on current d exceeds threshold.
    With probability p_random, sample a random d from [1, d_max] instead.
    """
    d_max: int
    threshold: float = 0.90
    p_random: float  = 0.20
    current_d: int   = 1

    def should_advance(self, accuracy: float) -> bool:
        return accuracy >= self.threshold and self.current_d < self.d_max

    def advance(self) -> None:
        if self.current_d < self.d_max:
            self.current_d += 1

    def sample_d(self, rng: np.random.Generator) -> int:
        if rng.random() < self.p_random:
            return int(rng.integers(1, self.current_d + 1))
        return self.current_d


def test_example_curriculum_advances_on_threshold() -> None:
    """Curriculum advances digit count when accuracy crosses 90%."""
    sched = CurriculumScheduler(d_max=20, threshold=0.90)
    assert sched.current_d == 1
    assert not sched.should_advance(0.89)
    assert sched.should_advance(0.91)
    sched.advance()
    assert sched.current_d == 2


def test_example_curriculum_does_not_exceed_max() -> None:
    """Curriculum stops advancing at d_max."""
    sched = CurriculumScheduler(d_max=3, threshold=0.5, current_d=3)
    assert not sched.should_advance(1.0)
    sched.advance()
    assert sched.current_d == 3   # stays at max


def test_example_curriculum_random_sampling() -> None:
    """With p_random=1.0, sampled d is always in [1, current_d]."""
    sched = CurriculumScheduler(d_max=20, p_random=1.0, current_d=5)
    rng = np.random.default_rng(0)
    for _ in range(50):
        d = sched.sample_d(rng)
        assert 1 <= d <= 5


# ---------------------------------------------------------------------------
# 7. Gradient noise schedule
# ---------------------------------------------------------------------------

def gradient_noise_std(
    step: int,
    noise_scale: float,
    error_fraction: float,
) -> float:
    """
    Gradient noise standard deviation from Section 3.3.

    sigma(t) = noise_scale * error_fraction / step^(1/4)

    error_fraction is the fraction of non-fully-correct outputs in the batch,
    which is 0 for a perfect model so noise vanishes on convergence.
    """
    if step <= 0:
        return 0.0
    return float(noise_scale * error_fraction / (step ** 0.25))


def test_example_gradient_noise_decreases_with_steps() -> None:
    """Gradient noise decreases as training progresses."""
    std_early = gradient_noise_std(step=1,    noise_scale=0.01, error_fraction=1.0)
    std_late  = gradient_noise_std(step=10000, noise_scale=0.01, error_fraction=1.0)
    assert std_early > std_late


def test_example_gradient_noise_zero_for_perfect_model() -> None:
    """Gradient noise is zero when all outputs are correct (error_fraction=0)."""
    std = gradient_noise_std(step=100, noise_scale=0.5, error_fraction=0.0)
    assert std == 0.0


# ---------------------------------------------------------------------------
# 8. Cellular automaton analogy (computational power argument)
# ---------------------------------------------------------------------------

def cellular_automaton_step(
    state: list[int],
    rule: dict[tuple[int, int, int], int],
) -> list[int]:
    """
    One step of a 1-D elementary cellular automaton with periodic boundary.

    The paper draws an analogy: a Neural GPU is like a dense, gated cellular
    automaton.  Cellular automata can multiply two n-bit numbers in O(n) steps
    using Atrubin's algorithm; the Neural GPU inherits this potential.
    """
    n = len(state)
    new_state: list[int] = []
    for i in range(n):
        left  = state[(i - 1) % n]
        center = state[i]
        right = state[(i + 1) % n]
        new_state.append(rule.get((left, center, right), 0))
    return new_state


def test_example_cellular_automaton_rule110() -> None:
    """Rule 110 (Turing-complete) evolves correctly for one step."""
    # Rule 110: output bit for each (left, center, right) neighbourhood
    rule110: dict[tuple[int, int, int], int] = {
        (1, 1, 1): 0,
        (1, 1, 0): 1,
        (1, 0, 1): 1,
        (1, 0, 0): 0,
        (0, 1, 1): 1,
        (0, 1, 0): 1,
        (0, 0, 1): 1,
        (0, 0, 0): 0,
    }
    state = [0, 0, 1, 0, 0]
    next_state = cellular_automaton_step(state, rule110)
    # expected: for each cell, look up (left, center, right) in rule110
    expected = [
        rule110[(state[-1], state[0], state[1])],
        rule110[(state[0],  state[1], state[2])],
        rule110[(state[1],  state[2], state[3])],
        rule110[(state[2],  state[3], state[4])],
        rule110[(state[3],  state[4], state[0])],
    ]
    assert next_state == expected


# ── Uncovered ──
# - Actual training loop with Adam optimiser and gradient clipping (norm ≤ 1)
# - Full 729-run grid search over 6 hyperparameters
# - Atrubin's O(n)-step parallel multiplication algorithm for cellular automata
# - Multi-layer CGRU forward pass with l=2 layers (only single layer shown)
# - Dropout applied to the full mental image s_t at each step t
# - Ensemble averaging of 5 models for robustness
# - Decimal-input experiments and failure modes
# - Embedding matrix E and output matrix O parameter learning
# - Comparison to stackRNN and LSTM+A baselines (Table 1)
