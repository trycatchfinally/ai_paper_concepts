"""
Graves, Wayne & Danihelka (2014) — "Neural Turing Machines"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import numpy as np
from typing import NamedTuple

# ── Memory and Read ────────────────────────────────────────────────────────────

class NTMState(NamedTuple):
    memory: np.ndarray      # M_t: N×M matrix (N locations, M vector size) — §3
    read_weights: np.ndarray  # w_t from previous read head — N-dim attention vector
    write_weights: np.ndarray # w_t from previous write head — N-dim attention vector


def ntm_read(memory: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """§3.1 Reading: r_t = sum_i w_t(i) * M_t(i) — convex combination of rows."""
    # weights: N-dim, memory: N×M — result is length-M read vector r_t
    return (weights[:, None] * memory).sum(axis=0)  # type: ignore[no-any-return]


def ntm_erase(memory: np.ndarray, weights: np.ndarray, erase: np.ndarray) -> np.ndarray:
    """§3.2 Writing (erase step): M̃_t(i) = M_{t-1}(i) * [1 - w_t(i)*e_t].
    Memory location i is zeroed only when both weight and erase element equal 1."""
    # erase: M-dim vector with values in (0,1)
    # outer product w_t(i)*e_t gives N×M erase matrix
    erase_matrix = np.outer(weights, erase)          # N×M
    return memory * (1.0 - erase_matrix)


def ntm_add(memory: np.ndarray, weights: np.ndarray, add: np.ndarray) -> np.ndarray:
    """§3.2 Writing (add step): M_t(i) = M̃_t(i) + w_t(i)*a_t.
    Add vector a_t allows fine-grained control over which elements are modified."""
    add_matrix = np.outer(weights, add)              # N×M
    return memory + add_matrix


def ntm_write(
    memory: np.ndarray,
    weights: np.ndarray,
    erase: np.ndarray,
    add: np.ndarray,
) -> np.ndarray:
    """§3.2 Combined erase-then-add write. Differentiable because both steps are."""
    return ntm_add(ntm_erase(memory, weights, erase), weights, add)


# ── Addressing: Content-Based ─────────────────────────────────────────────────

def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """K[u,v] in §3.3.1 — similarity measure used for content addressing."""
    norm_u = float(np.linalg.norm(u))
    norm_v = float(np.linalg.norm(v))
    if norm_u == 0.0 or norm_v == 0.0:
        return 0.0
    return float(np.dot(u, v)) / (norm_u * norm_v)


def content_addressing(
    memory: np.ndarray,
    key: np.ndarray,
    beta: float,
) -> np.ndarray:
    """§3.3.1 Content-based weighting w^c_t.
    key: length-M query vector k_t emitted by head.
    beta: key strength β_t ≥ 1 — sharpens or attenuates focus precision."""
    similarities = np.array([cosine_similarity(key, memory[i]) for i in range(len(memory))])
    # softmax of beta * similarity — higher beta → sharper focus
    logits = beta * similarities
    logits -= logits.max()                           # numerical stability
    w_c: np.ndarray = np.exp(logits)
    w_c /= w_c.sum()
    return w_c


# ── Addressing: Location-Based ────────────────────────────────────────────────

def interpolate_weights(
    w_prev: np.ndarray,
    w_c: np.ndarray,
    gate: float,
) -> np.ndarray:
    """§3.3.2 Interpolation gate g_t ∈ (0,1) blends previous weight with content weight.
    gate=0 → ignore content system; gate=1 → ignore previous location."""
    return gate * w_c + (1.0 - gate) * w_prev


def circular_convolve(weights: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """§3.3.2 Rotational shift via circular convolution — Eq.(8).
    shift: normalized distribution over allowed integer shifts (e.g. [-1,0,1]).
    Enables iteration through memory addresses (location-based addressing)."""
    n = len(weights)
    result = np.zeros(n)
    # shift distribution is centered; index s maps to actual shift s - len//2
    half = len(shift) // 2
    for s, s_weight in enumerate(shift):
        actual_shift = s - half
        for i in range(n):
            result[i] += s_weight * weights[(i - actual_shift) % n]
    return result


def sharpen_weights(weights: np.ndarray, gamma: float) -> np.ndarray:
    """§3.3.2 Sharpening via γ_t ≥ 1 — Eq.(9).
    Combats leakage/dispersion caused by non-sharp shift weightings.
    Higher γ → more focused attention on single location."""
    sharpened: np.ndarray = weights ** gamma
    sharpened /= sharpened.sum()
    return sharpened


def location_based_addressing(
    w_prev: np.ndarray,
    w_c: np.ndarray,
    gate: float,
    shift: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """§3.3 Full addressing pipeline: interpolate → convolve → sharpen.
    Supports three modes: pure content, content-then-shift, pure iteration."""
    w_g = interpolate_weights(w_prev, w_c, gate)  # interpolation gate
    w_tilde = circular_convolve(w_g, shift)       # rotational shift
    return sharpen_weights(w_tilde, gamma)        # sharpening


# ── Controller and Head Outputs ───────────────────────────────────────────────

class HeadOutputs(NamedTuple):
    """Outputs emitted by a read or write head from the controller network — §3.4."""
    key: np.ndarray        # k_t: length-M query vector for content addressing
    beta: float            # β_t ≥ 1: key strength (sharpness of content focus)
    gate: float            # g_t ∈ (0,1): interpolation gate
    shift: np.ndarray      # s_t: normalized shift distribution over allowed shifts
    gamma: float           # γ_t ≥ 1: sharpening exponent
    # write heads also emit erase e_t and add a_t vectors (not shown here)


def feedforward_controller_step(
    x_t: np.ndarray,
    r_prev: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """§3.4 Feedforward controller: h_t = tanh(W [x_t; r_{t-1}]).
    Alternative to LSTM controller — more transparent memory access patterns.
    With single read head, can only perform unary vector transform per step."""
    combined = np.concatenate([x_t, r_prev])
    return np.tanh(W @ combined)  # type: ignore[no-any-return]


# ── Algorithmic Tasks ─────────────────────────────────────────────────────────

def copy_task_pseudocode() -> list[str]:
    """§4.1 The copy algorithm NTM learns — combining content+location addressing.
    NTM infers this program structure from input/output examples alone."""
    return [
        "initialise: move head to start location",
        "while input delimiter not seen:",
        "  receive input vector",
        "  write input to head location",
        "  increment head location by 1 (location-based shift)",
        "return head to start (content-based lookup)",
        "while True:",
        "  read output vector from head location",
        "  emit output",
        "  increment head location by 1",
    ]


def priority_sort_insight() -> str:
    """§4.5 Priority sort: NTM writes to memory location proportional to priority.
    Linear function of priority predicts write location (Fig.17).
    Then reads in increasing address order to traverse sorted sequence."""
    return (
        "write_location ≈ α * priority + β  "
        "(fitted linear function matches observed write locations)"
    )


# ── N-Gram Dynamic Adaptation ─────────────────────────────────────────────────

def optimal_ngram_estimator(n_ones: int, n_zeros: int) -> float:
    """§4.4 Bayesian optimal estimator for 6-gram task — Eq. in paper.
    NTM approximates this by using memory as a rewritable count table.
    n_ones, n_zeros: counts of 1s and 0s after a given 5-bit context."""
    # Beta(1/2, 1/2) prior + observed counts → posterior predictive
    return (n_ones + 0.5) / (n_ones + n_zeros + 1.0)


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_read_is_convex_combination() -> None:
    """r_t must be a convex combination of memory rows (§3.1)."""
    rng = np.random.default_rng(0)
    N, M = 4, 6
    memory = rng.standard_normal((N, M))
    weights = np.array([0.1, 0.5, 0.3, 0.1])
    r = ntm_read(memory, weights)
    assert r.shape == (M,)
    expected = sum(weights[i] * memory[i] for i in range(N))
    assert np.allclose(r, expected)


def test_write_erase_zeros_when_weight_and_erase_are_one() -> None:
    """Memory element zeroed only when both w_t(i)=1 and e_t(j)=1 (§3.2)."""
    N, M = 3, 4
    memory = np.ones((N, M))
    weights = np.array([1.0, 0.0, 0.0])
    erase = np.ones(M)
    erased = ntm_erase(memory, weights, erase)
    assert np.allclose(erased[0], 0.0)   # location 0 fully erased
    assert np.allclose(erased[1], 1.0)   # location 1 unchanged (weight=0)
    assert np.allclose(erased[2], 1.0)   # location 2 unchanged (weight=0)


def test_content_addressing_is_normalized() -> None:
    """Content-based weighting must sum to 1 and focus on matching key (§3.3.1)."""
    rng = np.random.default_rng(1)
    N, M = 8, 10
    memory = rng.standard_normal((N, M))
    key = memory[3].copy()               # exact match to row 3
    weights = content_addressing(memory, key, beta=10.0)
    assert abs(float(weights.sum()) - 1.0) < 1e-6
    # With high beta and exact match, focus should be strongly on index 3
    assert int(np.argmax(weights)) == 3


def test_circular_convolution_shift_by_one() -> None:
    """Shift distribution [0,1,0] should not move weights; [0,0,1] shifts by +1 (§3.3.2)."""
    N = 5
    weights = np.array([0.0, 1.0, 0.0, 0.0, 0.0])  # focus on index 1
    no_shift = np.array([0.0, 1.0, 0.0])            # shift=0 (centered)
    result = circular_convolve(weights, no_shift)
    assert np.allclose(result, weights, atol=1e-6)

    right_shift = np.array([0.0, 0.0, 1.0])         # shift=+1
    result_shifted = circular_convolve(weights, right_shift)
    expected = np.array([0.0, 0.0, 1.0, 0.0, 0.0])  # focus moved to index 2
    assert np.allclose(result_shifted, expected, atol=1e-6)


def test_sharpening_increases_focus() -> None:
    """Higher gamma produces more peaked distribution (§3.3.2)."""
    weights = np.array([0.1, 0.7, 0.1, 0.1])
    sharpened = sharpen_weights(weights, gamma=5.0)
    assert abs(float(sharpened.sum()) - 1.0) < 1e-6
    # Peak mass should increase
    assert float(np.max(sharpened)) > float(np.max(weights))


def test_optimal_ngram_estimator_boundary_cases() -> None:
    """With zero observations, estimator returns prior mean 0.5."""
    assert abs(optimal_ngram_estimator(0, 0) - 0.5) < 1e-9
    # Many ones → high probability
    assert optimal_ngram_estimator(100, 0) > 0.99


def test_full_addressing_pipeline() -> None:
    """End-to-end: content → interpolate → shift → sharpen → normalized output (§3.3)."""
    rng = np.random.default_rng(2)
    N, M = 6, 8
    memory = rng.standard_normal((N, M))
    key = memory[2].copy()
    w_prev = np.ones(N) / N
    w_c = content_addressing(memory, key, beta=5.0)
    no_shift = np.array([0.0, 1.0, 0.0])
    w_final = location_based_addressing(w_prev, w_c, gate=0.9, shift=no_shift, gamma=2.0)
    assert abs(float(w_final.sum()) - 1.0) < 1e-6
    assert w_final.shape == (N,)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: LSTM controller — recurrent hidden state complements external memory;
#            omitted because it requires full LSTM cell implementation
# uncovered: multiple read/write heads — parallel heads needed for priority sort (§4.5);
#            omitted for simplicity
# uncovered: gradient flow / training — NTM trained end-to-end with RMSProp (§4.6);
#            omitted because backprop through memory requires autograd framework
# uncovered: associative recall task — key-value lookup combining content+location;
#            omitted to keep file focused on core mechanisms
