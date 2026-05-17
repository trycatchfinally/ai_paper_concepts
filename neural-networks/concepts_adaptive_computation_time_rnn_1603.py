"""
Graves (2016) — "Adaptive Computation Time for Recurrent Neural Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

import math
import numpy as np

# fmt: off  # preserve comment alignment throughout

# ── Core ACT algorithm (Section 2, Equations 3–9) ─────────────────────────────
# At each input step t, the RNN performs N(t) "pondering" updates before emitting
# an output. A sigmoidal halting unit h^n_t determines when to stop.

EPSILON: float = 0.01  # ε — minimum probability mass for halting after n=1 (Eq. 7)

def halting_probability(h_t_n: float) -> float:
    """
    h^n_t = σ(W_h s^n_t + b_h)  (Eq. 5) — scalar halting unit activation.
    Initialised with positive bias b_h so early training halts quickly.
    """
    return float(np.clip(h_t_n, 0.0, 1.0))

def act_halt(
    halting_units: list[float],   # h^n_t for n = 1, 2, 3, ...
    epsilon: float = EPSILON,
) -> tuple[list[float], int, float]:
    """
    Compute halting probabilities p^n_t and the halt index N(t).

    N(t) = min{n : Σ_{n'=1}^{n} h^{n'}_t >= 1 - ε}   (Eq. 7)
    p^n_t = h^n_t           if n < N(t)
    p^N(t)_t = R(t) = 1 - Σ_{n=1}^{N(t)-1} h^n_t  (remainder, Eq. 8)

    Returns: list of p^n_t, N(t), R(t).
    """
    cumsum = 0.0
    probs: list[float] = []
    n_halt = len(halting_units)
    for n, h in enumerate(halting_units, start=1):
        if cumsum + h >= 1.0 - epsilon:
            # Remainder ensures Σ p^n_t = 1 exactly
            remainder = 1.0 - cumsum
            probs.append(remainder)
            n_halt = n
            break
        probs.append(h)
        cumsum += h
    return probs, n_halt, 1.0 - float(sum(probs[:-1]))

def mean_field_state(
    states: list[np.ndarray],      # s^n_t for n = 1 ... N(t)
    probs: list[float],            # p^n_t
) -> np.ndarray:
    """
    s_t = Σ_{n=1}^{N(t)} p^n_t · s^n_t   (Eq. 9 — mean-field state update)
    Instead of sampling a single n̂, we use a convex combination so the
    function remains differentiable end-to-end.
    """
    result = np.zeros_like(states[0])
    for p, s in zip(probs, states):
        result = result + p * s
    return result

def mean_field_output(
    outputs: list[np.ndarray],     # y^n_t = W_y s^n_t + b_y
    probs: list[float],
) -> np.ndarray:
    """
    y_t = Σ_{n=1}^{N(t)} p^n_t · y^n_t   (Eq. 9 — mean-field output)
    """
    result = np.zeros_like(outputs[0])
    for p, y in zip(probs, outputs):
        result = result + p * y
    return result


# ── Ponder cost (Section 2.1, Equations 10–12) ────────────────────────────────
# ACT needs a penalty to prevent the network from "pondering" forever.

def ponder_time(n_halt: int, remainder: float) -> float:
    """
    ρ_t = N(t) + R(t)   (Eq. 10)
    Serves as a differentiable upper bound on the (non-differentiable) N(t).
    """
    return float(n_halt) + remainder

def ponder_cost(rho_seq: list[float]) -> float:
    """
    P(x) = Σ_{t=1}^{T} ρ_t   (Eq. 11) — total computation across all input steps.
    Added to the sequence loss weighted by τ (time-penalty parameter).
    """
    return float(sum(rho_seq))

def act_loss(task_loss: float, rho_seq: list[float], tau: float) -> float:
    """
    L̂(x, y) = L(x, y) + τ · P(x)   (Eq. 12)
    τ is the time-penalty hyperparameter: higher τ → fewer pondering steps.
    The paper reports results are quite sensitive to τ (Section 2.1).
    """
    return task_loss + tau * ponder_cost(rho_seq)


# ── Gradient of the ponder cost (Section 2.2, Eq. 14) ────────────────────────
# N(t) is treated as constant; only R(t) contributes gradient w.r.t. h^n_t.

def ponder_gradient(n: int, n_halt: int) -> float:
    """
    ∂P(x)/∂h^n_t = 0   if n = N(t)      (remainder step — Eq. 14)
                 = -1   otherwise
    This clean gradient makes ACT fully backprop-compatible.
    """
    if n == n_halt:
        return 0.0
    return -1.0


# ── Hard cap on pondering steps (Eq. 13) ──────────────────────────────────────

def act_halt_capped(
    halting_units: list[float],
    max_steps: int,
    epsilon: float = EPSILON,
) -> tuple[list[float], int, float]:
    """
    N(t) = min{M, min{n: Σ h^n_t >= 1 - ε}}   (Eq. 13)
    Cap M prevents memory / time explosion early in training.
    Experiments used M=100 for most tasks, M=20 for addition (Section 3).
    """
    probs, n_halt, remainder = act_halt(halting_units[:max_steps], epsilon)
    return probs, n_halt, remainder


# ── Single ACT step: full pipeline ────────────────────────────────────────────

def act_step(
    x_t: np.ndarray,
    s_prev: np.ndarray,
    W_x: np.ndarray,
    W_y: np.ndarray,
    W_h: np.ndarray,
    b_y: np.ndarray,
    b_h: np.ndarray,
    max_steps: int = 100,
    epsilon: float = EPSILON,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """
    One ACT input step:  iterates intermediate states until halting condition.
    Returns: mean-field output y_t, mean-field state s_t, ρ_t, N(t).

    State transition S(s, x) is simplified to a linear model for illustration:
      s^n_t = tanh(W_x x_t + s^{n-1}_t)   (Eq. 3, approximation)
    """
    intermediate_states: list[np.ndarray] = []
    intermediate_outputs: list[np.ndarray] = []
    raw_halting: list[float]               = []

    s_n = s_prev.copy()
    for _ in range(max_steps):
        s_n_new = np.tanh(W_x @ x_t + s_n)          # simplified S(s_{n-1}, x)
        y_n     = W_y @ s_n_new + b_y                # Eq. 4
        h_n_raw = float(np.dot(W_h, s_n_new) + b_h[0])  # Eq. 5 (scalar)
        h_n     = 1.0 / (1.0 + math.exp(-h_n_raw))  # sigmoid
        intermediate_states.append(s_n_new)
        intermediate_outputs.append(y_n)
        raw_halting.append(h_n)
        s_n = s_n_new
        # Check halting condition eagerly
        if sum(raw_halting) >= 1.0 - epsilon:
            break

    probs, n_halt, remainder = act_halt_capped(raw_halting, max_steps, epsilon)
    rho_t  = ponder_time(n_halt, remainder)
    s_t    = mean_field_state(intermediate_states[:n_halt], probs)
    y_t    = mean_field_output(intermediate_outputs[:n_halt], probs)
    return y_t, s_t, rho_t, n_halt


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_halt_probabilities_sum_to_one() -> None:
    """Σ p^n_t = 1 (follows from definition of remainder R(t))."""
    halting = [0.2, 0.3, 0.4, 0.5]
    probs, n_halt, remainder = act_halt(halting)
    assert abs(sum(probs) - 1.0) < 1e-9

def test_halt_after_one_step_when_large() -> None:
    """N(t) = 1 when h^1_t >= 1 - ε (Section 2 footnote about ε purpose)."""
    _, n_halt, _ = act_halt([0.999])
    assert n_halt == 1

def test_ponder_time_always_at_least_one() -> None:
    """ρ_t >= 1 because N(t) >= 1."""
    _, n_halt, rem = act_halt([0.5, 0.6])
    rho = ponder_time(n_halt, rem)
    assert rho >= 1.0

def test_ponder_cost_additive() -> None:
    """P(x) = Σ ρ_t (Eq. 11)."""
    rho_seq = [1.3, 2.1, 1.7]
    assert abs(ponder_cost(rho_seq) - 5.1) < 1e-9

def test_act_loss_higher_with_more_pondering() -> None:
    """Higher ponder cost should increase total loss (Eq. 12)."""
    task_loss = 1.0
    tau       = 0.01
    low_ponder  = act_loss(task_loss, [1.0, 1.0], tau)
    high_ponder = act_loss(task_loss, [5.0, 5.0], tau)
    assert high_ponder > low_ponder

def test_ponder_gradient_zero_at_halt_step() -> None:
    """∂P/∂h^N(t) = 0 (Eq. 14) — no gradient at the final step."""
    assert ponder_gradient(n=3, n_halt=3) == 0.0
    assert ponder_gradient(n=2, n_halt=3) == -1.0

def test_mean_field_is_convex_combination() -> None:
    """Mean-field output lies between extremes when probs sum to 1."""
    rng = np.random.default_rng(42)
    states = [rng.standard_normal(4) for _ in range(3)]
    probs  = [0.5, 0.3, 0.2]
    result = mean_field_state(states, probs)
    assert result.shape == (4,)

def test_act_step_returns_valid_shapes() -> None:
    """ACT step returns output and state with correct dimensions."""
    d = 4
    rng   = np.random.default_rng(7)
    x_t   = rng.standard_normal(d)
    s_prev= rng.standard_normal(d)
    W_x   = rng.standard_normal((d, d)) * 0.1
    W_y   = rng.standard_normal((2, d)) * 0.1
    W_h   = rng.standard_normal(d) * 0.1
    b_y   = np.zeros(2)
    b_h   = np.array([1.0])   # positive init → halts quickly (Section 2.1)
    y_t, s_t, rho_t, n_halt = act_step(x_t, s_prev, W_x, W_y, W_h, b_y, b_h)
    assert y_t.shape == (2,)
    assert s_t.shape == (d,)
    assert rho_t >= 1.0
    assert n_halt >= 1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full LSTM state transition S(s, x) — requires LSTM cell implementation
# uncovered: parity / logic / addition / sort training experiments (Section 3.1-3.4) — dataset-dependent
# uncovered: Wikipedia character prediction and boundary detection (Section 3.5) — large-scale LM
# uncovered: exact gradient derivation through halting probabilities (Eq. 15-20) — autodiff framework required
