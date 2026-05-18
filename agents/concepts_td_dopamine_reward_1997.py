"""
Schultz, Dayan & Montague (1997) — "A Neural Substrate of Prediction and Reward"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from typing import Sequence
import numpy as np


# ---------------------------------------------------------------------------
# Temporal Difference (TD) core — Eq. 1-3
# ---------------------------------------------------------------------------

def value_estimate(x: np.ndarray, w: np.ndarray) -> float:
    """V̂(t) = Σ_i w_i x_i(t)  — Eq. 4.

    x: feature vector of the sensory cue at time t (complete serial compound).
    w: learned prediction weights.
    """
    return float(np.dot(w, x))                   # linear value function (Eq. 4)


def td_error(
    r_t: float,
    v_next: float,
    v_current: float,
    gamma: float,
) -> float:
    """δ(t) = r(t) + γ V̂(t+1) − V̂(t)  — Eq. 3.

    This is the prediction error signal the paper argues dopamine neurons broadcast.
    Positive δ → reward better than expected (dopamine burst).
    Zero δ     → reward exactly as predicted (no phasic change).
    Negative δ → reward worse than expected / omitted (dopamine dip).
    """
    return r_t + gamma * v_next - v_current       # temporal difference error (δ)


def weight_update(
    w: np.ndarray,
    x: np.ndarray,
    delta: float,
    alpha: float,
) -> np.ndarray:
    """Δw_i = α · (Σ_t x_i(t) · δ(t))  — Eq. 5.

    Correlates the cue representation with the prediction error; drives
    V̂ toward V (true discounted future reward).
    """
    return w + alpha * x * delta                  # TD weight update


# ---------------------------------------------------------------------------
# Complete Serial Compound (CSC) stimulus representation — Fig. 2B
# ---------------------------------------------------------------------------

def make_csc_stimulus(
    cue_onset: int,
    horizon: int,
    trial_length: int,
) -> np.ndarray:
    """Build x(t) for a single trial using CSC (Sutton & Barto 1987).

    x_i(t) = 1 exactly i time steps after cue onset, 0 otherwise.
    horizon: maximum prediction window (number of delay components).
    Returns shape (trial_length, horizon).
    """
    x = np.zeros((trial_length, horizon))
    for i in range(horizon):
        t = cue_onset + i
        if t < trial_length:
            x[t, i] = 1.0                         # tapped delay line (Fig. 2B)
    return x


# ---------------------------------------------------------------------------
# Single-trial TD learning loop
# ---------------------------------------------------------------------------

def run_td_trial(
    w: np.ndarray,
    x: np.ndarray,                  # shape (T, H) from make_csc_stimulus
    rewards: np.ndarray,            # shape (T,)  — r(t) for each time step
    alpha: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one trial of TD learning; return updated weights and δ trace.

    Mirrors the training procedure illustrated in Fig. 3 of the paper.
    """
    T = x.shape[0]
    deltas = np.zeros(T)
    for t in range(T):
        v_t      = value_estimate(x[t],     w)
        v_next   = value_estimate(x[t + 1], w) if t + 1 < T else 0.0
        delta    = td_error(rewards[t], v_next, v_t, gamma)
        w        = weight_update(w, x[t], delta, alpha)
        deltas[t] = delta
    return w, deltas


# ---------------------------------------------------------------------------
# Dopamine neuron firing model — Fig. 1 interpretations
# ---------------------------------------------------------------------------

def dopamine_response(
    delta: float,
    baseline_hz: float = 5.0,
) -> float:
    """Convert TD error δ to a firing rate (spikes/s) relative to baseline.

    Paper argues VTA dopamine output ≈ b(t) + δ(t)  where b(t) is basal rate.
    This is a schematic; real neurons have floor at 0 Hz.
    """
    return max(0.0, baseline_hz + delta * baseline_hz)  # spike rate (Hz)


# ---------------------------------------------------------------------------
# Value surface / cognitive map — Fig. 4
# ---------------------------------------------------------------------------

class ColorCueCreature:
    """Three-weight creature that builds a value surface from colored objects (Fig. 4).

    Only one weight per color; creature makes one-step predictions via direction of gaze.
    After training: w_blue > w_green > w_red reflecting reward content.
    """
    def __init__(self) -> None:
        self.w = np.zeros(3)                      # weights for [blue, green, red]

    def perceive(self, blue_frac: float, green_frac: float, red_frac: float) -> np.ndarray:
        return np.array([blue_frac, green_frac, red_frac])

    def value(self, percept: np.ndarray) -> float:
        """V̂ = w · percept  (one-step lookahead, Fig. 4A)."""
        return float(np.dot(self.w, percept))

    def update(self, delta: float, percept: np.ndarray, alpha: float) -> None:
        self.w += alpha * percept * delta


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_td_error_signs() -> None:
    """Verify δ sign for the three key experimental conditions (Fig. 1)."""
    gamma = 0.9

    # (top) Unpredicted reward: v_current ~ 0, r_t = 1 → δ > 0 (dopamine burst)
    delta_unpredicted = td_error(r_t=1.0, v_next=0.0, v_current=0.0, gamma=gamma)
    assert delta_unpredicted > 0.0

    # (middle) Fully predicted reward: v_current ≈ v_next + r, r is predicted → δ ≈ 0
    # Simplified: once learned, predicted reward gives no error
    delta_predicted = td_error(r_t=0.0, v_next=0.0, v_current=0.0, gamma=gamma)
    assert math.isclose(delta_predicted, 0.0)

    # (bottom) Reward omitted: v_current > 0 (cue predicted reward), r_t=0, v_next≈0 → δ < 0
    delta_omitted = td_error(r_t=0.0, v_next=0.0, v_current=1.0, gamma=gamma)
    assert delta_omitted < 0.0


def test_example_csc_shape() -> None:
    x = make_csc_stimulus(cue_onset=10, horizon=5, trial_length=20)
    assert x.shape == (20, 5)
    # Component i fires exactly i steps after onset
    assert x[10, 0] == 1.0
    assert x[11, 1] == 1.0
    assert x[14, 4] == 1.0
    # All other components at those times should be 0
    assert x[10, 1] == 0.0


def test_example_td_training_convergence() -> None:
    """After many trials, weights should reflect the reward at time step 20."""
    horizon     = 25
    trial_length = 30
    cue_onset   = 5
    reward_time = 20
    gamma       = 0.95
    alpha       = 0.05

    w = np.zeros(horizon)
    rewards = np.zeros(trial_length)
    rewards[reward_time] = 1.0

    x = make_csc_stimulus(cue_onset, horizon, trial_length)

    for _ in range(500):
        w, _ = run_td_trial(w, x, rewards, alpha, gamma)

    # After convergence, weights at early delays should be non-zero
    # (prediction has propagated back to cue onset)
    assert np.any(w > 0.05), "weights should grow to represent future reward"


def test_example_color_creature() -> None:
    creature = ColorCueCreature()
    # Blue yields 1.0 reward, green 0.5, red 0.1
    rewards = [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 0.5), (0.0, 0.0, 1.0, 0.1)]
    for blue, green, red, r in rewards * 100:
        percept = creature.perceive(blue, green, red)
        v = creature.value(percept)
        delta = r - v                             # simplified 1-step TD
        creature.update(delta, percept, alpha=0.1)
    # Expect w_blue > w_green > w_red after training
    assert creature.w[0] > creature.w[1] > creature.w[2]


# uncovered: blocking and secondary conditioning (Kamin effect) — behavioral result, no new structure
# uncovered: dynamic programming / policy improvement via δ — covered conceptually; full Bellman sweep omitted
# uncovered: klinokinesis action selection — behavioral implementation detail
# uncovered: VTA anatomical connectivity (Fig. 2A) — neuroscience substrate, not algorithmic
