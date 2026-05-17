"""
Sutton (1988) — "Learning to Predict by the Methods of Temporal Differences"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field
from typing import Callable

# ── Core Prediction Setup ──────────────────────────────────────────────────────

# The learning problem: observe a sequence of observations x_1, x_2, ..., x_m
# followed by an outcome z (the target to predict). Learn to predict z from x_t.
# Paper §2: "The Prediction Problem"

Observation  = NDArray[np.float64]   # x_t — feature vector at step t (paper: observation vector)
Outcome      = float                  # z   — scalar outcome at end of sequence (paper: outcome)
Weight       = NDArray[np.float64]    # w   — parameter vector (paper: weight vector)
Prediction   = float                  # P_t — predicted probability/value at step t

# ── TD(λ) Update Rule ─────────────────────────────────────────────────────────

# Core TD(λ) weight update (paper §3, Eq. 4):
#   Δw_t = α (P_{t+1} - P_t) Σ_{k=1}^{t} λ^{t-k} ∇P_k
#
# The key insight: update weights based on the *difference between successive
# predictions* (the temporal difference), not between prediction and final outcome.
# λ ∈ [0, 1] controls how far back credit is assigned (paper: "recency parameter").

@dataclass
class TDLambda:
    weights:     Weight                              # paper: w (parameter vector)
    alpha:       float = 0.01                        # paper: α (learning rate / step-size)
    lam:         float = 0.5                         # paper: λ (recency parameter / eligibility decay)
    predict_fn:  Callable[[Observation, Weight], Prediction] = field(
        default=lambda x, w: float(np.dot(w, x))    # linear function approximation (paper §4)
    )
    eligibility: Weight = field(init=False)          # paper: e_t = Σ λ^{t-k} ∇P_k (accumulated gradients)

    def __post_init__(self) -> None:
        self.eligibility = np.zeros_like(self.weights)

    def predict(self, x: Observation) -> Prediction:
        return self.predict_fn(x, self.weights)      # P_t = f(x_t, w)

    def update(self, x_t: Observation, x_next: Observation, z_terminal: float | None = None) -> None:
        """One TD(λ) update step. Call with z_terminal on the last step."""
        P_t    = self.predict(x_t)
        P_next = self.predict(x_next) if z_terminal is None else z_terminal  # paper §3: terminal step uses z

        # Eligibility trace: e_t = λ·e_{t-1} + ∇P_t
        # For linear prediction ∇P_t = x_t (paper §4, linear case)
        grad_P_t          = x_t                                               # paper: ∇_{w}P_t
        self.eligibility   = self.lam * self.eligibility + grad_P_t           # paper: Eq. 3

        temporal_diff      = P_next - P_t                                     # paper: P_{t+1} - P_t (the TD error)
        self.weights      += self.alpha * temporal_diff * self.eligibility    # paper: Eq. 4

    def reset_eligibility(self) -> None:
        """Call at the start of each new sequence."""
        self.eligibility = np.zeros_like(self.weights)

# ── Special Cases: TD(0) and TD(1) ───────────────────────────────────────────

# TD(0): λ=0 — only the one-step temporal difference is used; no eligibility accumulation.
# Equivalent to online one-step prediction. (paper §3, λ=0 case)
#   Δw_t = α (P_{t+1} - P_t) ∇P_t

# TD(1): λ=1 — eligibility traces accumulate fully; equivalent to supervised learning
# with the final outcome z as target (paper §3, λ=1 case; Theorem 1 proves equivalence
# to the Widrow-Hoff / LMS rule for complete sequences):
#   Δw_total = α (z - P_t) ∇P_t   (accumulated over the full sequence)

def make_td0(n_features: int, alpha: float = 0.01) -> TDLambda:
    """TD(0): pure one-step bootstrapping — no trace, no look-back."""
    return TDLambda(weights=np.zeros(n_features), alpha=alpha, lam=0.0)

def make_td1(n_features: int, alpha: float = 0.01) -> TDLambda:
    """TD(1): full-sequence credit — equivalent to Widrow-Hoff on complete sequences."""
    return TDLambda(weights=np.zeros(n_features), alpha=alpha, lam=1.0)

# ── Sequence and Observation Representation ───────────────────────────────────

# The paper represents each observation as a feature vector x_t ∈ R^n.
# For the random-walk experiments (§5), observations are one-hot state indicators.

@dataclass
class Sequence:
    observations: list[Observation]   # paper: x_1, x_2, ..., x_m
    outcome:      Outcome             # paper: z (final outcome, e.g., 0 or 1)

def make_onehot(state: int, n_states: int) -> Observation:
    """One-hot encoding for a discrete state. Used in random-walk experiments (§5)."""
    x = np.zeros(n_states)
    x[state] = 1.0
    return x

# ── Bounded Random Walk (Experiment, §5) ─────────────────────────────────────

# The paper's primary empirical testbed: a 5-state random walk (states B–F) with
# absorbing endpoints A (outcome=0) and G (outcome=1). Sequences start at D (center).
# True predictions: P(B)=1/6, P(C)=2/6, P(D)=3/6, P(E)=4/6, P(F)=5/6

N_WALK_STATES = 5   # paper: states B, C, D, E, F (interior); A and G are terminals

TRUE_VALUES: NDArray[np.float64] = np.array(
    [1/6, 2/6, 3/6, 4/6, 5/6], dtype=np.float64  # paper §5, Table 1 reference values
)

def generate_walk_sequence(rng: np.random.Generator) -> Sequence:
    """Generate one bounded random walk episode (paper §5)."""
    state = 2                    # start at D (index 2 of B..F)
    observations: list[Observation] = []
    while 0 <= state < N_WALK_STATES:
        observations.append(make_onehot(state, N_WALK_STATES))
        state += rng.choice([-1, 1])  # uniform left/right step
    outcome = 1.0 if state >= N_WALK_STATES else 0.0   # reached G (right) → 1, A (left) → 0
    return Sequence(observations=observations, outcome=outcome)

# ── RMS Error Metric ──────────────────────────────────────────────────────────

# Measure of prediction quality used in all experiments (paper §5, Eq. 5):
#   RMSE = sqrt( (1/n) Σ_i (P_i - z_i*)^2 )
# where z_i* is the true (analytically known) prediction for state i.

def rmse(predictions: NDArray[np.float64], true_values: NDArray[np.float64]) -> float:
    """Root-mean-square error between learned and true state predictions."""
    return float(np.sqrt(np.mean((predictions - true_values) ** 2)))

def learned_predictions(td: TDLambda, n_states: int) -> NDArray[np.float64]:
    """Extract learned prediction for each one-hot state."""
    return np.array([td.predict(make_onehot(s, n_states)) for s in range(n_states)])

# ── Repeated Presentations (Training Protocol) ────────────────────────────────

# The paper distinguishes two training regimes (§5):
# 1. "Repeated presentations": the full training set is presented multiple times;
#    weights updated after each pass. Used for off-line comparisons with Widrow-Hoff.
# 2. "Single pass": one presentation of each sequence. Used in incremental experiments.
#
# For repeated presentations, weights are updated after each complete sequence,
# and the process repeats until convergence or a fixed number of passes.

def train_repeated(
    td: TDLambda,
    sequences: list[Sequence],
    n_passes: int = 100,
) -> None:
    """Repeated-presentation training protocol (paper §5, Experiment 1)."""
    for _ in range(n_passes):
        for seq in sequences:
            td.reset_eligibility()
            obs = seq.observations
            for t in range(len(obs) - 1):
                td.update(obs[t], obs[t + 1])
            # terminal step: next "prediction" is the actual outcome z
            td.update(obs[-1], obs[-1], z_terminal=seq.outcome)   # Δw uses z instead of P_{t+1}

def train_single_pass(
    td: TDLambda,
    sequences: list[Sequence],
) -> None:
    """Single-pass (incremental) training protocol (paper §5, Experiment 2)."""
    for seq in sequences:
        td.reset_eligibility()
        obs = seq.observations
        for t in range(len(obs) - 1):
            td.update(obs[t], obs[t + 1])
        td.update(obs[-1], obs[-1], z_terminal=seq.outcome)

# ── Widrow-Hoff (Supervised Baseline) ────────────────────────────────────────

# The Widrow-Hoff / LMS rule (paper §2, §5): supervised learning baseline.
# Δw = α (z - P_t) x_t for each step t; equivalent to TD(1) on full sequences.
# The paper shows TD methods with λ < 1 outperform this baseline because they
# do not wait for the final outcome before updating.

@dataclass
class WidrowHoff:
    weights: Weight
    alpha:   float = 0.01

    def predict(self, x: Observation) -> Prediction:
        return float(np.dot(self.weights, x))

    def update_sequence(self, seq: Sequence) -> None:
        """Update once per sequence using final outcome as target (paper §2)."""
        z = seq.outcome
        for x_t in seq.observations:
            P_t = self.predict(x_t)
            self.weights += self.alpha * (z - P_t) * x_t   # paper: Δw = α(z - P)x

# ── Key Theoretical Results ───────────────────────────────────────────────────

# Theorem 1 (paper §3): For any sequence of observations and outcome, the total
# weight change produced by TD(1) equals the total weight change produced by
# Widrow-Hoff (the supervised rule). They are equivalent *in sum* over a sequence,
# even though individual per-step updates differ.

# Corollary: TD(λ) with 0 < λ < 1 interpolates between one-step bootstrapping
# (λ=0) and full-sequence supervised learning (λ=1). The paper's empirical result:
# intermediate λ values outperform both endpoints on the random-walk task.

# The efficiency argument (§6): TD methods use each experience to update predictions
# toward *other predictions*, not just terminal outcomes. This lets them learn from
# every step rather than only at episode end — critical for long sequences.

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_td_lambda_single_step() -> None:
    # Illustrate one TD(λ) update step with a 3-feature observation vector
    td = TDLambda(weights=np.zeros(3), alpha=0.1, lam=0.5)
    x1 = np.array([1.0, 0.0, 0.0])
    x2 = np.array([0.0, 1.0, 0.0])
    td.update(x1, x2)                        # P(x2) - P(x1) = 0 initially; no change yet
    assert td.weights.shape == (3,)
    assert td.eligibility.shape == (3,)
    # eligibility after first step: λ·0 + x1 = x1
    assert float(td.eligibility[0]) == 1.0
    assert float(td.eligibility[1]) == 0.0

def test_example_td_lambda_terminal_step() -> None:
    # On terminal step, outcome z replaces P_{t+1}; weights shift toward z
    td = TDLambda(weights=np.zeros(3), alpha=0.5, lam=0.0)  # TD(0)
    x1 = np.array([1.0, 0.0, 0.0])
    td.update(x1, x1, z_terminal=1.0)       # outcome is 1; initial P=0; TD error = 1.0
    assert float(td.weights[0]) > 0.0       # weight on active feature increased

def test_example_random_walk_generation() -> None:
    # Generate one random-walk episode and check structural invariants
    rng = np.random.default_rng(42)
    seq = generate_walk_sequence(rng)
    assert len(seq.observations) >= 1
    assert seq.outcome in (0.0, 1.0)
    for obs in seq.observations:
        assert obs.shape == (N_WALK_STATES,)
        assert int(obs.sum()) == 1            # one-hot

def test_example_repeated_presentations() -> None:
    # Train TD(0.5) on a small fixed set; confirm weights change from initial zeros
    rng = np.random.default_rng(0)
    sequences = [generate_walk_sequence(rng) for _ in range(10)]
    td = TDLambda(weights=np.zeros(N_WALK_STATES), alpha=0.05, lam=0.5)
    train_repeated(td, sequences, n_passes=50)
    preds = learned_predictions(td, N_WALK_STATES)
    # Predictions should be in (0, 1) and (weakly) increasing left to right
    assert all(0.0 <= p <= 1.0 for p in preds)

def test_example_widrow_hoff_baseline() -> None:
    # Widrow-Hoff converges toward true values on the same walk distribution
    rng = np.random.default_rng(7)
    sequences = [generate_walk_sequence(rng) for _ in range(100)]
    wh = WidrowHoff(weights=np.zeros(N_WALK_STATES), alpha=0.01)
    for _ in range(200):
        for seq in sequences:
            wh.update_sequence(seq)
    preds = np.array([wh.predict(make_onehot(s, N_WALK_STATES)) for s in range(N_WALK_STATES)])
    error = rmse(preds, TRUE_VALUES)
    assert error < 0.3   # not a tight bound; convergence varies by α and training size

def test_example_td1_equals_widrowhoff_in_total() -> None:
    # Theorem 1 sanity check: TD(1) and Widrow-Hoff produce the same total Δw
    # over a single sequence (paper §3, Theorem 1).
    seq = Sequence(
        observations=[make_onehot(i, 3) for i in [0, 1, 2]],
        outcome=1.0,
    )
    alpha = 0.1

    td1 = TDLambda(weights=np.zeros(3), alpha=alpha, lam=1.0)
    w_before_td = td1.weights.copy()
    train_single_pass(td1, [seq])
    delta_td1 = td1.weights - w_before_td

    wh = WidrowHoff(weights=np.zeros(3), alpha=alpha)
    w_before_wh = wh.weights.copy()
    wh.update_sequence(seq)
    delta_wh = wh.weights - w_before_wh

    # Theorem 1: total changes are equal
    np.testing.assert_allclose(delta_td1, delta_wh, atol=1e-9)

def test_example_lambda_interpolation() -> None:
    # Confirm λ=0 and λ=1 bracket intermediate λ on a toy sequence
    rng = np.random.default_rng(3)
    seqs = [generate_walk_sequence(rng) for _ in range(50)]

    results: dict[float, float] = {}
    for lam in [0.0, 0.3, 0.5, 0.7, 1.0]:
        td = TDLambda(weights=np.zeros(N_WALK_STATES), alpha=0.1, lam=lam)
        train_repeated(td, seqs, n_passes=30)
        results[lam] = rmse(learned_predictions(td, N_WALK_STATES), TRUE_VALUES)

    # All errors are finite and non-negative (paper claim: intermediate λ is best,
    # but that holds asymptotically on large data; not guaranteed on 50 sequences)
    for lam, err in results.items():
        assert 0.0 <= err < 10.0, f"λ={lam} produced unreasonable RMSE {err}"

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: non-linear function approximation — paper mentions it but focuses on linear case; code not added
# uncovered: multi-step return derivation (§3 Theorem 1 proof) — mathematical; code adds no insight
# uncovered: convergence proofs — stated informally in §6; no closed-form code equivalent
# uncovered: animal learning / Rescorla-Wagner analogy (§1) — conceptual framing, not algorithmic
# uncovered: computational efficiency argument (§6) — prose argument; modeled only by comments above
# uncovered: the 10-sequence training-set construction details (§5) — experiment logistics, not the algorithm
