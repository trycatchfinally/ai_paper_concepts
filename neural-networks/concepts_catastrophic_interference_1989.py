"""
McCloskey & Cohen (1989) — "Catastrophic Interference in Connectionist Networks:
The Sequential Learning Problem"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ── Activation function ────────────────────────────────────────────────────────

def logistic(x: float) -> float:
    """§III.A — logistic activation: a = 1 / (1 + e^(-I))"""
    return 1.0 / (1.0 + math.exp(-x))

def logistic_vec(x: np.ndarray) -> np.ndarray:
    """Vectorised form used in forward passes throughout the paper."""
    return 1.0 / (1.0 + np.exp(-x))  # type: ignore[no-any-return]

# ── Network architecture ───────────────────────────────────────────────────────

@dataclass
class LayeredNetwork:
    """
    §III.A — three-layer feed-forward network of deterministic units.

    Activations range continuously from 0 to 1 (logistic units).
    All input units connect to all hidden units; all hidden to all output units.
    Each unit also has a bias (paper: "biases function precisely like connection weights").
    """
    n_input:  int
    n_hidden: int
    n_output: int

    # connection weights, initialised to small random values (§III.C — "from -0.3 to +0.3")
    W_ih: np.ndarray = field(init=False)   # input  → hidden  weights  (n_hidden × n_input)
    W_ho: np.ndarray = field(init=False)   # hidden → output  weights  (n_output × n_hidden)
    b_h:  np.ndarray = field(init=False)   # hidden biases
    b_o:  np.ndarray = field(init=False)   # output biases

    def __post_init__(self) -> None:
        rng = np.random.default_rng(0)
        self.W_ih = rng.uniform(-0.3, 0.3, (self.n_hidden, self.n_input))
        self.W_ho = rng.uniform(-0.3, 0.3, (self.n_output, self.n_hidden))
        self.b_h  = rng.uniform(-0.3, 0.3, (self.n_hidden,))
        self.b_o  = rng.uniform(-0.3, 0.3, (self.n_output,))

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        §III.A — propagate activation forward.
        Returns (hidden activations, output activations).
        """
        h = logistic_vec(self.W_ih @ x + self.b_h)   # hidden layer
        o = logistic_vec(self.W_ho @ h + self.b_o)   # output layer
        return h, o

# ── Target activation conventions ─────────────────────────────────────────────

# §III.C — Rumelhart et al. (1986) convention: use 0.9 and 0.1 as targets
# rather than 1.0 and 0.0, to prevent weights from growing very large and
# to keep activations away from the asymptotes where the logistic derivative
# approaches zero (see footnote 3 / §VI.A.5 discussion).
TARGET_ON:  float = 0.9   # paper: "unit that should be on"
TARGET_OFF: float = 0.1   # paper: "unit that should be off"

def make_target(bits: list[int]) -> np.ndarray:
    """Convert a 0/1 bit pattern to the paper's 0.1/0.9 target activation vector."""
    return np.array([TARGET_ON if b else TARGET_OFF for b in bits])

# ── Error signal (back-propagation) ───────────────────────────────────────────

def output_error_signal(t: float, a: float) -> float:
    """
    §III.C — output unit error signal:
        δ = (t - a) · a · (1 - a)
    where a · (1 - a) is the derivative of the logistic at activation a.
    """
    return (t - a) * a * (1.0 - a)

def hidden_error_signal(
    a_i:      float,
    W_col:    np.ndarray,   # column of W_ho corresponding to hidden unit i
    deltas_j: np.ndarray,   # error signals for all output units
) -> float:
    """
    §III.C — hidden unit error signal:
        δ_i = a_i · (1 - a_i) · Σ_j (w_ji · δ_j)
    """
    return a_i * (1.0 - a_i) * float(np.dot(W_col, deltas_j))

# ── Weight update with momentum ────────────────────────────────────────────────

@dataclass
class WeightUpdate:
    """
    §III.C — Δw_ji[n] = r · δ_j · p_i  +  m · Δw_ji[n-1]

    r = learning rate  (paper uses 0.25 as the "conservative" value)
    m = momentum       (paper uses 0.9 throughout)
    """
    learning_rate: float = 0.25   # paper: "r"; conservative choice §VI.A.2
    momentum:      float = 0.9    # paper: "m"
    prev_delta_W:  np.ndarray | None = None

    def step(self, delta: np.ndarray, activations: np.ndarray) -> np.ndarray:
        """Compute weight change matrix (outer product of error signals and activations)."""
        dW = self.learning_rate * np.outer(delta, activations)
        if self.prev_delta_W is not None:
            dW = dW + self.momentum * self.prev_delta_W
        self.prev_delta_W = dW
        return dW

# ── Training modes ─────────────────────────────────────────────────────────────

def squared_error(output: np.ndarray, target: np.ndarray) -> float:
    """
    §III.B — error measure: average squared difference between target and
    actual activation, averaged over output units and training problems.
    """
    return float(np.mean((target - output) ** 2))

def within_criterion(output: np.ndarray, target: np.ndarray, tol: float = 0.1) -> bool:
    """
    §IV — stringent "within .1" criterion: all output units within tol of target.
    Paper uses this as the primary learning criterion.
    """
    return bool(np.all(np.abs(output - target) <= tol))

def right_side_of_half(output: np.ndarray, target: np.ndarray) -> bool:
    """
    §IV — "right side of .5" criterion: each unit on the correct side of 0.5.
    Units that should be on (target=0.9) must have activation > 0.5, and vice versa.
    """
    on_mask  = target > 0.5
    off_mask = ~on_mask
    return bool(np.all(output[on_mask] > 0.5) and np.all(output[off_mask] < 0.5))

def best_match(
    output:   np.ndarray,
    correct:  np.ndarray,
    others:   list[np.ndarray],
) -> bool:
    """
    §IV — lax "best match" criterion: network output is closer (by squared error)
    to the correct target than to any other response in the task.
    Paper notes this criterion has a postprocessor problem (§VI.A.2.a).
    """
    correct_err = squared_error(output, correct)
    return all(squared_error(output, o) >= correct_err for o in others)

# ── Coarse-coded number representations (arithmetic experiment) ────────────────

# §IV, Table I — "coarse-coded" representations for digits 0-9.
# Each digit activates 3 adjacent units out of 12; nearby digits share units.
# Distributed across multiple units; no single unit represents one number.
COARSE_CODE: dict[int, list[int]] = {
    0: [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    1: [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    2: [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    3: [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    4: [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
    5: [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
    6: [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
    7: [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0],
    8: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
    9: [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
}

def encode_arithmetic_problem(a: int, b: int, op: str) -> np.ndarray:
    """
    §IV — 28-unit input encoding for one arithmetic problem.
    First 12 units: first operand; next 12 units: second operand;
    final 4 units: operation (addition=1000, multiplication=0100, etc.).
    """
    assert op in ("add", "mul", "sub", "div")
    op_bits = {"add": [1,0,0,0], "mul": [0,1,0,0], "sub": [0,0,1,0], "div": [0,0,0,1]}
    return np.array(
        COARSE_CODE[a] + COARSE_CODE[b] + op_bits[op],
        dtype=float,
    )

# ── Sequential vs. concurrent training ────────────────────────────────────────

@dataclass
class TrainingSet:
    """One set of input-output pairs presented to the network during one phase."""
    name:    str
    items:   list[tuple[np.ndarray, np.ndarray]]   # (input, target) pairs

def concurrent_training(phases: list[TrainingSet]) -> TrainingSet:
    """
    §III.B — concurrent training: combine all phases into one training set,
    presented repeatedly until convergence.
    Avoids catastrophic interference because all patterns pull simultaneously.
    """
    all_items: list[tuple[np.ndarray, np.ndarray]] = []
    for p in phases:
        all_items.extend(p.items)
    return TrainingSet(name="concurrent", items=all_items)

def sequential_training_phases(phases: list[TrainingSet]) -> list[TrainingSet]:
    """
    §III.B — sequential training: network is trained fully on phase 1,
    then trained on phase 2 (and so on), with no interleaving.
    This is where catastrophic interference emerges.
    """
    return phases   # phases are kept separate; caller trains one at a time

# ── Weight-space geometry of interference ─────────────────────────────────────

@dataclass
class WeightSpacePoint:
    """
    §VII — weight configuration as a point in a multidimensional space.
    Paper uses a 2-weight (P-R and Q-R) toy network to illustrate geometry.
    """
    w_PR: float   # weight on P→R connection (x-axis in paper's Fig. 13)
    w_QR: float   # weight on Q→R connection (y-axis in paper's Fig. 13)

def in_solution_space_p1(w: WeightSpacePoint) -> bool:
    """
    §VII — pattern 1 ([P=1, Q=1] → R=1) solution space:
    require x + y ≥ 2.20 so activation of R reaches ~0.9.
    (logistic(2.20) ≈ 0.9)
    """
    return (w.w_PR + w.w_QR) >= 2.20

def in_solution_space_p2(w: WeightSpacePoint) -> bool:
    """
    §VII — pattern 2 ([P=1, Q=0] → R=0) solution space:
    require x ≤ -2.20 so activation of R stays ≤ 0.1.
    Q is off, so it contributes nothing: only w_PR matters.
    """
    return w.w_PR <= -2.20

def in_overall_solution_space(w: WeightSpacePoint) -> bool:
    """
    §VII, Fig. 13C — weight configuration correct for both patterns:
    intersection of the two solution spaces (solid triangular region).
    """
    return in_solution_space_p1(w) and in_solution_space_p2(w)

# ── Retroactive interference (RI) paradigm ─────────────────────────────────────

@dataclass
class ABCItem:
    """
    §V — Barnes & Underwood (1959) A-B, A-C paired-associate design.
    Same stimulus (A) paired with two different responses (B, C) in two lists.
    """
    stimulus:  np.ndarray   # paper: A item (shared across lists)
    response_B: np.ndarray  # paper: B response (learned first)
    response_C: np.ndarray  # paper: C response (learned second, causes interference)

@dataclass
class ContextualInput:
    """
    §V.B.1 — context pattern differentiate A-B and A-C lists.
    Constant during A-B training; switched to a different pattern for A-C training.
    Context is concatenated with the stimulus to form the full input vector.
    """
    AB_context: np.ndarray   # 10-unit pattern, constant during A-B phase
    AC_context: np.ndarray   # different 10-unit pattern for A-C phase

    def full_input_AB(self, stimulus: np.ndarray) -> np.ndarray:
        return np.concatenate([stimulus, self.AB_context])

    def full_input_AC(self, stimulus: np.ndarray) -> np.ndarray:
        return np.concatenate([stimulus, self.AC_context])

# ── Local vs. distributed representations ─────────────────────────────────────

def local_stimulus_encoding(n_stimuli: int, idx: int) -> np.ndarray:
    """
    §VI.A.6 — "local" representation: each stimulus activates exactly one unit.
    E.g., stimulus 0 → [1,0,0,...], stimulus 1 → [0,1,0,...].
    Less overlap than distributed codes; does NOT eliminate catastrophic interference.
    """
    v = np.zeros(n_stimuli)
    v[idx] = 1.0
    return v

def distributed_stimulus_encoding(n_units: int, rng_seed: int, idx: int) -> np.ndarray:
    """
    §V.B.1 — "distributed" representation: random binary patterns across n units.
    Stimuli overlap with respect to active units; this overlap is why shared weights
    cause interference when a new list is learned.
    """
    rng = np.random.default_rng(rng_seed + idx)
    return rng.integers(0, 2, n_units).astype(float)

# ── Frozen-weights experiment ──────────────────────────────────────────────────

@dataclass
class SplitNetwork:
    """
    §VI.A.4 — freezing-weights manipulation.
    100 hidden units split into two halves:
      - 50 trained and then frozen after A-B learning
      - 50 kept at initial random values during A-B, then trained for A-C
    Freezing failed to prevent catastrophic interference because A-C weights
    still interact with A-B weights during forward passes.
    """
    net: LayeredNetwork
    frozen_hidden_indices: list[int]    # indices of hidden units frozen after A-B

    def forward_with_frozen(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Both halves contribute to activation; interference persists."""
        h, o = self.net.forward(x)
        return h, o   # no separation at inference time — both weight sets are active

# ── Rumelhart context-weights proposal (§VIII.B) ──────────────────────────────

@dataclass
class ContextWeightScheme:
    """
    §VIII.B — Rumelhart's tentative proposal: restrict new learning to context weights.
    Pre-experimental training establishes all word-word associations.
    Episodic learning then selects among pre-established associations by
    adjusting only context-unit → hidden-unit weights.

    Paper's critique: requires n² pre-experimental associations (infeasible),
    applies only to episodic not semantic knowledge, and breaks down when
    context patterns overlap.
    """
    n_context_units:  int
    n_stimulus_units: int
    n_hidden:         int
    n_output:         int

    # Only these weights change during episodic A-B / A-C learning
    W_context_hidden: np.ndarray = field(init=False)   # learnable during episodes
    # These weights are frozen after pre-experimental training
    W_stimulus_hidden: np.ndarray = field(init=False)  # fixed
    W_hidden_output:   np.ndarray = field(init=False)  # fixed

    def __post_init__(self) -> None:
        rng = np.random.default_rng(42)
        self.W_context_hidden  = rng.uniform(-0.3, 0.3, (self.n_hidden, self.n_context_units))
        self.W_stimulus_hidden = rng.uniform(-0.3, 0.3, (self.n_hidden, self.n_stimulus_units))
        self.W_hidden_output   = rng.uniform(-0.3, 0.3, (self.n_output, self.n_hidden))

    def no_interference_condition(
        self, ab_context: np.ndarray, ac_context: np.ndarray
    ) -> bool:
        """
        §VIII.B — interference is zero only when AB and AC context patterns
        are completely nonoverlapping (no shared active units).
        """
        return bool(np.dot(ab_context, ac_context) == 0.0)

# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_logistic_properties() -> None:
    # §III.A — logistic function at 0 → 0.5; large positive → 1.0; large negative → 0.0
    assert abs(logistic(0.0) - 0.5) < 1e-9
    assert logistic(10.0) > 0.99
    assert logistic(-10.0) < 0.01
    # input summing to 2.20 gives activation ≥ 0.9
    assert logistic(2.20) >= 0.9

def test_example_output_error_signal() -> None:
    # §III.C — example from paper: target 0.9, actual 0.71 for unit D
    delta_D = output_error_signal(t=TARGET_ON, a=0.71)
    assert abs(delta_D - 0.039) < 0.001   # paper: "0.039"
    # symmetric negative for unit E (target 0.1, actual 0.29)
    delta_E = output_error_signal(t=TARGET_OFF, a=0.29)
    assert abs(delta_E - (-0.039)) < 0.001

def test_example_coarse_code_overlap() -> None:
    # §IV — adjacent digits share active units (coarse coding)
    v5 = COARSE_CODE[5]
    v6 = COARSE_CODE[6]
    overlap = sum(a & b for a, b in zip(v5, v6))
    assert overlap == 2   # digits 5 and 6 share 2 active units

def test_example_arithmetic_input_encoding() -> None:
    # §IV — 28-unit input: 12 (first operand) + 12 (second) + 4 (op)
    x = encode_arithmetic_problem(6, 1, "add")
    assert x.shape == (28,)
    # first 12 units encode digit 6
    assert list(x[:12]) == [float(b) for b in COARSE_CODE[6]]
    # operation bits: add → [1,0,0,0]
    assert list(x[24:]) == [1.0, 0.0, 0.0, 0.0]

def test_example_weight_space_geometry() -> None:
    # §VII — illustrate concurrent vs. sequential solution spaces
    # Overall solution needs x ≤ -2.20 AND x + y ≥ 2.20, so y ≥ 4.40
    w_good = WeightSpacePoint(w_PR=-2.20, w_QR=4.40)
    assert in_overall_solution_space(w_good)

    # After training only on pattern 1 the config moves into pattern-1 space
    w_after_p1 = WeightSpacePoint(w_PR=1.10, w_QR=1.10)
    assert in_solution_space_p1(w_after_p1)
    assert not in_solution_space_p2(w_after_p1)  # p2 is violated

    # After training sequentially on pattern 2 the config moves into p2 space
    # but leaves p1 space — catastrophic interference
    w_after_p2 = WeightSpacePoint(w_PR=-2.20, w_QR=0.0)
    assert in_solution_space_p2(w_after_p2)
    assert not in_solution_space_p1(w_after_p2)  # p1 is now violated

def test_example_performance_criteria() -> None:
    # §IV — three criteria applied to same output
    target = make_target([1, 0, 1, 0])
    good   = np.array([0.88, 0.12, 0.85, 0.14])
    # bad: unit 0 is on wrong side of .5 (0.45 < 0.5, but target is 0.9)
    bad    = np.array([0.45, 0.55, 0.88, 0.12])   # unit 0 off-side; unit 1 off-side

    assert within_criterion(good, target, tol=0.1)
    assert not within_criterion(bad, target, tol=0.1)   # unit 0: |0.45 - 0.9| > 0.1
    assert right_side_of_half(good, target)
    assert not right_side_of_half(bad, target)           # unit 0 (should be on) < 0.5

def test_example_context_overlap_interference() -> None:
    # §VIII.B — zero overlap in context → no interference under Rumelhart scheme
    scheme = ContextWeightScheme(
        n_context_units=4, n_stimulus_units=8, n_hidden=20, n_output=8
    )
    ab_ctx = np.array([1.0, 1.0, 0.0, 0.0])
    ac_ctx = np.array([0.0, 0.0, 1.0, 1.0])
    assert scheme.no_interference_condition(ab_ctx, ac_ctx)   # non-overlapping → safe

    ab_ctx2 = np.array([1.0, 0.0, 1.0, 0.0])
    ac_ctx2 = np.array([0.0, 0.0, 1.0, 1.0])
    assert not scheme.no_interference_condition(ab_ctx2, ac_ctx2)   # overlap → interference

def test_example_local_vs_distributed() -> None:
    # §VI.A.6 — local: no unit overlap between different stimuli
    n = 8
    enc0 = local_stimulus_encoding(n, 0)
    enc1 = local_stimulus_encoding(n, 1)
    assert np.dot(enc0, enc1) == 0.0   # no shared active units

    # distributed: random overlap is expected
    d0 = distributed_stimulus_encoding(n_units=10, rng_seed=1, idx=0)
    d1 = distributed_stimulus_encoding(n_units=10, rng_seed=1, idx=1)
    # overlap exists but local encoding interference is still catastrophic (§VI.A.6)
    assert d0.shape == d1.shape == (10,)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full back-propagation training loop — running to convergence requires
#   many epochs; the learning dynamics are illustrated via the weight-space geometry
#   model above, which captures the conceptual contribution without runtime cost
# uncovered: arithmetic network simulation (28-50-24) — the paper's main empirical
#   result; the coarse-coded encoding and training logic are modeled, but the
#   hundreds-of-trials simulation is not reproduced
# uncovered: Barnes & Underwood (1959) human RI data — empirical comparison data
#   from the psychology literature; not modelable in code
# uncovered: momentum parameter sensitivity analysis (Tables IV–VII) — tables are
#   data not algorithms; covered conceptually in WeightUpdate
# uncovered: best-match postprocessor problem — argued discursively (§VI.A.2.a);
#   the criterion function is modeled; the critique of its circularity is prose only
# uncovered: Rumelhart scheme's 2.5-billion-association scaling argument (§VIII.B)
#   — combinatorial arithmetic; not worth implementing
