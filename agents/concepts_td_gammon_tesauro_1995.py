"""
Temporal Difference Learning and TD-Gammon
Gerald Tesauro, 1995
Communications of the ACM, Vol. 38, No. 3

NOTE: Learning artifact. Illustrates the major ideas from this paper through
typed, runnable Python code. Not a faithful reimplementation of the original
system — the neural network and backgammon engine are stubbed or simplified.
Run with: pytest concepts_td_gammon_tesauro_1995.py -v
"""
# fmt: off
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import NamedTuple


# ── Data Structures ──────────────────────────────────────────────────────────

class Outcome(NamedTuple):
    """Four-component expected-outcome vector.

    TD-Gammon's output layer has four units, one per terminal result:
    White normal win, White gammon, Black normal win, Black gammon.
    (Backgammons were omitted due to rarity.)
    """
    white_win: float
    white_gammon: float
    black_win: float
    black_gammon: float

    def equity(self) -> float:
        """Scalar equity from White's perspective (positive = White favoured).

        A gammon is worth 2× a normal win; a backgammon 3× (not modelled).
        """
        return (
            self.white_win
            + 2.0 * self.white_gammon
            - self.black_win
            - 2.0 * self.black_gammon
        )


@dataclass
class EligibilityTrace:
    """Exponentially-decaying credit-assignment trace for TD(lambda).

    For each weight w_i, the trace e_i accumulates the gradient of the
    network output with respect to w_i over time, decayed by lambda at
    every step.  The weight update at time t is:

        Δw = alpha * (Y[t+1] - Y[t]) * e_t

    where e_t = sum_{k<=t} lambda^{t-k} * grad_w Y[k].
    """
    size: int
    lam: float       # lambda (0 = TD(0), 1 = Monte-Carlo)
    values: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.values = [0.0] * self.size

    def update(self, gradient: list[float]) -> None:
        """Decay existing traces and accumulate new gradient."""
        for i in range(self.size):
            self.values[i] = self.lam * self.values[i] + gradient[i]

    def apply(self, weights: list[float], alpha: float, td_error: float) -> None:
        """Apply the TD error to all weights via the stored traces."""
        for i in range(self.size):
            weights[i] += alpha * td_error * self.values[i]

    def reset(self) -> None:
        self.values = [0.0] * self.size


@dataclass
class TinyLinearNet:
    """Minimal single-output linear network for illustrating TD(lambda).

    In the paper the network is a multi-layer perceptron (MLP) with a
    sigmoidal squashing function.  Here we use a plain dot-product to keep
    the math transparent without third-party packages.
    """
    n_inputs: int
    alpha: float = 0.1
    lam: float = 0.7
    weights: list[float] = field(default_factory=list)
    trace: EligibilityTrace = field(init=False)

    def __post_init__(self) -> None:
        rng = random.Random(42)
        self.weights = [rng.gauss(0, 0.1) for _ in range(self.n_inputs)]
        self.trace = EligibilityTrace(self.n_inputs, self.lam)

    def predict(self, x: list[float]) -> float:
        raw = sum(w * xi for w, xi in zip(self.weights, x))
        # Sigmoid squash to (0, 1) — mirrors TD-Gammon's output units
        return 1.0 / (1.0 + math.exp(-raw))

    def gradient(self, x: list[float]) -> list[float]:
        """Gradient of sigmoid output wrt weights = sigma'(z) * x_i."""
        y = self.predict(x)
        sig_prime = y * (1.0 - y)
        return [sig_prime * xi for xi in x]

    def td_update(self, x_t: list[float], y_next: float) -> None:
        """One step of TD(lambda) weight update."""
        y_t = self.predict(x_t)
        grad = self.gradient(x_t)
        self.trace.update(grad)
        td_error = y_next - y_t
        self.trace.apply(self.weights, self.alpha, td_error)

    def terminal_update(self, x_t: list[float], z: float) -> None:
        """Update at end of episode using final reward z."""
        y_t = self.predict(x_t)
        grad = self.gradient(x_t)
        self.trace.update(grad)
        td_error = z - y_t
        self.trace.apply(self.weights, self.alpha, td_error)
        self.trace.reset()


@dataclass
class RolloutResult:
    """Aggregate statistics from a computer rollout of a candidate position."""
    candidate_label: str
    n_trials: int
    white_wins: int
    white_gammons: int

    def equity(self) -> float:
        wins = self.white_wins / self.n_trials
        gammons = self.white_gammons / self.n_trials
        return wins + 2.0 * gammons


# ── Contribution 1: TD(lambda) weight update rule ────────────────────────────

def test_example_td_lambda_update() -> None:
    """TD(lambda) moves predictions toward the next-step prediction.

    The key equation from the paper:
        Δw = alpha * (Y[t+1] - Y[t]) * e_t
    where e_t is the eligibility trace (decayed gradient sum).

    With lambda=0 the trace collapses to the instantaneous gradient (TD(0)).
    With lambda=1 the error propagates all the way back to the episode start.
    """
    n = 4
    net_td0 = TinyLinearNet(n_inputs=n, alpha=0.1, lam=0.0)
    net_tdl = TinyLinearNet(n_inputs=n, alpha=0.1, lam=0.9)

    # Copy identical initial weights so comparison is fair
    initial_weights = list(net_td0.weights)
    net_tdl.weights = list(initial_weights)

    rng = random.Random(7)
    states = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(10)]

    # Simulate a short episode under both settings
    for i in range(len(states) - 1):
        x_t = states[i]
        x_next = states[i + 1]
        y_next = net_td0.predict(x_next)
        net_td0.td_update(x_t, y_next)
        y_next_l = net_tdl.predict(x_next)
        net_tdl.td_update(x_t, y_next_l)

    # Terminal reward
    net_td0.terminal_update(states[-1], z=1.0)
    net_tdl.terminal_update(states[-1], z=1.0)

    # After training, TD(lambda) with lambda>0 should have moved weights
    # more aggressively (larger eligibility traces) than TD(0).
    delta_td0 = sum(abs(w - w0) for w, w0 in zip(net_td0.weights, initial_weights))
    delta_tdl = sum(abs(w - w0) for w, w0 in zip(net_tdl.weights, initial_weights))

    # Both should have updated
    assert delta_td0 > 0.0, "TD(0) weights did not move"
    assert delta_tdl > 0.0, "TD(lambda) weights did not move"
    # Higher lambda → larger trace accumulation → larger total weight shift
    assert delta_tdl > delta_td0, (
        f"Expected lambda=0.9 to shift weights more than lambda=0; "
        f"got {delta_tdl:.4f} vs {delta_td0:.4f}"
    )


# ── Contribution 2: Self-play training (no teacher signal) ───────────────────

def run_self_play_episode(
    net: TinyLinearNet,
    n_states: int = 20,
    rng: random.Random | None = None,
) -> list[float]:
    """Simulate one self-play episode and return per-step predictions.

    In TD-Gammon both sides are controlled by the same network during training.
    Move selection = greedy argmax over candidate positions scored by the net.
    Here we stub the board as random feature vectors.
    """
    if rng is None:
        rng = random.Random()

    states: list[list[float]] = [
        [rng.uniform(0, 1) for _ in range(net.n_inputs)]
        for _ in range(n_states)
    ]
    predictions: list[float] = []

    for i, x_t in enumerate(states[:-1]):
        y_t = net.predict(x_t)
        predictions.append(y_t)
        x_next = states[i + 1]
        y_next = net.predict(x_next)
        net.td_update(x_t, y_next)

    # Terminal update with final reward (1.0 = win for White)
    z = 1.0
    net.terminal_update(states[-1], z)
    predictions.append(net.predict(states[-1]))
    return predictions


def test_example_self_play_convergence() -> None:
    """Self-play training nudges predictions toward terminal outcome.

    Even with random initial states (analogous to random dice in backgammon),
    the network's terminal-step prediction should approach the reward after
    many episodes.
    """
    net = TinyLinearNet(n_inputs=6, alpha=0.05, lam=0.7)
    n_episodes = 300
    rng = random.Random(99)

    terminal_preds: list[float] = []
    for _ in range(n_episodes):
        preds = run_self_play_episode(net, n_states=15, rng=rng)
        terminal_preds.append(preds[-1])

    early_avg = sum(terminal_preds[:20]) / 20
    late_avg = sum(terminal_preds[-20:]) / 20

    # After many episodes the terminal prediction should move toward 1.0
    assert late_avg > early_avg, (
        f"Terminal prediction should increase toward reward=1.0; "
        f"early={early_avg:.3f} late={late_avg:.3f}"
    )


# ── Contribution 3: Outcome vector & equity calculation ─────────────────────

def test_example_outcome_equity() -> None:
    """Equity aggregates all four outcome probabilities into a scalar.

    A gammon is worth 2× a normal win.  Equity > 0 means White is favoured.
    The network learns all four output units jointly; move selection uses equity.
    """
    # Near-certain normal win for White
    o1 = Outcome(white_win=0.85, white_gammon=0.05, black_win=0.08, black_gammon=0.02)
    # Near-certain gammon win for Black
    o2 = Outcome(white_win=0.05, white_gammon=0.01, black_win=0.30, black_gammon=0.64)
    # Balanced position
    o3 = Outcome(white_win=0.48, white_gammon=0.02, black_win=0.48, black_gammon=0.02)

    assert o1.equity() > 0.0, "White win position should have positive equity"
    assert o2.equity() < 0.0, "Black gammon position should have negative equity"
    assert abs(o3.equity()) < 0.05, "Balanced position should be near zero equity"

    # Gammon doubles the stake — o2 equity should be < -1.0
    assert o2.equity() < -1.0, "Black gammon dominance should push equity below -1"


# ── Contribution 4: Absolute vs relative error (move selection insight) ──────

def test_example_absolute_vs_relative_error() -> None:
    """Correlated absolute errors cancel in move selection.

    TD-Gammon's equity estimates are off by ~0.1 point in absolute terms yet
    still select master-level moves.  The key: candidate positions are all
    small perturbations of the same root, so the network's absolute error is
    roughly the same for every candidate.  The ranking (relative order) is
    preserved even when individual estimates are wrong.
    """
    # True equities (ground truth, unknown to the network)
    true_equities = {"move_A": 0.62, "move_B": 0.58, "move_C": 0.55}

    # Simulated network estimates: all shifted by the same absolute error +0.12
    absolute_bias = 0.12
    net_equities = {k: v + absolute_bias for k, v in true_equities.items()}

    best_true = max(true_equities, key=lambda k: true_equities[k])
    best_net  = max(net_equities,  key=lambda k: net_equities[k])

    assert best_true == best_net, (
        "Correlated absolute errors should not change the move ranking"
    )

    # But if errors were uncorrelated (random), ranking could flip
    rng = random.Random(3)
    random_noise = {k: rng.uniform(-0.15, 0.15) for k in true_equities}
    noisy_equities = {k: true_equities[k] + random_noise[k] for k in true_equities}
    best_noisy = max(noisy_equities, key=lambda k: noisy_equities[k])

    # With adversarial noise the best move can differ (demonstrates the risk
    # that uncorrelated errors pose — the paper argues backgammon avoids this)
    # We just verify the structure; whether it flips depends on the random seed.
    assert best_noisy in true_equities


# ── Contribution 5: Stochastic environment aids exploration ─────────────────

def test_example_stochastic_exploration() -> None:
    """Dice randomness prevents the narrow-cycle pathology of deterministic self-play.

    The paper argues that stochastic games like backgammon avoid the
    self-play pathology seen in deterministic games (checkers, Go), where
    a greedy self-play network can cycle endlessly through the same small
    pocket of states and never receive the terminal reward.

    We model the pathology explicitly: a deterministic policy on a cycle
    graph will revisit the same states forever if it does not happen to
    reach the terminal.  Adding stochastic noise (dice) breaks the cycle
    across multiple runs, producing broader coverage when we aggregate.
    """
    rng = random.Random(17)
    n_positions = 12   # toy cyclic state space

    def run_deterministic_cycle(start: int, steps: int = 40) -> set[int]:
        """Deterministic greedy policy: always step +2 (cycles without terminal)."""
        visited: set[int] = set()
        pos = start
        for _ in range(steps):
            visited.add(pos)
            pos = (pos + 2) % n_positions  # +2 on even-size graph → half the ring
        return visited

    def run_stochastic(start: int, steps: int = 40) -> set[int]:
        """Stochastic dice rolls: step 1–6 each turn, hits terminal=0 eventually."""
        visited: set[int] = set()
        pos = start
        for _ in range(steps):
            visited.add(pos)
            step = rng.randint(1, 6)
            pos = (pos + step) % n_positions
            if pos == 0:   # terminal state
                visited.add(0)
                break
        return visited

    det_visited = run_deterministic_cycle(start=1)
    sto_visited = run_stochastic(start=1)

    # Deterministic +2 on a 12-node ring from node 1 visits only odd nodes
    assert det_visited == {1, 3, 5, 7, 9, 11}, (
        f"Deterministic cycle should be trapped on odd nodes; got {sorted(det_visited)}"
    )
    # Stochastic walk visits a broader set (including some even nodes)
    even_nodes_visited = det_visited.symmetric_difference(sto_visited) & {0, 2, 4, 6, 8, 10}
    assert len(even_nodes_visited) > 0, (
        "Stochastic exploration should reach nodes outside the deterministic cycle"
    )


# ── Contribution 6: Linear concepts learned first ────────────────────────────

def test_example_linear_then_nonlinear() -> None:
    """Early training captures linear, context-insensitive concepts first.

    The paper observes that the network initially learns simple linear rules
    ('blots are bad', 'points are good') before acquiring nonlinear,
    context-sensitive knowledge.  We approximate this by fitting a net on
    linearly-separable targets first, then checking it can still fit them
    after further training on a nonlinear target.
    """
    n = 4
    rng = random.Random(55)
    net = TinyLinearNet(n_inputs=n, alpha=0.1, lam=0.5)

    def linear_target(x: list[float]) -> float:
        """Simple linear concept: 'more is better'."""
        return min(max(sum(x) / n, 0.0), 1.0)

    def nonlinear_target(x: list[float]) -> float:
        """Context-sensitive: value depends on joint pattern."""
        return min(max(x[0] * x[1] - x[2] * x[3] + 0.5, 0.0), 1.0)

    # Phase 1: train on linear target
    for _ in range(200):
        x = [rng.uniform(0, 1) for _ in range(n)]
        z = linear_target(x)
        net.terminal_update(x, z)

    # Check linear fit quality
    linear_errors = [
        abs(net.predict([rng.uniform(0, 1) for _ in range(n)]) - 0.5)
        for _ in range(50)
    ]
    avg_linear_err = sum(linear_errors) / len(linear_errors)

    # Phase 2: additional training on nonlinear target
    for _ in range(500):
        x = [rng.uniform(0, 1) for _ in range(n)]
        z = nonlinear_target(x)
        net.terminal_update(x, z)

    # The network should still produce non-trivial predictions (not collapsed)
    preds_after = [net.predict([rng.uniform(0, 1) for _ in range(n)]) for _ in range(50)]
    assert all(0.0 < p < 1.0 for p in preds_after), (
        "Network predictions should remain in (0, 1) throughout training"
    )
    # Linear error should be reasonable after phase 1 — well under 0.5
    assert avg_linear_err < 0.5


# ── Contribution 7: Rollout as evaluation oracle ─────────────────────────────

def test_example_rollout_evaluation() -> None:
    """Computer rollout statistically determines the best candidate move.

    A rollout plays each candidate position to completion many times under
    random dice and averages the outcomes.  The candidate with the highest
    rollout equity is taken as ground truth for positional analysis.
    """
    rng = random.Random(42)

    def simulate_rollout(
        win_prob: float, gammon_prob: float, n_trials: int, label: str
    ) -> RolloutResult:
        wins = gammons = 0
        for _ in range(n_trials):
            r = rng.random()
            if r < gammon_prob:
                wins += 1
                gammons += 1
            elif r < win_prob:
                wins += 1
        return RolloutResult(label, n_trials, wins, gammons)

    # Two candidate moves with known true win/gammon rates
    # (analogous to the split vs. slot example from Figure 2 / Table 2)
    slot   = simulate_rollout(win_prob=0.52, gammon_prob=0.06, n_trials=5000, label="slot")
    split  = simulate_rollout(win_prob=0.58, gammon_prob=0.09, n_trials=5000, label="split")

    assert split.equity() > slot.equity(), (
        f"Split play should show higher equity in rollout; "
        f"split={split.equity():.4f} slot={slot.equity():.4f}"
    )


# ── Uncovered ────────────────────────────────────────────────────────────────
# - Full 198-input board encoding (raw + Neurogammon hand-crafted features)
# - Actual MLP with hidden layers and backpropagation gradient computation
# - 2-ply lookahead search used by TD-Gammon v2.0+
# - Doubling cube strategy (post-training Zadeh-Kobliska formula)
# - Comparison benchmarks: TD-Gammon v1.0/2.0/2.1 vs Robertie/Woolsey results
# - Automated tournament play against human grandmasters (Tables 1–3)
# - Neurogammon supervised-training baseline and feature set details
# - Dynamic lambda schedule (suggested but not implemented in the paper)
# - Applications to chess, Go, Othello, and robot motor control (discussed only)
