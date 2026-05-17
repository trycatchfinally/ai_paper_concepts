"""
Williams, R. J. (1992). Simple statistical gradient-following algorithms for
connectionist reinforcement learning. Machine Learning, 8(3–4), 229–256.

NOTE: Learning artifact only. Illustrates the paper's key ideas in typed,
runnable Python. Not a production implementation; omits convergence guarantees,
baseline variance analysis, and recurrent/multi-layer extensions.
"""
# fmt: off

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, NamedTuple, Sequence


# ── Core data structures ──────────────────────────────────────────────────────

class Transition(NamedTuple):
    """One time-step record from a single-episode interaction."""
    obs:    tuple[float, ...]   # x_t  — observation fed to the network
    action: int                 # y_t  — action chosen (index into action space)
    log_prob: float             # log π(y_t | x_t, θ) at the moment of selection
    reward:  float              # r_t  — scalar reinforcement signal


@dataclass
class BernoulliUnit:
    """
    Stochastic semi-linear unit whose output is Bernoulli(σ(z)).

    Williams calls this the canonical stochastic unit:
      p(y=1 | z) = σ(z),   z = w · x + b
    where σ is the logistic sigmoid.
    """
    weights: list[float]
    bias:    float = 0.0

    def _logit(self, inputs: Sequence[float]) -> float:
        return sum(w * x for w, x in zip(self.weights, inputs)) + self.bias

    def forward(self, inputs: Sequence[float]) -> tuple[int, float]:
        """Return (sampled action, log-probability)."""
        logit = self._logit(inputs)
        prob  = 1.0 / (1.0 + math.exp(-logit))
        action = 1 if random.random() < prob else 0
        log_p  = math.log(prob if action == 1 else 1.0 - prob)
        return action, log_p

    def characteristic_eligibility(
        self, inputs: Sequence[float], action: int
    ) -> list[float]:
        """
        ∂ ln π / ∂w_i  for each weight.

        For a Bernoulli unit:  e_i = (y - p) * x_i
        This is the *characteristic eligibility* — Williams' term for the
        per-weight gradient of log π w.r.t. a parameter.
        """
        logit = self._logit(inputs)
        prob  = 1.0 / (1.0 + math.exp(-logit))
        delta = action - prob          # (y - p)
        return [delta * x for x in inputs]


@dataclass
class REINFORCEAgent:
    """
    Single stochastic unit trained with the REINFORCE update rule.

    Weight update (eq. 5 in the paper):
        Δw_ij = α (r - b) ∂ ln π / ∂w_ij

    where b is the *reinforcement baseline* — any value independent of the
    current action.  Setting b = 0 recovers vanilla REINFORCE.
    Setting b = E[r] (running mean) reduces variance without introducing bias.
    """
    unit:       BernoulliUnit
    lr:         float = 0.1          # α — learning rate
    baseline:   float = 0.0          # b — reinforcement baseline
    _step:      int   = field(default=0, init=False)
    _mean_r:    float = field(default=0.0, init=False)   # running mean for adaptive baseline

    def update(
        self,
        inputs:  Sequence[float],
        action:  int,
        reward:  float,
        use_running_baseline: bool = False,
    ) -> list[float]:
        """Apply one REINFORCE weight update; return the deltas."""
        self._step += 1

        if use_running_baseline:
            # Online mean: b_t = b_{t-1} + (r_t - b_{t-1}) / t
            self._mean_r += (reward - self._mean_r) / self._step
            b = self._mean_r
        else:
            b = self.baseline

        eligibilities = self.unit.characteristic_eligibility(inputs, action)
        deltas = [self.lr * (reward - b) * e for e in eligibilities]

        for i, delta in enumerate(deltas):
            self.unit.weights[i] += delta

        return deltas


# ── REINFORCE theorem (gradient identity) ─────────────────────────────────────

def reinforce_gradient_identity(
    log_prob_fn: Callable[[int], float],   # log π(y | θ)
    reward_fn:   Callable[[int], float],   # r(y)
    actions:     list[int],
    baseline:    float = 0.0,
) -> float:
    """
    Demonstrates the REINFORCE gradient identity (Theorem 1):

        E_π [ ∇_θ ln π(y | θ) · (r(y) - b) ]  =  ∇_θ E_π[r]

    This function computes a Monte Carlo estimate of the LHS using
    the supplied actions (sampled from π) and confirms it equals the
    known analytical gradient for a trivial two-action case.

    Returns the estimated gradient (scalar, for a single-parameter policy).
    """
    total = 0.0
    for a in actions:
        grad_log = log_prob_fn(a)          # ∂ ln π / ∂θ  (simplified to log π here)
        total += grad_log * (reward_fn(a) - baseline)
    return total / len(actions)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_example_bernoulli_unit_probabilities() -> None:
    """Unit with zero weights outputs p=0.5; log-prob is ln 0.5."""
    unit = BernoulliUnit(weights=[0.0, 0.0])
    # Run many samples; mean should be near 0.5
    random.seed(42)
    outcomes = [unit.forward([1.0, 1.0])[0] for _ in range(1000)]
    mean = sum(outcomes) / len(outcomes)
    assert 0.40 < mean < 0.60, f"Expected ~0.5 but got {mean}"


def test_example_characteristic_eligibility_sign() -> None:
    """
    When y=1 and p < 0.5, eligibility is positive (push weight up).
    When y=0 and p > 0.5, eligibility is negative (push weight down).
    """
    unit = BernoulliUnit(weights=[0.0])
    # p = 0.5 when bias=0; force p < 0.5 with negative bias
    unit.bias = -1.0   # p ≈ 0.27
    pos_e = unit.characteristic_eligibility([1.0], action=1)
    assert pos_e[0] > 0, "Choosing y=1 when it's unlikely should give positive eligibility"

    unit.bias = 1.0    # p ≈ 0.73
    neg_e = unit.characteristic_eligibility([1.0], action=0)
    assert neg_e[0] < 0, "Choosing y=0 when it's unlikely should give negative eligibility"


def test_example_reinforce_update_increases_prob_of_rewarded_action() -> None:
    """
    After a positive reward for action=1, the weight favouring that action
    should increase, raising p(y=1) for future inputs.
    """
    random.seed(0)
    unit   = BernoulliUnit(weights=[0.0])
    agent  = REINFORCEAgent(unit=unit, lr=0.5, baseline=0.0)

    logit_before = unit._logit([1.0])
    agent.update(inputs=[1.0], action=1, reward=1.0)
    logit_after  = unit._logit([1.0])

    assert logit_after > logit_before, (
        "Positive reward for action=1 should increase logit → higher p(y=1)"
    )


def test_example_reinforce_update_decreases_prob_of_penalised_action() -> None:
    """Negative reward for action=1 should decrease p(y=1)."""
    random.seed(0)
    unit  = BernoulliUnit(weights=[0.0])
    agent = REINFORCEAgent(unit=unit, lr=0.5, baseline=0.0)

    logit_before = unit._logit([1.0])
    agent.update(inputs=[1.0], action=1, reward=-1.0)
    logit_after  = unit._logit([1.0])

    assert logit_after < logit_before, (
        "Negative reward for action=1 should decrease logit → lower p(y=1)"
    )


def test_example_baseline_reduces_update_magnitude() -> None:
    """
    A fixed baseline b = E[r] reduces the magnitude of individual updates
    compared to b = 0, while keeping the expected gradient unbiased.

    We verify: for a constant-reward environment (r always = 1.0),
    both baselines produce identical net weight change (since b=0 and
    b=E[r]=1.0 differ, but the *expected* gradient is the same). With
    b = 1.0 the per-step update is (r - b) = 0, so the net change is 0;
    with b = 0 the per-step update is r = 1.0, so weights grow.

    This illustrates that the baseline shifts the *variance* of updates
    without changing the expectation — setting b too high zeroes them out.
    """
    random.seed(1)
    unit_no_b   = BernoulliUnit(weights=[0.0])
    unit_exact_b = BernoulliUnit(weights=[0.0])

    agent_no_b    = REINFORCEAgent(unit=unit_no_b,    lr=0.1, baseline=0.0)
    agent_exact_b = REINFORCEAgent(unit=unit_exact_b, lr=0.1, baseline=1.0)

    # Constant reward = 1.0; exact baseline b=1.0 → (r-b)=0 → no updates
    for _ in range(10):
        agent_no_b.update([1.0], action=1, reward=1.0, use_running_baseline=False)
        agent_exact_b.update([1.0], action=1, reward=1.0, use_running_baseline=False)

    assert unit_no_b.weights[0] != 0.0,   "No-baseline agent should update weights"
    assert unit_exact_b.weights[0] == 0.0, "Exact-mean baseline should zero out all updates"


def test_example_reinforce_gradient_identity_unbiased() -> None:
    """
    For a Bernoulli policy π_θ(1) = θ, the REINFORCE gradient estimate
    E[(y - θ) r] should equal d/dθ E_π[r] = r(1) - r(0).

    We verify this with a large sample and a zero baseline.
    """
    random.seed(42)
    theta = 0.3          # probability of action=1
    r     = {0: -1.0, 1: 2.0}

    # Analytical gradient: d/dθ [θ·r(1) + (1-θ)·r(0)] = r(1) - r(0)
    analytical = r[1] - r[0]   # 3.0

    n = 50_000
    actions = [1 if random.random() < theta else 0 for _ in range(n)]

    def log_prob_grad(a: int) -> float:
        # ∂ ln π / ∂θ  =  y/θ - (1-y)/(1-θ),  which equals (y-θ)/(θ(1-θ))
        # but for the eligibility form Williams uses: (y - θ) normalised
        return (a - theta)

    estimate = reinforce_gradient_identity(log_prob_grad, lambda a: r[a], actions)
    # Estimate has a factor: divide by θ(1-θ) to recover true gradient
    estimate_corrected = estimate / (theta * (1.0 - theta))

    assert abs(estimate_corrected - analytical) < 0.1, (
        f"REINFORCE gradient estimate {estimate_corrected:.3f} far from "
        f"analytical {analytical:.3f}"
    )


def test_example_running_mean_baseline_converges() -> None:
    """
    Running-mean baseline converges to the mean reward after many steps,
    centering updates around zero and reducing variance.
    """
    agent = REINFORCEAgent(
        unit=BernoulliUnit(weights=[0.0]),
        lr=0.0,          # freeze weights so only baseline tracks
        baseline=0.0,
    )
    rewards = [float(i % 3) for i in range(300)]   # 0, 1, 2 cycling → mean=1.0
    for r in rewards:
        agent.update([1.0], action=0, reward=r, use_running_baseline=True)

    assert abs(agent._mean_r - 1.0) < 0.05, (
        f"Running mean baseline should converge to 1.0, got {agent._mean_r:.4f}"
    )


# ── Uncovered ──
# - Multi-layer / recurrent network extensions: REINFORCE applied to full
#   networks where eligibilities are summed across units; backprop integration.
# - Delayed-reinforcement tasks: episodic return (sum of rewards) as the
#   reinforcement signal rather than per-step r_t.
# - REINFORCE with compatible function approximation (actor-critic connection).
# - Formal convergence proofs and conditions for asymptotic convergence.
# - Relationship to Boltzmann / Gibbs softmax output units (Gaussian units).
# - Variance reduction via control variates beyond the simple additive baseline.
# - Comparisons to contemporary algorithms: AHC, backpropagation, Barto's work.
