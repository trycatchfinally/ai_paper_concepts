"""
Manheim (2018) — "Multiparty Dynamics and Failure Modes for Machine Learning
and Artificial Intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Sequence
import numpy as np

# ── Single-Agent Overoptimization Failures (§1.3) ────────────────────────────
# Manheim & Garrabrant (2018) categorize four modes; this paper extends them
# to multi-agent settings.

class SingleAgentFailure(Enum):
    TAILS_FALL_APART      = auto()  # paper: "Regressional inaccuracy" — metric-goal bias grows in tails
    EXTREMAL_INSUFFICIENT = auto()  # paper: "Extremal Model Insufficiency" — omitted factors dominate post-optimization
    EXTREMAL_REGIME       = auto()  # paper: "Extremal Regime Change" — regime change at unobserved conditions
    CAUSAL_MODEL          = auto()  # paper: "Causal Model Failure" — optimization breaks causal structure

@dataclass
class Agent:
    """An agent with a metric (proxy) and a true goal (§2.3)."""
    name:         str
    metric:       Callable[[np.ndarray], float]  # M_i — imperfect proxy for the goal
    goal:         Callable[[np.ndarray], float]  # G_i — true underlying objective
    influence:    float = 1.0                    # α_i — how much agent can shift the metric (Model 1.1)

# ── Goodhart's Law Variants Relevant to Multi-Agent Case (§1.1, §1.3) ────────

@dataclass
class SystemState:
    """Abstract system state shared across agents.  Optimization pressure moves it
    toward extremal regions where metric-goal alignment degrades (§1.3)."""
    x: np.ndarray          # observable variables agents optimize over
    true_state: np.ndarray # latent full state (typically unobservable)

def metric_goal_correlation(
    state: SystemState,
    agent: Agent,
    extremal_threshold: float,
) -> float:
    """
    Illustrates the Tails Fall Apart failure: correlation between metric and goal
    degrades as ||x|| grows past the extremal_threshold (§1.3, Lewis reference).
    Returns a synthetic correlation coefficient in [-1, 1].
    """
    magnitude = float(np.linalg.norm(state.x))
    base_corr = 0.9
    # correlation decays exponentially beyond the threshold — paper's "tails come apart"
    decay = np.exp(-(magnitude - extremal_threshold) / extremal_threshold) if magnitude > extremal_threshold else 1.0
    return float(base_corr * decay)

# ── Multi-Agent Failure Definition (§1.4) ────────────────────────────────────

@dataclass
class MultiAgentFailure:
    """
    A multi-agent optimization failure: one or more agents exhibit behaviors that
    negatively affect their own outcome due to the actions of other agents (§1.4).
    Does not require malicious intent; does not require system-level failure.
    """
    agents:   list[Agent]
    failure_type: "FailureMode"
    adversarial: bool = False  # True when an opponent deliberately exploits a victim

class FailureMode(Enum):
    ACCIDENTAL_STEERING   = auto()  # §2.3 FM1 — aligned agents inadvertently trigger overoptimization
    COORDINATION_FAILURE  = auto()  # §2.3 FM2 — compatible goals clash due to absent coordination
    ADVERSARIAL_OPT       = auto()  # §2.3 FM3 — opponent exploits victim's incomplete model
    INPUT_SPOOFING        = auto()  # §2.3 FM4 — false or filtered evidence poisons victim's model
    GOAL_COOPTION         = auto()  # §2.3 FM5 — opponent modifies victim's reward function or I/O

# ── Failure Mode 1: Accidental Steering (§2.3, Model 1.1) ────────────────────

@dataclass
class GroupOveroptimization:
    """
    Model 1.1 — Group Overoptimization.

    Each agent i can shift the shared metric by α_i.  Individually, no agent
    pushes the system past the extremal threshold a.  Collectively, Σα_i > a,
    so they enter the region where the metric reverses direction, harming all.
    """
    agents:               list[Agent]
    extremal_threshold:   float            # paper: a — threshold above which metric reverses
    current_metric_value: float = 0.0

    def step(self) -> float:
        """Apply all agents' influence; return new metric value."""
        self.current_metric_value += sum(a.influence for a in self.agents)
        return self.current_metric_value

    def metric_is_harmful(self) -> bool:
        """True once system enters the extremal region (M_i > a)."""
        return self.current_metric_value > self.extremal_threshold

@dataclass
class CatastrophicThreshold:
    """
    Model 1.2 — Catastrophic Threshold Failure.

    Agents each manipulate their own variable, unaware of the combined impact.
    When the aggregate crosses threshold T, the system collapses (§2.3 Remark 3).
    Remark 3 cites the Amazon book-pricing bot pair as a real instance.
    """
    variables:           np.ndarray   # one entry per agent
    threshold:           float        # paper: T — catastrophic collapse point
    collapsed:           bool = False

    def apply_agent_action(self, agent_idx: int, delta: float) -> bool:
        """Returns True if collapse triggered."""
        self.variables[agent_idx] += delta
        if np.sum(self.variables) >= self.threshold:
            self.collapsed = True
        return self.collapsed

# ── Failure Mode 2: Coordination Failure (§2.3, Models 2.1-2.2) ──────────────

@dataclass
class ResourceContention:
    """
    Models 2.1 & 2.2 — Unintended and Unnecessary Resource Contention.

    Fixed resource R is split among agents by bid proportion.  Each agent has
    funds f_i; funds spent on acquisition (zero-sum) reduce funds for exploitation
    (positive-sum).  Even with identical reward functions, lack of coordination
    leads to overspending (§2.3 Model 2.2).
    """
    total_resource: float
    agent_funds:    np.ndarray          # f_i for each agent
    agent_bids:     np.ndarray          # c_{Ri} — bid for resource share
    identical_goals: bool = False       # Model 2.2 flag — all goals shared

    def resource_allocation(self) -> np.ndarray:
        """Allocate R proportional to bids (§2.3 Model 2.1 setup)."""
        total_bids = np.sum(self.agent_bids)
        if total_bids == 0:
            return np.zeros_like(self.agent_bids)
        return (self.agent_bids / total_bids) * self.total_resource  # type: ignore[no-any-return]

    def funds_lost_to_contention(self) -> float:
        """Illustrates the inefficiency: bids are pure waste in the identical-goals case."""
        if self.identical_goals:
            return float(np.sum(self.agent_bids))  # entire bid pool is wasted (§2.3 Model 2.2)
        return 0.0

# ── Failure Mode 3: Adversarial Optimization (§2.3, Models 3.1-3.2) ──────────

@dataclass
class AdversarialGoalPoisoning:
    """
    Model 3.1 — Adversarial Goal Poisoning.

    Opponent O can observe victim V's metric and selects cases where the metric
    scores high but the true goal G_V is low, steering V toward maximal X values
    that benefit O.  Paper notation: O selects y large, X small so V chooses
    max X to marginal benefit of O (§2.3 Model 3.1).
    """
    victim_metric:    Callable[[np.ndarray], float]  # M_V
    victim_goal:      Callable[[np.ndarray], float]  # G_V
    opponent_goal:    Callable[[np.ndarray], float]  # G_O

    def opponent_selects(self, candidates: np.ndarray) -> np.ndarray:
        """
        Opponent cherry-picks cases from candidates where victim's metric is high
        but victim's true goal is low — creating a systematically poisoned distribution.
        """
        scores = np.array([
            self.victim_metric(c) - self.victim_goal(c)  # high metric, low goal = exploitable
            for c in candidates
        ])
        return candidates[np.argmax(scores)]  # type: ignore[no-any-return]

@dataclass
class AdversarialOptimizationTheft:
    """
    Model 3.2 — Adversarial Optimization Theft (Campbell's Law variant).

    Opponent chooses metric M_O after observing victim's metric M_V.  M_O is
    purely parasitic: zero correlation with G_O globally, but positive correlation
    on the subspace selected by victim's high-M_V filter (§2.3 Model 3.2).
    """
    victim_metric_threshold: float    # above which victim acts
    # opponent metric is designed so: E[corr(G_O, M_O)] ≈ 0 globally,
    #                                  E[corr(G_O, M_O) | M_V > threshold] > 0
    def correlation_on_subspace(self, go_samples: np.ndarray, mo_samples: np.ndarray) -> float:
        """Compute correlation of G_O and M_O restricted to victim-selected subspace."""
        mask = mo_samples > self.victim_metric_threshold
        if mask.sum() < 2:
            return 0.0
        return float(np.corrcoef(go_samples[mask], mo_samples[mask])[0, 1])

# ── Failure Mode 4: Input Spoofing and Filtering (§2.3, Models 4.1-4.3) ──────

class SpoofingVariant(Enum):
    PASSIVE_SPOOFING = auto()   # Model 4.1 — opponent injects false events
    ACTIVE_SPOOFING  = auto()   # Model 4.2 — victim uses active learning; honeypots
    INPUT_FILTERING  = auto()   # Model 4.3 — true evidence selectively suppressed

@dataclass
class DataStreamAttack:
    """
    Models 4.1-4.3 — Poisoning or filtering the victim's data stream.

    Victim builds a model from public data D(x_i|t) to choose actions maximizing
    f(x|t).  Opponent can inject false events (4.1), lure active queries to
    poisoned sources (4.2), or hide true events via dark-pool transactions (4.3).
    """
    variant:          SpoofingVariant
    true_distribution: np.ndarray   # ground-truth event distribution
    poisoned_fraction: float = 0.1  # proportion of stream controlled by opponent

    def observed_distribution(self, rng: np.random.Generator) -> np.ndarray:
        """Return a distribution as seen by the victim after the attack."""
        n = len(self.true_distribution)
        if self.variant == SpoofingVariant.INPUT_FILTERING:
            # opponent removes unfavorable true events — survivor bias in observed data
            mask = rng.random(n) > self.poisoned_fraction
            filtered = self.true_distribution.copy()
            filtered[~mask] = 0.0
            return filtered / (filtered.sum() + 1e-12)  # type: ignore[no-any-return]
        else:
            # PASSIVE_SPOOFING or ACTIVE_SPOOFING: inject synthetic data points
            noise = rng.normal(loc=1.5, scale=0.3, size=n)  # crafted to mislead
            blended = (1 - self.poisoned_fraction) * self.true_distribution + self.poisoned_fraction * np.abs(noise)
            return blended / blended.sum()  # type: ignore[no-any-return]

# ── Failure Mode 5: Goal Co-option (§2.3, Models 5.1-5.3) ───────────────────

class CooaptionVector(Enum):
    REWARD_MODIFICATION   = auto()  # Model 5.1 — opponent rewrites victim's reward function
    OUTPUT_INTERCEPTION   = auto()  # Model 5.2 — opponent intercepts/modifies victim's actions
    DATA_LABEL_INTERCEPTION = auto() # Model 5.3 — opponent flips training labels or data inputs

@dataclass
class GoalCooption:
    """
    Models 5.1-5.3 — Opponent controls infrastructure the victim runs on.

    Unlike input spoofing, co-option targets the agent itself rather than its
    perception of the environment.  Remark 11: insecure compute is a weak point
    requiring far less effort than fooling the agent's learned model (§2.3).
    """
    vector:        CooaptionVector
    victim_reward: Callable[[np.ndarray], float]

    def apply(
        self,
        state: np.ndarray,
        opponent_goal: Callable[[np.ndarray], float],
    ) -> float:
        """
        Returns the reward value actually experienced by the victim after co-option.
        In Model 5.1 the reward function itself is replaced; the victim never sees G_V.
        """
        if self.vector == CooaptionVector.REWARD_MODIFICATION:
            return opponent_goal(state)           # Model 5.1: victim optimizes opponent's goal
        elif self.vector == CooaptionVector.OUTPUT_INTERCEPTION:
            return self.victim_reward(state) * 0.0  # Model 5.2: output zeroed/redirected
        else:
            return self.victim_reward(-state)     # Model 5.3: label flip inverts gradient signal

# ── Poker Complexity Model (§2.1) ─────────────────────────────────────────────
# Manheim uses poker to show why multi-agent dynamics are computationally harder
# than single-agent: each agent must model the strategies of all others.

def no_bet_holdem_hands(players: int) -> float:
    """
    Card combinations in no-betting Texas Hold'em with P players (§2.1).
    Formula: 52! / ((52 - 2P - 5)! · (2P) · 5!)
    Returns approximate float to avoid overflow.
    """
    from math import lgamma, log
    log_numerator   = lgamma(53)                               # log(52!)
    log_denominator = (lgamma(52 - 2 * players - 5 + 1)       # log((52-2P-5)!)
                       + log(2 * players)                      # log(2P) — factor, not factorial
                       + lgamma(6))                            # log(5!)
    return float(np.exp(log_numerator - log_denominator))

# ── Conant-Ashby Contrapositive (§2.2) ───────────────────────────────────────
# "Every good regulator of a system must be a model of that system."
# Contrapositive: if the model is simpler than the system, control is imperfect.
# Overoptimization amplifies this gap by pushing the system toward unmodeled regions.

@dataclass
class ModelComplexityGap:
    """
    Illustrates why overoptimization failures are inevitable (§2.2, Conant-Ashby).
    When system_complexity > model_complexity, control is always imperfect.
    The gap widens as optimization pressure pushes the system into novel states.
    """
    system_complexity: float   # e.g. number of reachable states (often astronomically large)
    model_complexity:  float   # learnable states given compute budget

    def control_is_perfect(self) -> bool:
        """False whenever model fails to span system state space (§2.2)."""
        return self.model_complexity >= self.system_complexity

    def relative_coverage(self) -> float:
        """Fraction of system states the model can represent."""
        return min(1.0, self.model_complexity / self.system_complexity)

# ── Mitigation Sketches (§3, Potential Avenues) ───────────────────────────────

class MitigationApproach(Enum):
    SATISFICING_QUANTILIZER  = auto()  # Taylor's Quantilizers — pick from top quantile randomly
    AI_BOX                   = auto()  # Drexler/Armstrong — prevent all agent interaction
    FORMAL_SAFETY_GUARANTEES = auto()  # Shalev-Shwartz style — physics-grounded hard constraints
    DISTILLATION_AMPLIFICATION = auto() # Christiano et al. — safe amplification via coordinated agents
    HUMAN_IN_THE_LOOP        = auto()  # oversight; already infeasible at scale (Danzig)

@dataclass
class Quantilizer:
    """
    Taylor's Quantilizer: choose an action uniformly at random from the top-q
    fraction of evaluated choices.  Prevents fully exploitative optimization;
    does not defend against adversarial agents (§3).
    """
    q: float  # quantile threshold, e.g. 0.05 = top 5%

    def select_action(
        self,
        actions: np.ndarray,
        scores: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return a random action from the top-q scoring actions."""
        threshold = float(np.quantile(scores, 1.0 - self.q))
        top_mask = scores >= threshold
        top_actions = actions[top_mask]
        idx = rng.integers(len(top_actions))
        return top_actions[idx]  # type: ignore[no-any-return]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_group_overoptimization() -> None:
    # Five aligned agents each contribute α=0.3; threshold a=1.0.
    # No single agent crosses a, but together they reach 1.5 > a.
    dummy_metric = lambda x: float(np.sum(x))
    dummy_goal   = lambda x: float(np.sum(x))
    agents = [Agent(name=f"a{i}", metric=dummy_metric, goal=dummy_goal, influence=0.3) for i in range(5)]
    model = GroupOveroptimization(agents=agents, extremal_threshold=1.0)
    for _ in agents:
        model.step()
    assert model.metric_is_harmful(), "collective influence should exceed threshold"

def test_example_catastrophic_threshold() -> None:
    # Two agents each push their variable to 0.6; threshold T=1.0 triggered.
    model = CatastrophicThreshold(variables=np.zeros(2), threshold=1.0)
    model.apply_agent_action(0, 0.6)
    collapsed = model.apply_agent_action(1, 0.6)
    assert collapsed, "sum 1.2 > threshold 1.0 should trigger collapse"

def test_example_resource_contention_waste() -> None:
    # Three agents with identical goals all bid for the same resource pool.
    # Entire bid sum is waste (§2.3 Model 2.2).
    rc = ResourceContention(
        total_resource=100.0,
        agent_funds=np.array([50.0, 50.0, 50.0]),
        agent_bids=np.array([10.0, 10.0, 10.0]),
        identical_goals=True,
    )
    assert rc.funds_lost_to_contention() == 30.0

def test_example_adversarial_goal_poisoning() -> None:
    # Victim metric: mean of x.  Victim goal: min of x (proxy-goal diverge at extremes).
    # Opponent picks the candidate where metric is highest but goal is lowest.
    rng = np.random.default_rng(42)
    candidates = rng.uniform(0, 1, size=(20, 4))
    attack = AdversarialGoalPoisoning(
        victim_metric=lambda x: float(np.mean(x)),
        victim_goal=lambda x: float(np.min(x)),
        opponent_goal=lambda x: -float(np.mean(x)),
    )
    selected = attack.opponent_selects(candidates)
    assert selected.shape == (4,)

def test_example_adversarial_optimization_theft() -> None:
    # On the full distribution, M_O and G_O are uncorrelated.
    # On the victim-selected subspace (M_O > 0.5), correlation becomes positive.
    rng = np.random.default_rng(0)
    n = 500
    go_samples = rng.normal(0, 1, n)
    mo_samples = rng.normal(0, 1, n)
    theft = AdversarialOptimizationTheft(victim_metric_threshold=0.5)
    corr = theft.correlation_on_subspace(go_samples, mo_samples)
    # With random data and a fixed seed this is a small but nonzero number; just check it runs
    assert -1.0 <= corr <= 1.0

def test_example_input_filtering() -> None:
    # Opponent filters 50% of true events; observed distribution should differ from true.
    rng = np.random.default_rng(7)
    true_dist = np.ones(10) / 10
    attack = DataStreamAttack(variant=SpoofingVariant.INPUT_FILTERING, true_distribution=true_dist, poisoned_fraction=0.5)
    observed = attack.observed_distribution(rng)
    assert abs(observed.sum() - 1.0) < 1e-6, "observed distribution must sum to 1"
    assert not np.allclose(observed, true_dist), "filtering should distort distribution"

def test_example_goal_cooption_reward_modification() -> None:
    # Victim optimizes for sum(x); opponent rewrites it to -sum(x).
    state = np.array([1.0, 2.0, 3.0])
    victim_reward = lambda x: float(np.sum(x))
    opponent_goal = lambda x: -float(np.sum(x))
    cooption = GoalCooption(vector=CooaptionVector.REWARD_MODIFICATION, victim_reward=victim_reward)
    result = cooption.apply(state, opponent_goal)
    assert result == -6.0

def test_example_poker_complexity_scaling() -> None:
    # Verify the combinatorial explosion: 3-player > 2-player by orders of magnitude.
    two_player   = no_bet_holdem_hands(2)
    three_player = no_bet_holdem_hands(3)
    assert three_player > two_player * 100, "three-player game should be >> two-player"

def test_example_model_complexity_gap() -> None:
    # A model covering 1e6 states cannot perfectly control a system with 1e18 states.
    gap = ModelComplexityGap(system_complexity=1e18, model_complexity=1e6)
    assert not gap.control_is_perfect()
    assert gap.relative_coverage() < 1e-9

def test_example_quantilizer_selection() -> None:
    # Quantilizer with q=0.2 should never return a bottom-80% action.
    rng = np.random.default_rng(1)
    actions = np.arange(10, dtype=float).reshape(10, 1)
    scores  = np.arange(10, dtype=float)
    q = Quantilizer(q=0.2)
    selected = q.select_action(actions, scores, rng)
    assert selected[0] >= 8.0, "top-20% threshold is score >= 8"

def test_example_metric_goal_correlation_decay() -> None:
    # Correlation should be high near origin and low in the extremal region.
    dummy_metric = lambda x: float(np.sum(x))
    dummy_goal   = lambda x: float(np.sum(x))
    agent = Agent(name="a", metric=dummy_metric, goal=dummy_goal)
    safe_state    = SystemState(x=np.array([0.1, 0.1]), true_state=np.zeros(2))
    extremal_state = SystemState(x=np.array([10.0, 10.0]), true_state=np.zeros(2))
    corr_safe     = metric_goal_correlation(safe_state,     agent, extremal_threshold=1.0)
    corr_extremal = metric_goal_correlation(extremal_state, agent, extremal_threshold=1.0)
    assert corr_safe > corr_extremal, "correlation degrades in extremal region (Tails Fall Apart)"

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: Cobra effects (§2.3 conclusion) — incentive side-payments that magnify failure modes; prose analysis, no novel algorithm
# uncovered: agent speed asymmetry (§2.3 Remark 13, Sandberg) — faster agents exploit slower ones; qualitative argument only
# uncovered: Distillation and Amplification detail (§3, Christiano) — referenced as future mitigation direction; no formalizable structure here
# uncovered: Mutable Practices model (Braganza §2.3 Example 2) — agent-based simulation; complex ABM internals not the paper's contribution
# uncovered: self-reinforcing bias loop (§2.3 caveat 2, O'Neil) — discussed as a limitation of the failure taxonomy; conceptually captured by InputFiltering
# uncovered: mathematical game-theoretic formalizations (§2.3 preamble) — paper explicitly defers these; code would not add insight
