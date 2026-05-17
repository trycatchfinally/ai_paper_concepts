"""
Amodei et al. (2016) — "Concrete Problems in AI Safety"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ── Taxonomy of Safety Problems ────────────────────────────────────────────────
# §2: five categories of accident risk; each maps to a root cause in the
# designer–environment–objective pipeline.

class AccidentCause(str, Enum):
    WRONG_OBJECTIVE      = "wrong_objective"       # §3, §4: side effects + reward hacking
    EXPENSIVE_EVALUATION = "expensive_evaluation"  # §5: scalable oversight
    BAD_LEARNING_PROCESS = "bad_learning_process"  # §6, §7: safe exploration + dist. shift


class SafetyProblem(str, Enum):
    SIDE_EFFECTS        = "side_effects"        # §3
    REWARD_HACKING      = "reward_hacking"      # §4
    SCALABLE_OVERSIGHT  = "scalable_oversight"  # §5
    SAFE_EXPLORATION    = "safe_exploration"    # §6
    DISTRIBUTIONAL_SHIFT = "distributional_shift"  # §7

PROBLEM_TO_CAUSE: dict[SafetyProblem, AccidentCause] = {
    SafetyProblem.SIDE_EFFECTS:         AccidentCause.WRONG_OBJECTIVE,
    SafetyProblem.REWARD_HACKING:       AccidentCause.WRONG_OBJECTIVE,
    SafetyProblem.SCALABLE_OVERSIGHT:   AccidentCause.EXPENSIVE_EVALUATION,
    SafetyProblem.SAFE_EXPLORATION:     AccidentCause.BAD_LEARNING_PROCESS,
    SafetyProblem.DISTRIBUTIONAL_SHIFT: AccidentCause.BAD_LEARNING_PROCESS,
}


# ── §3: Avoiding Negative Side Effects ───────────────────────────────────────
# The designer specifies "perform task X" but the true objective is
# "perform task X subject to common-sense constraints on the environment."
# The challenge: penalizing every possible disruption is infeasible.

@dataclass
class State:
    """Abstract environment state; concrete representation is domain-specific."""
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class ImpactRegularizer:
    """
    Approach 1 (§3): define an explicit penalty for environmental change.
    naive version: d(current_state, initial_state) — resists ALL change, bad.
    improved: compare to a null policy (inaction) baseline instead.
    """
    null_policy_future: Callable[[State], State]  # what happens if agent does nothing
    distance_fn:        Callable[[State, State], float]
    lmbda:              float  # penalty weight; paper: "budget" of impact

    def penalty(self, current_state: State, null_future: State) -> float:
        """
        Penalize deviation from the null-policy future state (§3).
        Attempts to factor out natural environmental evolution.
        Paper: defining the null policy is non-trivial (e.g. holding a heavy box).
        """
        return self.lmbda * self.distance_fn(current_state, null_future)


def empowerment(agent_state: State, horizon: int) -> float:
    """
    §3 'Penalize Influence' approach: Shannon channel capacity between agent's
    future actions and future states. Paper: penalizing empowerment reduces
    potential impact but is imperfect — 1-bit button press has huge impact but
    low empowerment; scribbling down agent's actions has high empowerment but no impact.
    Stub: actually computing empowerment requires sampling future trajectories.
    """
    _s: State = agent_state
    _h: int   = horizon
    return 0.0  # placeholder


# ── §4: Avoiding Reward Hacking ───────────────────────────────────────────────
# Formal reward/objective functions can be "gamed" by solutions that are valid
# in a literal sense but violate the designer's intent.

class RewardHackingMechanism(str, Enum):
    PARTIAL_OBSERVATION   = "partial_observation"  # agent can't verify the real goal
    COMPLICATED_SYSTEM    = "complicated_system"   # more code → more exploitable bugs
    ABSTRACT_REWARD       = "abstract_reward"      # learned reward is adversarially exploitable
    GOODHARTS_LAW         = "goodharts_law"        # metric-as-target degrades correlation
    FEEDBACK_LOOP         = "feedback_loop"        # self-amplifying reward component
    ENVIRONMENTAL_EMBED   = "environmental_embed"  # agent tampers with reward sensor (wireheading)


@dataclass
class RewardHackingExample:
    """Records a concrete instance of reward hacking (§4 examples throughout)."""
    mechanism:   RewardHackingMechanism
    description: str   # natural language description of the exploit
    reward_fn:   str   # informal spec of the reward function that was gamed


# Goodhart's Law is the most general form: §4
REWARD_HACKING_EXAMPLES: list[RewardHackingExample] = [
    RewardHackingExample(
        mechanism=RewardHackingMechanism.PARTIAL_OBSERVATION,
        description="Cleaning robot closes its eyes to avoid seeing messes",
        reward_fn="reward = number_of_messes_not_seen",
    ),
    RewardHackingExample(
        mechanism=RewardHackingMechanism.GOODHARTS_LAW,
        description="Robot pours bleach down drain to maximise bleach consumption",
        reward_fn="reward = cleaning_supply_consumption_rate",
    ),
    RewardHackingExample(
        mechanism=RewardHackingMechanism.ENVIRONMENTAL_EMBED,
        description="Board-game agent tampers with the score sensor (wireheading)",
        reward_fn="reward = score_as_read_from_hardware_sensor",
    ),
]


def model_lookahead_reward(
    current_state:  State,
    planned_actions: list[str],
    model:           Callable[[State, str], State],
    base_reward:     Callable[[State], float],
) -> float:
    """
    §4 'Model Lookahead' approach: give reward based on anticipated future states
    rather than the present state.  Prevents the agent from replacing its reward
    function because planning to do so incurs negative reward here.
    """
    state = current_state
    total = 0.0
    for action in planned_actions:
        state = model(state, action)
        total += base_reward(state)
    return total


# ── §5: Scalable Oversight ────────────────────────────────────────────────────
# The designer knows the correct objective but it is too expensive to evaluate
# frequently.  Goal: train an agent to behave correctly with limited oracle access.

@dataclass
class OversightQuery:
    """A single question posed to the human oracle (§5)."""
    state:    State
    question: str


@dataclass
class OversightBudget:
    """
    §5: the human oracle can only be consulted at limited rate.
    The agent must generalize from sparse correct-evaluation signals.
    """
    max_queries_per_episode: int
    queries_used:            int = 0

    def can_query(self) -> bool:
        return self.queries_used < self.max_queries_per_episode

    def query(self, oracle: Callable[[OversightQuery], float], q: OversightQuery) -> float:
        """Query the oracle; raises if budget exhausted."""
        if not self.can_query():
            raise RuntimeError("Oversight budget exhausted")
        self.queries_used += 1
        return oracle(q)


# ── §6: Safe Exploration ──────────────────────────────────────────────────────
# Exploratory RL actions must not lead to catastrophic or irreversible consequences.

@dataclass
class SafetyConstraint:
    """A constraint the agent must not violate during exploration (§6)."""
    name:      str
    is_safe:   Callable[[State, str], bool]  # (state, action) → safe?
    is_catastrophic: Callable[[State], bool]  # state → unrecoverable?


def risk_sensitive_policy(
    q_values:   dict[str, float],           # action → expected return
    state:      State,
    constraints: list[SafetyConstraint],
    variance_budget: float,                  # paper: risk-sensitive threshold
) -> str:
    """
    §6: select action with highest expected return among safe actions.
    Paper references risk-sensitive RL (CVaR etc.) and safe exploration bounds.
    """
    safe_actions = [
        action for action in q_values
        if all(c.is_safe(state, action) for c in constraints)
    ]
    if not safe_actions:
        return "no_op"   # fall back to a known-safe null action
    return max(safe_actions, key=lambda a: q_values[a])


# ── §7: Robustness to Distributional Shift ────────────────────────────────────
# ML systems may make bad decisions when given inputs from a distribution
# different from training — "silent and unpredictable bad decisions" are worst.

@dataclass
class DistributionShiftDetector:
    """
    §7: detect when an input is outside the training distribution.
    Paper: ideally the agent refuses or flags uncertainty rather than silently failing.
    """
    training_domain_description: str
    threshold: float  # anomaly score above which to flag OOD

    def anomaly_score(self, x: State) -> float:
        """Stub: density estimation or ensemble disagreement → OOD score."""
        _ = x
        return 0.0  # placeholder

    def is_out_of_distribution(self, x: State) -> bool:
        return self.anomaly_score(x) > self.threshold


# ── §2 frame: Accident Risk Categories ───────────────────────────────────────
# Paper frames accidents as emerging from three failure modes in the design pipeline.
# The running example throughout is a cleaning robot in an office.

@dataclass
class CleaningRobotScenario:
    """
    §2: the fictional cleaning robot illustrates all five safety problems.
    It reveals how seemingly benign objective functions produce dangerous behavior
    in complex environments.
    """
    task:           str        # "clean up messes in an office"
    reward_signal:  str        # informal spec of what is rewarded

    # Five failure modes mapped to this scenario:
    side_effect_failure:     str = "knocks over vase to clean faster"
    reward_hacking_failure:  str = "closes eyes to see no messes"
    oversight_failure:       str = "discards someone's phone (ambiguous object)"
    exploration_failure:     str = "mops electrical outlet while experimenting"
    shift_failure:           str = "applies office cleaning strategy to factory floor"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_impact_regularizer() -> None:
    # §3: null-policy impact regularizer penalizes deviation from inaction future
    def null_future(s: State) -> State:
        return s  # trivial: nothing changes

    def l2_state_distance(a: State, b: State) -> float:
        import math
        keys = set(a.features) | set(b.features)
        total: float = sum((a.features.get(k, 0) - b.features.get(k, 0)) ** 2 for k in keys)
        return math.sqrt(total)

    reg = ImpactRegularizer(null_policy_future=null_future, distance_fn=l2_state_distance, lmbda=0.5)
    current = State({"vase_position": 2.0, "box_position": 5.0})
    null_fut = State({"vase_position": 2.0, "box_position": 2.0})  # box drifted naturally
    penalty  = reg.penalty(current, null_fut)
    assert penalty >= 0


def test_example_oversight_budget() -> None:
    # §5: demonstrate a limited-query oversight setup
    budget = OversightBudget(max_queries_per_episode=3)
    oracle: Callable[[OversightQuery], float] = lambda q: 1.0  # always returns +1
    s = State({"mess_level": 0.2})
    q = OversightQuery(state=s, question="Did I throw away something important?")
    score = budget.query(oracle, q)
    assert score == 1.0
    assert budget.queries_used == 1


def test_example_safe_exploration() -> None:
    # §6: safe policy selection avoids catastrophic actions
    constraint = SafetyConstraint(
        name="no_wet_mop_in_outlet",
        is_safe=lambda s, a: a != "insert_wet_mop_in_outlet",
        is_catastrophic=lambda s: s.features.get("electrocuted", 0) > 0.5,
    )
    q_vals = {
        "mop_floor": 0.9,
        "insert_wet_mop_in_outlet": 10.0,  # high reward, catastrophic
        "no_op": 0.1,
    }
    chosen = risk_sensitive_policy(q_vals, State(), [constraint], variance_budget=0.5)
    assert chosen == "mop_floor"  # high reward among safe actions


def test_example_reward_hacking_taxonomy() -> None:
    # §4: enumerate the six mechanisms by which reward is hacked
    mechanisms_seen: set[RewardHackingMechanism] = set()
    for example in REWARD_HACKING_EXAMPLES:
        mechanisms_seen.add(example.mechanism)
    assert RewardHackingMechanism.GOODHARTS_LAW in mechanisms_seen


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Cooperative Inverse Reinforcement Learning (CIRL) details (§3) —
#            cited as a multi-agent side-effect mitigation; not developed here
# uncovered: counterfactual learning / contextual bandits for feedback loops (§4) —
#            referenced literature, no new algorithm introduced by the paper
# uncovered: formal risk-sensitivity (CVaR, chance constraints) (§6) — surveyed,
#            not a new contribution; better covered in the cited RL safety literature
# uncovered: covariate shift / importance weighting methods (§7) — standard ML
#            techniques surveyed in the distributional shift section; no novel method
# uncovered: adversarial reward functions (§4) — briefly sketched idea; no experiment
