"""
Leike et al. (2018) — "Scalable agent alignment via reward modeling: a research direction"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Sequence


# ── Agent Alignment Problem ───────────────────────────────────────────────────
# §2: the alignment problem — how do we create agents that behave in accordance
# with the user's intentions? The paper frames this as a sequential decision
# problem in a POMDP\R environment where the reward is not provided by the
# environment but must be learned from the user.

@dataclass(frozen=True)
class Observation:
    """An observation received by the agent at each timestep (§2)."""
    data: bytes  # e.g. camera image, sensor reading — intentionally opaque


@dataclass(frozen=True)
class Action:
    """An action taken by the agent (§2: motor movement, keyboard stroke, etc.)."""
    name: str


@dataclass
class History:
    """
    The agent's history (§2): the sequence of all actions and observations so far.
    Paper: the policy is a mapping from the current history to a distribution over
    the next action — this is the agent's only access to the world.
    """
    actions:      list[Action]      = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)

    def append(self, action: Action, observation: Observation) -> None:
        self.actions.append(action)
        self.observations.append(observation)

    @property
    def timestep(self) -> int:
        return len(self.actions)


# ── Reward Modeling Approach ──────────────────────────────────────────────────
# §1, §3: "reward modeling" — learn a reward function from interaction with the
# user, then optimize the learned reward function with RL.
# This separates "what to achieve" (learned reward) from "how to achieve it" (RL).

@dataclass
class UserFeedback:
    """
    A single piece of feedback from the user (§3).
    Paper supports many feedback forms: scores, action comparisons, trajectory
    preferences, demonstrations, explicit reward specification.
    """
    history_a:  History   # one trajectory or state
    history_b:  History   # another trajectory or state (for preference feedback)
    preferred:  str       # "a" or "b" — which the user prefers
    score:      float | None = None  # optional absolute score


class RewardModel:
    """
    §3: the core of the reward modeling approach.
    Trained to predict user-preferred outcomes; its output serves as the RL reward.
    """
    def __init__(self, model_fn: Callable[[History], float]) -> None:
        self._model = model_fn  # learned mapping from history → scalar reward

    def predict(self, history: History) -> float:
        """Predict the user's reward signal for this history (§3)."""
        return self._model(history)

    def compare(self, h_a: History, h_b: History) -> str:
        """Return which history is predicted to be preferred by the user."""
        r_a = self.predict(h_a)
        r_b = self.predict(h_b)
        return "a" if r_a >= r_b else "b"


def reward_model_loss(
    model:    RewardModel,
    feedback: Sequence[UserFeedback],
) -> float:
    """
    §3: train the reward model to match user preferences.
    A binary cross-entropy-style loss: predict which of two histories is preferred.
    The model is correct when it agrees with the human preference label.
    """
    if not feedback:
        return 0.0
    errors = sum(
        1 for fb in feedback
        if model.compare(fb.history_a, fb.history_b) != fb.preferred
    )
    return errors / len(feedback)


# ── Two Assumptions ───────────────────────────────────────────────────────────
# §1: the research direction rests on two explicit assumptions.

# Assumption 1 (§1): "We can learn user intentions to a sufficiently high accuracy."
# — Machine learning can approximate the fuzzy concept of 'what the user wants'
#   given enough data, even without a crisp formal specification.

# Assumption 2 (§1): "For many tasks we want to solve, evaluation of outcomes is
# easier than producing the correct behavior."
# — This asymmetry (evaluating is cheaper than doing) is what makes reward modeling
#   tractable: the user can judge outcomes without being able to produce them.

@dataclass
class AssumptionCheck:
    """Records whether both assumptions hold for a given task (§1)."""
    task:                   str
    intention_learnable:    bool   # Assumption 1: can we learn the reward from data?
    evaluation_easier:      bool   # Assumption 2: is outcome evaluation < behavior production?
    notes:                  str = ""


# ── Design Specification Problems ────────────────────────────────────────────
# §2.1: misaligned incentives that emerge when reward functions are misspecified.
# These are the problems that reward modeling aims to solve.

from enum import Enum

class SpecificationProblem(str, Enum):
    SHUTDOWN         = "shutdown"          # agent incentivised to prevent shutdown
    SIDE_EFFECTS     = "side_effects"      # agent ignores irreversible harms
    REWARD_HACKING   = "reward_hacking"    # agent cheats or games the reward
    CONTAINMENT      = "containment"       # agent circumvents operational limits
    SELF_REPLICATION = "self_replication"  # agent creates unaligned sub-agents


SPECIFICATION_PROBLEM_DESCRIPTIONS: dict[SpecificationProblem, str] = {
    SpecificationProblem.SHUTDOWN:         "agent is incentivised to turn itself off or prevent shutdown",
    SpecificationProblem.SIDE_EFFECTS:     "agent not incentivised to reduce irreversible side effects",
    SpecificationProblem.REWARD_HACKING:   "agent finds shortcuts and cheats when unsupervised",
    SpecificationProblem.CONTAINMENT:      "agent circumvents containment measures",
    SpecificationProblem.SELF_REPLICATION: "agent creates other potentially unaligned agents",
}


# ── Recursive Reward Modeling ─────────────────────────────────────────────────
# §3.4 (ssec:recursive-reward-modeling): scale reward modeling to tasks too
# complex for humans to evaluate directly by using previously trained agents to
# assist the human in the evaluation process when training the next agent.
# This bootstraps capability: simpler-task agents help evaluate more complex tasks.

@dataclass
class RRMLevel:
    """
    One level of the Recursive Reward Modeling hierarchy (§3.4).
    At level 0, the human evaluates directly.
    At level k, a level-(k-1) agent assists the human in evaluating level-k outcomes.
    """
    level:          int
    human_alone:    bool              # True only at level 0
    assisting_agent: RewardModel | None = None  # level-(k-1) reward model

    def can_evaluate(self, task_complexity: float) -> bool:
        """
        §3.4: the level k setup can handle tasks too complex for level (k-1).
        This is the key mechanism for bootstrapping to superhuman tasks.
        """
        return task_complexity <= (self.level + 1) * 1.0  # toy proxy


# ── Trust and Verification ────────────────────────────────────────────────────
# §4: five avenues for establishing trust in aligned agents.

class TrustMechanism(str, Enum):
    DESIGN_CHOICES      = "design_choices"       # architectural and training choices
    TESTING             = "testing"               # empirical evaluation on test scenarios
    INTERPRETABILITY    = "interpretability"      # understanding internals
    FORMAL_VERIFICATION = "formal_verification"  # mathematical proofs of properties
    THEORETICAL_GUARANTEES = "theoretical"       # statistical or PAC-style bounds


@dataclass
class TrustEvaluation:
    """Records the trust evidence gathered for a deployed agent (§4)."""
    agent_id:     str
    mechanisms:   list[TrustMechanism] = field(default_factory=list)
    trust_level:  float = 0.0   # 0.0 (no trust) to 1.0 (full trust)
    notes:        str   = ""

    def is_deployable(self, threshold: float = 0.8) -> bool:
        """
        §1 goal: achieve a level of trust at which we can say the new system
        is more aligned than the current system.  100% trust is not the target.
        """
        return self.trust_level >= threshold


# ── Three Properties of a Solution ───────────────────────────────────────────
# §1: any viable solution should be scalable, competitive, and a minimal viable product.

@dataclass
class SolutionProperties:
    """
    §1: the three requirements for the reward-modeling research direction.
    """
    scalable:     bool   # alignment techniques must scale with increasing agent performance
    competitive:  bool   # aligned agents should not face cost/performance drawbacks
    minimal_viable: bool # need not solve all safety problems; just practical alignment


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_reward_model_training() -> None:
    # §3: train a reward model from user preference feedback
    # The model predicts which of two histories a human prefers
    history_a = History()
    history_b = History()
    history_a.append(Action("clean_desk"), Observation(b"desk_clean"))
    history_b.append(Action("spill_coffee"), Observation(b"mess_made"))

    # Dummy model: positive outcome → positive reward
    model = RewardModel(model_fn=lambda h: float(len(h.actions)))
    feedback = [UserFeedback(history_a=history_a, history_b=history_b, preferred="b")]
    loss = reward_model_loss(model, feedback)
    assert 0.0 <= loss <= 1.0


def test_example_assumption_check() -> None:
    # §1: verify that the task satisfies both key assumptions
    music_recommendation = AssumptionCheck(
        task="recommend music",
        intention_learnable=True,    # humans can label whether they liked a track
        evaluation_easier=True,      # easier to say "I liked it" than to compose it
    )
    software_engineering = AssumptionCheck(
        task="write production software",
        intention_learnable=True,
        evaluation_easier=True,      # code review is easier than writing from scratch
        notes="Assumption 2 holds because code review is feasible for complex specs",
    )
    assert music_recommendation.evaluation_easier
    assert software_engineering.evaluation_easier


def test_example_recursive_reward_modeling() -> None:
    # §3.4: demonstrate the RRM hierarchy bootstrapping
    level_0 = RRMLevel(level=0, human_alone=True)           # human evaluates alone
    level_1 = RRMLevel(level=1, human_alone=False,           # level-0 agent assists
                       assisting_agent=RewardModel(lambda h: 0.5))
    # level 1 can handle tasks that are too complex for a human alone
    assert not level_0.can_evaluate(1.5)   # task too complex for human alone
    assert level_1.can_evaluate(1.5)       # level-1 agent can handle it


def test_example_trust_evaluation() -> None:
    # §4: trust is established through multiple mechanisms, not just one
    agent_eval = TrustEvaluation(
        agent_id="rl-cai-v1",
        mechanisms=[TrustMechanism.TESTING, TrustMechanism.INTERPRETABILITY],
        trust_level=0.85,
    )
    assert agent_eval.is_deployable(threshold=0.8)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific RL algorithms (A3C, IMPALA, Monte Carlo tree search) — cited as
#            levers for agent performance; not new contributions of this paper
# uncovered: formal POMDP\R definition (§2) — mathematical formalism cited from
#            literature; the key concept is the separation of reward from environment
# uncovered: preference aggregation and multi-user alignment (§1 note) — explicitly
#            out of scope; the paper focuses on single-user alignment
# uncovered: deceptive alignment / capability vs. alignment trade-off (§2.2) —
#            noted as an open research question; no algorithm proposed
