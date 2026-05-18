"""
Tomasello et al. (2005) — "Understanding and Sharing Intentions: The Origins of Cultural Cognition"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import ClassVar, Optional


# ---------------------------------------------------------------------------
# Intentional action — control-systems model (§1, Fig. 1)
# ---------------------------------------------------------------------------

class ActionResult(IntEnum):
    SUCCESS  = 1
    FAILURE  = 2    # tried but failed (persistent attempts follow)
    ACCIDENT = 3    # unintended result


@dataclass
class IntentionalAction:
    """Control-systems model of intentional action.

    Components (§1):
    - goal: internal reference value (desired state of the world)
    - action_plan: chosen means (intention = goal + plan)
    - attention: selective perceptual monitoring of relevant aspects
    """
    goal: str                   # internal goal (desired world state)
    action_plan: str            # chosen means — together with goal this is the *intention*
    current_reality: str        # what the organism currently perceives

    def execute(self) -> ActionResult:
        """Stub: compare result to goal and classify outcome."""
        # In a real implementation, the action changes reality and the organism monitors.
        # Here we illustrate the three-way classification (§1 Fig. 1).
        if self.current_reality == self.goal:
            return ActionResult.SUCCESS
        return ActionResult.FAILURE   # simplified; accidents require separate modelling

    def hierarchical_subgoals(self) -> list[str]:
        """Higher-level goals explain *why*; lower-level subplans explain *how* (§1)."""
        # stub: in the full model each subgoal is itself an IntentionalAction
        return [f"subgoal_of({self.action_plan})"]


def test_example_intentional_action() -> None:
    act = IntentionalAction(
        goal="box_open",
        action_plan="use_key",
        current_reality="box_closed",
    )
    result = act.execute()
    assert result == ActionResult.FAILURE   # box not yet open → persistent effort

    act2 = IntentionalAction(
        goal="box_open",
        action_plan="use_key",
        current_reality="box_open",
    )
    assert act2.execute() == ActionResult.SUCCESS


# ---------------------------------------------------------------------------
# Three levels of understanding intentional action in ontogeny (§2)
# ---------------------------------------------------------------------------

class IntentionUnderstandingLevel(IntEnum):
    """Developmental sequence for how an observer understands another's action (§2).

    Each level adds more internal structure to the observer's model of the actor.
    """
    ACTING_ANIMATELY = 1  # 6 mo: self-produced motion; no goal represented
    PURSUING_GOALS   = 2  # 9–10 mo: actor persists toward goal; monitors success/failure
    CHOOSING_PLANS   = 3  # 12–14 mo: actor chooses rationally among action plans (means)


@dataclass
class Observer:
    name: str
    understanding_level: IntentionUnderstandingLevel

    def interprets_as_goal_directed(self) -> bool:
        return self.understanding_level >= IntentionUnderstandingLevel.PURSUING_GOALS

    def interprets_rational_plan_selection(self) -> bool:
        """Gergely et al. (2002) rational imitation paradigm (§2.3)."""
        return self.understanding_level >= IntentionUnderstandingLevel.CHOOSING_PLANS

    def can_imitate_rationally(self) -> bool:
        """14-month-olds copy head-touch only when adult's hands were free (§2.3).

        They infer the adult *chose* head-touch (no other option available) vs.
        *was forced* to use it (hands occupied). Only chosen means are imitated.
        """
        return self.understanding_level >= IntentionUnderstandingLevel.CHOOSING_PLANS


def test_example_rational_imitation() -> None:
    infant_14mo = Observer("infant_14mo", IntentionUnderstandingLevel.CHOOSING_PLANS)
    infant_6mo  = Observer("infant_6mo",  IntentionUnderstandingLevel.ACTING_ANIMATELY)

    assert infant_14mo.can_imitate_rationally()
    assert not infant_6mo.can_imitate_rationally()


# ---------------------------------------------------------------------------
# Shared intentionality — joint cooperative activities (§3, Fig. 2)
# ---------------------------------------------------------------------------

@dataclass
class JointGoal:
    """Bratman (1992) joint cooperative activity.

    The goal representation contains both self and other as content (§3 Fig. 2).
    Each participant's goal is: that *we* do X together — not just that X happens.
    """
    shared_goal: str
    participant_a: str
    participant_b: str
    # role each participant plays in the coordinated action plan
    role_a: str = ""
    role_b: str = ""

    def each_knows_both_roles(self) -> bool:
        """Role-reversal requirement: each interactant understands both roles (§3)."""
        return bool(self.role_a) and bool(self.role_b)


@dataclass
class SharedIntentionalitySession:
    """Bratman (1992) three criteria for joint cooperative activity (§3).

    1. mutual responsiveness
    2. shared goal (each has the goal that *we* do X)
    3. coordinated action plans with role-reversal understanding
    """
    joint_goal: JointGoal
    mutually_responsive: bool
    plans_coordinated: bool

    def qualifies_as_joint_activity(self) -> bool:
        return (
            self.mutually_responsive
            and self.plans_coordinated
            and self.joint_goal.each_knows_both_roles()
        )


def test_example_shared_intentionality() -> None:
    goal = JointGoal(
        shared_goal="build_shelter",
        participant_a="human_A",
        participant_b="human_B",
        role_a="cut_timber",
        role_b="assemble_frame",
    )
    session = SharedIntentionalitySession(
        joint_goal=goal,
        mutually_responsive=True,
        plans_coordinated=True,
    )
    assert session.qualifies_as_joint_activity()

    # Great apes lack species-unique motivation to share psychological states;
    # they may understand individual intentions but not form joint goals (§abstract)
    ape_goal = JointGoal(
        shared_goal="reach_food",
        participant_a="ape_A",
        participant_b="ape_B",
        # roles not mutually represented — no role-reversal understanding
    )
    ape_session = SharedIntentionalitySession(
        joint_goal=ape_goal,
        mutually_responsive=True,
        plans_coordinated=False,
    )
    assert not ape_session.qualifies_as_joint_activity()


# ---------------------------------------------------------------------------
# Two ontogenetic pathways intertwining toward shared intentionality (§abstract)
# ---------------------------------------------------------------------------

class OntogeneticPathway(Enum):
    APE_LINE     = "ape_line"      # understanding others as animate, goal-directed agents
    HUMAN_UNIQUE = "human_unique"  # motivation to share emotions, experience, and activities


@dataclass
class DevelopmentalOutcome:
    """By ~14 months the two pathways merge into shared intentionality capacity."""
    ape_line_active: bool
    human_unique_active: bool

    def has_shared_intentionality(self) -> bool:
        """Both pathways required; neither alone is sufficient (§abstract)."""
        return self.ape_line_active and self.human_unique_active

    def can_use_linguistic_symbols(self) -> bool:
        """Symbol learning requires understanding others as intentional agents (§intro)."""
        return self.has_shared_intentionality()


def test_example_ontogenetic_pathways() -> None:
    # Great ape: ape-line only
    ape = DevelopmentalOutcome(ape_line_active=True, human_unique_active=False)
    assert not ape.has_shared_intentionality()

    # Human infant at ~14 months
    human_14mo = DevelopmentalOutcome(ape_line_active=True, human_unique_active=True)
    assert human_14mo.has_shared_intentionality()
    assert human_14mo.can_use_linguistic_symbols()


# ---------------------------------------------------------------------------
# Cultural cognition ratchet effect (§intro)
# ---------------------------------------------------------------------------

@dataclass
class CulturalArtifact:
    """Intentionally constituted artifact that accumulates modifications across generations."""
    name: str
    complexity: float            # arbitrary measure of accumulated improvement
    requires_shared_intentionality: bool = True


def ratchet(artifact: CulturalArtifact, generations: int) -> CulturalArtifact:
    """Cultural evolution via shared intentionality: each generation builds on previous.

    Without shared intentionality (e.g., in great apes), complexity does not
    ratchet up across generations — no cumulative cultural evolution (§intro).
    """
    if not artifact.requires_shared_intentionality:
        return artifact   # no accumulation without joint intentional transmission
    new_complexity = artifact.complexity * (1.05 ** generations)  # compound growth stub
    return CulturalArtifact(
        name=artifact.name,
        complexity=new_complexity,
        requires_shared_intentionality=True,
    )


def test_example_ratchet() -> None:
    stone_tool = CulturalArtifact("hand_axe", complexity=1.0)
    evolved = ratchet(stone_tool, generations=10)
    assert evolved.complexity > stone_tool.complexity

    ape_behavior = CulturalArtifact("nut_cracking", complexity=1.0,
                                    requires_shared_intentionality=False)
    unchanged = ratchet(ape_behavior, generations=10)
    assert unchanged.complexity == ape_behavior.complexity


# ---------------------------------------------------------------------------
# Dialogic cognitive representation (§3)
# ---------------------------------------------------------------------------

@dataclass
class DialogicRepresentation:
    """A cognitive representation that contains both self and other as content.

    Enables participants in shared intentionality to represent their own role
    AND the partner's role within a single mental structure (§3 Fig. 2).
    """
    self_goal: str
    other_goal: str
    shared_commitment: str       # the "we" goal binding both

    def is_dialogic(self) -> bool:
        return bool(self.self_goal) and bool(self.other_goal) and bool(self.shared_commitment)


def test_example_dialogic_representation() -> None:
    rep = DialogicRepresentation(
        self_goal="open_box_together",
        other_goal="open_box_together",
        shared_commitment="we_open_box",
    )
    assert rep.is_dialogic()


# uncovered: autism spectrum findings — apes and children with autism share
#            the gap in shared intentionality; detailed empirical comparisons
#            are data summaries, not architectural concepts
# uncovered: joint attention / gaze-following experimental paradigms —
#            empirical methodology; the concepts here capture the theoretical constructs
# uncovered: social institutions as collective intentionality (Searle 1995) —
#            downstream application of shared intentionality; beyond paper scope
