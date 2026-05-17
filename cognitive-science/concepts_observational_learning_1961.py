"""
Bandura, Ross, and Ross (1961) — "Transmission of Aggression Through Imitation
of Aggressive Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The "Bobo doll" experiment established that behavior can be acquired purely through
observation — without direct reinforcement. This is the founding demonstration of
Social Learning Theory (later Bandura's Social Cognitive Theory): an observer watches
a model act, encodes the behavior, and reproduces it in a new context without ever
having been rewarded for doing so.

Key contributions:
- Observational (vicarious) learning: acquisition without direct reinforcement
- Model salience factors: sex of model × sex of observer interaction effects
- Generalization across contexts: behavior reproduced in room where model was absent
- Imitative vs. non-imitative aggression distinction (response novelty vs. disinhibition)
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import numpy as np


# ── Experimental design ────────────────────────────────────────────────────────

class ModelCondition(Enum):
    AGGRESSIVE     = auto()   # adult model attacks Bobo doll physically and verbally
    NON_AGGRESSIVE = auto()   # adult model plays quietly with Tinkertoy set (§ Method)
    CONTROL        = auto()   # no model present; child plays alone


class Sex(Enum):
    MALE   = auto()
    FEMALE = auto()


@dataclass
class Participant:
    """One child subject (N=72, mean age ~52 months; § Subjects)."""
    id: int
    sex: Sex
    pretest_aggression_score: float   # paper: "ratings of aggressive behavior"; used for matched-pairs assignment
    condition: ModelCondition
    model_sex: Optional[Sex]          # None for control group


@dataclass
class MatchedTriplet:
    """
    Three participants balanced on pretest_aggression_score before random assignment.
    Ensures conditions are equivalent at baseline (§ Procedure: 'matched individually
    on the basis of pre-existing levels of aggressive behavior').
    """
    aggressive_child:      Participant
    non_aggressive_child:  Participant
    control_child:         Participant


# ── Observed behavior taxonomy ─────────────────────────────────────────────────

@dataclass
class BehaviorCounts:
    """
    Dependent variables coded by two observers (inter-rater reliability r = 0.90).
    All counts recorded during the 20-minute post-exposure free-play session (§ Response Measures).
    """
    # Imitative responses — exact reproduction of model's novel acts
    imitative_physical_aggression: int = 0   # e.g., punching/kicking Bobo doll as model did
    imitative_verbal_aggression:   int = 0   # e.g., saying "Pow!" exactly as model did
    imitative_non_aggressive_acts: int = 0   # e.g., sitting on Bobo and staring; non-aggression control measure

    # Partially imitative — same target, different topography
    mallet_aggression:             int = 0   # uses mallet on objects other than Bobo
    sits_on_bobo:                  int = 0   # sits on Bobo without punching

    # Non-imitative aggression — novel aggressive acts not shown by model (disinhibition)
    non_imitative_physical:        int = 0
    non_imitative_verbal:          int = 0

    # Non-aggressive behavior (baseline comparison)
    non_aggressive_play:           int = 0


def total_aggression(counts: BehaviorCounts) -> int:
    """Composite measure used in omnibus ANOVA (§ Results)."""
    return (
        counts.imitative_physical_aggression
        + counts.imitative_verbal_aggression
        + counts.mallet_aggression
        + counts.sits_on_bobo
        + counts.non_imitative_physical
        + counts.non_imitative_verbal
    )


# ── Social learning: observation → acquisition → performance ──────────────────

@dataclass
class ObservationalLearningTrace:
    """
    Bandura's theoretical decomposition of what happens when a child watches a model.
    The paper demonstrates acquisition without reinforcement; this structure makes the
    phases explicit. (§ Discussion: 'learning can occur through observation alone')
    """
    # Phase 1 — Attention: child attends to the model's behavior
    attended: bool = False           # necessary condition; model salience affects this

    # Phase 2 — Retention: behavior encoded in memory during the observation period
    encoded_acts: list[str] = field(default_factory=list)   # symbolic / imaginal representation

    # Phase 3 — Reproduction: motor reproduction in the test room (model now absent)
    #   Key manipulation: mild frustration (stopping play with attractive toys) raises
    #   arousal and motivates reproduction (§ Procedure: 'mild frustration')
    reproduced_acts: list[str] = field(default_factory=list)

    # Phase 4 — Motivation: whether reproduction is performed publicly
    #   In 1961 the paper does not fully theorize this phase; Bandura elaborates it
    #   in his 1977 social learning theory book. Here, all children who saw aggressive
    #   models were equivalently motivated by the frustration manipulation.
    motivated: bool = False


def can_reproduce(trace: ObservationalLearningTrace, act: str) -> bool:
    """
    An act can be reproduced iff it was attended to and encoded.
    Reinforcement is NOT required — this is the paper's core claim vs. operant-only accounts.
    """
    return trace.attended and act in trace.encoded_acts


# ── Model salience: sex-of-model × sex-of-observer interaction ────────────────

@dataclass
class ModelSalienceFactors:
    """
    The paper found that same-sex models produced more imitation for some measures,
    particularly physical aggression for boys (§ Results: sex-of-model effects).
    This encodes the design cells; the interaction is the substantive finding.
    """
    observer_sex: Sex
    model_sex: Sex

    def same_sex(self) -> bool:
        return self.observer_sex == self.model_sex

    def predicted_imitation_boost(self) -> str:
        """
        Qualitative prediction from the hypotheses (§ Introduction: Hypothesis 3).
        Boys show stronger boost from male model for physical aggression specifically.
        """
        if self.observer_sex == Sex.MALE and self.same_sex():
            return "high — especially physical aggression"
        elif self.same_sex():
            return "moderate"
        else:
            return "low"


# ── Experimental procedure as a state machine ─────────────────────────────────

class Phase(Enum):
    PRETEST         = auto()   # aggression ratings collected in nursery school
    OBSERVATION     = auto()   # 10-min exposure to model (or alone for control)
    MILD_FRUSTRATION = auto()  # child stopped from playing with attractive toys (~2 min)
    FREE_PLAY_TEST  = auto()   # 20-min session in room with aggressive and non-aggressive toys
    CODING          = auto()   # two observers score video/observation notes


@dataclass
class ChildSession:
    """Full experimental arc for one participant."""
    participant: Participant
    phases_completed: list[Phase] = field(default_factory=list)
    behavior: BehaviorCounts = field(default_factory=BehaviorCounts)
    learning_trace: ObservationalLearningTrace = field(default_factory=ObservationalLearningTrace)

    def advance(self, phase: Phase) -> None:
        self.phases_completed.append(phase)

    def observation_complete(self) -> bool:
        return Phase.OBSERVATION in self.phases_completed


# ── Context generalization: the key transfer result ───────────────────────────

@dataclass
class ContextTransfer:
    """
    The paper's central empirical contribution: behavior acquired in Room A (with model)
    is reproduced in Room B (model absent). This falsifies a strict contiguity account
    (reinforcement in the same context required) and supports observational learning.
    (§ Information / Conclusion: 'generalise to new settings in the absence of that model')
    """
    acquisition_context: str   # e.g., "experimental room with model and Bobo doll"
    test_context: str          # e.g., "second room; model not present"
    model_present_at_test: bool = False

    def demonstrates_latent_learning(self) -> bool:
        """
        True when transfer occurs despite model's absence — the signature result.
        'Latent learning' because acquisition is covert (no performance during observation).
        """
        return not self.model_present_at_test


# ── Statistical analysis structure ────────────────────────────────────────────

@dataclass
class AnovaResult:
    """
    The paper reports Lindquist Type III ANOVA (sex × condition × model-sex mixed design)
    plus Friedman's rank-based test and t-tests for specific comparisons (§ Results).
    This stub captures the design cell structure used for the omnibus tests.
    """
    f_statistic: float
    p_value: float
    df_between: int
    df_within: int

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


def build_condition_means(
    sessions: list[ChildSession],
    measure: str = "imitative_physical_aggression",
) -> dict[ModelCondition, float]:
    """
    Aggregate one behavior measure by condition.
    The paper reports means per condition cell; aggressive condition yields highest scores.
    (§ Results, Table 1)
    """
    from collections import defaultdict
    totals: dict[ModelCondition, list[int]] = defaultdict(list)
    for s in sessions:
        val = getattr(s.behavior, measure, 0)
        totals[s.participant.condition].append(val)
    return {
        cond: float(np.mean(vals)) if vals else 0.0
        for cond, vals in totals.items()
    }


# ── Theoretical framing: SLT vs. operant conditioning ─────────────────────────

@dataclass
class LearningTheoryComparison:
    """
    The paper explicitly contrasts Social Learning Theory (SLT) with pure operant accounts.
    (§ Discussion)
    """
    # Operant (Skinnerian) account — acquisition requires direct reinforcement of the target response
    operant_requires_direct_reinforcement: bool = True    # paper argues this is *insufficient*

    # SLT account — observation of model + consequences to model is sufficient
    slt_vicarious_reinforcement_sufficient: bool = True   # paper's positive claim

    # 1961 paper does not yet use "vicarious reinforcement" formally;
    # that terminology crystallizes in Bandura (1965). Here, the model's consequences
    # are not manipulated — the demonstration is purely about no-reinforcement acquisition.
    consequences_to_model_manipulated: bool = False       # extended in Bandura (1965)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_context_transfer() -> None:
    # Demonstrates the core empirical claim: behavior reproduced in new context without model
    transfer = ContextTransfer(
        acquisition_context="room_with_model",
        test_context="room_without_model",
        model_present_at_test=False,
    )
    assert transfer.demonstrates_latent_learning()


def test_example_model_salience_same_sex() -> None:
    # Boys observing male model predicted to show higher physical imitation
    factors = ModelSalienceFactors(observer_sex=Sex.MALE, model_sex=Sex.MALE)
    assert factors.same_sex()
    assert "high" in factors.predicted_imitation_boost()


def test_example_model_salience_opposite_sex() -> None:
    # Cross-sex pairing yields lower predicted imitation
    factors = ModelSalienceFactors(observer_sex=Sex.FEMALE, model_sex=Sex.MALE)
    assert not factors.same_sex()
    assert factors.predicted_imitation_boost() == "low"


def test_example_observational_learning_no_reinforcement() -> None:
    # Acquisition happens through encoding; no reward needed at observation time
    trace = ObservationalLearningTrace(
        attended=True,
        encoded_acts=["punch_bobo", "say_pow"],
        reproduced_acts=["punch_bobo"],
        motivated=True,
    )
    assert can_reproduce(trace, "punch_bobo")
    assert can_reproduce(trace, "say_pow")     # encoded but not yet reproduced — still acquired
    assert not can_reproduce(trace, "kick_bobo")  # never encoded → not available


def test_example_total_aggression_composite() -> None:
    # Composite score used in ANOVA; aggressive-condition children score higher
    counts = BehaviorCounts(
        imitative_physical_aggression=5,
        imitative_verbal_aggression=3,
        non_imitative_physical=2,
        non_imitative_verbal=1,
    )
    assert total_aggression(counts) == 11


def test_example_matched_triplet_assignment() -> None:
    # Three children matched on pretest score, then randomly split across conditions
    child_a = Participant(1, Sex.MALE, pretest_aggression_score=4.2,
                          condition=ModelCondition.AGGRESSIVE, model_sex=Sex.MALE)
    child_b = Participant(2, Sex.MALE, pretest_aggression_score=4.1,
                          condition=ModelCondition.NON_AGGRESSIVE, model_sex=Sex.MALE)
    child_c = Participant(3, Sex.MALE, pretest_aggression_score=4.3,
                          condition=ModelCondition.CONTROL, model_sex=None)
    triplet = MatchedTriplet(
        aggressive_child=child_a,
        non_aggressive_child=child_b,
        control_child=child_c,
    )
    scores = [
        triplet.aggressive_child.pretest_aggression_score,
        triplet.non_aggressive_child.pretest_aggression_score,
        triplet.control_child.pretest_aggression_score,
    ]
    # Scores within triplet should be close (matching criterion)
    assert max(scores) - min(scores) < 0.5


def test_example_session_phase_progression() -> None:
    # Full session arc: pretest → observation → frustration → free play → coding
    p = Participant(7, Sex.FEMALE, 3.5, ModelCondition.AGGRESSIVE, Sex.FEMALE)
    session = ChildSession(participant=p)
    for phase in [Phase.PRETEST, Phase.OBSERVATION, Phase.MILD_FRUSTRATION,
                  Phase.FREE_PLAY_TEST, Phase.CODING]:
        session.advance(phase)
    assert session.observation_complete()
    assert len(session.phases_completed) == 5


def test_example_condition_means_ordering() -> None:
    # Aggressive condition should yield higher mean than control (paper's main result)
    agg_p  = Participant(1, Sex.MALE, 3.0, ModelCondition.AGGRESSIVE, Sex.MALE)
    ctrl_p = Participant(2, Sex.MALE, 3.1, ModelCondition.CONTROL, model_sex=None)
    agg_session  = ChildSession(participant=agg_p,
                                behavior=BehaviorCounts(imitative_physical_aggression=8))
    ctrl_session = ChildSession(participant=ctrl_p,
                                behavior=BehaviorCounts(imitative_physical_aggression=1))
    means = build_condition_means([agg_session, ctrl_session])
    assert means[ModelCondition.AGGRESSIVE] > means[ModelCondition.CONTROL]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Friedman two-way ANOVA by ranks — statistical method; not the conceptual contribution
# uncovered: Lindquist Type III ANOVA formulas — mechanical; design structure captured above
# uncovered: specific mean scores per table cell — numerical data; not structural concepts
# uncovered: ethical critique (demand characteristics, Bobo novelty effect) — commentary, not mechanism
# uncovered: ecological validity discussion — qualitative; no code representation adds insight
# uncovered: Bandura (1965) vicarious reinforcement extension — published separately; out of scope for 1961 paper
