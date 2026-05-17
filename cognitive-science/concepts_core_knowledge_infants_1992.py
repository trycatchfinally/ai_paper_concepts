"""
Spelke, Breinlinger, Macomber, and Jacobson (1992) — "Origins of Knowledge"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, NamedTuple
import numpy as np

# ── Core theoretical framework ─────────────────────────────────────────────────

class PhysicalConstraint(Enum):
    """Four constraints on object motion studied in the paper (§"Knowledge of Material Objects").

    Continuity and solidity are "central" to mature commonsense conceptions;
    gravity and inertia are "peripheral" — held less consistently by adults.
    """
    CONTINUITY = auto()   # objects move only on connected paths; no teleportation
    SOLIDITY   = auto()   # no two objects occupy the same place at the same time
    GRAVITY    = auto()   # unsupported objects move downward
    INERTIA    = auto()   # objects do not change motion abruptly without cause


class ConstraintStatus(Enum):
    """Paper's classification of whether a constraint is core or peripheral (General Discussion)."""
    CORE       = auto()   # present at 2.5–4 months; retained in adult commonsense
    PERIPHERAL = auto()   # develops later; more variable in adult reasoning


# Mapping from constraint to its developmental status (core knowledge thesis)
CONSTRAINT_STATUS: dict[PhysicalConstraint, ConstraintStatus] = {
    PhysicalConstraint.CONTINUITY: ConstraintStatus.CORE,
    PhysicalConstraint.SOLIDITY:   ConstraintStatus.CORE,
    PhysicalConstraint.GRAVITY:    ConstraintStatus.PERIPHERAL,   # develops ~6 months+
    PhysicalConstraint.INERTIA:    ConstraintStatus.PERIPHERAL,   # develops ~8–10 months+
}


# ── Two competing theses about cognitive origins ───────────────────────────────

class CognitiveDevelopmentThesis(Enum):
    """Two competing accounts of how knowledge originates (§"Two Views of Cognitive Development")."""
    PERIPHERAL_ORIGINS = auto()  # Piaget/Helmholtz: cognition builds on perception+action
    CENTRAL_ORIGINS    = auto()  # Descartes/Kant/Chomsky: cognition is innate, not derived


@dataclass
class ActiveRepresentationsThesis:
    """Claim 1 of the central-origins view (§"A Central-Origins Thesis").

    Young infants can represent states they no longer perceive and derive
    new information by operating on those representations.
    """
    min_age_months: float = 2.5   # Experiment 3 established at 2.5 months


@dataclass
class CoreKnowledgeThesis:
    """Claim 2 of the central-origins view (§"A Central-Origins Thesis").

    Infants' reasoning accords with principles at the center of mature
    commonsense conceptions; development enriches but does not overturn that core.
    """
    core_constraints: list[PhysicalConstraint] = field(default_factory=lambda: [
        PhysicalConstraint.CONTINUITY,
        PhysicalConstraint.SOLIDITY,
    ])
    peripheral_constraints: list[PhysicalConstraint] = field(default_factory=lambda: [
        PhysicalConstraint.GRAVITY,
        PhysicalConstraint.INERTIA,
    ])


# ── Preferential looking (habituation) paradigm ────────────────────────────────

class EventOutcome(Enum):
    """Whether a test outcome is physically consistent or inconsistent (§"Overview of the Experiments")."""
    CONSISTENT   = auto()   # new position, but reachable on a connected, unobstructed path
    INCONSISTENT = auto()   # familiar position, but requires a physical violation to reach


@dataclass
class HabituationTrial:
    """Single trial in the invisible-displacement preferential-looking method (§"Overview").

    Infant habituates to a familiarization event, then is tested with
    consistent vs. inconsistent outcomes.  Only looking time *after*
    screen is raised is recorded.
    """
    trial_number:   int
    looking_time_s: float                  # seconds looking at outcome display
    outcome:        Optional[EventOutcome] # None during familiarization trials
    is_test:        bool = False


def habituation_criterion(looking_times: list[float], window: int = 3) -> bool:
    """Return True when the 50% decline criterion is met (§"Procedure", Experiment 1).

    Criterion: looking time on the most recent `window` consecutive trials
    is ≤ 50% of the first `window` consecutive trials that each exceeded 12 s.
    """
    above_12 = [t for t in looking_times if t > 12.0]
    if len(above_12) < window:
        return False
    baseline = sum(above_12[:window])
    recent   = sum(looking_times[-window:])
    return recent <= baseline * 0.50


@dataclass
class ExperimentCondition:
    """Experimental vs. control condition structure shared across all 5 experiments."""
    is_experimental: bool     # False = control; sees same outcomes but via consistent events
    trials:          list[HabituationTrial] = field(default_factory=list)

    @property
    def test_trials(self) -> list[HabituationTrial]:
        return [t for t in self.trials if t.is_test]

    def preference_score(self) -> float:
        """Inconsistent − consistent total looking time (positive = prefers inconsistent)."""
        incon = sum(t.looking_time_s for t in self.test_trials
                    if t.outcome == EventOutcome.INCONSISTENT)
        con   = sum(t.looking_time_s for t in self.test_trials
                    if t.outcome == EventOutcome.CONSISTENT)
        return incon - con


# ── The five experiments ────────────────────────────────────────────────────────

class ExperimentID(Enum):
    EXP1 = "Experiment 1: falling ball, continuity+solidity, 4 months"
    EXP2 = "Experiment 2: gap-size, solidity+continuity, 4 months"
    EXP3 = "Experiment 3: rolling ball+obstacle, 2.5 months; adults"
    EXP4 = "Experiment 4: midair ball, gravity+inertia, 4 months"
    EXP5 = "Experiment 5: gap in support surface, gravity, 3 months"


@dataclass
class ExperimentResult:
    """Summary of one experiment's finding.

    Paper uses nonparametric Wilcoxon-Mann-Whitney as the principal test
    because looking-time distributions are highly irregular (§Analysis, Exp 1).
    """
    experiment:            ExperimentID
    age_months:            float
    constraints_tested:    list[PhysicalConstraint]
    significant_preference: bool   # did experimental > control on inconsistent outcome?
    wmw_z:                 float   # Wilcoxon-Mann-Whitney z statistic
    p_value:               float
    notes:                 str = ""


RESULTS: list[ExperimentResult] = [
    ExperimentResult(
        experiment          = ExperimentID.EXP1,
        age_months          = 4.0,
        constraints_tested  = [PhysicalConstraint.CONTINUITY, PhysicalConstraint.SOLIDITY],
        significant_preference = True,
        wmw_z               = 1.82,
        p_value             = 0.05,
        notes               = "Ball fell behind screen; reappeared below vs. above a shelf",
    ),
    ExperimentResult(
        experiment          = ExperimentID.EXP2,
        age_months          = 4.0,
        constraints_tested  = [PhysicalConstraint.CONTINUITY, PhysicalConstraint.SOLIDITY],
        significant_preference = True,
        wmw_z               = 3.03,
        p_value             = 0.005,
        notes               = "Ball size vs. gap size; rules out context + habituation confounds",
    ),
    ExperimentResult(
        experiment          = ExperimentID.EXP3,
        age_months          = 2.5,
        constraints_tested  = [PhysicalConstraint.CONTINUITY, PhysicalConstraint.SOLIDITY],
        significant_preference = True,
        wmw_z               = 2.32,
        p_value             = 0.02,
        notes               = "Same pattern in adults; earliest demonstrated age for core constraints",
    ),
    ExperimentResult(
        experiment          = ExperimentID.EXP4,
        age_months          = 4.0,
        constraints_tested  = [PhysicalConstraint.GRAVITY, PhysicalConstraint.INERTIA],
        significant_preference = False,
        wmw_z               = -1.70,
        p_value             = 0.10,
        notes               = "Ball revealed midair; no reliable novelty reaction to inconsistency",
    ),
    ExperimentResult(
        experiment          = ExperimentID.EXP5,
        age_months          = 3.0,
        constraints_tested  = [PhysicalConstraint.GRAVITY],
        significant_preference = False,
        wmw_z               = 1.57,
        p_value             = 0.12,
        notes               = "Rolling ball over gap; no evidence for gravity sensitivity",
    ),
]


# ── Core vs. peripheral distinction in empirical data ─────────────────────────

def constraint_sensitivity_by_age(age_months: float) -> dict[PhysicalConstraint, bool]:
    """Return which constraints an infant at `age_months` is reliably sensitive to.

    Based on the paper's five experiments and cited follow-up studies
    (Spelke et al., 1992; Katz, Spelke & Purcell, 1990).
    """
    return {
        PhysicalConstraint.CONTINUITY: age_months >= 2.5,   # Experiment 3
        PhysicalConstraint.SOLIDITY:   age_months >= 2.5,   # Experiment 3
        PhysicalConstraint.GRAVITY:    age_months >= 6.0,   # follow-up; still fragile at 6 mo
        PhysicalConstraint.INERTIA:    age_months >= 8.0,   # Katz et al. 1990
    }


# ── Induction analysis: what predisposition is needed? ────────────────────────

class PhysicalInduction(NamedTuple):
    """One of three candidate inductions a perceptual-learning account could endow infants with.

    The paper argues (§"The Origins of Knowledge") that the data require
    Induction 3, which is no simpler than directly endowing the continuity+solidity
    constraints — undermining the peripheral-origins thesis.
    """
    label:       str
    description: str
    consistent_with_exp4: bool   # Exp 4 showed infants do NOT make this induction


INDUCTIONS: list[PhysicalInduction] = [
    PhysicalInduction(
        label                = "Induction 1",
        description          = "A falling object will land on some surface",
        consistent_with_exp4 = False,  # infants did not react to midair ball as inconsistent
    ),
    PhysicalInduction(
        label                = "Induction 2",
        description          = "A falling object will land on the first surface in its path",
        consistent_with_exp4 = True,   # a possible reading of Exp 1 finding
    ),
    PhysicalInduction(
        label                = "Induction 3",
        description          = (
            "A falling object lands where it can reach by moving continuously "
            "such that no part of it passes through any surface"
        ),
        consistent_with_exp4 = True,   # most general; subsumes solidity+continuity jointly
    ),
]


# ── Developmental trajectory of physical knowledge ────────────────────────────

@dataclass
class DevelopmentalMilestone:
    """A change in physical reasoning competence over infancy (§"The Development of Knowledge")."""
    age_months_approx: float
    constraint:        PhysicalConstraint
    description:       str


MILESTONES: list[DevelopmentalMilestone] = [
    DevelopmentalMilestone(2.5,  PhysicalConstraint.CONTINUITY,
        "Infers hidden rolling ball stops before obstacle (Experiment 3)"),
    DevelopmentalMilestone(2.5,  PhysicalConstraint.SOLIDITY,
        "Represents metric size relative to gap for unseen object (Experiment 3)"),
    DevelopmentalMilestone(4.0,  PhysicalConstraint.CONTINUITY,
        "Infers falling ball halted by upper shelf (Experiment 1)"),
    DevelopmentalMilestone(6.0,  PhysicalConstraint.GRAVITY,
        "Fragile but present sensitivity to support relations (follow-up study)"),
    DevelopmentalMilestone(8.0,  PhysicalConstraint.INERTIA,
        "Linear-motion extrapolation begins (Katz et al., 1990)"),
    DevelopmentalMilestone(10.0, PhysicalConstraint.INERTIA,
        "Still not fully robust at 10-12 months (Katz et al., 1990)"),
]


# ── Control condition logic ────────────────────────────────────────────────────

@dataclass
class ControlConditionDesign:
    """Design choices for the control condition that equate perceptible features (§"Overview").

    The key constraint: experimental and control infants see identical displays
    during the time their looking is recorded.  Only the prior event context differs.
    This rules out preferences based on intrinsic display attractiveness.
    """
    same_outcome_displays:   bool   # True in all 5 experiments
    prior_event_consistent:  bool   # True for controls: event before screen-raise is consistent
    first_view_at_test:      bool   # Experiment 3 improvement: no 1-s pretrial exposure


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_habituation_criterion() -> None:
    # Illustrates how the 50% decline criterion terminates familiarization
    looking_times = [8.0, 12.5, 14.0, 13.5, 10.0, 8.0, 7.0, 6.5]
    # baseline: first three trials > 12 s = [12.5, 14.0, 13.5], sum=40
    # recent three: [8.0, 7.0, 6.5], sum=21.5 < 40*0.5=20 → not quite met
    assert not habituation_criterion(looking_times)
    looking_times_2 = [12.5, 14.0, 13.5, 9.0, 6.0, 5.0]
    # recent: [9.0, 6.0, 5.0]=20.0 == 40*0.5 → meets criterion
    assert habituation_criterion(looking_times_2)


def test_example_preference_score() -> None:
    # Illustrates that a positive preference_score means more looking at inconsistent outcome
    cond = ExperimentCondition(is_experimental=True, trials=[
        HabituationTrial(7,  8.2, EventOutcome.INCONSISTENT, is_test=True),
        HabituationTrial(8,  4.1, EventOutcome.CONSISTENT,   is_test=True),
        HabituationTrial(9,  9.0, EventOutcome.INCONSISTENT, is_test=True),
        HabituationTrial(10, 3.5, EventOutcome.CONSISTENT,   is_test=True),
    ])
    score = cond.preference_score()   # (8.2+9.0) - (4.1+3.5) = 9.6
    assert score > 0.0


def test_example_core_vs_peripheral_at_age() -> None:
    # At 4 months: continuity+solidity present, gravity+inertia absent
    sens = constraint_sensitivity_by_age(4.0)
    assert sens[PhysicalConstraint.CONTINUITY] is True
    assert sens[PhysicalConstraint.SOLIDITY]   is True
    assert sens[PhysicalConstraint.GRAVITY]    is False
    assert sens[PhysicalConstraint.INERTIA]    is False


def test_example_results_match_thesis() -> None:
    # Core constraints produced significant looking preferences; peripheral did not
    core_exps = [r for r in RESULTS if all(
        CONSTRAINT_STATUS[c] == ConstraintStatus.CORE for c in r.constraints_tested
    )]
    peripheral_exps = [r for r in RESULTS if any(
        CONSTRAINT_STATUS[c] == ConstraintStatus.PERIPHERAL for c in r.constraints_tested
    )]
    assert all(r.significant_preference for r in core_exps)
    assert all(not r.significant_preference for r in peripheral_exps)


def test_example_induction_analysis() -> None:
    # Only Inductions 2 and 3 are consistent with Experiment 4's null result
    feasible = [ind for ind in INDUCTIONS if ind.consistent_with_exp4]
    assert len(feasible) == 2
    # Induction 1 is ruled out: infants did NOT reliably expect a midair ball to fall
    ruled_out = [ind for ind in INDUCTIONS if not ind.consistent_with_exp4]
    assert ruled_out[0].label == "Induction 1"


def test_example_developmental_ordering() -> None:
    # Gravity sensitivity emerges later than continuity/solidity
    gravity_age = next(
        m.age_months_approx for m in MILESTONES
        if m.constraint == PhysicalConstraint.GRAVITY
    )
    continuity_age = next(
        m.age_months_approx for m in MILESTONES
        if m.constraint == PhysicalConstraint.CONTINUITY
    )
    assert gravity_age > continuity_age


def test_example_looking_time_distribution() -> None:
    # Paper notes distributions are "highly irregular" → nonparametric stats required
    # Illustrates skew typical of infant looking times
    rng = np.random.default_rng(42)
    # Simulate: many short looks, occasional very long looks (up to 120 s max)
    samples = rng.exponential(scale=8.0, size=24)
    samples = np.clip(samples, 0, 120.0)
    skewness = float(np.mean((samples - np.mean(samples))**3) / np.std(samples)**3)
    assert skewness > 0  # right-skewed, as observed in infant data


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: Baillargeon rotating-screen paradigm — described as prior work, not modeled here;
#            would require a full screen-rotation simulation that adds no new insight about Spelke's contribution
# uncovered: adult commonsense physics errors (McCloskey, Kaiser et al.) — reviewed in §Introduction
#            but not a contribution of this paper; statistical code would add no insight
# uncovered: Piaget object-permanence search tasks — compared as a foil throughout but not
#            re-implemented; the preferential-looking vs. search contrast is the conceptual point
# uncovered: history-of-science argument (quantum mechanics vs. commonsense) — philosophical
#            discussion in General Discussion; proof-style argument, code adds no insight
# uncovered: nativism vs. empiricism philosophical discussion — text-level argument; not modelable
#            as data structures without collapsing the distinctions the paper is drawing
