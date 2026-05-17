"""
Baillargeon (1987) — "Object Permanence in 3½- and 4½-Month-Old Infants"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import numpy as np

# ── Core experimental design ──────────────────────────────────────────────────

class EventType(Enum):
    IMPOSSIBLE = auto()   # screen rotates full 180° through space where box stands
    POSSIBLE   = auto()   # screen stops at ~112° when it would contact the occluded box
    CONTROL_180 = auto()  # no box present; screen rotates 180°  (control condition)
    CONTROL_112 = auto()  # no box present; screen rotates 112°  (control condition)

class HabituationOutcome(Enum):
    FAST = auto()   # criterion reached in 6–7 trials; paper: "fast habituators"
    SLOW = auto()   # criterion reached in 8–9 trials, or never; paper: "slow habituators"

@dataclass
class Infant:
    age_days: int                         # age at time of testing
    condition: str                        # "experimental" or "control"
    hab_outcome: HabituationOutcome
    habituation_trials: int               # number of trials to reach criterion (max 9)
    looking_times: list[float] = field(default_factory=list)   # seconds, per trial

    @property
    def age_months(self) -> float:
        return self.age_days / 30.44

# ── Drawbridge apparatus ───────────────────────────────────────────────────────

@dataclass
class DrawbridgeApparatus:
    """
    Physical setup: §Method / Apparatus.
    A silver cardboard screen (31 × 28 cm) rotates on a horizontal axis at
    ~45°/s, like a drawbridge. A yellow box (25 × 15 × 5 cm) sits behind the
    screen, occluded from the infant once rotation begins.
    Platform under the box can be secretly lowered (impossible event) or
    held in place (possible event).
    """
    screen_height_cm: float = 31.0
    screen_width_cm:  float = 28.0
    rotation_rate_deg_per_s: float = 45.0    # constant rate used by experimenter
    box_height_cm:    float = 25.0           # Experiment 1–2; 15.5 cm for Mr. Potato Head (Exp 3)
    max_arc_deg:      float = 180.0          # full sweep shown in impossible / control-180 event
    contact_arc_deg:  float = 112.0          # arc at which screen would meet box (Exp 1–2)

    def time_to_contact(self) -> float:
        """Seconds until screen would contact the box if not stopped."""
        return self.contact_arc_deg / self.rotation_rate_deg_per_s

    def full_sweep_time(self) -> float:
        return self.max_arc_deg / self.rotation_rate_deg_per_s

# ── Habituation procedure ──────────────────────────────────────────────────────

@dataclass
class HabituationProcedure:
    """
    Infant-control habituation: §Procedure.
    Infants watch a rotating screen (no box) until looking declines to ≤50% of
    baseline (average of first 3 trials), measured over 3 consecutive trials.
    Minimum 6 trials; maximum 9 trials (paper: "criterion of habituation").
    """
    max_trials: int = 9
    min_trials: int = 6        # can't declare criterion before 3-trial window closes
    criterion_fraction: float  = 0.50   # 50% decline from baseline
    baseline_window: int = 3   # first N trials form the baseline
    criterion_window: int = 3  # N consecutive trials must all fall below threshold

    def baseline_looking(self, trial_looks: list[float]) -> float:
        """Mean looking time over first 3 habituation trials."""
        return float(np.mean(trial_looks[:self.baseline_window]))

    def criterion_met(self, trial_looks: list[float]) -> bool:
        """
        Returns True if the last `criterion_window` trials each fall at or below
        50% of the baseline. Paper's stopping rule (§Procedure).
        """
        if len(trial_looks) < self.baseline_window + self.criterion_window:
            return False
        baseline = self.baseline_looking(trial_looks)
        threshold = baseline * self.criterion_fraction
        recent = trial_looks[-self.criterion_window:]
        return all(t <= threshold for t in recent)

    def classify_habituator(self, n_trials: int) -> HabituationOutcome:
        """
        Fast: 6–7 trials to criterion.
        Slow: 8–9 trials or failed to reach criterion within 9 trials.
        Classification introduced in Experiment 2 (§Fast and Slow Habituators).
        """
        if n_trials <= 7:
            return HabituationOutcome.FAST
        return HabituationOutcome.SLOW

# ── Violation-of-expectation paradigm ─────────────────────────────────────────

@dataclass
class ViolationOfExpectation:
    """
    Core inference logic: §Discussion (General).
    If the infant looks *longer* at the impossible event than the possible event,
    it suggests the infant:
      (a) represented the occluded object as still existing, and
      (b) understood the solidity constraint — the screen cannot pass through
          the space the object occupies.
    Longer looking = surprise = expectation violated.
    Shorter or equal looking = no surprise = either no representation or no expectation.
    """
    impossible_looking_s: float    # mean looking time, impossible event
    possible_looking_s:   float    # mean looking time, possible event

    def surprise_index(self) -> float:
        """
        Unsigned difference. Positive means longer looking at impossible event,
        consistent with violation of expectation. (Not a formal paper metric —
        used here for illustration.)
        """
        return self.impossible_looking_s - self.possible_looking_s

    def shows_object_permanence(self, threshold_s: float = 0.0) -> bool:
        """
        Conservative test: looking at impossible event exceeds possible event
        by more than `threshold_s`. Paper uses repeated-measures ANOVA rather
        than a simple threshold (§Results, Experiments 1–3).
        """
        return self.surprise_index() > threshold_s

# ── Experimental conditions and controls ──────────────────────────────────────

@dataclass
class ExperimentCondition:
    """
    Two-arm design used across all three experiments (§Method).
    Experimental arm: box present behind screen.
    Control arm:      no box behind screen (Experiments 1–2).
    The control rules out preference for longer rotation as an alternative explanation.
    """
    has_box: bool                  # True = experimental; False = control
    event_impossible: EventType    # impossible or control-180
    event_possible:   EventType    # possible   or control-112

    @staticmethod
    def experimental() -> ExperimentCondition:
        return ExperimentCondition(
            has_box=True,
            event_impossible=EventType.IMPOSSIBLE,
            event_possible=EventType.POSSIBLE,
        )

    @staticmethod
    def control() -> ExperimentCondition:
        return ExperimentCondition(
            has_box=False,
            event_impossible=EventType.CONTROL_180,
            event_possible=EventType.CONTROL_112,
        )

# ── Piagetian baseline claim ───────────────────────────────────────────────────

@dataclass
class PiagetianClaim:
    """
    The theory being challenged: Piaget (1954), §Introduction.
    Piaget held that before ~9 months, infants lack object permanence because
    they do not search for hidden objects. He attributed emergence to
    coordination of sensorimotor schemes (~9 months).
    """
    object_permanence_onset_months: int = 9    # Piaget's claimed emergence age
    evidence_type: str = "manual_search"       # reaching for hidden objects
    mechanism: str = "sensorimotor_coordination"

    def predicts_permanent(self, age_months: float) -> bool:
        """Returns True if Piaget's theory predicts permanence at this age."""
        return age_months >= self.object_permanence_onset_months

@dataclass
class BaillargeonsCounterclaim:
    """
    Alternative account: §General Discussion.
    Infants fail Piaget's task not from absence of permanence, but from inability
    to perform coordinated means-end action sequences (e.g., lift cloth, then grasp).
    Object permanence can be detected earlier via looking-time (violation-of-expectation)
    rather than manual-search tasks.
    """
    earliest_demonstrated_months: float = 3.5   # fast habituators, Experiments 2–3
    method: str = "violation_of_expectation"     # looking time, not search
    alternative_mechanism_a: str = "innate_core_knowledge"   # Spelke 1985 hypothesis
    alternative_mechanism_b: str = "rapid_perceptual_learning"  # learning mechanism hypothesis

    def action_gap_hypothesis(self) -> str:
        """
        Why do infants with object permanence still fail search tasks? (§General Discussion)
        Manual search requires a means-end action sequence applied across two separate objects,
        a capacity that develops around 7–9 months independently of representational permanence.
        """
        return (
            "Infants possess the *belief* in object permanence by 3.5 months, "
            "but lack the *action coordination* needed to demonstrate it via search until ~9 months."
        )

# ── Statistical design (simplified) ───────────────────────────────────────────

@dataclass
class MixedModelANOVA:
    """
    Analysis used in Experiments 1–3: §Results.
    Mixed-model ANOVA with:
      between-subjects factors: Condition (experimental/control), Order (which event shown first)
      within-subjects factors:  Event (impossible vs. possible), Test Pair (1–4)
    Experiment 2 & 3 add Habituation (fast/slow) as a third between-subjects factor.
    Key interaction: Habituation × Condition × Event (Experiment 2, F(1,189)=6.54, p<.05).
    """
    between_factors: list[str]   # e.g. ["Condition", "Order"] or ["Habituation","Condition","Order"]
    within_factors:  list[str]   # e.g. ["Event", "TestPair"]

    def experiment1_design(self) -> MixedModelANOVA:
        return MixedModelANOVA(
            between_factors=["Condition", "Order"],
            within_factors=["Event", "TestPair"],
        )

    def experiment2_design(self) -> MixedModelANOVA:
        return MixedModelANOVA(
            between_factors=["Habituation", "Condition", "Order"],
            within_factors=["TestPair", "Event"],
        )

# ── Looking-time data (Experiment 1, summary) ─────────────────────────────────

@dataclass
class LookingTimeSummary:
    """
    Reported means and SDs for test events; §Results of each experiment.
    """
    condition: str
    group: str                     # "fast" / "slow" / "all"
    event: EventType
    mean_s: float
    sd_s: float

EXPERIMENT_1_RESULTS: list[LookingTimeSummary] = [
    # Experimental condition, all infants (N=12)
    LookingTimeSummary("experimental", "all", EventType.IMPOSSIBLE,  29.2, 20.6),
    LookingTimeSummary("experimental", "all", EventType.POSSIBLE,    17.7, 13.1),
    # Control condition, all infants (N=12)
    LookingTimeSummary("control",      "all", EventType.CONTROL_180, 15.1,  9.3),
    LookingTimeSummary("control",      "all", EventType.CONTROL_112, 16.2, 12.3),
]

EXPERIMENT_2_FAST_RESULTS: list[LookingTimeSummary] = [
    # Experimental condition, fast habituators (n=9)
    LookingTimeSummary("experimental", "fast", EventType.IMPOSSIBLE, 23.78, 18.28),
    LookingTimeSummary("experimental", "fast", EventType.POSSIBLE,   14.68, 11.79),
    # Experimental condition, slow habituators (n=11)
    LookingTimeSummary("experimental", "slow", EventType.IMPOSSIBLE, 23.45, 19.05),
    LookingTimeSummary("experimental", "slow", EventType.POSSIBLE,   27.68, 20.97),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_drawbridge_rotation() -> None:
    # Verifies basic geometry of the two test events
    app = DrawbridgeApparatus()
    assert app.time_to_contact() < app.full_sweep_time()
    # possible event stops before the full arc; impossible event continues past contact point
    assert app.contact_arc_deg < app.max_arc_deg

def test_example_habituation_criterion() -> None:
    # Demonstrates the 50%-decline stopping rule
    proc = HabituationProcedure()
    # Baseline: first 3 trials average 40 s; criterion threshold = 20 s
    # Fast: last 3 trials all ≤20 s, so criterion met at trial 6 (6 trials total → FAST)
    trials_fast = [40.0, 42.0, 38.0, 19.0, 18.0, 15.0]
    # Slow: last 3 trials only fall below threshold at trial 9 → SLOW
    trials_slow = [40.0, 42.0, 38.0, 30.0, 28.0, 25.0, 22.0, 19.0, 17.0]
    assert proc.criterion_met(trials_fast)
    assert proc.classify_habituator(len(trials_fast)) == HabituationOutcome.FAST
    assert proc.classify_habituator(len(trials_slow)) == HabituationOutcome.SLOW

def test_example_violation_of_expectation() -> None:
    # Fast habituators in Exp 1: clear preference for impossible event
    exp1 = ViolationOfExpectation(impossible_looking_s=29.2, possible_looking_s=17.7)
    assert exp1.shows_object_permanence()
    # Control condition in Exp 1: no reliable difference
    ctrl1 = ViolationOfExpectation(impossible_looking_s=15.1, possible_looking_s=16.2)
    assert not ctrl1.shows_object_permanence()

def test_example_piaget_vs_baillargeon() -> None:
    # Piaget predicts no object permanence below 9 months
    piaget = PiagetianClaim()
    assert not piaget.predicts_permanent(3.5)
    assert not piaget.predicts_permanent(4.5)
    assert piaget.predicts_permanent(9.0)
    # Baillargeon's finding: fast habituators show permanence at 3.5 months
    baillargeon = BaillargeonsCounterclaim()
    assert baillargeon.earliest_demonstrated_months < piaget.object_permanence_onset_months

def test_example_fast_slow_habituator_split() -> None:
    # Fast habituators: surprised by impossible event (longer looking)
    fast = ViolationOfExpectation(impossible_looking_s=23.78, possible_looking_s=14.68)
    # Slow habituators: no reliable preference (possibly not attending)
    slow = ViolationOfExpectation(impossible_looking_s=23.45, possible_looking_s=27.68)
    assert fast.shows_object_permanence()
    assert not slow.shows_object_permanence()

def test_example_action_gap() -> None:
    # The action-competence vs. representational-competence dissociation
    b = BaillargeonsCounterclaim()
    gap = b.action_gap_hypothesis()
    assert "3.5 months" in gap
    assert "9 months" in gap

def test_example_experiment_results_summary() -> None:
    # Confirm that in Experiment 1, experimental infants looked reliably longer at impossible
    exp_impossible = next(
        r for r in EXPERIMENT_1_RESULTS
        if r.condition == "experimental" and r.event == EventType.IMPOSSIBLE
    )
    exp_possible = next(
        r for r in EXPERIMENT_1_RESULTS
        if r.condition == "experimental" and r.event == EventType.POSSIBLE
    )
    assert exp_impossible.mean_s > exp_possible.mean_s

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: interobserver reliability calculation — averaging agreement across trials is
#            procedural bookkeeping, not conceptually central; paper reports ≥88% agreement.
# uncovered: SAS GLM unbalanced ANOVA computation — implementation of Type III SS is a
#            statistical toolbox concern, not a cognitive-science concept.
# uncovered: longitudinal predictions for fast/slow habituators — discussed as future work
#            in §General Discussion; no data to model.
# uncovered: Spelke's core-knowledge innate hypothesis — cited as one of two candidate
#            mechanisms; not operationalized in this paper; would require a separate treatment.
# uncovered: familiarization trial details — one-off procedural step; adds no conceptual model.
