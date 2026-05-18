"""
Meltzoff and Moore (1983) — "Newborn Infants Imitate Adult Facial Gestures"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ---------------------------------------------------------------------------
# Study design
# ---------------------------------------------------------------------------

class Gesture(Enum):
    """The two modeled adult gestures tested in the study (§Method — Procedure)."""
    MOUTH_OPENING    = "mouth_opening"
    TONGUE_PROTRUSION = "tongue_protrusion"


class ResponseType(Enum):
    """How each infant's response is categorised relative to the matching gesture."""
    GREATER = "+"   # more of this behavior to the matching adult display
    LESSER  = "-"   # less of this behavior to the matching display
    EQUAL   = "0"   # equal frequency/duration to both displays


class ResponsePattern(NamedTuple):
    """
    Ordered pair (mouth_response, tongue_response) for one infant subject
    (Table 1 rows: '+ +', '+ -', '0 +', etc.).
    """
    mouth:  ResponseType
    tongue: ResponseType


@dataclass
class InfantObservation:
    """
    Per-subject data record.

    subject_id:       anonymous identifier.
    age_h:            age at test in hours (range 0.7–71 h, §Method — Subjects).
    mouth_freq_mo:    mouth-opening frequency during mouth-opening condition.
    mouth_freq_tp:    mouth-opening frequency during tongue-protrusion condition.
    tongue_freq_mo:   tongue-protrusion frequency during mouth-opening condition.
    tongue_freq_tp:   tongue-protrusion frequency during tongue-protrusion condition.
    mouth_dur_mo_s:   mouth-opening duration (seconds) during mouth-opening condition.
    mouth_dur_tp_s:   mouth-opening duration (seconds) during tongue-protrusion condition.
    tongue_dur_mo_s:  tongue-protrusion duration (seconds) during mouth-opening condition.
    tongue_dur_tp_s:  tongue-protrusion duration (seconds) during tongue-protrusion condition.
    """
    subject_id:      int
    age_h:           float
    mouth_freq_mo:   int   = 0
    mouth_freq_tp:   int   = 0
    tongue_freq_mo:  int   = 0
    tongue_freq_tp:  int   = 0
    mouth_dur_mo_s:  float = 0.0
    mouth_dur_tp_s:  float = 0.0
    tongue_dur_mo_s: float = 0.0
    tongue_dur_tp_s: float = 0.0

    def response_pattern_freq(self) -> ResponsePattern:
        """Categorise the subject's frequency response for each gesture (Table 1)."""
        def classify(match_val: int, mismatch_val: int) -> ResponseType:
            if match_val > mismatch_val:
                return ResponseType.GREATER
            if match_val < mismatch_val:
                return ResponseType.LESSER
            return ResponseType.EQUAL

        return ResponsePattern(
            mouth  = classify(self.mouth_freq_mo,  self.mouth_freq_tp),
            tongue = classify(self.tongue_freq_tp, self.tongue_freq_mo),
        )

    def response_pattern_dur(self) -> ResponsePattern:
        """Categorise the subject's duration response for each gesture (Table 1)."""
        def classify(match_val: float, mismatch_val: float) -> ResponseType:
            if match_val > mismatch_val:
                return ResponseType.GREATER
            if match_val < mismatch_val:
                return ResponseType.LESSER
            return ResponseType.EQUAL

        return ResponsePattern(
            mouth  = classify(self.mouth_dur_mo_s,  self.mouth_dur_tp_s),
            tongue = classify(self.tongue_dur_tp_s, self.tongue_dur_mo_s),
        )


# ---------------------------------------------------------------------------
# Burst-pause stimulus procedure
# ---------------------------------------------------------------------------

@dataclass
class ModelingPeriod:
    """
    One 4-minute modeling period: alternating 20-s gesture bursts and 20-s
    passive pauses (§Method — Procedure).

    The paper's key methodological contribution: a constant gesture leads to
    visual habituation; alternation maintains the infant's attention and may
    carry social turn-taking significance (§Discussion).
    """
    gesture:        Gesture
    n_intervals:    int   = 12        # twelve 20-s intervals per period
    gesture_duration_s:  float = 20.0
    pause_duration_s:    float = 20.0

    def timeline_s(self) -> list[tuple[float, float, str]]:
        """
        Return (start_s, end_s, event) for each interval in the period.
        Gesture and passive face alternate; the experimenter demonstrates
        at 4 gestures / 20 s (§Procedure).
        """
        events: list[tuple[float, float, str]] = []
        t: float = 0.0
        for i in range(self.n_intervals):
            if i % 2 == 0:
                events.append((t, t + self.gesture_duration_s, "gesture"))
            else:
                events.append((t, t + self.pause_duration_s, "passive"))
            t += self.gesture_duration_s   # each interval is 20 s
        return events


# ---------------------------------------------------------------------------
# Three theoretical accounts compared
# ---------------------------------------------------------------------------

class ImitationAccount(Enum):
    """
    The three mechanisms considered in §Discussion (Meltzoff & Moore 1977).

    INSTRUMENTAL_LEARNING:  stimulus-response linkages built through conditioning.
    INNATE_RELEASING:       fixed-action patterns triggered by sign stimuli (Lorenz & Tinbergen).
    ACTIVE_INTERMODAL:      active matching via a supramodal representation of body transformations.
    """
    INSTRUMENTAL_LEARNING = "instrumental_associative_learning"
    INNATE_RELEASING      = "innate_releasing_mechanism"
    ACTIVE_INTERMODAL     = "active_intermodal_matching"


@dataclass
class TheoreticalPrediction:
    """
    What each account predicts for newborns (0–72 h), compared to the data (§Discussion).

    requires_postnatal_learning:  account requires learning through caretaker interaction.
    requires_postnatal_maturation: account allows maturation to complete after birth.
    predicts_cross_modal_transfer: infant can match a seen gesture to an unseen one.
    predicts_stereotypy:          response should be a rigid fixed-action pattern.
    consistent_with_data:         whether the observed results are consistent.
    """
    account:                        ImitationAccount
    requires_postnatal_learning:    bool
    requires_postnatal_maturation:  bool
    predicts_cross_modal_transfer:  bool
    predicts_stereotypy:            bool
    consistent_with_data:           bool


THEORETICAL_ACCOUNTS: list[TheoreticalPrediction] = [
    TheoreticalPrediction(
        account                       = ImitationAccount.INSTRUMENTAL_LEARNING,
        requires_postnatal_learning   = True,
        requires_postnatal_maturation = True,
        predicts_cross_modal_transfer = False,
        predicts_stereotypy           = False,
        consistent_with_data          = False,   # newborns < 72 h have no training history
    ),
    TheoreticalPrediction(
        account                       = ImitationAccount.INNATE_RELEASING,
        requires_postnatal_learning   = False,
        requires_postnatal_maturation = False,
        predicts_cross_modal_transfer = False,   # sign stimulus ≠ response morphology
        predicts_stereotypy           = True,    # classic fixed-action pattern
        consistent_with_data          = False,   # infants correct and refine — not stereotyped
    ),
    TheoreticalPrediction(
        account                       = ImitationAccount.ACTIVE_INTERMODAL,
        requires_postnatal_learning   = False,
        requires_postnatal_maturation = False,
        predicts_cross_modal_transfer = True,    # supramodal body-transformation representation
        predicts_stereotypy           = False,   # convergent correction observed
        consistent_with_data          = True,
    ),
]


# ---------------------------------------------------------------------------
# Scoring and reliability
# ---------------------------------------------------------------------------

@dataclass
class ScoringReliability:
    """
    Inter- and intra-scorer Pearson r values reported in §Method — Response measures.

    All r values exceeded 0.92, establishing high agreement on the fine-grained
    frame-by-frame coding of lip and tongue movements.
    """
    measure:        str
    intra_r:        float   # scored 1 week apart by same observer
    inter_r:        float   # scored by a second independent observer

    def meets_threshold(self, threshold: float = 0.90) -> bool:
        return self.intra_r >= threshold and self.inter_r >= threshold


RELIABILITY_TABLE: list[ScoringReliability] = [
    ScoringReliability("mouth_opening_frequency",    intra_r=0.99, inter_r=0.92),
    ScoringReliability("tongue_protrusion_frequency", intra_r=0.99, inter_r=0.96),
    ScoringReliability("mouth_opening_duration",     intra_r=0.99, inter_r=0.96),
    ScoringReliability("tongue_protrusion_duration", intra_r=0.99, inter_r=0.99),
]


# ---------------------------------------------------------------------------
# Statistical summary (aggregate from paper)
# ---------------------------------------------------------------------------

@dataclass
class GroupResult:
    """
    Aggregate Wilcoxon matched-pairs signed-ranks result for one measure (§Results).
    """
    gesture_type:    Gesture     # which infant gesture was measured
    match_mean:      float       # mean when condition matches gesture
    mismatch_mean:   float       # mean when condition mismatches
    n:               int
    z_stat:          float
    p_value:         float       # one-tailed

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


FREQUENCY_RESULTS: list[GroupResult] = [
    GroupResult(
        gesture_type  = Gesture.MOUTH_OPENING,
        match_mean    = 7.1,
        mismatch_mean = 5.4,
        n=38, z_stat=2.26, p_value=0.024,   # paper reports p < .05; one-tailed Z=2.26 ≈ p=0.024
    ),
    GroupResult(
        gesture_type  = Gesture.TONGUE_PROTRUSION,
        match_mean    = 9.9,
        mismatch_mean = 6.5,
        n=33, z_stat=3.31, p_value=0.001,
    ),
]


# ---------------------------------------------------------------------------
# Active intermodal matching model (theoretical, §Discussion)
# ---------------------------------------------------------------------------

@dataclass
class SupramodalRepresentation:
    """
    The paper's proposed mechanism: a common representational space for both
    visual and proprioceptive body transformations (§Discussion).

    Infants can compare the model's visually perceived gesture to their own
    unseen motor actions within this shared framework — enabling correction
    over successive attempts.
    """
    visual_input:        str    # description of perceived gesture (e.g. "tongue_out")
    proprioceptive_repr: str    # internal motor state representation
    match_achieved:      bool   = False

    def attempt_match(self, attempt: str) -> bool:
        """
        Each attempt moves the motor output closer to the visual target.
        Full convergence = match_achieved.  Models the successive-correction
        pattern described in §Discussion.
        """
        self.match_achieved = (attempt == self.visual_input)
        return self.match_achieved


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_response_pattern() -> None:
    """
    An infant who produces more mouth openings during mouth-opening trials
    and more tongue protrusions during tongue-protrusion trials is classified
    as the '+ +' pattern (the most common cell in Table 1).
    """
    obs = InfantObservation(
        subject_id=1, age_h=24.0,
        mouth_freq_mo=8,  mouth_freq_tp=4,
        tongue_freq_mo=3, tongue_freq_tp=10,
    )
    pattern = obs.response_pattern_freq()
    assert pattern.mouth  == ResponseType.GREATER
    assert pattern.tongue == ResponseType.GREATER


def test_example_burst_pause_timeline() -> None:
    """Verify the alternating gesture/passive structure of each modeling period."""
    period = ModelingPeriod(gesture=Gesture.TONGUE_PROTRUSION)
    timeline = period.timeline_s()
    assert timeline[0][2] == "gesture"
    assert timeline[1][2] == "passive"
    assert len(timeline) == 12


def test_example_theoretical_accounts() -> None:
    """Only active intermodal matching is consistent with the newborn data."""
    consistent = [a for a in THEORETICAL_ACCOUNTS if a.consistent_with_data]
    assert len(consistent) == 1
    assert consistent[0].account == ImitationAccount.ACTIVE_INTERMODAL


def test_example_reliability() -> None:
    """All four scoring measures meet the 0.90 reliability threshold."""
    for r in RELIABILITY_TABLE:
        assert r.meets_threshold(0.90), f"{r.measure} failed reliability check"


def test_example_frequency_results_significant() -> None:
    """Both frequency measures show significant differential responding."""
    for result in FREQUENCY_RESULTS:
        assert result.significant(alpha=0.05)
        assert result.match_mean > result.mismatch_mean


def test_example_active_intermodal_correction() -> None:
    """
    Model the observed pattern: infants produce small approximations first,
    then converge on the target gesture over successive attempts (§Discussion).
    """
    rep = SupramodalRepresentation(
        visual_input="tongue_out",
        proprioceptive_repr="neutral",
    )
    attempts = ["small_tongue_move", "tongue_at_lip", "tongue_out"]
    for attempt in attempts:
        matched = rep.attempt_match(attempt)
    assert matched is True
    assert rep.match_achieved is True


# uncovered: Wilcoxon signed-ranks test computation — statistical procedure, not a conceptual model of imitation
# uncovered: infrared video equipment and luminance calibration — apparatus details, not theoretical
# uncovered: chi-square test on response-pattern table — statistical, not mechanistic
# uncovered: Spearman correlations of age / gestational age with imitation score — null results; no model insight
# uncovered: Mann-Whitney sex and order effects — likewise null; control checks only
