"""
Xu & Spelke (2000) — "Large number discrimination in 6-month-old infants"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, NamedTuple

import numpy as np

# ── Core theoretical distinction ──────────────────────────────────────────────

class NumberSystem(Enum):
    OBJECT_TRACKING = "object_tracking"    # paper: object-based attention; ≤3-4 items (§1)
    APPROXIMATE_NUMBER = "approximate_number"  # paper: "number sense" / ANS (§1, §4)

# The paper tests whether large-set discrimination (8 vs. 16) comes from
# object-based attention or a true approximate number system (ANS).
# The ANS hypothesis requires a 1:2 ratio to succeed (Weber's Law). (§4)

# ── Weber's Law for numerosity ─────────────────────────────────────────────────

def weber_discriminability(n1: int, n2: int) -> float:
    """Compute the Weber ratio between two numerosities.

    paper: discrimination follows Weber's Law — depends on ratio, not absolute
    difference (§1, §4). Animals, adults, and (this paper shows) 6-month infants
    all share this signature.
    """
    smaller, larger = sorted([n1, n2])
    return larger / smaller  # ratio ≥ 1; larger → easier discrimination

DISCRIMINABLE_RATIO   = 2.0   # 8 vs. 16 → ratio 2.0; Exp. 1 succeeds (§2.3)
NONDISCRIMINABLE_RATIO = 1.5  # 8 vs. 12 → ratio 1.5; Exp. 2 fails  (§3.2)

# ── Confound variables the experiments controlled ──────────────────────────────

@dataclass
class DisplayProperties:
    """Continuous perceptual variables that covary with numerosity.

    paper: §2.1.4 — previous studies failed to control these; Xu & Spelke equate
    them across habituation conditions via inverse dot-size scaling.
    """
    n_elements:        int    # numerosity (the variable of interest)
    dot_diameter_cm:   float  # inversely scaled with n so total area is equated
    element_density:   float  # dots/cm²; varied between habituation conditions
    total_contour:     float  # ∝ n × circumference; equated by scaling dot size
    mean_brightness:   float  # average luminance of elements; equated
    display_width_cm:  float  # test displays: width scales with n to fix density

def make_habituation_display(n: int, board_area_cm2: float = 18 * 19) -> DisplayProperties:
    """Build a habituation display following Exp. 1 stimulus logic (§2.1.4).

    Dot size is scaled inversely so total dot area (and thus brightness and
    contour) stay constant across 8-dot and 16-dot habituations.
    """
    target_total_area = np.pi * (1.30 / 2) ** 2 * 16  # calibrated to 16-dot baseline
    dot_area           = target_total_area / n
    dot_diameter       = 2 * np.sqrt(dot_area / np.pi)
    density            = n / board_area_cm2
    total_contour      = n * np.pi * dot_diameter
    mean_brightness    = n * dot_area / board_area_cm2  # proxy: covered fraction

    return DisplayProperties(
        n_elements      = n,
        dot_diameter_cm = dot_diameter,
        element_density = density,
        total_contour   = total_contour,
        mean_brightness = mean_brightness,
        display_width_cm= 18.0,  # fixed for habituation
    )

# ── Habituation paradigm ───────────────────────────────────────────────────────

@dataclass
class HabituationState:
    """Track infant looking-time across trials until criterion is met.

    paper: §2.1.5 — criterion: 50% decline over 3 consecutive trials relative
    to first 3 trials that summed to ≥ 12 s; max 14 trials.
    """
    looking_times:        list[float] = field(default_factory=list)
    max_trials:           int = 14
    criterion_window:     int = 3         # consecutive trials evaluated at end
    criterion_ratio:      float = 0.50   # must drop to ≤ 50% of baseline
    min_baseline_seconds: float = 12.0

    def baseline_mean(self) -> float | None:
        """Mean of first 3 trials if they sum to ≥ 12 s, else None."""
        if len(self.looking_times) < self.criterion_window:
            return None
        first_three = self.looking_times[:self.criterion_window]
        return np.mean(first_three) if sum(first_three) >= self.min_baseline_seconds else None  # type: ignore[return-value]

    def habituated(self) -> bool:
        """Return True when the 50% criterion is satisfied."""
        baseline = self.baseline_mean()
        if baseline is None or len(self.looking_times) < 2 * self.criterion_window:
            return False
        recent_mean = float(np.mean(self.looking_times[-self.criterion_window:]))
        return recent_mean <= baseline * self.criterion_ratio

    def add_trial(self, looking_time_s: float) -> None:
        self.looking_times.append(looking_time_s)

# ── Test trial design ──────────────────────────────────────────────────────────

class TrialType(Enum):
    OLD_NUMBER = "old"  # familiar numerosity from habituation
    NEW_NUMBER = "new"  # novel numerosity; predicted to elicit longer looking

class TestOrder(Enum):
    __test__ = False  # domain class; not a pytest test suite
    OLD_FIRST = "old_first"
    NEW_FIRST = "new_first"

@dataclass
class TestPhase:
    """Six alternating test trials after habituation.

    paper: §2.1.3 — orthogonally counterbalanced order; both old/new and
    new/old sequences used across infants to rule out trial-position effects.
    """
    __test__: ClassVar[bool] = False  # domain class; not a pytest test suite
    n_pairs:   int = 3              # 3 pairs of 2 trials = 6 test trials total
    order:     TestOrder = TestOrder.NEW_FIRST

    def trial_sequence(self) -> list[TrialType]:
        """Return the ordered list of OLD/NEW labels for the 6 test trials."""
        if self.order == TestOrder.NEW_FIRST:
            pair = [TrialType.NEW_NUMBER, TrialType.OLD_NUMBER]
        else:
            pair = [TrialType.OLD_NUMBER, TrialType.NEW_NUMBER]
        return pair * self.n_pairs

# ── Novelty preference as numerical discrimination measure ─────────────────────

class LookingTimeResult(NamedTuple):
    mean_novel_s:    float   # M=6.2 s for Exp. 1 (§2.2)
    mean_familiar_s: float   # M=4.7 s for Exp. 1 (§2.2)
    n_infants:       int
    n_preferring_novel: int  # paper: 12 of 16 in Exp. 1

    def novelty_preference_rate(self) -> float:
        """Fraction of infants looking longer at the new numerosity."""
        return self.n_preferring_novel / self.n_infants

    def discrimination_succeeded(self) -> bool:
        """Positive result when infants look longer at novel number.

        paper: main effect of test trial type, F(1,15)=4.722, p<0.05 (§2.2).
        """
        return self.mean_novel_s > self.mean_familiar_s

# Experiment 1 results: 8 vs. 16 (ratio 2.0) — discrimination SUCCEEDS
EXP1_RESULT = LookingTimeResult(
    mean_novel_s        = 6.2,
    mean_familiar_s     = 4.7,
    n_infants           = 16,
    n_preferring_novel  = 12,
)

# Experiment 2 results: 8 vs. 12 (ratio 1.5) — discrimination FAILS
EXP2_RESULT = LookingTimeResult(
    mean_novel_s        = 5.0,   # approximately equal; no significant effect (§3.2)
    mean_familiar_s     = 5.0,
    n_infants           = 16,
    n_preferring_novel  = 8,     # chance-level
)

# ── Two-system theory of infant number representation ─────────────────────────

@dataclass
class TwoSystemAccount:
    """Paper's theoretical conclusion linking small vs. large set processing (§4).

    Small sets (≤3): handled by object-file / object-based attention mechanism.
      - Represents individual objects, not cardinality.
      - Explains why infants track 2 vs. 3 but not 4 vs. 6 (Starkey & Cooper 1980).
      - Also explains sensitivity to continuous variables in small-number studies.

    Large sets (>3): overwhelm object tracking; ANS engages.
      - Represents cardinality of whole set (approximate).
      - Weber's Law: 1:2 ratio needed; 1:1.5 fails.
      - Predisposition shifts from individuals → set-level properties.
    """
    small_set_limit:   int   = 3     # capacity of object-based attention (§1)
    min_success_ratio: float = 2.0   # smallest ratio yielding discrimination (§4)

    def predicts_success(self, n1: int, n2: int) -> bool:
        """True when ANS hypothesis predicts discrimination will succeed."""
        exceeds_object_limit = min(n1, n2) > self.small_set_limit
        ratio_sufficient     = weber_discriminability(n1, n2) >= self.min_success_ratio
        return exceeds_object_limit and ratio_sufficient

# ── Statistical design note ───────────────────────────────────────────────────

@dataclass
class ANOVADesign:
    """2×2×3 repeated-measures ANOVA used in both experiments (§2.2, §3.2).

    Factors:
      - habituation_condition: which numerosity (e.g. 8 or 16) infant saw
      - test_trial_type: old vs. new number  ← the critical factor
      - test_trial_pair: 1st, 2nd, or 3rd pair of trials
    """
    habituation_conditions: list[str]  = field(default_factory=lambda: ["8-dot", "16-dot"])
    trial_types:            list[str]  = field(default_factory=lambda: ["old", "new"])
    trial_pairs:            list[int]  = field(default_factory=lambda: [1, 2, 3])

    def n_cells(self) -> int:
        return len(self.habituation_conditions) * len(self.trial_types) * len(self.trial_pairs)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_weber_ratio() -> None:
    # Weber's Law: discriminability depends on ratio, not absolute difference
    assert weber_discriminability(8, 16) == 2.0   # Exp. 1 — succeeds
    assert weber_discriminability(8, 12) == 1.5   # Exp. 2 — fails
    assert weber_discriminability(2, 3)  == 1.5   # small sets — succeeds (anomaly)

def test_example_display_controls() -> None:
    # Dot size is inversely scaled so total area/brightness/contour are equated
    d8  = make_habituation_display(8)
    d16 = make_habituation_display(16)
    assert d8.n_elements == 8
    assert d16.n_elements == 16
    # Larger dots for fewer elements — total area equated
    assert d8.dot_diameter_cm > d16.dot_diameter_cm

def test_example_habituation_criterion() -> None:
    # 50% decline over last 3 trials relative to first 3 that sum ≥ 12 s
    h = HabituationState()
    for t in [5.0, 4.5, 4.0]:   # baseline: sum=13.5 ≥ 12, mean=4.5
        h.add_trial(t)
    assert not h.habituated()   # only 3 trials so far; need 6 minimum
    for t in [2.0, 2.1, 2.0]:   # recent mean=2.03 ≤ 4.5×0.5=2.25 → criterion met
        h.add_trial(t)
    assert h.habituated()

def test_example_test_trial_sequence() -> None:
    # Six alternating test trials; order counterbalanced across infants
    phase = TestPhase(order=TestOrder.NEW_FIRST)
    seq   = phase.trial_sequence()
    assert len(seq) == 6
    assert seq[0] == TrialType.NEW_NUMBER
    assert seq[1] == TrialType.OLD_NUMBER

def test_example_discrimination_results() -> None:
    # Exp. 1 (8 vs. 16): succeeds; Exp. 2 (8 vs. 12): fails
    assert EXP1_RESULT.discrimination_succeeded()
    assert not EXP2_RESULT.discrimination_succeeded()
    assert EXP1_RESULT.novelty_preference_rate() == 0.75  # 12 of 16

def test_example_two_system_predictions() -> None:
    # ANS predicts success only when sets exceed object-tracking limit AND ratio ≥ 2
    account = TwoSystemAccount()
    assert     account.predicts_success(8, 16)  # large + 1:2 ratio → success
    assert not account.predicts_success(8, 12)  # large but 1:1.5 ratio → failure
    assert not account.predicts_success(2, 4)   # ratio OK but sets ≤ object limit

def test_example_anova_design() -> None:
    # 2×2×3 design yields 12 cells
    design = ANOVADesign()
    assert design.n_cells() == 12

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: exact stimulus randomization algorithm — implementation detail, not conceptual contribution
# uncovered: observer reliability / inter-rater agreement — procedural, not modeled
# uncovered: Wynn & Bloom (1999) complementary experiment replication — secondary citation, not this paper's data
# uncovered: neuroscience predictions (§4) — speculative future-work; no data in this paper
# uncovered: statistical F-values and p-values as computed quantities — trivially derived from the ANOVA design already modeled
