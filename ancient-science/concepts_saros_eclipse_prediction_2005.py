"""
Brack-Bernsen & Steele (2005) — "Eclipse Prediction and the Length of the Saros in Babylonian Astronomy"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

# ── Saros cycle fundamentals ──────────────────────────────────────────────────

SAROS_SYNODIC_MONTHS: int = 223
# paper §1: the Saros cycle (SC) = 223 synodic months

ECLIPSE_POSSIBILITY_INTERVAL_LONG:  int = 6   # months; most EPs
ECLIPSE_POSSIBILITY_INTERVAL_SHORT: int = 5   # months; 5 per Saros

def saros_ep_distribution() -> tuple[int, int]:
    """
    Solve 6a + 5b = 223 for EPs (eclipse possibilities) within one Saros.
    Paper §1: a = 33 long intervals, b = 5 short intervals → 38 EPs total.
    """
    # 6a + 5b = 223, a + b = 38 → a = 33, b = 5
    b = 5
    a = (SAROS_SYNODIC_MONTHS - ECLIPSE_POSSIBILITY_INTERVAL_SHORT * b) // ECLIPSE_POSSIBILITY_INTERVAL_LONG
    return a, b          # (33, 5)

LONG_INTERVALS, SHORT_INTERVALS = saros_ep_distribution()
ECLIPSE_POSSIBILITIES_PER_SAROS: int = LONG_INTERVALS + SHORT_INTERVALS   # 38

# ── Eclipse possibility groups ────────────────────────────────────────────────

@dataclass
class SarosGroup:
    """
    Five short intervals distributed as evenly as possible yield five groups.
    Each group starts with a 5-month interval; remainder are 6-month.
    Paper §1: groups of 8, 7, 8, 7, 8 EPs.
    """
    index: int           # 1–5
    size:  int           # number of EPs in this group
    starts_with_short: bool = True  # first EP in each group follows a 5-month gap

EP_GROUPS: list[SarosGroup] = [
    SarosGroup(1, 8),
    SarosGroup(2, 7),
    SarosGroup(3, 8),
    SarosGroup(4, 7),
    SarosGroup(5, 8),
]

def total_ep_check() -> bool:
    return sum(g.size for g in EP_GROUPS) == ECLIPSE_POSSIBILITIES_PER_SAROS

# ── Saros matrix ──────────────────────────────────────────────────────────────

class SarosMatrix(NamedTuple):
    """
    EPs arranged as rows × columns; each column is one Saros later than the previous.
    Paper §1: 38 EPs × n Saroi → forward prediction by reading across a column.
    Tablet covering 24 Saroi (747 BC – 315 BC) cited in paper.
    """
    rows:    int = ECLIPSE_POSSIBILITIES_PER_SAROS  # 38 EP rows
    columns: int = 24                               # 24 Saroi on the large compilation

def predict_ep_date(base_date_jd: float,
                    saros_count: int,
                    saros_length_days: float) -> float:
    """
    Add `saros_count` complete Saroi to a known eclipse date to predict the next.
    Paper §1: Saros prediction = observed date + n × SC length.
    """
    return base_date_jd + saros_count * saros_length_days

# ── Saros length variation ────────────────────────────────────────────────────

SAROS_LENGTH_MIN_US:   float = 1.583   # paper: ~1,35 uš excess over whole days
SAROS_LENGTH_MAX_US:   float = 2.25    # paper: ~2,15 uš  (1 uš = 4 minutes)
SAROS_LENGTH_MIN_HOURS: float = 6.0    # paper abstract: ~6 hours excess
SAROS_LENGTH_MAX_HOURS: float = 9.0    # paper abstract: ~9 hours excess

# The variation arises from solar and lunar anomaly (position in anomalistic cycle).
# Paper's main contribution: two Babylonian functions model this variation.

# ── BM 45861 zigzag function ──────────────────────────────────────────────────

@dataclass
class ZigzagFunction:
    """
    Simple zigzag (linear zig-zag) function used to model a quasi-periodic quantity.
    Tablet BM 45861 presents a zigzag for Saros length with period = 18 years.
    Paper §§3-4.
    """
    period_years:  float       # oscillation period
    minimum:       float       # minimum value of the function
    maximum:       float       # maximum value of the function
    unit:          str         # "us" (uš) or "hours"

    def amplitude(self) -> float:
        return (self.maximum - self.minimum) / 2.0

    def mean(self) -> float:
        return (self.maximum + self.minimum) / 2.0

BM45861_ZIGZAG: ZigzagFunction = ZigzagFunction(
    period_years=18.0,
    minimum=SAROS_LENGTH_MIN_US,
    maximum=SAROS_LENGTH_MAX_US,
    unit="us",
)

# ── TU 11 month-dependent function ────────────────────────────────────────────

@dataclass
class MonthDependentFunction:
    """
    Procedure text TU 11 provides rules to compute Saros length from the
    calendar month of the eclipse.  Paper §5: this function varies with month
    of the year rather than with a fixed 18-year period directly.
    """
    source_tablet: str = "TU 11"
    basis:         str = "calendar month of eclipse possibility"
    period_months: float = 12.0  # approximate annual periodicity in the rules
    note:          str   = "shown by paper to be closely related to BM 45861 zigzag"

TU11_FUNCTION: MonthDependentFunction = MonthDependentFunction()

# ── Relating the two functions ────────────────────────────────────────────────

def functions_are_related(zigzag: ZigzagFunction,
                           monthly: MonthDependentFunction) -> bool:
    """
    Paper §6 conclusion: both functions model nature well and are closely related.
    The TU 11 month-based rules produce values consistent with the BM 45861 zigzag.
    This is a stub — the detailed algebraic equivalence is shown in the paper's tables.
    """
    return zigzag.period_years == 18.0 and monthly.period_months == 12.0

# ── Eclipse time prediction mechanism ────────────────────────────────────────

class TimeReference(str, Enum):
    SYZYGY_TIME   = "syzygy"       # mathematical astronomy gives time of conjunction
    ECLIPSE_BEGIN = "eclipse_begin" # observed/recorded moment of first contact

@dataclass
class EclipsePrediction:
    """
    Paper §1: predicted eclipse time = previous observed time of eclipse start
    + Saros length.  Using 'begin' time (not syzygy) removes need for a
    separate duration correction function.
    """
    previous_eclipse_jd:    float
    saros_length_days:       float
    time_reference:          TimeReference = TimeReference.ECLIPSE_BEGIN

    def predicted_time_jd(self) -> float:
        return self.previous_eclipse_jd + self.saros_length_days

# ── Historical dating ─────────────────────────────────────────────────────────

@dataclass
class TabletEvidence:
    """Links a cuneiform tablet to the period it attests for Saros scheme use."""
    tablet_id:  str
    attests_by: int    # latest possible BC date for scheme being in use
    description: str

HISTORICAL_ATTESTATIONS: list[TabletEvidence] = [
    TabletEvidence(
        "LBAT *1420",
        575,
        "eclipses 604–576 BC with EPs interleaved; exact Saros-scheme distribution",
    ),
    TabletEvidence(
        "large 24-Saros compilation (3 tablets)",
        575,
        "covers 747–315 BC; reconstructed by Steele 2000a; predictions for all EPs",
    ),
]

SCHEME_IN_USE_BY_BC: int = 575   # paper §1: certainly by ~575 BC; possibly earlier

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ep_distribution() -> None:
    # 6a + 5b = 223 → a=33, b=5
    a, b = saros_ep_distribution()
    assert a == 33
    assert b == 5
    assert 6*a + 5*b == SAROS_SYNODIC_MONTHS

def test_example_total_eps() -> None:
    assert ECLIPSE_POSSIBILITIES_PER_SAROS == 38
    assert total_ep_check()

def test_example_group_sizes() -> None:
    # Groups 1,3,5 have 8 EPs; groups 2,4 have 7
    sizes = [g.size for g in EP_GROUPS]
    assert sizes == [8, 7, 8, 7, 8]
    assert sum(sizes) == 38

def test_example_saros_length_range() -> None:
    # Saros length excess: 6–9 hours
    assert SAROS_LENGTH_MIN_HOURS == 6.0
    assert SAROS_LENGTH_MAX_HOURS == 9.0

def test_example_zigzag_mean() -> None:
    # Mean of the zigzag ≈ 1.9 uš
    mean = BM45861_ZIGZAG.mean()
    assert 1.8 < mean < 2.0

def test_example_functions_related() -> None:
    assert functions_are_related(BM45861_ZIGZAG, TU11_FUNCTION)

def test_example_prediction_adds_saros() -> None:
    pred = EclipsePrediction(previous_eclipse_jd=1000.0, saros_length_days=6585.321)
    assert abs(pred.predicted_time_jd() - 7585.321) < 0.001

def test_example_historical_dating() -> None:
    # Both tablets attest scheme in use by at least 575 BC
    for t in HISTORICAL_ATTESTATIONS:
        assert t.attests_by <= SCHEME_IN_USE_BY_BC

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: detailed numerical tables from BM 45861 — cuneiform number lists;
#            their reproduction as Python arrays adds no structural insight
# uncovered: full TU 11 rule set — procedure text with month-by-month entries;
#            stub is sufficient to capture the concept
# uncovered: solar/lunar anomaly cycles underlying length variation — requires
#            full Babylonian System A/B arithmetic astronomy; outside paper's scope
# uncovered: so-called "Text S" eclipse duration column — single text, mentioned
#            briefly as a possible exception; not the paper's main subject
