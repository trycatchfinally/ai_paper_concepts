"""
Brack-Bernsen (2020) — "Babylonian astronomy: a new understanding of column Phi"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

# ── Sexagesimal arithmetic (Babylonian base-60) ───────────────────────────────

# Babylonians used a positional base-60 (sexagesimal) system.
# Neugebauer convention: digits separated by "," and ";" separates units from fractions.
# e.g. 2.13;20  =  2*60 + 13 + 20/60  =  133.333...
# Paper §1 "Preliminaries"

def from_sexagesimal(s: str) -> float:
    """Parse Neugebauer sexagesimal notation like '2,13;20' into a float."""
    integer_part, _, fractional_str = s.partition(";")
    digits = [int(d) for d in integer_part.split(",")]
    value: float = sum(d * (60 ** (len(digits) - 1 - i)) for i, d in enumerate(digits))
    if fractional_str:
        frac_digits = [int(d) for d in fractional_str.split(",")]
        value += sum(d / (60 ** (i + 1)) for i, d in enumerate(frac_digits))
    return value

# Time unit conversions (§1 "Preliminaries")
# 1 UŠ = 4 minutes of clock time; 1 beru = 30 UŠ = 2 hours
US_PER_BERU: int = 30
NINDA_PER_US: int = 60
MINUTES_PER_US: int = 4

# ── Babylonian lunisolar calendar ─────────────────────────────────────────────

# Month begins at first visibility of the crescent after new moon.
# 12 months/year; intercalary 13th month inserted ~every 3 years to keep
# month I (Nisanu) near the spring equinox.
# Paper §1 "Babylonian lunisolar calendar"

MONTHS_PER_YEAR: int = 12
INTERCALARY_CYCLE_YEARS: int = 3     # approximate; exact: 7 intercalary months per 19 years

class BabylonianMonth(NamedTuple):
    number: int         # I=1 through XII=12
    day_length_us: float   # duration of daylight at full moon day (day 15), in UŠ
    night_length_us: float # duration of night at full moon day (day 15), in UŠ

# Schematic day/night lengths from EAE tables C and D; all values in UŠ (§1, Table 1)
# The zigzag pattern: increases from III (longest day) back to XII (equinox)
SCHEMATIC_MONTHS: list[BabylonianMonth] = [
    BabylonianMonth(1,  from_sexagesimal("3,20"),  from_sexagesimal("2,40")),   # I
    BabylonianMonth(2,  from_sexagesimal("3,40"),  from_sexagesimal("2,20")),   # II
    BabylonianMonth(3,  from_sexagesimal("4,00"),  from_sexagesimal("2,00")),   # III  (summer solstice)
    BabylonianMonth(4,  from_sexagesimal("3,40"),  from_sexagesimal("2,20")),   # IV
    BabylonianMonth(5,  from_sexagesimal("3,20"),  from_sexagesimal("2,40")),   # V
    BabylonianMonth(6,  from_sexagesimal("3,00"),  from_sexagesimal("3,00")),   # VI   (equinox)
    BabylonianMonth(7,  from_sexagesimal("2,40"),  from_sexagesimal("3,20")),   # VII
    BabylonianMonth(8,  from_sexagesimal("2,20"),  from_sexagesimal("3,40")),   # VIII
    BabylonianMonth(9,  from_sexagesimal("2,00"),  from_sexagesimal("4,00")),   # IX   (winter solstice)
    BabylonianMonth(10, from_sexagesimal("2,20"),  from_sexagesimal("3,40")),   # X
    BabylonianMonth(11, from_sexagesimal("2,40"),  from_sexagesimal("3,20")),   # XI
    BabylonianMonth(12, from_sexagesimal("3,00"),  from_sexagesimal("3,00")),   # XII  (equinox)
]

# ── Linear zigzag functions ───────────────────────────────────────────────────

# Babylonian numerical tables where values increase/decrease by a constant difference
# between a minimum (m) and maximum (M). Used for day length, night length, lunar
# retardation, and column Phi. Paper §1 "linear zigzag functions"

@dataclass
class ZigzagFunction:
    minimum: float       # m — lower turning value
    maximum: float       # M — upper turning value
    difference: float    # d — step size per period

    def value_at(self, step: int) -> float:
        """Compute value at the given step by walking the zigzag from the minimum."""
        period = 2 * (self.maximum - self.minimum) / self.difference
        t = step % int(period)
        rising_steps = (self.maximum - self.minimum) / self.difference
        if t <= rising_steps:
            return self.minimum + t * self.difference
        return self.maximum - (t - rising_steps) * self.difference

# TU 11 prediction rule produces a zigzag X with min=1.40 UŠ, max=2.20 UŠ (§1, Table 1)
ECLIPSE_TIME_SHIFT_ZIGZAG = ZigzagFunction(
    minimum=from_sexagesimal("1,40"),    # 100 UŠ
    maximum=from_sexagesimal("2,20"),    # 140 UŠ
    difference=from_sexagesimal("6;40"), # derived from night-length steps
)

# ── Saros period and eclipse prediction ───────────────────────────────────────

# Saros = 223 lunar months ≈ 18 years; eclipses recur under similar conditions.
# Paper §1 "Saros" and §"TU 11 prediction rule"

SAROS_MONTHS: int = 223
SAROS_YEARS_APPROX: int = 18
EPS_PER_SAROS: int = 38        # Eclipse Possibilities (EPs) per Saros cycle
EPS_ASCENDING_NODE: int = 19   # EPs near ascending node per Saros
EPS_DESCENDING_NODE: int = 19  # EPs near descending node per Saros

@dataclass
class EclipsePossibility:
    saros_cycle: int
    ep_index: int          # 1..38 within the cycle
    babylonian_date: str   # e.g. "-746 Feb 6"
    time_shift_us: float   # predicted time shift from previous eclipse, in UŠ

# ── TU 11 prediction rule ─────────────────────────────────────────────────────

# TU 11 predicts eclipse time by computing: time_shift = 1,0 + (1/3) * night_length
# This is a "simple 18-year function" derived from schematic night lengths.
# Paper §1 "TU 11 prediction rule", §"New ideas"

def tu11_time_shift(night_length_us: float) -> float:
    """TU 11 rule: time_shift = 60 UŠ + (1/3) * night_length (in UŠ)."""
    return 60.0 + night_length_us / 3.0

# ── Lunar Four and Goal-Year method ──────────────────────────────────────────

# The "Lunar Four" are four time intervals between sunset/sunrise and
# moonrise/moonset measured around full moon and new moon.
# The Goal-Year method uses 18-year (Saros) recurrence to predict future values
# from observed ones. Paper §"Goal-Year method"

class LunarFour(NamedTuple):
    na:   float   # time from sunset to moonrise on the evening before full moon (UŠ)
    shu:  float   # time from moonset to sunrise on the morning after full moon (UŠ)
    pm:   float   # time from moonrise to sunset on the evening of full moon (UŠ)
    na2:  float   # time from sunrise to moonset on the morning before full moon (UŠ)

def lunar_four_sum(lf: LunarFour) -> float:
    """Sum of the Lunar Four — connected to column Phi in the paper's new interpretation."""
    return lf.na + lf.shu + lf.pm + lf.na2

# ── Column Phi (Φ) ───────────────────────────────────────────────────────────

# Column Phi is a numerical column in Babylonian astronomical tables (System A).
# It is closely connected to lunar velocity and the Saros duration.
# The paper's new claim: Phi ≈ sum of Lunar Four, enabling eclipse time prediction
# analogous to the TU 11 rule. Paper §"New understanding of column Phi"

@dataclass
class ColumnPhiEntry:
    year_se: int          # Seleucid Era year (year 0 SE = spring 311 BC)
    month: int            # Babylonian month number
    phi_value: float      # value of column Phi in UŠ

def phi_predicts_eclipse_time(phi: float, base_time_us: float) -> float:
    """
    New interpretation: use Phi to correct a base eclipse time prediction.
    Details are in paper §"New ideas"; exact formula is left as a stub.
    """
    return base_time_us + phi   # placeholder; paper's arithmetic derivation is complex

# ── R-S scheme ────────────────────────────────────────────────────────────────

# The paper introduces "R-S schemes" to explain the structure and development of
# column Phi. An R-S scheme connects the sum of Lunar Four over successive months
# to predict the duration of 1, 6, or 12 months. Paper §"R-S schemes"

@dataclass
class RSScheme:
    r_value: float  # "R" — sum value at one node of the scheme
    s_value: float  # "S" — sum value at another node
    month_span: int # 1, 6, or 12 — the duration predicted by this scheme

# ── Goal-Year prediction loop ─────────────────────────────────────────────────

# Goal-Year method: to predict a Lunar Four value for a target date,
# look up the observed value from 18 years (1 Saros) earlier.
# Combined with TU 11 and column Phi, this enables improved eclipse timing.
# Paper §"Combining Goal-Year and schematic astronomy"

def goal_year_predict(observed_value: float) -> float:
    """Predict next-Saros value using Goal-Year method (identity for Lunar Four)."""
    return observed_value  # exact value recurs after one Saros by definition

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sexagesimal_parsing() -> None:
    # illustrates Neugebauer sexagesimal notation used throughout the paper
    val = from_sexagesimal("2,13;20")
    assert abs(val - (2 * 60 + 13 + 20 / 60)) < 1e-9

def test_example_tu11_rule() -> None:
    # illustrates the TU 11 eclipse time-shift rule (§1 Table 1, month IX)
    night_ix = from_sexagesimal("4,00")   # 240 UŠ for month IX
    shift = tu11_time_shift(night_ix)
    expected = from_sexagesimal("2,20;00")  # 140 UŠ
    assert abs(shift - expected) < 1e-9

def test_example_zigzag_minimum() -> None:
    # illustrates the zigzag function minimum value
    assert ECLIPSE_TIME_SHIFT_ZIGZAG.minimum == from_sexagesimal("1,40")

def test_example_lunar_four_sum() -> None:
    # illustrates the Lunar Four sum concept central to the new Phi interpretation
    lf = LunarFour(na=10.0, shu=8.0, pm=12.0, na2=9.0)
    assert lunar_four_sum(lf) == 39.0

def test_example_saros_constants() -> None:
    # illustrates the Saros period structure used in eclipse prediction tables
    assert EPS_PER_SAROS == EPS_ASCENDING_NODE + EPS_DESCENDING_NODE

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full derivation of column Phi values from System A tables — requires
#            cuneiform tablet data not reproduced in the extracted text
# uncovered: detailed R-S scheme arithmetic — paper's §"R-S schemes" derivation is
#            a mathematical argument; code stubs don't add insight
# uncovered: EAE / MUL.APIN full numerical schemes — tables are large; structure is
#            captured by SCHEMATIC_MONTHS above
# uncovered: Exeligmos (3×Saros) correction — covered more fully in the 2008 Freeth paper
# uncovered: System B vs. System A distinction — beyond the scope of the paper's focus
