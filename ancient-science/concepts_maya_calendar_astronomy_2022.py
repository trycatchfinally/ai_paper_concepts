"""
Aldana (2022) — "Maya Calendar and Mesoamerican Astronomy"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

# ── The 260 Day Count (tzolk'in / chol qiij) ──────────────────────────────────

# The oldest and most durable calendric device in Mesoamerica.
# Combines 13 numbers × 20 Day Signs = 260 unique combinations.
# Origins ca. 650 BCE; still used in highland Mayan communities.
# Paper §"The 260 Day Count"

DAY_SIGNS: list[str] = [
    "Imix", "Ik'", "Ak'bal", "K'an", "Chikchan", "Kimi",
    "Manik", "Lamat", "Muluk", "Ok", "Chuwen", "Eb", "Ben",
    "Ix", "Men", "Kib", "Kaban", "Etz'nab", "Kawak", "Ajaw",
]  # Yucatec Mayan names; 20 signs total (paper §"The 260 Day Count")

TRECENA_NUMBERS: list[int] = list(range(1, 14))   # 1..13

TZOLKIN_LENGTH: int = len(DAY_SIGNS) * len(TRECENA_NUMBERS)  # 260 days

class TzolkinDate(NamedTuple):
    number:   int   # 1..13 (trecena number)
    day_sign: str   # one of DAY_SIGNS

def tzolkin_sequence(start_number: int = 1, start_sign: str = "Imix") -> list[TzolkinDate]:
    """
    Generate the full 260-day tzolk'in cycle from a given starting date.
    Paper §"The 260 Day Count": 'the count works by cycling through each part
    of the count with each passing day to generate 260 different combinations.'
    """
    sign_idx  = DAY_SIGNS.index(start_sign)
    num_idx   = TRECENA_NUMBERS.index(start_number)
    result: list[TzolkinDate] = []
    for i in range(TZOLKIN_LENGTH):
        result.append(TzolkinDate(
            number=TRECENA_NUMBERS[(num_idx + i) % 13],
            day_sign=DAY_SIGNS[(sign_idx + i) % 20],
        ))
    return result

# ── The 365-day Haab (solar year) ─────────────────────────────────────────────

# 18 named months of 20 days each + 5 "wayeb" days = 365 days.
# The Haab does not contain leap days; it drifts ~0.25 days/year vs. the solar year.
# Paper references Haab in context of the Calendar Round.

HAAB_MONTHS: list[str] = [
    "Pop", "Wo", "Sip", "Sotz'", "Sek", "Xul", "Yaxk'in", "Mol",
    "Ch'en", "Yax", "Sak", "Keh", "Mak", "K'ank'in", "Muwan", "Pax",
    "K'ayab", "Kumk'u",
]  # 18 months × 20 days = 360 days
WAYEB_DAYS: int = 5          # 5 unnamed/unlucky intercalary days
HAAB_LENGTH: int = 360 + WAYEB_DAYS  # 365

class HaabDate(NamedTuple):
    day:   int   # 0..19 within the month (0-based Mayan convention)
    month: str   # one of HAAB_MONTHS, or "Wayeb"

# ── Calendar Round ────────────────────────────────────────────────────────────

# The Calendar Round is the 18,980-day (≈52-year) cycle where the tzolk'in and
# Haab realign. A Calendar Round date uniquely identifies a day within any
# 52-year span — a fundamental unit of Mayan historical reckoning.
# Paper §"Formative Period" (Calendar Round dates on stelae)

def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a

CALENDAR_ROUND_LENGTH: int = (TZOLKIN_LENGTH * HAAB_LENGTH) // _gcd(TZOLKIN_LENGTH, HAAB_LENGTH)  # 18980 ≈ 52 solar years

# ── Long Count ────────────────────────────────────────────────────────────────

# The Long Count is a linear count of days from a mythological starting point
# (typically correlated to 3114 BCE). It enables historical dates beyond 52 years.
# Forstemann cracked the Long Count in the late 19th century to find Venus periods
# in the Dresden Codex. Paper §"Historiography"

@dataclass
class LongCount:
    bak_tun:  int = 0   # 1 bak'tun = 400 tuns = 144,000 days
    k_atun:   int = 0   # 1 k'atun  = 20  tuns = 7,200   days
    tun:      int = 0   # 1 tun     = 18  uinals = 360   days
    uinal:    int = 0   # 1 uinal   = 20  k'ins  = 20    days
    k_in:     int = 0   # 1 k'in    = 1 day

    def to_days(self) -> int:
        """Convert Long Count to total day count from the mythological base date."""
        return (self.bak_tun * 144000 + self.k_atun * 7200
                + self.tun * 360 + self.uinal * 20 + self.k_in)

# ── Political phases of astronomical application ──────────────────────────────

# The paper organises Mayan astronomical use around three political phases
# (paper §"A Brief History of Maya Time"):
#   i)  Alliance (Formative period, ~2000 BCE – 200 CE)
#   ii) Ajawlel / lordship (Classic period, ~200 – 900 CE)
#   iii) Professionalism (Postclassic period, ~900 – 1500 CE)

@dataclass
class AstronomyPhase:
    name:        str
    period:      str
    political_function: str

PHASES: list[AstronomyPhase] = [
    AstronomyPhase(
        "alliance",
        "Formative ~2000 BCE – 200 CE",
        "stabilise trade-network stations; shared ritual calendar legitimates alliances",
    ),
    AstronomyPhase(
        "ajawlel",   # paper: "ajawlel" = Maya term for lordship/rulership
        "Classic ~200 – 900 CE",
        "dynastic legitimation; war timing; ruler genealogy recorded with calendar dates",
    ),
    AstronomyPhase(
        "professionalism",
        "Postclassic ~900 – 1500 CE",
        "specialised astronomer-scribes; Dresden Codex Venus and eclipse tables",
    ),
]

# ── Dresden Codex Venus table ─────────────────────────────────────────────────

# The Dresden Codex is one of three surviving Mayan books (codices).
# Its Venus table tracks the 584-day synodic period of Venus across 5 cycles = 2,920 days.
# Forstemann used the Long Count to identify this table (paper §"Historiography").

VENUS_SYNODIC_DAYS: int = 584          # synodic period of Venus (approximate)
VENUS_TABLE_CYCLES: int = 5            # Dresden Codex tracks 5 Venus synodic periods
VENUS_TABLE_DAYS: int = VENUS_SYNODIC_DAYS * VENUS_TABLE_CYCLES   # 2,920 days

# 2,920 = 8 × 365 (haab years) = 5 × 584 (Venus synodic periods) — the key resonance
VENUS_HAAB_RESONANCE: bool = (VENUS_TABLE_DAYS == 8 * HAAB_LENGTH)

# ── Hieroglyphic writing and decipherment context ─────────────────────────────

# By the late 1990s, epigraphers deciphered >90% of Classic period hieroglyphs,
# revealing that astronomical inscriptions are fewer than previously assumed —
# most texts are historical, genealogical, or political.
# Paper §"A Brief History of Maya Time" (final section)

@dataclass
class DeciphermentTimeline:
    event:     str
    approx_ce: int

DECIPHERMENT_MILESTONES: list[DeciphermentTimeline] = [
    DeciphermentTimeline("Forstemann cracks Long Count; finds Venus table in Dresden Codex", 1880),
    DeciphermentTimeline("Proskouriakoff shows calendar patterns fit historical, not astronomical, events", 1960),
    DeciphermentTimeline("Linguists demonstrate phonetic+logographic writing system", 1970),
    DeciphermentTimeline(">90% of hieroglyphs deciphered; historical readings dominate", 2000),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_tzolkin_cycle_length() -> None:
    # illustrates the 260-day cycle mechanics
    seq = tzolkin_sequence(1, "Imix")
    assert len(seq) == TZOLKIN_LENGTH == 260
    assert seq[0]  == TzolkinDate(1, "Imix")
    assert seq[259] == TzolkinDate(13, "Ajaw")   # last day before reset

def test_example_calendar_round_lcm() -> None:
    # illustrates that the Calendar Round is lcm(260, 365) = 18,980 days ≈ 52 years
    assert CALENDAR_ROUND_LENGTH == 18980
    assert CALENDAR_ROUND_LENGTH % TZOLKIN_LENGTH == 0
    assert CALENDAR_ROUND_LENGTH % HAAB_LENGTH == 0

def test_example_venus_resonance() -> None:
    # illustrates the Venus table resonance between synodic and solar years
    assert VENUS_HAAB_RESONANCE  # 5 × 584 = 8 × 365

def test_example_long_count_conversion() -> None:
    # illustrates Long Count positional arithmetic
    lc = LongCount(bak_tun=9, k_atun=15, tun=12, uinal=2, k_in=2)
    assert lc.to_days() == 9*144000 + 15*7200 + 12*360 + 2*20 + 2

def test_example_political_phases() -> None:
    # illustrates the three-phase framework
    assert len(PHASES) == 3
    assert PHASES[0].name == "alliance"

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific stelae inscription readings — text-critical analysis; no
#            computable structure beyond the date types already modelled
# uncovered: Postclassic eclipse tables in Dresden Codex — paper treats them as
#            context; detailed structure belongs to a dedicated codex study
# uncovered: Olmec calendar origins and iconographic continuity — primarily
#            archaeological argument; no computable model
# uncovered: Books of Chilam Balam and colonial-period calendar persistence —
#            text corpus; no algorithmic structure to model
# uncovered: mathematical proofs for Venus table resonances — integer arithmetic
#            captured in VENUS_HAAB_RESONANCE; proof is trivial, not load-bearing
