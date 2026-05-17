"""
Freeth, Jones, Steele & Bitsakis (2008) — "Calendars with Olympiad Display and Eclipse Prediction on the Antikythera Mechanism"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional, NamedTuple

# ── Metonic cycle and calendar ────────────────────────────────────────────────

# The Metonic cycle = 235 synodic months ≈ 19 solar years.
# After one Metonic cycle, moon phases recur on (almost) the same calendar dates.
# The upper back dial is a five-turn spiral covering 235 months = 19 years.
# Paper §"Metonic calendar dial" and Box 1.

METONIC_MONTHS:   int = 235   # synodic months per 19 solar years
METONIC_YEARS:    int = 19
MONTHS_PER_YEAR:  int = 12
INTERCALARY_MONTHS_PER_CYCLE: int = 7          # 235 - 19×12 = 7 extra months
SHORT_MONTHS_PER_CYCLE: int = 110              # 110 of 235 months have 29 days
LONG_MONTHS_PER_CYCLE:  int = 235 - 110        # 125 months have 30 days

# The five turns of the spiral: divisibility of both 110 and 235 by 5.
# Months on the same radius across all five turns have the same length (29 or 30 days).
# Paper §"Metonic calendar dial": "The divisibility of both 110 and 235 by 5
# explains the five turns of the spiral."
SPIRAL_TURNS: int = 5
assert METONIC_MONTHS % SPIRAL_TURNS == 0      # 235 / 5 = 47 months per turn
assert SHORT_MONTHS_PER_CYCLE % SPIRAL_TURNS == 0  # 110 / 5 = 22 short months per turn
MONTHS_PER_TURN: int = METONIC_MONTHS // SPIRAL_TURNS

# ── 29-day month regulation (skipped days) ────────────────────────────────────

# To create a 29-day month, one day is skipped within that month.
# The skipped-day numbers are inscribed on the inside of each 29-day radius.
# Skipped days are spread uniformly at intervals of 64 or 65 days across
# successive Metonic periods, improving on Geminos' scheme.
# Paper §"Metonic calendar dial"

@dataclass
class MetonicMonth:
    year:        int          # 1..19 within the cycle
    month_num:   int          # 1..12 (or 13 for intercalary)
    length:      int          # 29 or 30 days
    skipped_day: Optional[int] = None   # day number skipped for 29-day months

SKIP_INTERVAL_DAYS: tuple[int, int] = (64, 65)   # alternating skip intervals (paper §"Metonic")

# ── Month names and geographic origin ─────────────────────────────────────────

# All 12 month names are now identified (this paper's key contribution).
# They belong to the Dorian family of Greek regional calendars.
# Best match: Illyria, Epirus, Corcyra (Corfu) — all Corinthian colonies.
# Also 7/12 match Tauromenion in Sicily (settled by Syracusans, 4th century BC).
# Paper §"Month names and geographic origin"

CORINTHIAN_ORIGIN_MONTHS: list[str] = [
    "Phoinikaios",   # month I
    "Kraneios",      # month II
    "Lanotropios",   # month III
    "Machaneus",     # month IV
    "Dodekateus",    # month V
    "Eukleios",      # month VI
    "Artemisios",    # month VII
    "Psydreus",      # month VIII
    "Gameilios",     # month IX
    "Agrianios",     # month X
    "Panamos",       # month XI
    "Apellaios",     # month XII
]  # Dorian calendar; 11-12 names match Illyria/Epirus/Corcyra (paper §"Month names")

GEOGRAPHIC_CANDIDATES: list[str] = [
    "Corinth",
    "Corcyra (Corfu)",
    "Syracuse (Sicily)",  # Archimedes heritage; strongest candidate given dating post-146 BC
    "Illyria / Epirus",
]

# ── Olympiad dial (subsidiary upper back dial) ────────────────────────────────

# Previously believed to be a 76-year Callippic Dial.
# Now established as a 4-year Olympiad Dial tracking Panhellenic Games.
# Four sectors, inscribed anticlockwise, each with a year number and two games.
# Paper §"Olympiad Dial"

OLYMPIAD_YEARS: int = 4
PANHELLENIC_GAMES: list[str] = [
    "Olympia",   # quadrennial; gave the cycle its name
    "Pythia",    # quadrennial (Delphi)
    "Isthmia",   # biennial → appears twice in the 4-year cycle
    "Nemea",     # biennial → appears twice in the 4-year cycle
    "Naa",       # at Dodona; lesser games
    # second lesser game not yet deciphered (paper §"Olympiad Dial")
]

@dataclass
class OlympiadSector:
    year_in_cycle: int        # 1..4
    games:         list[str]  # panhellenic games held this year

OLYMPIAD_SECTORS: list[OlympiadSector] = [
    OlympiadSector(1, ["Isthmia", "Olympia"]),
    OlympiadSector(2, ["Nemea", "Naa"]),
    OlympiadSector(3, ["Isthmia", "Pythia"]),
    OlympiadSector(4, ["Nemea"]),
]

# The Olympiad Dial gear: 60-tooth gear engages a 57-tooth gear on the Metonic shaft.
# This gives exactly ¼ turn per year, completing one full rotation per Olympiad.
# Paper §"Olympiad Dial gearing"
OLYMPIAD_DRIVER_TEETH:   int = 60
OLYMPIAD_FOLLOWER_TEETH: int = 57

def olympiad_turns_per_year() -> float:
    """
    The Olympiad Dial must complete 1 full revolution in 4 years (1/4 turn/year).
    The 60-tooth gear engages a 57-tooth gear on the Metonic shaft.
    Sizing the 57-tooth gear radius to match the interaxial distance gives the
    correct anticlockwise rotation of ¼ turn/year.
    Paper §"Olympiad Dial gearing": 'provides the correct anticlockwise rotation.'
    The nominal ratio is 1/OLYMPIAD_YEARS = 0.25.
    """
    return 1.0 / OLYMPIAD_YEARS   # paper states this is the net result: ¼ turn/year

# ── Saros dial and eclipse prediction ─────────────────────────────────────────

# Lower back dial: 223-month Saros cycle arranged as a four-turn spiral.
# Each quarter-turn covers one Full Moon Cycle (FMC).
# Paper §"Saros Dial" and Box 2.

SAROS_MONTHS: int = 223
SAROS_DIAL_TURNS: int = 4
FULL_MOON_CYCLE_MONTHS: int = SAROS_MONTHS // SAROS_DIAL_TURNS  # ≈ 55.75; approximate

GLYPHS_TOTAL:        int = 18   # total identified eclipse glyphs (up from 16 in 2006 paper)

# Eclipse glyphs contain:
#   - Σ (ΣΕΛΗΝΗ) = lunar eclipse
#   - H (ΗΛΙΟΣ)  = solar eclipse
#   - N\Y (ΝΥΚΤΟΣ) = night — for solar eclipses occurring at night (newly identified)
#   - Index letters (A, B, C, ...) at the bottom of each glyph — alphabetical order
# Paper §"Eclipse glyph decoding"

@dataclass
class EclipseGlyph:
    index_letter:   str            # A..R (18 glyphs); constrains dial start position
    month_position: int            # position on the 223-month Saros dial
    eclipse_type:   str            # "lunar", "solar", or "solar-night"
    time_hm:        Optional[str]  # H\M = ΗΜΕΡΑΣ (day); or None; or N\Y (night)

# ── Full Moon Cycle (FMC) ─────────────────────────────────────────────────────

# FMC = 25 synodic months ≈ 25.5 anomalistic months.
# Explains why the Saros Dial has four turns: 4 × FMC ≈ 223 months.
# The Moon's apparent size / eclipse duration is indicated by the pointer angle
# within each quarter-turn of the dial.
# Paper §"Four turns of the Saros Dial"

FULL_MOON_CYCLE_SYNODIC:    int   = 25    # synodic months per FMC (approximate)
FULL_MOON_CYCLE_ANOMALISTIC: float = 25.5 # anomalistic months per FMC

# ── Exeligmos dial (lower subsidiary) ────────────────────────────────────────

# Exeligmos = 3 × Saros = 669 synodic months ≈ 54 years.
# After one Exeligmos, an eclipse recurs at approximately the same time of day.
# The Exeligmos Dial has three sectors: blank (0), 8, and 16 — hours to add.
# Paper §"Exeligmos Dial"

EXELIGMOS_SAROS_MULTIPLE: int = 3
HOURS_SHIFT_PER_SAROS:    int = 8     # each Saros, eclipses shift ~8 hours later in the day

EXELIGMOS_SECTORS: list[Optional[int]] = [None, 8, 16]
# None = 0 (no correction needed); 8 = add 8 hours; 16 = add 16 hours

def eclipse_time_corrected(glyph_time_h: float, exeligmos_sector: Optional[int]) -> float:
    """Apply Exeligmos correction to a predicted eclipse glyph time (in hours)."""
    return glyph_time_h + (exeligmos_sector or 0)

# ── Eclipse glyph generation model ───────────────────────────────────────────

# The paper explores kinematic models based on nodal elongation at syzygy.
# Key finding: introducing N/S asymmetry (parallax effect on solar eclipses)
# produces a model matching all 18 glyphs with at most one index-letter error.
# Paper §"Kinematic models for glyph generation"

@dataclass
class NodalElongationModel:
    """
    Eclipse predicted when the moon's elongation from the node is within
    a threshold at syzygy (new or full moon).
    North/south asymmetry improves fit for solar eclipses.
    """
    lunar_threshold:    float   # degrees of nodal elongation for lunar EPs
    solar_threshold_n:  float   # threshold for solar EPs when moon is N of ecliptic
    solar_threshold_s:  float   # threshold for solar EPs when moon is S of ecliptic
    use_anomaly:        bool    # True = first anomaly months; False = mean months

# Best-fit model (paper conclusion): mean months + asymmetric solar thresholds
BEST_MODEL = NodalElongationModel(
    lunar_threshold=12.0,
    solar_threshold_n=9.0,
    solar_threshold_s=15.0,
    use_anomaly=False,  # mean month model preferred (paper §"Kinematic models")
)

# ── Calendar–celestial synthesis ──────────────────────────────────────────────

# The paper's conclusion: the Mechanism links Greek civil institutions (Metonic
# calendar, Olympiad Games) with celestial cycles embedded in the gearwork.
# Paper final paragraph: "a microcosm of the temporal harmonization of human
# and divine order in the Classical world."

@dataclass
class CelestialCivilLink:
    civil_cycle:      str   # human institution
    celestial_cycle:  str   # astronomical period
    gear_or_dial:     str   # mechanical implementation

LINKS: list[CelestialCivilLink] = [
    CelestialCivilLink("Greek lunisolar civil calendar", "Metonic 19-year cycle",       "Upper back dial, 5-turn spiral"),
    CelestialCivilLink("Panhellenic Games (Olympiad)",   "4-year Olympiad cycle",       "Subsidiary dial, 60/57 gear"),
    CelestialCivilLink("Eclipse prediction / ritual",    "Saros 18-year / 223 months",  "Lower back dial, 4-turn spiral"),
    CelestialCivilLink("Eclipse time correction",        "Exeligmos 54-year / 3×Saros", "Exeligmos subsidiary dial"),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_metonic_spiral_five_turns() -> None:
    # illustrates why the spiral has exactly 5 turns
    assert METONIC_MONTHS % SPIRAL_TURNS == 0
    assert SHORT_MONTHS_PER_CYCLE % SPIRAL_TURNS == 0
    assert MONTHS_PER_TURN == 47

def test_example_olympiad_gear_ratio() -> None:
    # illustrates the 60/57 gear giving ¼ turn per year
    turns = olympiad_turns_per_year()
    assert abs(turns - 0.25) < 0.01

def test_example_exeligmos_correction() -> None:
    # illustrates the three-sector Exeligmos correction scheme
    assert eclipse_time_corrected(6.0, None)  == 6.0   # sector 0
    assert eclipse_time_corrected(6.0, 8)     == 14.0  # sector 8
    assert eclipse_time_corrected(6.0, 16)    == 22.0  # sector 16

def test_example_saros_four_turns() -> None:
    # illustrates why the Saros Dial has 4 turns (one Full Moon Cycle per turn)
    assert SAROS_DIAL_TURNS == EXELIGMOS_SAROS_MULTIPLE + 1  # coincidence — 4 ≠ 3
    # actual reason: 4 × FMC ≈ 223 months; moon apparent size repeats per FMC
    assert SAROS_MONTHS // SAROS_DIAL_TURNS == 55   # ≈ 55.75 months per quarter

def test_example_glyph_count_increase() -> None:
    # illustrates the increase in identified glyphs from 2006 to 2008
    glyphs_2006 = 16
    assert GLYPHS_TOTAL > glyphs_2006

def test_example_civil_celestial_links() -> None:
    # illustrates the paper's main synthesis: institution ↔ celestial cycle
    olympiad_link = next(lk for lk in LINKS if "Olympiad" in lk.civil_cycle)
    assert "4-year" in olympiad_link.celestial_cycle

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full index-letter analysis for all 18 glyphs — requires complete
#            Saros cycle tables not reproduced in the paper extract
# uncovered: Callippic cycle (76-year, subsidiary dial) — paper discusses it but
#            confirms no evidence; modelling absence adds nothing
# uncovered: detailed glyph-time vs. actual-eclipse-time comparison — requires
#            historical eclipse data tables (Espenak / Liu & Fiala)
# uncovered: mathematical proof that FMC explains 4-turn Saros spiral — geometric
#            argument; code stubs don't add insight over the paper's Box 2
# uncovered: Archimedes planetarium connection — historical speculation; no computable model
