"""
Freeth et al. (2006) — "Decoding the Antikythera Mechanism"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional, NamedTuple

# ── Physical fragments ────────────────────────────────────────────────────────

# The mechanism survives as 82 fragments: seven large (A–G) and 75 smaller (1–75).
# Supplementary Notes 1 provides dimensions for all fragments.
# Paper Supplementary Notes 1 (Fragments)

LARGE_FRAGMENTS: list[str] = ["A", "B", "C", "D", "E", "F", "G"]
TOTAL_FRAGMENTS: int = 82   # 7 large + 75 smaller

@dataclass
class Fragment:
    label:              str
    area_cm2:           float   # area of largest section in cm²
    weight_g:           float   # weight in grams
    layers:             int     # discernible corrosion layers

# Fragment A is by far the largest (224 cm², 369 g, 6 layers)
FRAGMENT_A = Fragment("A", 224.209, 369.1, 6)

# ── Imaging technologies used in decoding ─────────────────────────────────────

# Two primary techniques were used to reveal hidden information:
#   1. PTM (Polynomial Texture Mapping) — surface inscription reading
#   2. Microfocus X-ray CT — internal gear structure and hidden text
# Paper §"Scientific data" and Supplementary Notes 2

@dataclass
class ImagingResult:
    technique:          str            # "PTM" or "X-ray CT"
    characters_found:   int            # inscribed characters recovered
    fragment:           str            # which fragment

# Fragment G example: Price (1974) found 180 chars; CT found 932
FRAGMENT_G_CHARACTERS_PRICE: int = 180
FRAGMENT_G_CHARACTERS_CT:    int = 932  # Supplementary Notes 2

# ── Eclipse glyphs on the Lower Back Dial (Saros dial) ────────────────────────

# 16 glyphs were observed on the Saros dial (lower back dial).
# Each glyph marks an Eclipse Possibility (EP) within the 223-month Saros cycle.
# Glyphs contain Σ (lunar eclipse, from ΣΕΛΗΝΗ) or H (solar eclipse, from ΗΛΙΟΣ).
# Some contain both (lunar & solar in the same month).
# Paper Supplementary Notes 2 (Glyphs)

EclipseType = str   # "lunar", "solar", or "lunar+solar"

@dataclass
class EclipseGlyph:
    index:          int          # glyph number on the Saros dial (e.g. 206, 218)
    month_position: int          # lunar month number around the Saros dial
    eclipse_type:   EclipseType  # "lunar", "solar", "lunar+solar"
    hour_symbol:    Optional[str] = None   # Greek letter numeral for predicted hour

# 16 glyphs observed; anchor-like symbol = omegarho = "hora" (hour)
SAROS_MONTHS: int = 223
OBSERVED_GLYPHS: int = 16    # in the 2006 paper; increased to 18 in 2008 paper

# ── Gear nomenclature and tooth counts ────────────────────────────────────────

# The gear train encodes astronomical periods as gear-tooth ratios.
# Each gear is labelled by a letter+number (e.g. b1, b2, e3, e4).
# Paper Supplementary Notes 3 (Gears)

@dataclass
class Gear:
    label:       str     # e.g. "b1", "e3", "k1"
    tooth_count: int     # estimated number of teeth
    axis:        str     # which shaft/axis this gear sits on
    notes:       str = ""

# Key gears from Supplementary Notes 3 / main paper gear train
GEARS: list[Gear] = [
    Gear("b1",  48,  "input shaft",       "drives the Saros pointer train"),
    Gear("b2",  24,  "input shaft",       "drives the solar/lunar train"),
    Gear("c1",  38,  "c axis",            ""),
    Gear("c2",  48,  "c axis",            ""),
    Gear("d1",  24,  "d axis",            ""),
    Gear("d2",  127, "d axis",            ""),  # 127 = prime; key to lunar anomaly
    Gear("e1",  38,  "e axis",            ""),
    Gear("e2",  96,  "e axis",            ""),
    Gear("e3",  223, "e3/e4 epicycle",    "Saros period numerator"),  # paper: 223 months
    Gear("e4",  188, "e3/e4 epicycle",    ""),
    Gear("k1",  50,  "k axis",            ""),
    Gear("k2",  50,  "k axis",            ""),
]

# ── Babylonian period relations encoded as gear ratios ────────────────────────

# The gear train ratios exploit simple Babylonian period relations.
# Paper Supplementary Notes 3: "The gear train ratios are explained on the basis of
# simple Babylonian period relations."

class PeriodRelation(NamedTuple):
    name:       str
    numerator:  int    # months / synodic cycles
    denominator: int   # years / sidereal cycles
    value:      float  # ratio

# Key periods embedded in the gear train
METONIC_CYCLE      = PeriodRelation("Metonic cycle",    235, 19, 235 / 19)
SAROS_PERIOD       = PeriodRelation("Saros",            223, 18, 223 / 18)
SYNODIC_MONTH_DAYS = 29.530589   # days (paper uses this implicitly)

# ── Hipparchos lunar theory via epicyclic / pin-and-slot mechanism ────────────

# The mechanism uses a pin-and-slot device equivalent to an epicyclic gear train.
# This mechanically implements Hipparchos' first anomaly of the moon (variation
# in lunar speed due to orbital eccentricity).
# Paper Supplementary Notes 3: "The equivalence of the epicyclic gearing and
# pin-and-slot mechanism to Hipparchos' theory of the moon is proved."

@dataclass
class PinAndSlotMechanism:
    """
    Two gears (e3, e4) rotate on a common axis but at slightly different rates.
    A pin on e3 fits in a slot on e4 so that e4's rotation oscillates relative to
    the mean rate — producing an output with a periodic speed variation.
    This is equivalent to Hipparchos' lunar epicycle model.
    """
    driver_teeth:   int = 223   # e3
    follower_teeth: int = 188   # e4
    pin_eccentricity: float = 0.0   # distance of pin from gear centre; determines anomaly amplitude

# ── Front and back dials ──────────────────────────────────────────────────────

# Front dial: Zodiac scale and Egyptian calendar ring.
# Upper back dial: 19-year Metonic calendar (five-turn spiral, 235 months).
# Lower back dial: 223-month Saros eclipse prediction (four-turn spiral).
# Paper main text and Supplementary Notes 2

@dataclass
class Dial:
    name:   str
    face:   str        # "front" or "back"
    turns:  int        # number of turns in the spiral (if spiral)
    period: str        # astronomical period displayed

DIALS: list[Dial] = [
    Dial("Zodiac / Egyptian calendar", "front", 1, "solar year"),
    Dial("Metonic calendar",           "back",  5, "19-year Metonic cycle (235 months)"),
    Dial("Saros eclipse dial",         "back",  4, "18-year Saros cycle (223 months)"),
]

# ── Parapegma inscription ─────────────────────────────────────────────────────

# A parapegma is an astronomical almanac — star-phase calendar listing heliacal
# risings and settings of stars. The Antikythera Mechanism has a parapegma
# inscription on the front door, keyed by letters of the Greek alphabet.
# Paper Supplementary Notes 2 (Inscriptions)

@dataclass
class ParapegmaEntry:
    letter:    str    # Greek letter keying this entry to a position on the zodiac scale
    event:     str    # e.g. "Pleiades rise heliacally" or "Arcturus sets"

# ── Dating evidence from letter-forms ────────────────────────────────────────

# Palaeographic analysis of the inscriptions dates the mechanism to ~150–100 BC.
# Paper Supplementary Notes 2 (Inscriptions / dating)

MECHANISM_DATE_BCE_RANGE: tuple[int, int] = (100, 150)   # 100–150 BC
DATING_CRITERION: str = (
    "letter forms (pi with unequal legs; sigma at angle; mu at angle) "
    "indicate second half of 2nd century BC to beginning of 1st century BC"
)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_fragment_count() -> None:
    # illustrates the physical fragmentation of the mechanism
    assert TOTAL_FRAGMENTS == len(LARGE_FRAGMENTS) + 75
    assert FRAGMENT_A.area_cm2 > 200

def test_example_glyph_count() -> None:
    # illustrates the eclipse glyph structure on the Saros dial
    assert OBSERVED_GLYPHS == 16   # 2006 paper figure; expanded to 18 in 2008
    assert SAROS_MONTHS == 223

def test_example_ct_vs_ptm_characters() -> None:
    # illustrates the dramatic improvement from CT over surface reading
    assert FRAGMENT_G_CHARACTERS_CT > FRAGMENT_G_CHARACTERS_PRICE * 5

def test_example_metonic_ratio() -> None:
    # illustrates the Metonic cycle as a gear-tooth ratio
    assert METONIC_CYCLE.numerator == 235
    assert METONIC_CYCLE.denominator == 19

def test_example_dial_structure() -> None:
    # illustrates the three-dial layout
    back_dials = [d for d in DIALS if d.face == "back"]
    assert len(back_dials) == 2
    saros_dial = next(d for d in back_dials if "Saros" in d.name)
    assert saros_dial.turns == 4

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Greek inscriptions (front door, back door, back plate) — transliterated
#            text in extracted.txt; textual content not modellable as algorithm
# uncovered: complete gear-train kinematic equations — Supplementary Notes 3 contains
#            a matrix of tooth counts; full derivation is a mechanical engineering proof
# uncovered: proof that pin-and-slot ≡ epicycle — mathematical equivalence argument;
#            code cannot add insight over the paper's geometric proof
# uncovered: eclipse glyph matching against 400–1 BC eclipse data — requires full
#            historical eclipse catalogue not included in the paper extract
# uncovered: fragment reconstruction from CT scans — image analysis; no algorithmic
#            structure computable from paper text alone
