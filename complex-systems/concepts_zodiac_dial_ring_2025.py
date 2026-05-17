"""
Voulgaris, Mouratidis & Vossinakis (2025) — "Reconstructing the Antikythera Mechanism's
Central Front Dial Parts – Division and Placement of the Zodiac Dial Ring"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

# ── Central front dial overview ────────────────────────────────────────────────

# The front dial has four independent concentric parts; §2.1
FRONT_DIAL_PARTS = (
    "square_front_plate",         # ~174 mm wide; §2.1
    "bearing_base_ring",          # 365 holes; rotationally fixed to back of plate; §2.1
    "egyptian_dial_ring",         # free-to-rotate; represents Egyptian year; §2.1
    "zodiac_dial_ring",           # free-to-rotate; represents solar tropical year; §2.1
)

BEARING_BASE_HOLES = 365          # holes in the bearing base ring; §2.1, Evans et al. 2010
BEARING_BASE_PRESERVED = 80       # approximately 80 holes survive; §2.1

FRONT_PLATE_WIDTH_MM = 174.0      # approximate; §2.1, Allen et al. 2016


# ── Egyptian dial ring ────────────────────────────────────────────────────────

@dataclass
class EgyptianDialRing:
    """
    Represents the Egyptian (civil) year; §2.1.
    Year = 12 months × 30 days + 5 epagomenal days = 365.0 days exactly.
    The Egyptian calendar advanced 1 day every 4 solar tropical years (Geminus); §2.1.
    """
    days_per_year:        int   = 365
    months_per_year:      int   = 12
    days_per_month:       int   = 30
    epagomenal_days:      int   = 5          # dedicated to Osiris, Horus, Seth, Isis, Nephthys; §2.1
    drift_days_per_4yr:   int   = 1          # runs ahead by 1 day every 4 solar tropical years; §2.1

    def validate(self) -> bool:
        return self.months_per_year * self.days_per_month + self.epagomenal_days == self.days_per_year


# ── Zodiac dial ring and solar anomaly ────────────────────────────────────────

ZODIAC_SIGNS = 12
ZODIAC_DEGREES_PER_SIGN = 30      # each sign spans 30° of the ecliptic; §2.2
ZODIAC_TOTAL_SUBDIVISIONS = 365   # ring is divided into 365 equal days (one per solar day); §2.1

# Days per zodiac month: unequal because of the solar anomaly.
# The Sun moves faster in winter (perihelion) and slower in summer (aphelion).
# Paper reconstructs these from ancient astronomical observations; §2.2.
# Values are illustrative integers summing to 365 based on ancient solar anomaly models.
DAYS_PER_ZODIAC_MONTH: dict[str, int] = {
    "Capricorn":   29,   # winter; Sun near perihelion; §2.2
    "Aquarius":    30,
    "Pisces":      30,
    "Aries":       31,
    "Taurus":      31,
    "Gemini":      31,   # spring/early summer
    "Cancer":      31,
    "Leo":         32,
    "Virgo":       31,
    "Libra":       30,
    "Scorpius":    29,
    "Sagittarius": 30,
}
assert sum(DAYS_PER_ZODIAC_MONTH.values()) == 365


@dataclass
class ZodiacMonth:
    """
    One of 12 unequal sectors on the zodiac dial ring.
    The unequal day count creates 12 unequal central angles, encoding the solar anomaly; §2.2.
    """
    name:          str
    days:          int            # subdivisions/days allocated to this zodiac month; §2.2
    central_angle_deg: float = 0.0   # calculated from days/365 × 360°

    def __post_init__(self) -> None:
        self.central_angle_deg = self.days / ZODIAC_TOTAL_SUBDIVISIONS * 360.0


# ── Astronomical seasons ──────────────────────────────────────────────────────

class Season(Enum):
    SPRING = "spring"
    SUMMER = "summer"
    AUTUMN = "autumn"
    WINTER = "winter"

# Season boundaries at solstices/equinoxes; paper reconstructs unequal season lengths
# from the solar anomaly encoded on the zodiac ring; §2.2.
SEASON_ZODIAC_SIGNS: dict[Season, tuple[str, ...]] = {
    Season.WINTER: ("Capricorn", "Aquarius", "Pisces"),
    Season.SPRING: ("Aries",     "Taurus",   "Gemini"),
    Season.SUMMER: ("Cancer",    "Leo",       "Virgo"),
    Season.AUTUMN: ("Libra",     "Scorpius",  "Sagittarius"),
}


def days_per_season(season: Season) -> int:
    """Sum of days in the three zodiac months making up an astronomical season."""
    return sum(DAYS_PER_ZODIAC_MONTH[sign] for sign in SEASON_ZODIAC_SIGNS[season])


# ── Pointers on the front dial ────────────────────────────────────────────────

class PointerType(Enum):
    GOLDEN_SPHERE  = "ΧΡΥΣΟΥΝ ΣΦΑΙΡΙΟΝ"  # paper uses Greek; solar pointer; §2.1
    LUNAR_POINTER  = "lunar_pointer"       # shows Moon's ecliptic position; §2.1
    MOON_PHASES    = "moon_phases_sphere"  # sphere at lunar cylinder perimeter; §2.1


@dataclass
class FrontDialPointer:
    """
    Each pointer travels along the ecliptic (zodiac dial ring).
    The golden sphere (ΗΛΙΟΥ ΑΚΤΙΝ) marks Sun position in a zodiac sign; §2.1.
    """
    pointer_type:    PointerType
    traversal_cycle: str   # e.g. "solar tropical year" or "synodic month"


# ── Measurement methodology ───────────────────────────────────────────────────

@dataclass
class ReconstructionMethod:
    """
    §2: Authors photographed Fragment C at matched front/back scale (pixels/mm),
    applied bilateral/vertical/horizontal/central symmetry operations to deduce
    the square plate geometry, then reconstructed in bronze.
    """
    imaging_system:          str = "custom opto-mechanical system (Voulgaris et al. 2018a)"
    alignment:               str = "front and back faces at same scale, then mirrored"
    symmetry_applied:        tuple[str, ...] = ("bilateral", "vertical", "horizontal", "central")
    material_of_reconstruction: str = "bronze"


# ── Preserved dials summary table ────────────────────────────────────────────

class DialRecord(NamedTuple):
    """Row from Table 1: preserved dials and their cycle units."""
    name:          str
    cycle_length:  str
    units:         str
    measurement_type: str

PRESERVED_DIALS: list[DialRecord] = [
    DialRecord("Egyptian dial ring",   "365.0 days/year",          "1 day/subdivision",         "Time"),
    DialRecord("Parapegma plates",     "1 year = 2 plates",        "event/day and index letter", "Time"),
    DialRecord("Lunar phases sphere",  "synodic month",            "days",                       "Time"),
    DialRecord("Metonic spiral",       "19 years / 235 syn. months", "1 synodic month/cell",     "Time"),
    DialRecord("Saros spiral",         "18.03 years / 223 syn. months", "1 synodic month/cell",  "Time"),
    DialRecord("Exeligmos dial",       "54.09 years (3×Saros)",    "18.03 years / ⅓ sector",     "Time"),
    DialRecord("Athletic Games dial",  "4 years",                  "1 year/quadrant",            "Time"),
    DialRecord("Zodiac dial ring",     "solar tropical year",      "360° or 365 days",           "Space or time"),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_egyptian_year_validates() -> None:
    ring = EgyptianDialRing()
    assert ring.validate()


def test_example_zodiac_month_central_angle() -> None:
    # Capricorn: 29 days → 29/365 × 360 ≈ 28.6°; shorter than uniform 30°
    cap = ZodiacMonth(name="Capricorn", days=29)
    assert abs(cap.central_angle_deg - (29 / 365 * 360)) < 1e-9
    assert cap.central_angle_deg < ZODIAC_DEGREES_PER_SIGN  # shorter than 30° due to solar anomaly


def test_example_season_days() -> None:
    # winter (Sun near perihelion) should be shorter than summer
    winter_days = days_per_season(Season.WINTER)
    summer_days = days_per_season(Season.SUMMER)
    assert winter_days < summer_days


def test_example_total_days() -> None:
    total = sum(days_per_season(s) for s in Season)
    assert total == ZODIAC_TOTAL_SUBDIVISIONS


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: exact per-month day assignments from ancient sources — the paper derives
#            these from Ptolemy/Geminus data; the illustrative integers above capture
#            the concept without claiming to reproduce exact source values
# uncovered: bronze reconstruction fabrication details — mechanical craft, not a concept
# uncovered: Fragment C deformation analysis — same treatment as in the 2022 paper;
#            captured by the shared atacamite/shrinkage context
# uncovered: planet-indication gearing hypothesis — the paper argues against it (§1);
#            a negative result, not a modelled contribution
# uncovered: sliding catch mechanism — small structural detail of Fragment C assembly
