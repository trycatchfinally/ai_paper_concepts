"""
Laurencich-Minelli & Magli (2008) — "A calendar Quipu of the early 17th century and its relationship with the Inca astronomy"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# ── Astronomical Symbol Vocabulary ────────────────────────────────────────────

class MoonPhase(Enum):
    """
    Paper §2: the 13th pendant directory lists four lunar phase symbols.
    Each pendant begins with the new-moon symbol (mosocquilla).
    """
    NEW_MOON      = "mosocquilla"         # paper: square without color = ticcisimi quilla
    WAXING        = "pacaricquilla"       # paper: left-handed crescent
    FULL_MOON     = "pascaquilla"         # paper: white square
    WANING        = "huañucquilla"        # paper: right-handed crescent

class SolarEvent(Enum):
    """
    Paper §2: solstice and equinox markers recorded in the 13th pendant directory.
    Encoded as combined sun (yellow square = ticcisimi inti) and night (bow = ticcisimi tuta) symbols.
    """
    WINTER_SOLSTICE  = "hatuntuta"     # paper: sun covered by bow — midwinter (June, southern hemisphere)
    SUMMER_SOLSTICE  = "hatunpunchau"  # paper: sun above bow — midsummer (December)
    EQUINOX          = "pitucuni"      # paper: sun knotted with bow at same level

class EclipseType(Enum):
    """Paper §2: eclipse symbols in the 13th pendant directory."""
    LUNAR  = "yanpintuy"   # paper: 1/3 white + 2/3 grey rectangle — "black sheet"
    SOLAR  = "yntihuanuy"  # paper: 2/3 grey + 1/3 yellow rectangle

class AstronomicalSymbol(Enum):
    """Paper §2: complete symbol vocabulary appearing in the Pachaquipu."""
    PLEIADES = "Collcacapac"   # paper: rectangle with eight-pointed star

# ── Knot Color and Period Encoding ────────────────────────────────────────────

class KnotColor(Enum):
    """
    Paper §2: alternate colors encode 15-day half-months (hanan/hurin periods).
    Red = hanan (upper half), Green = hurin (lower half).
    """
    RED   = "red"    # paper: hanan pacha — upper/first half of month
    GREEN = "green"  # paper: hurin pacha — lower/second half of month

@dataclass
class KnotGroup:
    """
    Paper §2: knots are grouped in two simultaneous cycles on each pendant.
    - Groups of 10 = Inca week (decimal basis, also used in ordinary quipus)
    - Groups of 15 = half-month (alternating red/green)
    """
    count:  int         # number of knots in this group
    color:  KnotColor   # encodes hanan or hurin half-month

# ── Cartouche Symbols ────────────────────────────────────────────────────────

@dataclass
class Cartouche:
    """
    Paper §2: each pendant has a cartouche above it containing the month symbol
    (ticcisimi or unique pictograph) plus the month name written in Quechua.
    """
    symbol:       str   # description of the ticcisimi or pictograph
    quechua_name: str   # Quechua month name (Latin characters in the document)
    notes:        str = ""  # iconographic parallels, e.g. to EI document

# ── Pendant (Month Cord) ──────────────────────────────────────────────────────

@dataclass
class CalendarPendant:
    """
    Paper §2: one of 13 pendants on the Pachaquipu.
    Pendants 1-12 each represent one synodic month; pendant 13 is the
    epagomenal/directory pendant.
    """
    index:          int                          # 1-based; 13 = epagomenal pendant
    quechua_name:   str                          # full pacha-name, e.g. 'yntiraymipacha'
    days:           int                          # 29 or 30 for months 1-12
    knot_groups:    list[KnotGroup]              # alternating red/green groups of 15
    cartouche:      Optional[Cartouche]          = None
    special_knots:  list[str]                    = field(default_factory=list)
    # paper: pendant 13 has 5 green (intercalary) + 5 red (epagomenal) knots
    # special_knots example: ["black knot day 20"] for pendant 6

# ── Calendar Structure ────────────────────────────────────────────────────────

@dataclass
class PachaquipuCalendar:
    """
    Paper §2: the Pachaquipu ('Quipu of the time') encodes a 365-day calendar.
    12 synodic months × (29 or 30 days) = 354 days + 5 intercalary + 6 epagomenal = 365.
    The calendar starts with the new moon before the June (winter) solstice.

    Paper §1: the document is attached to the Jesuit manuscript EI (Exsul Immeritus),
    signed by Blas Valera, dated 1618.
    """
    pendants:          list[CalendarPendant]  # 13 pendants total
    total_knots:       int = 365              # paper: total of 365 knots
    directory_pendant: int = 13              # paper: 13th pendant = astronomical symbol directory

    @property
    def month_pendants(self) -> list[CalendarPendant]:
        return [p for p in self.pendants if p.index < self.directory_pendant]

    @property
    def computed_days(self) -> int:
        return sum(p.days for p in self.month_pendants)

# ── Dual Counting Cycles ──────────────────────────────────────────────────────

@dataclass
class DualCycle:
    """
    Paper §2: two independent period counts run simultaneously on each month pendant.
    'Periods of ten days are marked by groups of knots' (Inca weeks, decimal basis).
    'Periods of 15 days are alternately marked by red and green knots' (half-months).
    The two cycles are knotted on the same pendant but track different things.
    """
    inca_weeks:      list[int]   # knot counts per 10-day group on this pendant
    half_months:     list[KnotColor]  # [RED, GREEN] = [hanan, hurin] halves

# ── Source Document Context ───────────────────────────────────────────────────

@dataclass
class MiccinelliDocument:
    """
    Paper §1: the Pachaquipu is physically attached to the Jesuit manuscript EI.
    The Miccinelli Documents also include HR (Historia et Rudimenta).
    """
    codename:  str    # "EI" or "HR"
    author:    str    # Blas Valera (EI) or Cumis/Oliva (HR)
    date:      str    # e.g. "1618" for EI
    language:  str    # Latin + Quechua (EI) or Latin + Italian (HR)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_month_day_count() -> None:
    # Paper: months 1,3,4,6,10 have 29 days; remaining 7 have 30 days
    # 5 × 29 + 7 × 30 = 145 + 210 = 355
    short_months = {1, 3, 4, 6, 10}
    month_days = [29 if i in short_months else 30 for i in range(1, 13)]
    assert sum(month_days) == 355   # 5 synodic months of 29 days + 7 of 30 days

def test_example_total_calendar_days() -> None:
    # Paper §2: 5 short months (29d) + 7 long months (30d) = 355
    # + 5 green intercalary + 5 red epagomenal on pendant 13 = 365
    # "five green knots ... and five red further knots, needed to bring the solar count to 365"
    base        = 355   # 5×29 + 7×30
    intercalary = 5     # green knots on pendant 13
    epagomenal  = 5     # red knots on pendant 13
    assert base + intercalary + epagomenal == 365

def test_example_dual_cycle_on_pendant() -> None:
    # Pendant 1 (yntiraymipacha): 30 days = 2 halves of 15 (red/green) + 3 Inca weeks of 10
    pendant1_cycle = DualCycle(
        inca_weeks=[10, 10, 10],          # 3 × 10-day Inca weeks
        half_months=[KnotColor.RED, KnotColor.GREEN],  # hanan then hurin
    )
    assert sum(pendant1_cycle.inca_weeks) == 30
    assert len(pendant1_cycle.half_months) == 2

def test_example_directory_pendant() -> None:
    # Pendant 13 contains the astronomical symbol legend
    symbols = [
        MoonPhase.NEW_MOON, MoonPhase.WAXING, MoonPhase.FULL_MOON, MoonPhase.WANING,
        SolarEvent.WINTER_SOLSTICE, SolarEvent.SUMMER_SOLSTICE, SolarEvent.EQUINOX,
        EclipseType.LUNAR, EclipseType.SOLAR, AstronomicalSymbol.PLEIADES,
    ]
    assert len(symbols) == 10   # paper §2: ten symbols listed in directory

def test_example_solar_symbol_encoding() -> None:
    # Sun + night ticcisimi combined to indicate solar events
    # ticcisimi inti (sun) = yellow square; ticcisimi tuta (night) = bow
    winter_solstice_desc = "sun covered by bow"   # hatuntuta = sun below night
    summer_solstice_desc = "sun above bow"         # hatunpunchau = sun above night
    assert winter_solstice_desc != summer_solstice_desc

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full month-by-month symbol interpretation (pendants 1-12) — art-historical
#   and iconographic analysis; prose is the appropriate medium
# uncovered: NC calendar cross-comparison table — comparative textual scholarship;
#   no algorithmic structure to model
# uncovered: ceque system / Inca sacred geography — background context for the
#   Paititi state proposal; not a computation or data structure
# uncovered: authentication argument for the Miccinelli documents — historiographic
#   argument; code adds no insight
# uncovered: yupana (Inca abacus) encoding — mentioned but not the paper's focus
