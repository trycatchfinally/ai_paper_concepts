"""
Kak (2003) — "Babylonian and Indian Astronomy: Early Connections"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Nakshatra system ──────────────────────────────────────────────────────────

@dataclass
class Nakshatra:
    index:   int         # 1-based position in the ecliptic division list
    name:    str         # Sanskrit name (e.g. "Krttika", "Rohini")
    star:    str         # modern stellar identification (e.g. "eta Tauri", "alpha Tauri")
    deity:   str         # presiding deity; names from Taittiriya Samhita 4.4.10
    degrees: float = field(default=13.333)  # paper: each nakshatra = 13⅓° of ecliptic

# The 27 nakshatras divide the ecliptic into equal arcs; the moon passes through
# one per night (sidereal cycle = 27⅓ days).  Extra ⅓ day causes a 3-circuit drift
# correction.  Paper §"Nakshatras".
NAKSHATRAS: list[Nakshatra] = [
    Nakshatra(1,  "Krttika",        "eta Tauri (Pleiades)",  "Agni"),
    Nakshatra(2,  "Rohini",         "alpha Tauri (Aldebaran)", "Prajapati"),
    Nakshatra(3,  "Mrgasirsa",      "beta Tauri",            "Soma"),
    Nakshatra(4,  "Ardra",          "gamma Geminorum",       "Rudra"),
    Nakshatra(5,  "Punarvasu",      "beta Geminorum (Pollux)", "Aditi"),
    Nakshatra(6,  "Tisya/Pusya",    "delta Cancri",          "Brhaspati"),
    Nakshatra(7,  "Asresa",         "delta/epsilon/zeta Hydrae", "Sarpah"),
    Nakshatra(8,  "Magha",          "alpha Leonis (Regulus)", "Pitarah"),
    Nakshatra(9,  "Purva Phalguni", "delta/theta Leonis",    "Aryaman"),
    Nakshatra(10, "Uttara Phalguni","beta Leonis",           "Bhaga"),
    Nakshatra(11, "Hasta",          "gamma Virginis",        "Savitar"),
    Nakshatra(12, "Citra",          "alpha Virginis (Spica)", "Indra"),
    Nakshatra(13, "Svati",          "pi Hydrae",             "Vayu"),
    Nakshatra(14, "Visakha",        "alpha/beta/sigma Librae","Indragna"),
    Nakshatra(15, "Anuradha",       "beta/delta/pi Scorpii", "Mitra"),
    Nakshatra(16, "Jyestha",        "alpha Scorpii (Antares)","Indra"),
    Nakshatra(17, "Mula",           "epsilon-lambda Scorpii", "Pitarah"),
    Nakshatra(18, "Purva Asadha",   "delta/epsilon Sagittarii","Apah"),
    Nakshatra(19, "Uttara Asadha",  "sigma/zeta Sagittarii", "Visve devah"),
    Nakshatra(20, "Sravana",        "beta Capricornus",      "Visnu"),
    Nakshatra(21, "Sravishtha",     "delta Capricornus",     "Vasavah"),
    Nakshatra(22, "Satabhisaj",     "lambda Aquarii",        "Indra"),
    Nakshatra(23, "Prosthapada",    "alpha Pegasi",          "Aja Ekapada"),
    Nakshatra(24, "Uttare Prosthapada","gamma Pegasi",       "Ahirbudhnya"),
    Nakshatra(25, "Revati",         "eta Piscium",           "Pusan"),
    Nakshatra(26, "Asvayujau",      "beta/alpha Arietis",    "Asvinau"),
    Nakshatra(27, "Apabharani",     "delta Arietis group",   "Yama"),
]

# ── Calendrical correspondences ───────────────────────────────────────────────

@dataclass
class CalendarParam:
    """A shared numerical parameter cited as evidence of contact or common origin."""
    value:       int | float
    description: str
    vedic_source:  str   # Vedic text or tradition
    babylonian_source: str  # Babylonian equivalent

# Table of shared parameters discussed in paper §"Shared parameters"
SHARED_PARAMS: list[CalendarParam] = [
    CalendarParam(30,  "divisions of the lunar month",
                  "Vedic tradition (tithi count)",
                  "Babylonian lunar month subdivisions"),
    CalendarParam(360, "civil-year divisions",
                  "Vedic 360-day year; wheel of time",
                  "Babylonian 360-day schematic calendar"),
    CalendarParam(360, "circle divisions",
                  "27 nakshatras × ~13.3° + sub-division",
                  "Babylonian degree system"),
    CalendarParam(27,  "ecliptic segments (nakshatras)",
                  "Vedic nakshatra list; 27×27=729 ≈ 720",
                  "Babylonian 36 decans (different count)"),
]

# ── Precession dating via nakshatra list start ─────────────────────────────────

@dataclass
class SolsticeRecord:
    """Links a textual assertion about a solstice location to an approximate epoch."""
    nakshatra:   str
    event:       str        # "winter solstice" or "vernal equinox"
    approx_epoch_bc: int    # estimated millennium / century BCE
    text_source: str

# The opening nakshatra of the list marks the approximate position of the
# vernal equinox at the time of composition.  Paper §"Nakshatras":
# earliest lists start at Krttika → ~3rd millennium BCE epoch.
SOLSTICE_RECORDS: list[SolsticeRecord] = [
    SolsticeRecord("Krttika",   "vernal equinox", 2500,
                   "earliest Vedic nakshatra lists"),
    SolsticeRecord("Asvini",    "vernal equinox", 500,
                   "later lists (6th century AD boundary Revati/Asvini)"),
    SolsticeRecord("Sravishtha","winter solstice", 1400,
                   "Vedanga Jyotisa explicit statement"),
]

# ── Luni-solar intercalation ──────────────────────────────────────────────────

def lunisolar_drift_days(solar_year_days: float = 365.25,
                         lunar_year_days: float = 354.0) -> float:
    """Annual lag of lunar year behind solar year (paper: ~11+ days)."""
    return solar_year_days - lunar_year_days

def intercalary_month_needed(accumulated_drift: float,
                             threshold: float = 30.0) -> bool:
    """
    Embolismic month is inserted when drift exceeds one full month.
    Paper: luni-solar system corrects via intercalary months.
    """
    return accumulated_drift >= threshold

# ── Zodiac derivation hypothesis ─────────────────────────────────────────────

@dataclass
class ZodiacSign:
    """
    Paper §"Solar zodiac" proposes Vedic rasi symbols derive from
    nakshatra presiding deity iconography; each rasi = ~30° arc.
    """
    rasi_name:   str    # Sanskrit zodiac sign name
    deity:       str    # nakshatra deity providing the symbol
    icon_hint:   str    # proposed iconographic derivation

ZODIAC_DERIVATION_EXAMPLES: list[ZodiacSign] = [
    ZodiacSign("Mesa (Aries)",      "Asvini (Asvinau)",    "twin horsemen → ram"),
    ZodiacSign("Vrsabha (Taurus)",  "Rohini (Prajapati)",  "bull imagery of Prajapati"),
    ZodiacSign("Simha (Leo)",       "Magha (Pitarah)",     "royal lion of ancestral rites"),
]

# ── Vedanga Jyotisa parameters ────────────────────────────────────────────────

@dataclass
class YugaCycle:
    """
    Vedanga Jyotisa's fundamental 5-year yuga calibrates luni-solar calendar.
    Paper §"Vedanga Jyotisa".
    """
    solar_years:    int = 5
    lunar_months:   int = 62    # 5 solar years ≈ 62 lunar months
    sidereal_days:  int = 1830  # 5 × 366 civil days
    intercalary_months: int = 2 # 2 extra months in 5 years

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_nakshatra_coverage() -> None:
    # Confirm the 27-nakshatra list is complete and degrees total ~360°
    assert len(NAKSHATRAS) == 27
    total = sum(n.degrees for n in NAKSHATRAS)
    assert abs(total - 360.0) < 0.1

def test_example_shared_param_count() -> None:
    # Paper identifies several shared numerical parameters across the two traditions
    assert len(SHARED_PARAMS) >= 4

def test_example_lunisolar_drift() -> None:
    # Annual drift between solar and lunar year is approximately 11 days
    drift = lunisolar_drift_days()
    assert 10.0 < drift < 12.0

def test_example_intercalary_trigger() -> None:
    # After ~3 years of drift (3 × 11 ≈ 33 days), an intercalary month is needed
    accumulated = 3 * lunisolar_drift_days()
    assert intercalary_month_needed(accumulated)

def test_example_yuga_cycle() -> None:
    # 5-year yuga: 62 lunar months ≈ 5 solar years
    yuga = YugaCycle()
    assert yuga.lunar_months == 62
    assert yuga.intercalary_months == 2

def test_example_precession_epoch_order() -> None:
    # Earlier nakshatra lists correspond to earlier epochs (higher BC number)
    krttika = next(r for r in SOLSTICE_RECORDS if r.nakshatra == "Krttika")
    asvini  = next(r for r in SOLSTICE_RECORDS if r.nakshatra == "Asvini")
    assert krttika.approx_epoch_bc > asvini.approx_epoch_bc

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Sarasavati river drying date argument — archaeological/geographic
#            argument supporting Rgveda ~3000 BC; no code adds insight
# uncovered: bija corrections to Surya Siddhanta — numerical correction scheme
#            applied in medieval Indian astronomy; not elaborated in the paper
# uncovered: Mitanni / Kassite linguistic evidence — philological argument for
#            Indo-Aryan presence in Mesopotamia; not amenable to code modeling
# uncovered: Billard's siddhanta parameter dating method — statistical fit of
#            sidereal parameters to observation epochs; complex numerical method
#            outside the paper's scope here
# uncovered: upanakshatras (27×27 sub-divisions) — mentioned briefly; only the
#            720-part approximation insight is noted
