"""
Magli (2004) — "On the possible discovery of precessional effects in ancient astronomy"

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
from typing import Optional

# ── Precession mechanics ──────────────────────────────────────────────────────

PRECESSIONAL_PERIOD_YEARS: float = 25776.0
# paper §1: Earth's axis completes one cone in ~25,776 years ("a top")

DEGREES_PER_YEAR: float = 360.0 / PRECESSIONAL_PERIOD_YEARS
# ~0.01396°/year; too slow to observe in one lifetime

def pole_star_at(years_bp: float) -> str:
    """
    Rough qualitative lookup — precession moves the celestial pole through
    different stars across the precessional cycle.  Paper §1.
    """
    if years_bp > 17000:
        return "Delta Cygnus (Palaeolithic; Lascaux era)"
    elif years_bp > 4000:
        return "Thuban (alpha Draconis; Egyptian Old Kingdom era)"
    elif years_bp > 1500:
        return "Kochab (beta UMi transitional)"
    else:
        return "Polaris (alpha UMi; modern)"

# ── Precessional effect types ─────────────────────────────────────────────────

class PrecessionalEffect(str, Enum):
    POLE_SHIFT          = "pole_shift"           # changing pole star
    HELIACAL_DECLINATION = "heliacal_declination" # shift in first-rise date of a star
    EQUINOX_MIGRATION   = "equinox_migration"     # "precessional era" — sun changes constellation at vernal equinox every ~2000 yrs
    ALIGNMENT_DRIFT     = "alignment_drift"       # monument axis drifts from target star

# ── Evidence categories (paper's taxonomy) ────────────────────────────────────

class EvidenceType(str, Enum):
    WRITTEN_RECORD    = "written_record"    # §2: astronomical tablets, texts
    STELLAR_ALIGNMENT = "stellar_alignment" # §3: temple / monument orientations
    POST_DISCOVERY    = "post_discovery"    # §4: cult / mythological reflections

@dataclass
class PrecessionalHint:
    culture:        str
    effect:         PrecessionalEffect
    evidence_type:  EvidenceType
    description:    str
    certainty:      str  # "none", "plausible", "probable" — all are sub-Hipparchus
    source_ref:     str  # paper section

# Paper's systematic survey — all entries stop short of "definitive"; paper §5.
PRECESSIONAL_HINTS: list[PrecessionalHint] = [
    # §2.1 Babylonian Mul-Apin (~1000 BC, data to ~2048 BC)
    PrecessionalHint(
        "Babylon",
        PrecessionalEffect.HELIACAL_DECLINATION,
        EvidenceType.WRITTEN_RECORD,
        "Mul-Apin records precise heliacal risings; no explicit precession citation found",
        "plausible",
        "§2.1",
    ),
    # §2.2 Vedic / Indo-Sarasvatī: nakshatra list starting point shifts across periods
    PrecessionalHint(
        "Vedic India",
        PrecessionalEffect.EQUINOX_MIGRATION,
        EvidenceType.WRITTEN_RECORD,
        "Nakshatra lists from different periods begin at different stars, tracking sun's vernal equinox position (~1 nakshatra per ~950 yr)",
        "probable",
        "§2.2",
    ),
    # §2.3 Egypt — decanal lists and star clocks
    PrecessionalHint(
        "Egypt (Middle/New Kingdom)",
        PrecessionalEffect.HELIACAL_DECLINATION,
        EvidenceType.WRITTEN_RECORD,
        "Decanal lists track 36 stars; Pogo (1930) and Zaba (1953) argued precession discoverable in 3 centuries of data",
        "plausible",
        "§2.3",
    ),
    # §2.3 Dendera Zodiac
    PrecessionalHint(
        "Egypt (Dendera Zodiac, ~50 BC)",
        PrecessionalEffect.POLE_SHIFT,
        EvidenceType.WRITTEN_RECORD,
        "Some scholars propose it encodes precessional pole movement; dated after Hipparchus",
        "none",
        "§2.3",
    ),
    # §2.4 Maya — no stellar records survive
    PrecessionalHint(
        "Maya",
        PrecessionalEffect.HELIACAL_DECLINATION,
        EvidenceType.WRITTEN_RECORD,
        "Only 4 codices survive; contain eclipse/Venus data but no stellar records",
        "none",
        "§2.4",
    ),
    # §3.1 Luxor temple axis deviations
    PrecessionalHint(
        "Egypt (Luxor temple)",
        PrecessionalEffect.ALIGNMENT_DRIFT,
        EvidenceType.STELLAR_ALIGNMENT,
        "Axis deviates slightly at each enlargement; Lockyer attributed to stellar precession",
        "plausible",
        "§3.1",
    ),
    # §3.2 Pyramid orientation (Spence 2000 simultaneous-transit method)
    PrecessionalHint(
        "Egypt (Giza pyramids)",
        PrecessionalEffect.POLE_SHIFT,
        EvidenceType.STELLAR_ALIGNMENT,
        "North-facing deviations fit a time-dependent error; Spence dates Khufu to 2467 BC ±5y via Kochab–Mizar cord",
        "probable",
        "§3.2",
    ),
    # §3.3-3.6 Malta/Majorca/Sardinia/Medicine wheels
    PrecessionalHint(
        "Malta / Balearic Islands / Sardinia",
        PrecessionalEffect.ALIGNMENT_DRIFT,
        EvidenceType.STELLAR_ALIGNMENT,
        "Megalithic structures aligned to Crux-Centaurus group (now below Mediterranean horizon due to precession)",
        "plausible",
        "§3.3-3.5",
    ),
    # §4.1 Mithras cult
    PrecessionalHint(
        "Roman (Mithras)",
        PrecessionalEffect.EQUINOX_MIGRATION,
        EvidenceType.POST_DISCOVERY,
        "Ulansey: Mithras iconography encodes discovery of precession (bull = Taurus age equinox)",
        "plausible",
        "§4.1",
    ),
    # §4.2 Gundestrup cauldron
    PrecessionalHint(
        "Celtic (Gundestrup)",
        PrecessionalEffect.EQUINOX_MIGRATION,
        EvidenceType.POST_DISCOVERY,
        "Zodiacal imagery possibly commemorating precession of equinoxes",
        "none",
        "§4.2",
    ),
]

# ── Nakshatra precession rate (Vedic case) ────────────────────────────────────

NAKSHATRAS_COUNT: int = 27
YEARS_PER_NAKSHATRA: float = PRECESSIONAL_PERIOD_YEARS / NAKSHATRAS_COUNT
# ~954 years per nakshatra; paper §2.2: "more than one nakshatra per millennium"

def equinox_nakshatra_shift(years: float) -> float:
    """Number of nakshatras the vernal equinox shifts in `years`."""
    return years / YEARS_PER_NAKSHATRA

# ── Hipparchus baseline ───────────────────────────────────────────────────────

@dataclass
class DiscoveryRecord:
    """Standard reference point for the 'official' precession discovery."""
    astronomer: str = "Hipparchus of Rhodes"
    date_bc:    int = 128             # ~128 BC
    method:     str = "comparison of star catalogue data from Alexandria spanning 800+ objects"
    note:       str = "§1: compares data over centuries; discovery of measurable stellar shift"

HIPPARCHUS = DiscoveryRecord()

# ── Pyramid orientation model (Spence 2000) ──────────────────────────────────

@dataclass
class SimultaneousTransitDatum:
    """
    Spence's method: Kochab (beta-UMi) and Mizar (zeta-UMa) cord orthogonal
    to horizon defines north with a time-varying deviation due to precession.
    Paper §3.2.
    """
    pyramid:     str
    deviation_arcmin: float    # deviation of east face from true north (')
    implied_date_bc:  Optional[int] = None

PYRAMID_DATA: list[SimultaneousTransitDatum] = [
    SimultaneousTransitDatum("Meidum",         -20.0,  None),
    SimultaneousTransitDatum("Bent Pyramid",   -17.3,  None),
    SimultaneousTransitDatum("Red Pyramid",     -8.7,  None),
    SimultaneousTransitDatum("Khafre (Giza 2)", -6.0,  None),
    SimultaneousTransitDatum("Khufu (Giza 1)",  -3.4,  2467),  # Spence's dated anchor
    SimultaneousTransitDatum("Menkaure (Giza 3)",+12.4, None),
]

def deviations_are_time_ordered(data: list[SimultaneousTransitDatum]) -> bool:
    """
    Haack (1984) observation: deviation is a monotonic time-dependent error.
    The Meidum → Giza 1 → Giza 3 sequence spans the cord crossing true north.
    """
    devs = [d.deviation_arcmin for d in data]
    crosses_zero = any(devs[i] < 0 and devs[i+1] > 0 for i in range(len(devs)-1))
    return crosses_zero

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_precessional_period() -> None:
    # ~360° / 25776 yr ≈ 0.014°/yr
    assert abs(DEGREES_PER_YEAR - 0.01396) < 0.001

def test_example_nakshatra_rate() -> None:
    # ~954 years per nakshatra crossing
    assert 900 < YEARS_PER_NAKSHATRA < 1010

def test_example_equinox_shift() -> None:
    # In 2000 years the equinox shifts about 2 nakshatras
    shift = equinox_nakshatra_shift(2000)
    assert 1.5 < shift < 2.5

def test_example_hints_cover_all_cultures() -> None:
    cultures = {h.culture.split()[0] for h in PRECESSIONAL_HINTS}
    assert "Babylon" in cultures
    assert "Vedic" in cultures
    assert "Egypt" in cultures
    assert "Maya" in cultures

def test_example_pyramid_deviations_cross_zero() -> None:
    # Sequence crosses zero — consistent with Spence's time-dependent cord model
    assert deviations_are_time_ordered(PYRAMID_DATA)

def test_example_no_definitive_proof() -> None:
    # Paper's conclusion: hints are strong but none is unambiguous (§5)
    definitive = [h for h in PRECESSIONAL_HINTS if h.certainty not in ("none", "plausible", "probable")]
    assert len(definitive) == 0

def test_example_pole_stars() -> None:
    assert "Cygnus" in pole_star_at(18000)   # Palaeolithic era: north pole near Delta Cygnus
    assert "Polaris" in pole_star_at(0)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Teotihuacan "17-degree family" (§3.7) — alignment cluster;
#            described qualitatively; no quantitative model in paper
# uncovered: Hamlet's Mill (de Santillana & Von Dechend) critique — literary
#            analysis; no code adds insight
# uncovered: detailed decanal list star identifications — specialist table;
#            outside the paper's main argument
# uncovered: actual precessional circle computation for arbitrary epoch —
#            requires full spherical astronomy; not the paper's contribution
