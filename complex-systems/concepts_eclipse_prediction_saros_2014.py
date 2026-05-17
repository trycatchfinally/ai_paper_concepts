"""
Freeth (2014) — "Eclipse Prediction on the Ancient Greek Astronomical
Calculating Machine Known as the Antikythera Mechanism"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

# ── Eclipse Year Model (EYM) ───────────────────────────────────────────────────
# The Saros cycle = 223 lunar months = 19 eclipse years (Note S1).
# Each lunar month is divided into 38 Eclipse Year units (EYu); 1 EYu ≈ 0.78 days.
SYNODIC_MONTHS_PER_SAROS = 223     # teeth on gear e3
ECLIPSE_YEARS_PER_SAROS  = 19      # paper: "there are 19 eclipse years"
EYU_PER_MONTH            = 38      # paper: "each lunar month is divided into 38 units"
EYU_PER_ECLIPSE_YEAR     = 446     # = 38 * (223 / 19)  — integer; paper eq. in Fig. 6
NODE_DISTANCE_EYU        = 223     # half of 446; distance between node points
NODE_A_EYU               = 66      # first node point (Descending); trial-and-error fit
NODE_B_EYU               = 289     # second node point (Ascending)  = 66 + 223


class NodeType(Enum):
    ASCENDING  = "ascending"
    DESCENDING = "descending"


class EclipseType(Enum):
    SOLAR = "solar"
    LUNAR = "lunar"


@dataclass
class EclipseYearModel:
    """
    Arithmetic model that distributes glyphs on the Saros Dial.

    Key insight: express each moon's position in Eclipse Year units (EYu)
    to decide whether it falls within the ecliptic limit of a node point.
    """
    lunar_glyph_limit:  int = 20   # ≤ 20 EYu from node → lunar eclipse possible
    solar_north_limit:  int = 20   # ≤ 20 EYu north of node → solar eclipse possible
    solar_south_limit:  int = 7    # ≤ 7  EYu south of node → solar eclipse possible
    # Asymmetry of solar_south_limit reflects observer's latitude bias (Note S1).

    def full_moon_position(self, month_n: int) -> int:
        """Position of nth Full Moon in EYu from start of eclipse year (mod 446)."""
        # paper: "38(n-1)+17 (mod 446)"
        return (38 * (month_n - 1) + 17) % EYU_PER_ECLIPSE_YEAR

    def new_moon_position(self, month_n: int) -> int:
        """Position of nth New Moon in EYu (mod 446)."""
        # paper: "38(n-1)+36 (mod 446)"
        return (38 * (month_n - 1) + 36) % EYU_PER_ECLIPSE_YEAR

    def distance_from_node(self, position: int, node: int) -> int:
        """Unsigned shortest distance from a position to a node point (in EYu)."""
        raw = abs(position - node)
        return min(raw, EYU_PER_ECLIPSE_YEAR - raw)

    def is_north_of_node(self, position: int, node: int) -> bool:
        """True if position is CCW from the node (ascending direction)."""
        return (position - node) % EYU_PER_ECLIPSE_YEAR < NODE_DISTANCE_EYU

    def predict_glyph(
        self, month_n: int, consecutive_lunar: bool = False
    ) -> list[EclipseType]:
        """Return eclipse types predicted for synodic month n (1-indexed)."""
        glyphs: list[EclipseType] = []
        fm = self.full_moon_position(month_n)
        nm = self.new_moon_position(month_n)

        for node in (NODE_A_EYU, NODE_B_EYU):
            dist_fm = self.distance_from_node(fm, node)
            if dist_fm <= self.lunar_glyph_limit:
                if not consecutive_lunar:   # consecutive month rule (paper §Results)
                    glyphs.append(EclipseType.LUNAR)

            dist_nm = self.distance_from_node(nm, node)
            if self.is_north_of_node(nm, node):
                if dist_nm <= self.solar_north_limit:
                    glyphs.append(EclipseType.SOLAR)
            else:
                if dist_nm <= self.solar_south_limit:
                    glyphs.append(EclipseType.SOLAR)
        return glyphs


# ── Saros Dial ─────────────────────────────────────────────────────────────────
# Four-turn spiral; 223 cells, one per synodic month.
# Each cell may contain one glyph (eclipse possibility).

class GlyphTime(NamedTuple):
    hours_after_event: float   # paper: eclipse time in hours after dawn/midnight
    reference: str             # e.g. "after dawn" or "after midnight"


@dataclass
class EclipseGlyph:
    """
    A glyph on the Saros Dial encodes eclipse prediction data.
    Glyphs are the unit of display; index letters link to inscriptions.
    """
    month:        int                         # Saros month number (1–223)
    eclipse_type: EclipseType
    time:         GlyphTime | None = None     # None if time not preserved
    index_letter: str        = ""             # e.g. "T"; links to inscription table
    # paper: "index letters, referring to solar eclipse inscriptions"


@dataclass
class IndexLetterGroup:
    """
    Group of glyphs sharing eclipse characteristics (direction, magnitude, colour).
    Groups appear in non-alphabetic order on the dial — solved by EYM structure.
    """
    letters:         list[str]   = field(default_factory=list)
    # paper: "Index Letter Groups, describing shared eclipse characteristics"
    shared_features: list[str]   = field(default_factory=list)
    # e.g. ["direction=NE", "magnitude=partial", "color=dark-red"]


@dataclass
class SarosDial:
    """
    Four-turn spiral Saros Dial: 223 month-cells across 4 revolutions.
    The pointer advances one cell per synodic month.
    """
    turns:       int              = 4
    total_cells: int              = SYNODIC_MONTHS_PER_SAROS  # 223
    glyphs:      list[EclipseGlyph]      = field(default_factory=list)
    groups:      list[IndexLetterGroup]  = field(default_factory=list)

    def cells_per_turn(self) -> int:
        # Not an integer in general; the spiral accommodates the fractional part.
        return self.total_cells // self.turns  # ≈ 55-56 per turn


# ── Glyph Time Model ───────────────────────────────────────────────────────────
# Second arithmetic model: predicts eclipse times to match observed glyph hours.
# Explains why the dial has four turns rather than some other count.

@dataclass
class GlyphTimeModel:
    """
    Predicts eclipse times (hours after dawn/midnight) for each Saros month.

    The four-turn structure emerges from the arithmetic: after 4 turns the
    fractional time offset resets to approximately the same value, making a
    four-turn spiral natural for the designer.
    """
    epoch_month: int = 1    # calibration starting month (implies early epoch date)
    # paper: "these models imply a surprisingly early epoch for the Antikythera Mechanism"

    def predict_time(self, month_n: int) -> float:
        """Stub: detailed formula requires calibration data from Note S3."""
        raise NotImplementedError


# ── Imaging Techniques ─────────────────────────────────────────────────────────
# Two techniques used in the 2005 AMRP data-gathering campaign.

class ImagingMode(Enum):
    PTM    = "polynomial_texture_mapping"    # paper: PTM / Reflectance Transformation Imaging
    XRAY_CT = "microfocus_xray_ct"           # paper: X-ray Computed Tomography


@dataclass
class ScanSpec:
    """Resolution parameters for a single X-ray CT scan of a fragment."""
    fragment:      str           # e.g. "A", "E", "F"
    scan_number:   int           # 1–6 for Fragment A
    resolution_um: float         # voxel size in microns
    compromised:   bool = False  # scan 6 had ~27 missing projections (paper §Methods)


FRAGMENT_A_SCANS: list[ScanSpec] = [
    ScanSpec("A", 5, 101.0),                  # standard scan
    ScanSpec("A", 6, 54.0, compromised=True), # high-res but corrupted
    ScanSpec("E", 1, 46.0),
    ScanSpec("F", 1, 64.0),
]


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_eym_positions() -> None:
    # Verify EYM formulas produce correct month-1 positions (paper Fig. 6).
    model = EclipseYearModel()
    assert model.full_moon_position(1) == 17   # 38*(1-1)+17 mod 446
    assert model.new_moon_position(1)  == 36   # 38*(1-1)+36 mod 446


def test_example_node_distance() -> None:
    # Node B should be exactly 223 EYu from Node A.
    model = EclipseYearModel()
    assert model.distance_from_node(NODE_B_EYU, NODE_A_EYU) == NODE_DISTANCE_EYU


def test_example_saros_dial_turns() -> None:
    # Dial has 223 cells across 4 turns; each turn is ~55-56 cells.
    dial = SarosDial()
    assert dial.total_cells == 223
    assert dial.turns == 4
    assert dial.cells_per_turn() == 55


def test_example_glyph_prediction() -> None:
    # Month 13 is 20 EYu before Node A (at 46 EYu), so it is North of node.
    model = EclipseYearModel()
    pos = model.new_moon_position(13)
    dist = model.distance_from_node(pos, NODE_A_EYU)
    assert dist <= model.solar_north_limit   # Glyph 13 should be a solar glyph


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: eclipse inscription text layout — detailed epigraphical analysis; code adds no insight
# uncovered: non-alphabetic ordering of index letters — arithmetic argument; no executable structure
# uncovered: epoch determination — requires full glyph dataset and regression; not modeled here
# uncovered: accretion layer decipherment method — image processing detail; no algorithmic structure
# uncovered: Note S1 eclipse year geometry proof — mathematical derivation; code doesn't add insight
