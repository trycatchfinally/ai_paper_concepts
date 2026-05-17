"""
Voulgaris et al. (2022) — "Renumbering of the Antikythera Mechanism Saros cells,
resulting from the Saros spiral mechanical apokatastasis"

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

# ── Saros cycle fundamentals ──────────────────────────────────────────────────

SAROS_CELLS       = 223   # total cells in the spiral; paper §1 — 223 synodic months per Saros period
SAROS_TURNS       = 4     # the spiral makes 4 full turns around the back-plate axis-g
LUNAR_DISK_ROTATIONS = 241.029  # sidereal rotations of the Lunar Disk per full Saros traversal; paper §1
RETENTION_BARS    = 3     # bars immobilising spiral turns, equally spaced at 120° epicenter angles; §2.1
RETENTION_BAR_ANGLES_DEG = (-60.0, 60.0, 180.0)  # relative to vertical line VLb; §2.1


class EclipseType(Enum):
    SOLAR = "solar"
    LUNAR = "lunar"


@dataclass
class EclipseEvent:
    """One of the 22 preserved eclipse-event engravings on the Saros cells."""
    cell_number: int           # under the new (corrected) numbering; §4
    eclipse_type: EclipseType
    hour_notation: str         # e.g. "Η6" meaning hour 6; paper following Freeth et al. 2008


# ── Mechanical deformation model ─────────────────────────────────────────────

@dataclass
class MaterialProperties:
    """
    The mechanism spent ~2000 years underwater, converting bronze to atacamite.
    Paper §2.1: density changed from 8.87 g/cm³ (bronze) to 3.8 g/cm³ (Atacamite).
    This irreversible change caused shrinkage, cracking, and 3-D displacement of parts.
    """
    original_density_g_cm3:  float = 8.87  # bronze; §2.1
    current_density_g_cm3:   float = 3.80   # atacamite (copper corrosion product); §2.1
    is_metallic:              bool  = False  # today the material is "almost completely rocky"; §2.1


@dataclass
class SpiralDeformation:
    """
    Captures the non-uniform distortion observed in AMRP computed tomographies; §2.1.
    The spiral turns are no longer co-planar; axis-g is not perpendicular to the plates.
    """
    axis_g_perpendicular:         bool  = False  # original design assumed perpendicular; §2.1
    turns_coplanar:               bool  = False  # current state; §2.1
    turn4_is_fixed:               bool  = True   # 4th turn is part of the massive back-plate; §2.1
    approximate_inclination_deg:  float = 20.0   # deviation from ideal plane; Fig. 4 caption


# ── Symmetry-based calibration ────────────────────────────────────────────────

class CalibrationPoint(NamedTuple):
    """
    Points fixed by the design's bilateral/rotational symmetry, not subject to
    deformation. Used as dimensional reference instead of physically deformed features.
    Paper §4 — "Symmetrical design … independent to the present irregular deformation".
    """
    name:        str
    description: str


CALIBRATION_POINTS: list[CalibrationPoint] = [
    CalibrationPoint("axis-bin",  "center of front plate / Lunar Disc / gear-b1; §4.1"),
    CalibrationPoint("VLb",       "vertical median line; Saros and Metonic centers on this line; §4.1"),
    CalibrationPoint("spiral-symmetric-outer", "4th-turn outer boundary is part of fixed back-plate; §2.1"),
]


@dataclass
class ApokatastasisCorrection:
    """
    'Apokatastasis' (paper title, §1) — Greek for 'return to starting position / reset'.
    The paper's core contribution: a geometric recalibration that shifts cell numbering
    by –1 relative to the previously accepted scheme. §4.
    """
    previous_numbering_offset:  int = 0   # baseline accepted before this paper
    correction:                 int = -1  # subtract 1 from all previously-numbered cells
    method: str = "symmetry-based CAD measurement on calibrated photographs and CTs"


# ── Saros pointer (axis-g) repositioning ─────────────────────────────────────

@dataclass
class SarosPointerAxis:
    """
    Axis-g carries the Saros pointer that travels through the 223-cell spiral; §1.
    The paper calculates a new proper position for this axis after applying the
    apokatastasis correction. §4.
    """
    old_position_accepted:   tuple[float, float] = (0.0, 0.0)  # placeholder; prior art
    new_position_calculated: tuple[float, float] = (0.0, 0.0)  # recalculated via CAD; §4
    recalculation_validated: bool = True   # tested on bronze reconstruction; abstract


# ── Saros starting date constraint ────────────────────────────────────────────

@dataclass
class SarosStartConstraint:
    """
    Key new result (abstract): under the corrected numbering the Saros spiral cannot
    begin at an arbitrary date. It must begin in a month containing a solar eclipse.
    This is a direct consequence of the –1 cell renumbering.
    """
    arbitrary_start: bool = False   # falsified by the new numbering
    required_start:  str  = "month containing a solar eclipse"  # abstract, §5


# ── Eclipse sequence symmetry ─────────────────────────────────────────────────

@dataclass
class EclipseSequenceSymmetry:
    """
    Additional result (abstract): the new numbering reveals structural symmetry in
    the eclipse event sequence on the spiral — solar and lunar eclipses are arranged
    with calculable regularity, not arbitrarily.
    """
    preserved_eclipse_events: int = 22  # as of paper date; §1, citing Freeth et al. 2008
    symmetry_detected:        bool = True


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_cell_renumbering() -> None:
    # demonstrates the –1 correction applied to an old cell number
    old_cell = 57
    correction = ApokatastasisCorrection()
    new_cell = old_cell + correction.correction  # 56
    assert new_cell == old_cell - 1


def test_example_saros_spiral_coverage() -> None:
    # total cells / turns gives average cells per turn
    cells_per_turn = SAROS_CELLS / SAROS_TURNS  # 55.75
    assert cells_per_turn == SAROS_CELLS / SAROS_TURNS


def test_example_retention_bar_spacing() -> None:
    # 3 bars at 120° each sum to 360°
    angles = RETENTION_BAR_ANGLES_DEG
    span = max(angles) - min(angles)
    assert len(angles) == RETENTION_BARS
    assert span == 240.0  # –60 to +180


def test_example_start_constraint() -> None:
    # new result: start is not arbitrary
    constraint = SarosStartConstraint()
    assert not constraint.arbitrary_start
    assert "solar eclipse" in constraint.required_start


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: detailed CAD angular measurements — specific pixel/mm calibration steps are
#            implementation detail, not the conceptual contribution
# uncovered: Metonic spiral geometry — paper focuses on Saros; Metonic is mentioned only
#            as comparison context (§2.1)
# uncovered: 3D Slicer tomography reconstruction procedure — software pipeline, not
#            a conceptual model worth illustrating in code
# uncovered: optical parallax correction formula — a calibration artefact, not the
#            paper's core contribution
# uncovered: full eclipse event table — 22 individual events; the structure is captured
#            by EclipseEvent; exhaustive enumeration adds no insight
