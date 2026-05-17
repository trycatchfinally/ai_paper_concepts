"""
Voulgaris, Mouratidis & Vossinakis (2022) — "Reconstructing the lost eclipse
events of the Saros spiral applying the Draconic gearing on the Antikythera
Mechanism. The impact of the gearing errors on the pointers' position"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
import math

# ── Saros cycle and phase equivalences ────────────────────────────────────────
# "1 Saros cycle = 223 Synodic = 242 Draconic = 239 Anomalistic" (paper §Abstract, §3).

SAROS_SYNODIC     = 223
SAROS_DRACONIC    = 242
SAROS_ANOMALISTIC = 239
SAROS_SIDEREAL    = 241.029   # approximate (paper §3 and Supplementary)

SAROS_DAYS = 6585.322   # 18 years 11.3 days; the 8-hour shift per Saros noted in paper §2

EXELIGMOS_SAROS_COUNT = 3    # 3 Saros = 1 Exeligmos ≈ 54y 34d; eclipse repeats same place


# ── Lunar cycle phases represented on the Mechanism ──────────────────────────

class LunarCyclePhase(Enum):
    """Characteristic reference points within each cycle, as used on the Mechanism."""
    # Synodic
    NEW_MOON  = "new_moon"    # Lunar pointer aligned with Golden Sphere (Sun)
    FULL_MOON = "full_moon"   # Lunar pointer opposite Sun
    # Draconic
    NODE_A    = "node_a"      # ascending node; Moon crosses Ecliptic upward
    NODE_B    = "node_b"      # descending node
    # Anomalistic
    APOGEE    = "apogee"      # Moon farthest; minimum angular velocity
    PERIGEE   = "perigee"     # Moon nearest; maximum angular velocity


# ── Eclipse event encoding on the Saros spiral ───────────────────────────────
# "H = ΗΛΙΟΣ (Helios-Sun) → solar eclipse; Σ = ΣΕΛΗΝΗ (Selene-Moon) → lunar eclipse"
# paper §2.

class EclipseSymbol(Enum):
    SOLAR  = "H"   # Η (Eta) for Helios
    LUNAR  = "S"   # Σ (Sigma) for Selene
    BOTH   = "HS"  # both in same cell (rare)
    NONE   = ""


@dataclass
class SarosCell:
    """
    One cell in the 223-cell Saros spiral.
    Preserved cells appear in Fragments A2, F, and E (about 30% of the spiral).
    paper §2.
    """
    month_number: int           # 1–223
    symbol:       EclipseSymbol = EclipseSymbol.NONE
    is_preserved: bool          = False   # True for the ~30% surviving cells


# ── Starting condition (calibration epoch) ────────────────────────────────────
# "22/23 December 178 BC" as calibration starting point (paper §2, citing Voulgaris et al. 2022i).
# At this date: New Moon at Apogee and at Node-A (solar eclipse, long-duration annular).

@dataclass
class CalibrationEpoch:
    """
    Initial position of all three cycle phases used to anchor the DracoNod simulation.
    paper §4.2: "New Moon phase at Apogee and at Node-A was selected."
    """
    synodic_phase:    LunarCyclePhase = LunarCyclePhase.NEW_MOON
    draconic_phase:   LunarCyclePhase = LunarCyclePhase.NODE_A
    anomalistic_phase: LunarCyclePhase = LunarCyclePhase.APOGEE
    date_description: str = "22/23 December 178 BC"


# ── Ecliptic limits ────────────────────────────────────────────────────────────
# Angular distance (from a node) within which New/Full Moon → eclipse possible.
# Two windows (A and B) are asymmetric; calibrated against preserved spiral events.
# paper §4.1 and §4.2.

@dataclass
class EclipticWindow:
    """
    One of two ecliptic-limit arcs (A or B) on the Draconic scale.
    Angles in degrees, measured counter-clockwise from the corresponding node.
    """
    node:       str     # "A" or "B"
    limit_cw:   float   # degrees CW from node (negative CCW value)
    limit_ccw:  float   # degrees CCW from node (positive)

    def angular_width(self) -> float:
        return self.limit_ccw + abs(self.limit_cw)

    def contains_angle(self, angle_ccw_from_node: float) -> bool:
        """True if angle falls within this ecliptic window."""
        return -abs(self.limit_cw) <= angle_ccw_from_node <= self.limit_ccw


# Calibrated windows (paper §4.2, Table of results).
# Ptolemy's limits (20.41°/11.22° solar, 15.12° lunar) produced mismatches → recalibrated.
WINDOW_A = EclipticWindow(node="A", limit_cw=22.5, limit_ccw=6.5)
WINDOW_B = EclipticWindow(node="B", limit_cw=16.9, limit_ccw=5.4)


# ── DracoNod simulation model ─────────────────────────────────────────────────
# "We implemented a simulation created in Python programming language"  paper §4.2

@dataclass
class LunarCycleState:
    """
    Phase angles (degrees, 0–360) for the three lunar cycles at a given synodic month.
    Angular velocities are normalised to the Saros equivalences.
    """
    synodic_deg:    float   # 0° = New Moon; 180° = Full Moon
    draconic_deg:   float   # 0° / 180° = at a node
    anomalistic_deg: float  # 0° = Apogee; 180° = Perigee


def advance_one_synodic_month(state: LunarCycleState) -> LunarCycleState:
    """
    Advance all three cycle phases by one synodic month, using Saros ratios.
    paper §4.2: "using the equivalence with the Saros circle and the pin&slot anomaly approximation"

    Draconic advance per synodic month = 360° × (SAROS_SYNODIC / SAROS_DRACONIC)
    Anomalistic advance per synodic month = 360° × (SAROS_SYNODIC / SAROS_ANOMALISTIC)
    """
    draconic_advance    = 360.0 * SAROS_SYNODIC / SAROS_DRACONIC
    anomalistic_advance = 360.0 * SAROS_SYNODIC / SAROS_ANOMALISTIC

    return LunarCycleState(
        synodic_deg    = (state.synodic_deg    + 360.0) % 360.0,   # completes one Synodic cycle
        draconic_deg   = (state.draconic_deg   + draconic_advance) % 360.0,
        anomalistic_deg= (state.anomalistic_deg + anomalistic_advance) % 360.0,
    )


def classify_eclipse(
    state: LunarCycleState,
    window_a: EclipticWindow = WINDOW_A,
    window_b: EclipticWindow = WINDOW_B,
) -> EclipseSymbol:
    """
    Classify eclipse event for the current state using Draconic pointer position.
    A solar eclipse requires New Moon (synodic ≈ 0°) within an ecliptic window.
    A lunar eclipse requires Full Moon (synodic ≈ 180°) within an ecliptic window.
    paper §3 and §4.1.
    """
    # Draconic angle relative to Node-A (window A) and Node-B (= +180°).
    angle_a = state.draconic_deg % 360.0
    angle_b = (state.draconic_deg - 180.0) % 360.0

    in_window = (
        window_a.contains_angle(angle_a)
        or window_b.contains_angle(angle_b)
    )

    is_new_moon  = abs((state.synodic_deg + 180) % 360 - 180) < 5   # ±5° tolerance
    is_full_moon = abs((state.synodic_deg       ) % 360 - 180) < 5

    if not in_window:
        return EclipseSymbol.NONE
    if is_new_moon and is_full_moon:
        return EclipseSymbol.BOTH
    if is_new_moon:
        return EclipseSymbol.SOLAR
    if is_full_moon:
        return EclipseSymbol.LUNAR
    return EclipseSymbol.NONE


def simulate_saros_spiral(epoch: CalibrationEpoch) -> list[SarosCell]:
    """
    Run the 223-month simulation starting from epoch, classify each cell.
    paper §4.2: "we ran the DracoNod and we recorded the solar and lunar eclipses
    on their corresponding cells."
    """
    state = LunarCycleState(
        synodic_deg     = 0.0,    # New Moon
        draconic_deg    = 0.0,    # at Node-A
        anomalistic_deg = 0.0,    # at Apogee
    )
    cells: list[SarosCell] = []
    for month in range(1, SAROS_SYNODIC + 1):
        symbol = classify_eclipse(state)
        cells.append(SarosCell(month_number=month, symbol=symbol))
        state = advance_one_synodic_month(state)
    return cells


# ── Gear eccentricity error ───────────────────────────────────────────────────

@dataclass
class GearEccentricity:
    """
    Eccentricity of a gear: centre of rotation offset from geometric centre of teeth.
    Introduces a periodic angular error in the output pointer.
    "The eccentricity error of a gear which is preserved on the ancient prototype" (paper §Abstract).

    This error may explain some missing or extra eclipses in the preserved Saros cells.
    """
    gear_label:       str
    eccentricity_mm:  float      # radial offset
    reference_radius: float      # nominal pitch radius

    def relative_eccentricity(self) -> float:
        """e/R; dimensionless measure of shape imperfection."""
        return self.eccentricity_mm / self.reference_radius

    def max_angular_error_deg(self) -> float:
        """
        Approximate maximum angular position error in degrees.
        For small e/R: error ≈ 2 * (e/R) radians (first-order approximation).
        paper: "the strong impact the Antikythera Mechanism pointers have on the results"
        """
        return math.degrees(2.0 * self.relative_eccentricity())


# ── Penumbral eclipse exclusion rule ─────────────────────────────────────────
# "Penumbral lunar eclipse is difficult to detect"  paper §4.1.
# Three events in two successive cells → invalid (would include undetectable penumbrals).

FORBIDDEN_PATTERNS: list[tuple[EclipseSymbol, EclipseSymbol]] = [
    (EclipseSymbol.BOTH,  EclipseSymbol.LUNAR),   # Σ+Η then Σ
    (EclipseSymbol.SOLAR, EclipseSymbol.BOTH),     # Η then Σ+Η
]


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_saros_constants() -> None:
    # Standard Saros values (paper §3 and Table 1).
    assert SAROS_SYNODIC == 223
    assert SAROS_DRACONIC == 242
    assert SAROS_ANOMALISTIC == 239


def test_example_draconic_advance() -> None:
    # After 1 synodic month the Draconic pointer advances by 360*(223/242) degrees.
    expected = 360.0 * 223 / 242
    state0 = LunarCycleState(0.0, 0.0, 0.0)
    state1 = advance_one_synodic_month(state0)
    assert abs(state1.draconic_deg - expected % 360.0) < 1e-9


def test_example_window_a_width() -> None:
    # Ecliptic window A spans 22.5 + 6.5 = 29.0 degrees total.
    assert abs(WINDOW_A.angular_width() - 29.0) < 1e-9


def test_example_window_contains() -> None:
    # Angle of +3° from Node-A is inside window A (within +6.5°).
    assert WINDOW_A.contains_angle(3.0)
    # Angle of +10° from Node-A is outside window A.
    assert not WINDOW_A.contains_angle(10.0)


def test_example_eccentricity_error() -> None:
    # 0.5 mm eccentricity on a 30 mm gear → ~1.9° max angular error (approx).
    gear = GearEccentricity("e3", 0.5, 30.0)
    assert gear.max_angular_error_deg() > 0.0


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: GeoGebra visualisation of simulation output — UI concern; no abstract structure
# uncovered: full calibrated list of 223 reconstructed eclipse cells — data table; not code structure
# uncovered: Exeligmos timing analysis — arithmetic extension of Saros; no new structures
# uncovered: experimental triangular-tooth gear rig details — physical apparatus; not modeled
# uncovered: Ptolemy Almagest ecliptic limit tables — numerical reference; covered by EclipticWindow values
