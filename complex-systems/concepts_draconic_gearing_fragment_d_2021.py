"""
Voulgaris, Mouratidis & Vossinakis (2022) — "Assembling the Fragment D on the
Antikythera Mechanism: Its Role and Operation in the Draconic Gearing"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum

# ── Four lunar cycles ──────────────────────────────────────────────────────────
# The Antikythera Mechanism era knew four lunar cycles.  Three are preserved in
# surviving gearing; the Draconic is the subject of this paper.

class LunarCycle(Enum):
    SYNODIC      = "synodic"       # New Moon → New Moon; main calendar unit
    SIDEREAL     = "sidereal"      # Moon returns to same star background
    ANOMALISTIC  = "anomalistic"   # Moon returns to Apogee; variable angular speed
    DRACONIC     = "draconic"      # Moon crosses same Ecliptic node; governs eclipses
    # paper: "The four well known lunar motions … extensively observed and studied"


# Cycle durations in days (Hellenistic-era values; paper Table 1).
CYCLE_DAYS: dict[LunarCycle, float] = {
    LunarCycle.SYNODIC:     29.530,
    LunarCycle.SIDEREAL:    27.322,
    LunarCycle.ANOMALISTIC: 27.555,
    LunarCycle.DRACONIC:    27.212,   # = 27d 5h 5m 35.8s (true); rounded in paper
}

# Saros equivalences: 223 Synodic = 242 Draconic = 239 Anomalistic = 241 Sidereal (approx).
SAROS_SYNODIC     = 223
SAROS_DRACONIC    = 242    # paper §3 and Table 1
SAROS_ANOMALISTIC = 239


# ── Gear trains encoding the three preserved cycles ───────────────────────────

@dataclass
class GearTrain:
    """
    Represents one gear train on the Antikythera Mechanism and the cycle it encodes.
    """
    name:       str
    encodes:    LunarCycle
    tooth_counts: list[int]   = field(default_factory=list)
    # e.g. Metonic: c2/d1 * d2 = (2 × 127) = 254 Sidereal months (paper §1)


SYNODIC_TRAIN = GearTrain(
    "Lunar-Disc / bin-axis", LunarCycle.SYNODIC,
    tooth_counts=[],   # primary input axis; fastest rotating
)

SIDEREAL_TRAIN = GearTrain(
    "Metonic", LunarCycle.SIDEREAL,
    tooth_counts=[254],  # (c2/d1)*d2 = 2*127 = 254 (paper §1)
)

ANOMALISTIC_TRAIN = GearTrain(
    "pin-and-slot k1/k2 on e3", LunarCycle.ANOMALISTIC,
    tooth_counts=[],  # eccentric off-axis pin converts constant → variable speed
)


# ── Pin-and-slot mechanism (Anomalistic encoding) ──────────────────────────────

@dataclass
class PinSlotMechanism:
    """
    Two gears (k1/k2) mounted off-axis on large gear e3.

    The offset between k1 and k2 centers means torque transfer produces a
    periodically variable angular velocity — encoding the Moon's speed variation
    between Apogee (slow) and Perigee (fast).  Paper §3.
    """
    carrier_gear:  str = "e3"    # large gear; k-axis is on-board
    pin_gear:      str = "k1"
    slot_gear:     str = "k2"
    axis_offset:   bool = True   # centres do NOT coincide (eccentric)


# ── Fragment D and the Draconic gear r1 ───────────────────────────────────────

@dataclass
class FragmentD:
    """
    Unplaced fragment carrying gear r1 (detected in radiographies by C. Karakalos).

    Two competing hypotheses for its position:
      (a) Freeth & Jones (2012), Freeth et al. (2021): part of hypothetical
          planet-indication gearing (requires >33 hypothetical gears + >40 moving parts).
      (b) This paper: part of the Draconic gearing — requires only ONE hypothetical gear.
    Paper §2 argues (b) is mechanically consistent with AMRP tomographies.
    """
    gear_label:  str  = "r1"
    preserved:   bool = True    # "preserved in excellent condition" (paper §Abstract)

    # Proposed engagement: r1 meshes with gear a1 (which meshes with b1).
    proposed_mesh: str = "a1"   # paper §4 and §Supplementary Material


class FragmentDHypothesis(Enum):
    PLANET_GEARING  = "planet_indication"   # Freeth et al. 2021; many hypothetical parts
    DRACONIC_GEARING = "draconic"           # this paper; minimal hypothetical parts


# ── Draconic gearing structure ─────────────────────────────────────────────────

@dataclass
class DraconicGearing:
    """
    Proposed gear train representing the Draconic (nodal) cycle.

    Output: Draconic pointer rotating around a Draconic scale.
    Scale features: a circle (lunar orbit) + engraved line-diameter (Line of Nodes).
    Eclipse condition: Draconic pointer within ecliptic-limit arc at New/Full Moon.
    Paper §3 and §Abstract.
    """
    hypothetical_gears: int = 1     # minimum needed; contrast with >33 for planet hypothesis
    draconic_pointer:   str = "Draconic_pointer"
    line_of_nodes:      str = "engraved_diameter"  # parallels the Zodiac month ring plane
    # "Fragment D(raconic)" — paper's label for gear r1 once its role is established


@dataclass
class DraconicScale:
    """
    Circular dial for the Draconic pointer.

    Two ecliptic-limit arcs (A and B, one per node) define the windows in which
    New/Full Moon → eclipse possible.  Paper §3.
    """
    ecliptic_window_a_degrees: tuple[float, float] = (-22.5, 6.5)   # CCW from Node-A
    ecliptic_window_b_degrees: tuple[float, float] = (-16.9, 5.4)   # CCW from Node-B
    # Asymmetric limits; calibrated against preserved Saros spiral events (paper §4.2).


# ── Eclipse condition ──────────────────────────────────────────────────────────

@dataclass
class EclipseCondition:
    """
    Eclipse occurs when BOTH conditions hold simultaneously (paper §3):
      1. Moon is at New Moon (solar eclipse) or Full Moon (lunar eclipse).
      2. Draconic pointer is within the ecliptic-limit arc.
    """
    synodic_phase:    str    # "new_moon" or "full_moon"
    draconic_in_arc:  bool   # pointer inside ecliptic window

    def eclipse_possible(self) -> bool:
        return self.draconic_in_arc and self.synodic_phase in ("new_moon", "full_moon")


# ── Functional model and experimental setup ───────────────────────────────────

@dataclass
class FunctionalModel:
    """
    Bronze reconstruction of the Antikythera Mechanism used to test mechanical
    hypotheses (paper §2, FRAMe Project).

    A pulley on the Lunar Disc + electric motor drives the input axis so that
    pointer motion can be observed in real time.
    """
    project:       str  = "FRAMe"
    input_axis:    str  = "Lunar_Disc"    # paper argues this, not crank a1, is the input
    drive_method:  str  = "belt_and_motor"


class GearToothProfile(Enum):
    TRIANGULAR = "triangular"   # ancient prototype; paper §Abstract and experimental §


@dataclass
class EccentricityError:
    """
    Gear eccentricity: centre of rotation ≠ centre of teeth circle.
    Paper §Abstract: "eccentricity error of a gear which is preserved on the ancient prototype"

    Eccentricity introduces a periodic position error in the output pointer,
    which may explain some of the 'missing' eclipses in the preserved Saros spiral.
    """
    gear_label:       str
    eccentricity_mm:  float    # radial offset of rotation centre
    # Experimental triangular-tooth gear rigs quantify how error propagates (paper §Abstract).


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_saros_equivalences() -> None:
    # 1 Saros = 223 Synodic = 242 Draconic (approximately).
    assert SAROS_SYNODIC == 223
    assert SAROS_DRACONIC == 242


def test_example_eclipse_condition() -> None:
    # New Moon + pointer inside arc → eclipse possible.
    cond = EclipseCondition(synodic_phase="new_moon", draconic_in_arc=True)
    assert cond.eclipse_possible()

    # New Moon but pointer outside arc → no eclipse.
    cond2 = EclipseCondition(synodic_phase="new_moon", draconic_in_arc=False)
    assert not cond2.eclipse_possible()


def test_example_minimal_hypothetical_gears() -> None:
    # Draconic hypothesis requires only 1 hypothetical gear (paper §Abstract).
    dg = DraconicGearing()
    assert dg.hypothetical_gears == 1


def test_example_cycle_ranking() -> None:
    # Draconic month is the shortest of the four lunar cycles.
    values = list(CYCLE_DAYS.values())
    assert CYCLE_DAYS[LunarCycle.DRACONIC] == min(values)


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: DracoNod Python simulation internals — separate software artifact; not this paper's contribution to model
# uncovered: bronze reconstruction mechanical dimensions — engineering drawings; no abstract structure
# uncovered: Ptolemy vs. calibrated ecliptic limits comparison — numerical table; covered by DraconicScale values
# uncovered: detailed gear tooth count derivation for Draconic ratio — arithmetic walk-through; no new data structure
