"""
Hakimov et al. (2024) — "Mechanical Marvels: Innovations in Engineering During the Islamic Golden Age"
Archives for Technical Sciences 2024, 31(2), 159-167

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

# ── Core device taxonomy ───────────────────────────────────────────────────────

class DeviceCategory(Enum):
    WATER_CLOCK   = auto()   # §"Water Clocks and Automaton" — timekeepers driven by regulated flow
    AUTOMATON     = auto()   # §"Al-Jazari" — self-acting mechanical figures
    WATER_RAISING = auto()   # §"Innovations in Water Management" — noria, saqiya, piston pump
    WATER_SUPPLY  = auto()   # qanat, aqueduct — conveyance and distribution
    MUSICAL       = auto()   # §"Banu Musa" — programmable flute player


class PowerSource(Enum):
    WATER_FLOW    = auto()   # kinetic energy of flowing water (noria, water clock)
    ANIMAL        = auto()   # ox or donkey turning saqiya gearwork
    GRAVITY       = auto()   # falling weight or draining vessel (pulleys in Castle Clock)
    PNEUMATIC     = auto()   # controlled airflow (Banu Musa flute player, §"Banu Musa")


class DriveTransmission(Enum):
    """Mechanical elements named in §"Influence on European Engineering" (Table 2)."""
    CRANKSHAFT      = auto()   # converts rotary motion ↔ linear; water-lifting machines and sawmills
    SEGMENTAL_GEAR  = auto()   # partial-tooth gear allowing intermittent motion; precise control
    VALVE           = auto()   # one-way flow control in reciprocating pump (§"Al-Jazari")
    SUCTION_PIPE    = auto()   # negative-pressure lift; double-acting pump (§"Al-Jazari")
    BUCKET_RIM      = auto()   # noria bucket array on wheel periphery (§"Noria")


# ── Hydraulic control: flow regulation ────────────────────────────────────────

@dataclass
class FlowRegulator:
    """
    Core timing element inside every water clock and automaton.
    Paper: water flow between containers governs figure movement and time display.
    §"Water Clocks and Automaton": "regulating the flow of water between containers,
    often showing the passage of time through the gradual filling or draining of a vessel."
    """
    vessel_volume_liters:   float         # capacity of the float-chamber or basin
    orifice_diameter_mm:    float         # controls drip rate → period of each action cycle
    current_fill_fraction:  float = 0.0   # 0.0 = empty, 1.0 = full

    def ticks_per_half_hour(self) -> float:
        # paper: Elephant Clock actions fire every half-hour (§"Water Clocks and Automaton")
        fill_rate = self.orifice_diameter_mm ** 2   # proportional to cross-section area
        return (self.vessel_volume_liters * 0.5) / (fill_rate + 1e-9)


# ── Al-Jazari's Elephant Clock ─────────────────────────────────────────────────

@dataclass
class AutomatonFigure:
    """
    One animated figure within a composite automaton device.
    Paper uses "robotic figure", "humanoid robot", "dragon" (§"Water Clocks and Automaton").
    """
    name:           str
    action:         str               # e.g. "strikes cymbal", "swivels head", "writes on tablet"
    trigger_fill:   float             # fraction of regulator fill that fires this action (0–1)


@dataclass
class ElephantClock:
    """
    Al-Jazari's most famous device (§"Water Clocks and Automaton", Table 1).
    Over 3 m tall; internal aquarium inside elephant body drives coordinated figure sequence.
    Paper: "Elephant Clock" — integration of Indian, Greek, Egyptian cultural elements.
    """
    height_meters:     float = 3.2
    regulator:         FlowRegulator = field(
        default_factory=lambda: FlowRegulator(
            vessel_volume_liters=20.0,
            orifice_diameter_mm=4.0,
        )
    )
    figures:           list[AutomatonFigure] = field(default_factory=list)

    def __post_init__(self) -> None:
        # paper: dragon swivels, robotic figure strikes cymbal, scribe writes — every half-hour
        self.figures = [
            AutomatonFigure("dragon",        "swivels head",       trigger_fill=0.5),
            AutomatonFigure("robotic_scribe","strikes cymbal",      trigger_fill=0.5),
            AutomatonFigure("writing_scribe","writes on tablet",    trigger_fill=0.5),
        ]

    def tick(self, elapsed_fraction: float) -> list[str]:
        """Return list of actions triggered at this fill fraction."""
        self.regulator.current_fill_fraction = elapsed_fraction
        return [
            f.action for f in self.figures
            if abs(self.regulator.current_fill_fraction - f.trigger_fill) < 0.05
        ]


# ── Al-Jazari device catalogue (Table 1) ──────────────────────────────────────

@dataclass
class AlJazariDevice:
    """One entry in the paper's Table 1 taxonomy of Al-Jazari's water clocks and automata."""
    name:             str
    description:      str
    functionality:    str
    innovative_aspect: str
    power_source:     PowerSource
    drive:            Optional[DriveTransmission] = None


ALJAZARI_DEVICES: list[AlJazariDevice] = [
    AlJazariDevice(
        name              = "Elephant Clock",
        description       = "Timepiece integrating cultural elements with automated figures",
        functionality     = "Told time; automated sequences via water-regulated figure movements",
        innovative_aspect = "Cultural integration; complex automaton system powered by water",
        power_source      = PowerSource.WATER_FLOW,
        drive             = DriveTransmission.VALVE,
    ),
    AlJazariDevice(
        name              = "Castle Clock",
        description       = "Monumental clock as castle with automated musicians and zodiac indicators",
        functionality     = "Displayed time, seasonal changes, astrological data via pulleys/weights",
        innovative_aspect = "Combined astronomy, hydraulics, mechanical engineering; automated musicians",
        power_source      = PowerSource.GRAVITY,
        drive             = DriveTransmission.SEGMENTAL_GEAR,
    ),
    AlJazariDevice(
        name              = "Water-Powered Scribe",
        description       = "Water-driven scribe automaton simulating writing",
        functionality     = "Arm moved to simulate writing, controlled by water flow",
        innovative_aspect = "Early automated writing; fluid dynamics controlling human-like action",
        power_source      = PowerSource.WATER_FLOW,
        drive             = DriveTransmission.CRANKSHAFT,
    ),
    AlJazariDevice(
        name              = "Peacock Fountain",
        description       = "Ornate fountain with peacock and automated figurines dispensing water",
        functionality     = "Ornamental and practical water distribution; hidden channels",
        innovative_aspect = "Advanced fluid mechanics; ornamental design for public display",
        power_source      = PowerSource.WATER_FLOW,
    ),
    AlJazariDevice(
        name              = "Basin of Two Scribes",
        description       = "Large basin with two automated scribes writing letters in sync",
        functionality     = "Demonstrated synchronized automation via water-pressure-controlled arms",
        innovative_aspect = "Precise synchronization using hydraulics; detailed craftsmanship",
        power_source      = PowerSource.WATER_FLOW,
    ),
]


# ── Double-acting reciprocating piston pump ────────────────────────────────────

@dataclass
class Cylinder:
    diameter_mm:  float
    stroke_mm:    float

    def swept_volume_ml(self) -> float:
        import math
        radius = self.diameter_mm / 2
        return math.pi * radius ** 2 * self.stroke_mm / 1000.0


@dataclass
class ReciprocatingPistonPump:
    """
    Al-Jazari's double-acting pump with valves and suction pipe (§"Al-Jazari").
    Paper: "first known reciprocating piston pump, with double-acting cylinders and valves."
    Ancestor of the modern reciprocating pump.
    """
    cylinders:       list[Cylinder]         # double-acting: two cylinders in alternating phase
    drive:           DriveTransmission = DriveTransmission.CRANKSHAFT
    has_suction_pipe: bool = True           # paper: key innovation enabling negative-pressure lift
    phase_offset_deg: float = 180.0        # cylinders 180° out of phase → near-continuous flow

    def flow_per_stroke_ml(self) -> float:
        return sum(c.swept_volume_ml() for c in self.cylinders)


# ── Banu Musa brothers: programmable automata ─────────────────────────────────

class ProgramElement(Enum):
    """
    Control primitives present in Banu Musa devices (§"Banu Musa Brothers").
    "Kitab al-Hiyal" — feedback mechanisms and programmable elements.
    """
    FEEDBACK_VALVE     = auto()   # float-controlled valve maintaining constant head
    TIMED_RELEASE      = auto()   # metered orifice releasing at a calibrated interval
    AIRFLOW_ROUTING    = auto()   # directed air through chambers to produce melodic tones


@dataclass
class ProgrammableFlutePlayer:
    """
    Mechanical automaton playing multiple melodies (§"Banu Musa Brothers").
    Paper: "manipulation of airflow in its interior could play many different melodies";
    first mechanical device with a pre-programmed sequence of discrete actions.
    """
    melody_count:       int                        # number of distinct programmed sequences
    control_elements:   list[ProgramElement]       # primitives composing the program
    power_source:       PowerSource = PowerSource.PNEUMATIC

    def program_depth(self) -> int:
        """Rough measure: distinct control primitives × melody count."""
        return len(self.control_elements) * self.melody_count


BANU_MUSA_FLUTE = ProgrammableFlutePlayer(
    melody_count     = 4,                # illustrative; paper does not specify exact count
    control_elements = [
        ProgramElement.AIRFLOW_ROUTING,
        ProgramElement.TIMED_RELEASE,
        ProgramElement.FEEDBACK_VALVE,
    ],
)


# ── Water management systems ───────────────────────────────────────────────────

@dataclass
class Qanat:
    """
    Underground channel tapping subterranean aquifer (§"Qanats").
    Paper: "indigenous to ancient Persia but perfected and diffused by the engineers of Islam";
    series of vertical shafts linked by gently-sloped tunnels; no pumps required.
    """
    length_km:           float
    gradient_per_km_m:   float   # typical: a few centimetres per km; gravity-driven flow
    shaft_count:         int     # vertical access shafts for maintenance
    origin_region:       str     # historically: Iran, Arabian Peninsula; spread to North Africa, Spain

    def head_loss_m(self) -> float:
        return self.gradient_per_km_m * self.length_km


@dataclass
class Noria:
    """
    Overshot water wheel with bucket or pot rim (§"Noria (Water Wheels)").
    Paper: wheels up to 20 m high; common in Syria, Spain, North Africa.
    """
    diameter_m:    float          # paper: "some over 20 meters high"
    bucket_count:  int            # evenly spaced on wheel rim
    power_source:  PowerSource = PowerSource.WATER_FLOW   # river current turns wheel

    def lift_height_m(self) -> float:
        """Maximum elevation gain ≈ wheel diameter."""
        return self.diameter_m


@dataclass
class Saqiya:
    """
    Animal-powered water-lifting device (§"Saqiya (Water-Lifting Devices)").
    Paper: "vertical wheel with attached buckets … turned in a circular path";
    incorporates gears and cranks; used in Egypt, Levant, Maghreb.
    """
    power_source:     PowerSource = PowerSource.ANIMAL    # ox or donkey
    drive:            DriveTransmission = DriveTransmission.CRANKSHAFT
    has_gear_train:   bool = True   # paper: "incorporated gears and cranks"
    bucket_count:     int = 12


# ── Knowledge-transmission pathway ────────────────────────────────────────────

@dataclass
class KnowledgeTransfer:
    """
    Represents one channel by which Islamic engineering reached European practice
    (§"Influence on European Engineering", Table 2).
    Paper: Latin translations of Arabic manuscripts were the primary vector.
    """
    innovation:        str
    transmission_mode: str       # e.g. "translated Arabic manuscripts", "direct observation"
    european_impact:   str
    long_term_legacy:  str


TRANSFER_TABLE: list[KnowledgeTransfer] = [
    KnowledgeTransfer(
        innovation       = "Crankshaft",
        transmission_mode= "Translated Arabic manuscripts (Al-Jazari, Banu Musa)",
        european_impact  = "Fundamental in sawmills and mechanical hammers; medieval Europe",
        long_term_legacy = "Core component of modern automotive and industrial machinery",
    ),
    KnowledgeTransfer(
        innovation       = "Segmental Gears",
        transmission_mode= "Latin translations; direct observation by European travellers",
        european_impact  = "Enabled complex clock mechanisms; early European horology",
        long_term_legacy = "Paved way for complex mechanical clocks and astronomical devices",
    ),
    KnowledgeTransfer(
        innovation       = "Water-Powered Machinery",
        transmission_mode= "Translations; adapted in European water-powered mills and factories",
        european_impact  = "Laid groundwork for Industrial Revolution water power use",
        long_term_legacy = "Transformed European industry efficiency; drove economic expansion",
    ),
    KnowledgeTransfer(
        innovation       = "Noria Systems",
        transmission_mode= "Knowledge spread via translated texts and direct interactions",
        european_impact  = "Inspired similar designs; enhanced agricultural productivity",
        long_term_legacy = "Contributed to improved agricultural techniques in Europe",
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_elephant_clock_half_hour_actions() -> None:
    # verify all three figures fire at the half-hour mark
    clock = ElephantClock()
    actions = clock.tick(0.5)
    assert len(actions) == 3


def test_example_reciprocating_pump_flow() -> None:
    # double-acting pump: two cylinders out of phase give near-continuous delivery
    pump = ReciprocatingPistonPump(
        cylinders=[Cylinder(diameter_mm=80, stroke_mm=200),
                   Cylinder(diameter_mm=80, stroke_mm=200)],
    )
    assert pump.flow_per_stroke_ml() > 0
    assert pump.phase_offset_deg == 180.0


def test_example_flute_player_program_depth() -> None:
    # programmable flute: program depth = primitives × melody count
    depth = BANU_MUSA_FLUTE.program_depth()
    assert depth == 3 * 4


def test_example_qanat_head_loss() -> None:
    # 10 km qanat at 0.5 m/km gradient → 5 m total head
    q = Qanat(length_km=10, gradient_per_km_m=0.5, shaft_count=20, origin_region="Iran")
    assert abs(q.head_loss_m() - 5.0) < 1e-9


def test_example_noria_lift_height() -> None:
    # lift height ≈ wheel diameter; paper notes wheels over 20 m
    big_noria = Noria(diameter_m=20.0, bucket_count=24)
    assert big_noria.lift_height_m() == 20.0


def test_example_aljazari_device_catalogue() -> None:
    # all five Table 1 devices are represented
    names = {d.name for d in ALJAZARI_DEVICES}
    assert "Elephant Clock" in names
    assert "Castle Clock" in names
    assert len(ALJAZARI_DEVICES) == 5


def test_example_transfer_table_coverage() -> None:
    # Table 2 has four named Islamic-to-European transfers
    assert len(TRANSFER_TABLE) == 4
    assert all(t.long_term_legacy for t in TRANSFER_TABLE)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: variable-day-length display in water clocks — paper mentions zodiac pointers
#   and adjustable displays accounting for seasonal day length variation (§"Water Clocks");
#   the astronomical calculation would obscure the mechanical concept
# uncovered: Banu Musa mathematical contributions (conic sections, geometry) — paper
#   mentions them briefly; no engineering mechanism to model; pure mathematics
# uncovered: aqueduct construction details (stone-and-mortar precision, gradient maintenance)
#   — paper discusses Cordoba and Baghdad aqueducts (§"Advanced Aqueduct Systems") but
#   civil-engineering geometry does not add insight beyond the Qanat dataclass above
# uncovered: feedback-controlled self-trimming lamp (Banu Musa) — paper lists it as
#   one device among 100+ in Kitab al-Hiyal; same feedback-valve primitive as FlutePlayer
# uncovered: cross-cultural symbolism of Elephant Clock (Indian, Greek, Egyptian elements)
#   — cultural semiotics; not mechanically modelable
