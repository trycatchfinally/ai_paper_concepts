"""
FSTC (2007) — "The Mechanics of Banu Musa in the Light of Modern System and Control Engineering"

Review of: Atilla Bir, *"Kitâb al-Hiyal" of Banû Mûsâ bin Shâkir Interpreted in Sense of
Modern System and Control Engineering* (IRCICA, Istanbul, 1990).

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, NamedTuple

# ── Banu Musa brothers and their specialisations ──────────────────────────────

class Brother(Enum):
    MUHAMMAD = auto()   # geometry and astronomy
    AHMAD    = auto()   # mechanics — primary author of Kitab al-hiyal
    AL_HASAN = auto()   # geometry

@dataclass
class BanuMusa:
    """The three sons of Musa ibn Shakir (9th-century Baghdad, Abbasid dynasty)."""
    century: str       = "9th CE"
    city:    str       = "Baghdad"
    dynasty: str       = "Abbasid"
    patron:  str       = "al-Ma'mun (r. 813–833)"   # guardian after their father's death
    mechanic: Brother  = Brother.AHMAD               # Kitab al-hiyal attributed mainly to Ahmad

# ── Kitab al-hiyal: the 100-device catalogue ─────────────────────────────────

class DeviceCategory(Enum):
    TRICK_VESSEL         = auto()   # ~73 devices; aerostatic/hydrostatic pressure effects
    AUTOMATIC_CONTROL    = auto()   # 15 devices; feedback and programmatic behavior
    WATER_JET            = auto()   # 7 devices; fountain designs
    OIL_LAMP             = auto()   # 3 devices; self-trimming / auto-regulated
    BELLOW               = auto()   # 1 device
    LIFTING_MECHANISM    = auto()   # 1 device

@dataclass
class Device:
    """One entry in the 100-device catalogue of Kitab al-hiyal (The Book of Ingenious Devices)."""
    number:   int             # 1–100
    category: DeviceCategory
    description: str
    # paper: identified by sequential model number, e.g. "Model 88-A"
    model_id: str = ""

DEVICE_COUNTS: dict[DeviceCategory, int] = {
    DeviceCategory.TRICK_VESSEL:      73,
    DeviceCategory.AUTOMATIC_CONTROL: 15,
    DeviceCategory.WATER_JET:          7,
    DeviceCategory.OIL_LAMP:           3,
    DeviceCategory.BELLOW:             1,
    DeviceCategory.LIFTING_MECHANISM:  1,
}
# total: 100 devices (review §1)

# ── Mechanical motifs: reusable building blocks ───────────────────────────────

class MotifType(Enum):
    """
    Bir's key insight: all 100 models are assembled from a small set of recurring motifs.
    "Certain motifs are frequently reused … others are rarely used or developed to be
    used only for one determined system." (review §2, quoting Bir ch. 2 pp. 9–10)
    """
    FLOAT_VALVE          = auto()   # valve activated by buoyancy
    CONICAL_VALVE        = auto()   # automatically activated conical valve (§1)
    SIPHON               = auto()   # aerostatic pressure switching
    TURBINE              = auto()   # rotary water-driven element; special symbol in diagrams
    BALANCED_VALVE       = auto()   # 2- or 3-position; hardest to model (Bir ch. 2, "Motif 6")
    ELEVATION_TANK       = auto()   # head-pressure supply (e.g. fountain A1)
    FEEDBACK_CONTROLLER  = auto()   # closed-loop pressure regulation (§1)

@dataclass
class Motif:
    """A reusable mechanical sub-system that appears across multiple device models."""
    kind:  MotifType
    # physical_principle: which of aerostatics / hydrostatics drives this motif
    physical_principle: str
    # linear: True when the motif can be approximated by a linear transfer function
    linear: bool

# ── System-engineering model (Bir's methodology) ─────────────────────────────

# Transfer function: Laplace-domain ratio of output to input (all initial conditions = 0)
# paper: "the transfer function of a linear system is defined as the Laplace transformed
#          ratio of the output variable to the input variable" (review §2)
TransferFunction = str   # symbolic, e.g. "K / (s + a)"

@dataclass
class LinearBlock:
    """A linear or linearized element in a block diagram."""
    label:             str
    transfer_function: TransferFunction

@dataclass
class NonlinearBlock:
    """
    An element whose input–output relationship cannot be linearized.
    "The unlinearized elements … are shown in the models through non-linear blocks.
    These nonlinear blocks are drawn double-framed … the input-output relation is
    drawn in cartesian coordinates." (review §2)
    """
    label:            str
    # characteristic: sampled (input, output) pairs approximating the curve
    characteristic:   list[tuple[float, float]] = field(default_factory=list)

class LogicElementKind(Enum):
    SWITCH    = auto()   # symbol used for valves and taps
    MEMORY    = auto()   # latching behavior across state changes
    TURBINE   = auto()   # special derived symbol (review §2)

@dataclass
class LogicElement:
    """Logic and memory elements in the block diagram."""
    kind:  LogicElementKind
    label: str

BlockComponent = LinearBlock | NonlinearBlock | LogicElement   # union for block diagram nodes

@dataclass
class BlockDiagram:
    """
    Complete system model for one device in Bir's methodology.
    Equivalent to Bir's derived block diagram for a given device number.
    """
    device:     Device
    motifs:     list[Motif]
    components: list[BlockComponent]
    # notes: captures modelling choices and assumptions (Bir ch. 2 methodology)
    notes: str = ""

# ── Hydrostatic / aerostatic pressure principles ─────────────────────────────

class PhysicalPrinciple(Enum):
    """The two physics domains that underlie virtually all 100 devices. (review §1)"""
    HYDROSTATIC  = auto()   # liquid-pressure effects
    AEROSTATIC   = auto()   # air-pressure / pneumatic effects

@dataclass
class SwitchingMechanism:
    """
    The core innovation of the trick vessels: effects obtained by switching mechanisms
    operated by 'small variations in aerostatic and hydraulic pressures'. (review §1)
    """
    trigger:   PhysicalPrinciple
    threshold: float              # pressure differential that trips the switch (arbitrary units)
    valve:     MotifType          # which valve kind implements the switch

# ── Trick vessel examples ─────────────────────────────────────────────────────

@dataclass
class ThreeColorPitcher:
    """
    Trick vessel: three liquids poured in succession discharge in pour order when tap opened.
    Demonstrates ordered aerostatic switching. (review §1)
    """
    colors:   tuple[str, str, str] = ("red", "blue", "green")   # pour sequence = discharge sequence
    mechanism: str = "aerostatic switching with sequential siphon isolation"

@dataclass
class ReplenishingBasin:
    """
    Trick vessel: refills when small amounts are extracted; does not refill for large extractions.
    Demonstrates threshold-dependent feedback. (review §1)
    """
    small_threshold_l: float = 0.1    # litres; below this → replenish
    large_threshold_l: float = 0.5    # litres; above this → no replenish
    mechanism: str = "differential float-valve with two conical valve positions"

# ── Self-trimming oil lamp (automatic control example) ────────────────────────

@dataclass
class SelfTrimmingLamp:
    """
    Oil lamp in which wick is automatically regulated and oil level automatically controlled.
    One of 3 oil-lamp devices; illustrates closed-loop control. (review §1, Figure 2)
    """
    control_variable:  str = "oil level"      # regulated quantity
    actuator:          str = "float valve"    # paper: buoyancy-driven oil feed
    wick_regulation:   str = "automatic"      # paper: self-trimming

# ── Fountain Model 88-A: lily / shield / spear modes ─────────────────────────

class FountainShape(Enum):
    LILY   = auto()   # water rotates tangentially up through inclined pipes then spreads
    SHIELD = auto()   # cover at end-k deflects into thin rotating membrane
    SPEAR  = auto()   # full pressure from end-a; thick column falls back as drops

@dataclass
class FountainBody:
    """
    Internal geometry of Model 88-A fountain. (review §2, pp. 188)
    Two sections separated by partition z-e; five inclined pipes h connect them.
    """
    lower_section: str = "receives water from tank-d via pipe d-b"
    upper_section: str = "pressurised through pipes h; discharges at end k"
    funnel:        str = "reversed funnel over partition z-e; end a squirts drops"
    pipes_h_count: int = 5    # inclined pipes connecting lower to upper section

@dataclass
class Fountain88A:
    """Model 88-A: fountain spurting water as lily, shield, or spear shape. (review §2)"""
    model_id: str         = "88-A"
    body:     FountainBody = field(default_factory=FountainBody)
    shape:    FountainShape = FountainShape.LILY

# ── Bir's modern re-analysis methodology ─────────────────────────────────────

@dataclass
class SystemAnalysis:
    """
    Bir's methodology: treat each device as a system, decompose into motifs,
    derive dynamic equations, build block diagrams. (review §2)
    The only method that 'fully explains how all these devices worked'. (review §2)
    """
    device:         Device
    motif_models:   list[Motif]
    block_diagram:  BlockDiagram
    # chosen_model: when multiple models are possible, one is selected and kept consistent
    chosen_model:   str = ""

# ── Historical lineage ────────────────────────────────────────────────────────

class Source(NamedTuple):
    author: str
    title:  str
    year:   int

PRECURSORS: list[Source] = [
    Source("Heron of Alexandria", "Pneumatica",       ~60),    # paper: Kitab al-hiyal based partly on Heron
    Source("Philon of Byzantium", "Pneumatica",      ~250),    # paper: also referenced by Banu Musa
]

TRANSLATIONS: list[Source] = [
    Source("Wiedemann & Hauser", "German partial translation",            1915),
    Source("Donald R. Hill",     "English translation and annotation",    1979),
    Source("Ahmad Y. al-Hassan", "Critical edition of Arabic text",       1981),
    Source("Atilla Bir",         "Modern systems-engineering analysis",   1990),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_device_catalogue() -> None:
    # verify that the device category counts sum to 100 (review §1)
    total = sum(DEVICE_COUNTS.values())
    assert total == 100

def test_example_trick_vessel_switching() -> None:
    # illustrate threshold-dependent switching in the replenishing basin
    basin = ReplenishingBasin()
    drawn = 0.05  # litres
    replenish = drawn < basin.small_threshold_l
    assert replenish is True

    drawn_large = 0.8
    replenish_large = drawn_large < basin.small_threshold_l
    assert replenish_large is False

def test_example_fountain_modes() -> None:
    # demonstrate that model 88-A supports three shape modes
    shapes = list(FountainShape)
    assert FountainShape.LILY   in shapes
    assert FountainShape.SHIELD in shapes
    assert FountainShape.SPEAR  in shapes

def test_example_block_diagram_construction() -> None:
    # build a minimal block diagram for a float-valve motif
    motif = Motif(
        kind=MotifType.FLOAT_VALVE,
        physical_principle="hydrostatic",
        linear=True,
    )
    linear_blk = LinearBlock(
        label="float_valve_transfer",
        transfer_function="K / (tau*s + 1)",   # first-order lag
    )
    device = Device(
        number=1,
        category=DeviceCategory.AUTOMATIC_CONTROL,
        description="Self-trimming oil lamp",
        model_id="lamp-1",
    )
    diagram = BlockDiagram(device=device, motifs=[motif], components=[linear_blk])
    assert len(diagram.components) == 1
    assert diagram.components[0] == linear_blk

def test_example_balanced_valve_nonlinear() -> None:
    # Balanced valve with 2 or 3 positions is the hardest motif to model (review §2 "Motif 6")
    valve = NonlinearBlock(
        label="balanced_valve_3pos",
        characteristic=[(0.0, 0.0), (0.5, 0.3), (1.0, 1.0)],   # simplified curve
    )
    assert len(valve.characteristic) == 3

def test_example_lineage() -> None:
    # confirm the intellectual chain: Greek sources → Banu Musa → Bir's modern analysis
    assert len(PRECURSORS) == 2
    assert len(TRANSLATIONS) == 4
    bir_entry = TRANSLATIONS[-1]
    assert bir_entry.author == "Atilla Bir"
    assert bir_entry.year == 1990

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: exact Laplace-domain derivations for each motif — symbolic math; code adds no insight
# uncovered: full device specifications for all 100 entries — catalogue data, not conceptual
# uncovered: astronomical observations (latitude measurement, star Regulus) — outside scope of mechanics article
# uncovered: geometry treatise (Kitab masahat al-ashkal) — separate work; article focuses on Kitab al-hiyal
# uncovered: Thabit ibn Qurra patronage network — historical context only, no system-engineering content
# uncovered: alternating hot/cold fountain (A2) — similar motif to A1 elevation tank; no new model type
