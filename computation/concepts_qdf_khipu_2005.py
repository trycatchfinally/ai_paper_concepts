"""
Izquierdo Peña (2005) — "The QDF file format: an electronic system to describe ancient andean khipus"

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

# ── Color Encoding ────────────────────────────────────────────────────────────

@dataclass
class ColorRGB:
    """Paper §4.1.2 — <color_rgb/> tag; HTML hex triplet #rrggbb."""
    value: str   # e.g. "#8B4513" — paper: matches HTML color format

@dataclass
class ColorICCNBS:
    """Paper §4.1.3 — <color_iccnbs/> tag; ISCC-NBS color naming system."""
    value: str   # e.g. "moderate reddish brown"

# ── Material / Media ──────────────────────────────────────────────────────────

class LengthUnit(Enum):
    """Paper §5 — <metric_unit/> tag; one of three allowed length units."""
    MM = "mm"   # millimeters
    CM = "cm"   # centimeters
    IN = "in"   # inches

@dataclass
class MaterialItem:
    """
    Paper §4.1 — <material_item> </material_item>; describes one cord material.
    Minimal building material or a mixture of prior materials.
    """
    label:       str              # paper: 'label' parameter — ID for later reference
    description: str              # paper: §4.1.1 — "wool", "cotton", or mix description
    color_rgb:   Optional[ColorRGB]   = None
    color_iccnbs: Optional[ColorICCNBS] = None
    mix:         list[str]        = field(default_factory=list)  # paper §4.1.4 — ref to prior labels

# ── Knot Types ────────────────────────────────────────────────────────────────

class KnotType(Enum):
    """Paper §6.1.3 — knots section; Andean quipu knot taxonomy."""
    SINGLE      = "S"   # paper: S-knot (simple overhand)
    LONG        = "L"   # paper: L-knot (long knot, value = turn count)
    FIGURE_EIGHT = "E"  # paper: figure-eight knot; typically encodes digit 1

@dataclass
class Knot:
    """Paper §6.1.3 — one knot in the knots section of a cord."""
    knot_type:  KnotType
    turns:      int = 1        # paper: for long knots, number of turns encodes digit value
    position:   float = 0.0   # distance from cord top in metric_unit

# ── Pendants and Cords ────────────────────────────────────────────────────────

class CordDirection(Enum):
    """Paper §6.1 — attachment direction of a pendant to the main cord."""
    RECTO  = "r"   # paper: attached to front face of main cord
    VERSO  = "v"   # paper: attached to back face

class SpinDirection(Enum):
    """Paper §6.1 — ply/spin direction of the cord fiber."""
    S = "S"   # paper: S-spin
    Z = "Z"   # paper: Z-spin

@dataclass
class Transcription:
    """
    Paper §6.1.4 — <transcription> section; researcher's reading of a pendant's numeric value.
    The paper stores values, units, and data category here.
    """
    value:    Optional[str] = None    # decoded numeric or textual value
    units:    str            = ""
    category: str            = ""     # e.g. "census", "tribute", "calendar"

@dataclass
class Cord:
    """
    Paper §6.1 — a single pendant (subordinated cord) attached to the main cord or
    another pendant. Khipu structure is hierarchical — like a filesystem of directories
    and files (paper §1 introduction comparison).
    """
    length:     float                        # in metric_unit
    color:      str                          # references a MaterialItem label
    direction:  CordDirection                = CordDirection.RECTO
    spin:       SpinDirection                = SpinDirection.S
    knots:      list[Knot]                   = field(default_factory=list)   # paper §6.1.3
    pendants:   list["Cord"]                 = field(default_factory=list)   # paper §6.1.1 — subsidiary cords
    media:      list[str]                    = field(default_factory=list)   # paper §6.1.2 — material labels
    transcription: Optional[Transcription]  = None                          # paper §6.1.4

# ── Catalog Header ────────────────────────────────────────────────────────────

@dataclass
class Author:
    """Paper §3.4 — <author> subsection; researcher who encoded the QDF file."""
    name:        str
    institution: str = ""   # paper §3.4.2 — optional
    year:        str = ""   # paper §3.4.3 — year of QDF generation
    email:       str = ""   # paper §3.4.4
    address:     str = ""   # paper §3.4.5

@dataclass
class CatalogHeader:
    """
    Paper §3 — <about> section; identification metadata for the khipu.
    source and codename are required; all others optional.
    """
    source:    str              # paper §3.1 — archaeological origin or museum location
    codenames: list[str]        # paper §3.3 — ≥1 researcher identifier codes
    dating:    str = ""         # paper §3.2 — known dating of the khipu
    authors:   list[Author] = field(default_factory=list)  # paper §3.4
    comment:   str = ""         # paper §3.5

# ── Top-Level Quipu Document ──────────────────────────────────────────────────

@dataclass
class Quipu:
    """
    Paper §2 — top-level QDF document structure (<quipu> root element).
    Four ordered sections: catalog header, media index, metric unit, maincord.
    Paper §1: 'a khipu is composed of a main cord where subordinated cords with
    knots are attached, following a hierarchical order, very similar to the layout
    of directories and files present on a computer filesystem.'
    """
    about:       CatalogHeader          # paper §3 — <about>
    media_index: list[MaterialItem]     # paper §4 — <media_index>
    metric_unit: LengthUnit             # paper §5 — <metric_unit/>
    maincord:    list[Cord]             # paper §6 — <maincord>; list of top-level pendants

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_minimal_quipu() -> None:
    # A minimal valid QDF document: one pendant with one long knot
    wool = MaterialItem(label="w1", description="wool", color_rgb=ColorRGB("#8B4513"))
    pendant = Cord(
        length=15.3,
        color="w1",
        knots=[Knot(KnotType.LONG, turns=3, position=5.0)],
    )
    quipu = Quipu(
        about=CatalogHeader(source="Pachacamac, Peru", codenames=["UR006"]),
        media_index=[wool],
        metric_unit=LengthUnit.CM,
        maincord=[pendant],
    )
    assert quipu.metric_unit == LengthUnit.CM
    assert quipu.maincord[0].knots[0].turns == 3

def test_example_hierarchical_cord() -> None:
    # Subsidiary cord attached to a pendant (paper §6.1.1 — 'attached pendants section')
    child  = Cord(length=8.0, color="w1", knots=[Knot(KnotType.SINGLE)])
    parent = Cord(length=20.0, color="w1", pendants=[child])
    assert len(parent.pendants) == 1

def test_example_mixed_material() -> None:
    # Mixed cord: two base materials blended (paper §4.1.4 <mix/>)
    red  = MaterialItem(label="r1", description="red wool", color_rgb=ColorRGB("#FF0000"))
    blue = MaterialItem(label="b1", description="blue wool", color_rgb=ColorRGB("#0000FF"))
    mix  = MaterialItem(label="m1", description="red-blue mix", mix=["r1", "b1"])
    assert "r1" in mix.mix

def test_example_transcription() -> None:
    # Researcher attaches a decoded value to a cord
    cord = Cord(
        length=12.0,
        color="w1",
        transcription=Transcription(value="240", units="heads", category="census"),
    )
    assert cord.transcription is not None
    assert cord.transcription.category == "census"

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full DTD grammar (paper §8) — XML schema validation rules; no code insight
# uncovered: complete QDF XML serialization — XML generation is mechanical plumbing,
#   not the paper's intellectual contribution
# uncovered: color ICCNBS value lookup table — external standard, not defined in paper
# uncovered: numeric decoding algorithm for long-knot values — paper describes the
#   encoding physically but leaves decoding to the quipu scholars
