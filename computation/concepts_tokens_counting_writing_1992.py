"""
Schmandt-Besserat (1992) — "Tokens: their Significance for the Origin of Counting and Writing"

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

# ── Token Taxonomy ────────────────────────────────────────────────────────────

class TokenClass(Enum):
    PLAIN   = "plain"    # paper: plain tokens — geometric, even surface; 8000-3500 BC
    COMPLEX = "complex"  # paper: complex tokens — lines/dots, naturalistic; 3500-3100 BC

class TokenShape(Enum):
    # Plain token shapes (ca. 7500 BC onward); each shape encodes a commodity type
    CONE        = "cone"        # small measure of cereals (paper: §1)
    SPHERE      = "sphere"      # larger measure of cereals
    FLAT_DISK   = "flat_disk"   # largest measure of cereals; also "lenticular disk"
    CYLINDER    = "cylinder"    # one domesticated animal
    TETRAHEDRON = "tetrahedron" # one unit of labor (man/day?)
    OVOID       = "ovoid"       # one jar of oil
    # Complex token shapes (ca. 3500 BC onward)
    TRIANGLE    = "triangle"    # ingot of metal
    PARABOLOID  = "paraboloid"  # garment
    QUADRANGLE  = "quadrangle"  # textile (with lines denoting quality)
    BICONOID    = "biconoid"    # complex-period geometric shape

class TokenSize(Enum):
    SMALL  = "small"   # ~1 cm — denotes smaller quantity
    LARGE  = "large"   # ~3 cm — denotes larger quantity

@dataclass
class Token:
    shape:      TokenShape
    size:       TokenSize     = TokenSize.SMALL
    kind:       TokenClass    = TokenClass.PLAIN
    markings:   list[str]     = field(default_factory=list)  # lines/dots on complex tokens
    commodity:  str           = ""                            # human-readable gloss

# ── Concrete vs. Abstract Counting ────────────────────────────────────────────

@dataclass
class ConcreteCount:
    """
    Paper: §1 — 'Concrete counting is characterized by different numerations
    or different sequences of number words to count different categories of items.'
    Each commodity has its own token type; quantity is one-to-one correspondence.
    """
    commodity: str
    tokens:    list[Token]     # one token per unit — paper: one-to-one correspondence

    @property
    def quantity(self) -> int:
        return len(self.tokens)  # paper: 3 jars of oil → 3 ovoid tokens (no abstract numeral)

@dataclass
class AbstractCount:
    """
    Paper: §5 — abstract numerals such as '1', '10', '60' replaced one-to-one
    correspondence after writing emerged (~3100 BC).
    """
    numeral:   int    # e.g. 33
    commodity: str    # e.g. "jars of oil"
    # paper example: 3 circular signs (×10) + 3 wedges (×1) = 33 jars of oil (fig. 5)

# ── Storage Containers ────────────────────────────────────────────────────────

@dataclass
class StringBundle:
    """Paper: tokens perforated and strung together (after ca. 3500 BC)."""
    tokens: list[Token]

@dataclass
class Bulla:
    """
    Paper: bulla (plural bullae) — hollow clay ball (envelope) holding tokens.
    Some displayed surface impressions of the tokens inside. ~3300 BC.
    Multiple office seals on bullae evidence city-state administration.
    """
    tokens_inside:        list[Token]
    surface_impressions:  list[str]    = field(default_factory=list)  # 2D impressions of enclosed tokens
    seal_impressions:     list[str]    = field(default_factory=list)  # official seals pressed into clay

# ── Sign Evolution: Token → Tablet ────────────────────────────────────────────

class SignType(Enum):
    IMPRESSED   = "impressed"   # paper: token pressed into wet clay surface → 2D impression
    PICTOGRAPH  = "pictograph"  # paper: stylus sketch of token shape; ca. 3100 BC
    PHONOGRAM   = "phonogram"   # paper: rebus signs for sounds; ca. 3000 BC

@dataclass
class Sign:
    """
    Paper: §5 — the transition from 3D tokens to 2D impressed signs is the
    'beginning of writing'. Impressed cones → wedges; spheres → circles.
    """
    glyph:       str       # e.g. "wedge", "circle"
    sign_type:   SignType
    value:       str       # commodity or number it encodes
    numeric:     Optional[int] = None  # abstract numeral value, once abstraction emerged

@dataclass
class ClayTablet:
    """Paper: clay tablets bearing impressed signs replaced token-filled envelopes."""
    signs:      list[Sign]
    period:     str  # e.g. "3200 BC", "3100 BC", "3000 BC"

# ── Administrative Function ────────────────────────────────────────────────────

@dataclass
class RedistributionRecord:
    """
    Paper: §3 — main function of tokens: track household/workshop contributions
    of surplus goods to communal wealth and their redistribution.
    """
    contributor:  str
    commodities:  list[ConcreteCount]
    settled:      bool = False  # paper: bullae held debt tokens until settled (§3)

# ── Cognitive Stages ──────────────────────────────────────────────────────────

class CognitionStage(Enum):
    """
    Paper: §4 and §5 — progression of abstraction over ~4500 years.
    Data processing moved from tactile/concrete to abstract/symbolic.
    """
    TACTILE_CONCRETE    = 1  # paper: tokens grasped, moved by hand; concrete counting
    TWO_DIMENSIONAL     = 2  # paper: impressions on envelopes abstract the tokens
    ABSTRACT_NUMERAL    = 3  # paper: numerals decouple from commodity type (~3100 BC)
    PHONETIC            = 4  # paper: phonograms record personal names (~3000 BC)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_concrete_counting() -> None:
    # Three jars of oil: three ovoid tokens in one-to-one correspondence
    ovoid = Token(shape=TokenShape.OVOID, commodity="jar of oil")
    record = ConcreteCount(commodity="oil", tokens=[ovoid, ovoid, ovoid])
    assert record.quantity == 3

def test_example_bulla_with_impressions() -> None:
    # Envelope from Susa: lenticular disks (flocks) + cones (grain measures)
    disk  = Token(shape=TokenShape.FLAT_DISK, commodity="flock (~10 animals)")
    cone  = Token(shape=TokenShape.CONE,      commodity="small grain measure")
    bulla = Bulla(
        tokens_inside=[disk, disk, cone],
        surface_impressions=["lenticular_disk", "lenticular_disk", "cone"],
    )
    assert len(bulla.tokens_inside) == len(bulla.surface_impressions)

def test_example_impressed_tablet() -> None:
    # Godin Tepe tablet (fig. 5): 33 jars of oil = 3×circle(10) + 3×wedge(1)
    signs = (
        [Sign("circle", SignType.IMPRESSED, "grain_large", numeric=10)] * 3
        + [Sign("wedge",  SignType.IMPRESSED, "grain_small", numeric=1)]  * 3
        + [Sign("ovoid_sketch", SignType.PICTOGRAPH, "jar of oil")]
    )
    tablet = ClayTablet(signs=signs, period="3100 BC")
    total = sum(s.numeric for s in tablet.signs if s.numeric is not None)
    assert total == 33

def test_example_abstraction_stages() -> None:
    # Stages are ordered; phonetic stage is last
    stages = list(CognitionStage)
    assert stages[-1] == CognitionStage.PHONETIC

def test_example_complex_token() -> None:
    # Complex token: disk with three parallel lines = particular quality of textile
    textile_token = Token(
        shape=TokenShape.QUADRANGLE,
        kind=TokenClass.COMPLEX,
        markings=["line", "line", "line"],
        commodity="textile (specific quality)",
    )
    assert textile_token.kind == TokenClass.COMPLEX

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: geographic distribution of plain tokens beyond Near East — archaeological
#   survey data (Central Asia, Indus Valley, Europe, Mesoamerica); code doesn't add insight
# uncovered: sealing typology / office seal impressions — specialized epigraphic detail
# uncovered: commodity-to-token shape lookup table — implicit in TokenShape enum values
# uncovered: mathematical operations (add/subtract/multiply/divide) with tokens — fully
#   described in prose; simulation would require a full redistribution model
