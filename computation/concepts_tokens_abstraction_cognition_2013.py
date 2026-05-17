"""
Schmandt-Besserat (2013) — "Tokens and Writing: the Cognitive Development"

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

# ── Counting Mode ─────────────────────────────────────────────────────────────

class CountingMode(Enum):
    """
    Paper §'Cognitive Significance of Tokens':
    Counting evolved from concrete (token-era) to abstract (writing-era).
    """
    CONCRETE   = "concrete"    # paper: each category counted with its own numeration; 7500-3100 BC
    ABSTRACT   = "abstract"    # paper: numbers independent of the item counted; post-3100 BC

class PluralityMode(Enum):
    """
    Paper §'Tablets and Counting':
    How plurality was expressed changed at the transition from tokens to writing.
    """
    ONE_TO_ONE   = "one_to_one"    # paper: 3 jars of oil → 3 ovoid tokens
    NUMERAL_SIGN = "numeral_sign"  # paper: numeral precedes commodity sign (abstract)

# ── Token Shapes ──────────────────────────────────────────────────────────────

class TokenShape(Enum):
    """
    Paper §'Cognitive Significance': ~12 shapes at 7500 BC, ~350 by 3500 BC.
    Plain geometric shapes encode agricultural commodities; complex shapes
    encode urban workshop products.
    """
    # Plain tokens (agricultural, 7500 BC onward)
    CONE        = "cone"        # small grain measure
    SPHERE      = "sphere"      # larger grain measure
    DISK        = "disk"        # largest grain measure (also: 'lenticular disk')
    CYLINDER    = "cylinder"    # one animal
    TETRAHEDRON = "tetrahedron" # unit of labor
    OVOID       = "ovoid"       # jar of oil
    # Complex tokens (urban workshop, 3500 BC onward)
    QUADRANGLE  = "quadrangle"  # textile; lines denote quality/type
    PARABOLOID  = "paraboloid"  # garment
    TRIANGLE    = "triangle"    # metal ingot

@dataclass
class Token:
    shape:     TokenShape
    markings:  list[str] = field(default_factory=list)  # lines/dots on complex tokens
    commodity: str       = ""

# ── Abstraction Operations Enabled by Tokens ──────────────────────────────────

class AbstractionCapability(Enum):
    """
    Paper §'Tokens and Abstraction': five capabilities the token system introduced.
    Each bullet in the paper corresponds to one enum value.
    """
    BULK_WEIGHT     = "bulk_weight"    # paper: 'tokens abstracted the bulk and weight of merchandise'
    LIFE_MOVEMENT   = "life_movement"  # paper: 'tokens abstracted life or movement' — animals registered
    TIME            = "time"           # paper: 'tokens abstracted time' — goods in field vs. stored vs. pledged
    ARITHMETIC      = "arithmetic"     # paper: add/subtract/multiply/divide by moving tokens
    PATTERNING      = "patterning"     # paper: lines and columns for budget organization

@dataclass
class PatternLayout:
    """
    Paper §'Tokens and Abstraction' bullet on patterning:
    tokens organized in columns by type, direction (entry/expenditure), donor/recipient, and value.
    """
    columns_by_type:      list[str]   # commodity types across columns
    direction_axis:       str         # "entries vs. expenditures"
    party_axis:           str         # "donors vs. recipients"
    value_order:          str         # "large units above, small units below"

# ── Sign Evolution ────────────────────────────────────────────────────────────

class SignGeneration(Enum):
    """
    Paper §'Transition from Tokens to Writing' and §'Tablets and Counting':
    Three-stage sign evolution ca. 3300–3000 BC.
    """
    TOKEN_IMPRESSION   = "impressed"    # paper: token pressed into wet clay → 2D impression
    PICTOGRAPH         = "pictograph"   # paper: ~3100 BC — stylus sketch of token shape
    PHONOGRAM          = "phonogram"    # paper: ~3000 BC — rebus; sign for sound of Sumerian word

@dataclass
class Sign:
    """One written sign on a clay tablet."""
    generation:  SignGeneration
    shape:       str            # e.g. "wedge", "circle", "ovoid sketch", "man silhouette"
    value:       str            # commodity, numeral, or phonetic syllable
    numeric:     Optional[int] = None   # set when sign encodes a numeral

@dataclass
class RebusPrinciple:
    """
    Paper §'Tablets and Counting': ~3000 BC personal names recorded using rebus.
    'Drawing of a man stood for "lu"; mouth for "ka".' (Sumerian word sounds)
    """
    syllables:  list[tuple[str, str]]   # (drawn-object, sound-value) pairs
    # e.g. [("man", "lu"), ("mouth", "ka")] encodes phonetic sequence "lu-ka"

# ── Cognitive Stages ──────────────────────────────────────────────────────────

@dataclass
class AbstractionStride:
    """
    Paper §'Writing and Abstraction': three strides in ca. 3100-3000 BC.
    Each stride marks a new level of cognitive abstraction over the token baseline.
    """
    year_bc:     int
    development: str   # description of the abstraction step
    contrast:    str   # how it differs from the token-era approach

# ── Standardization of Measures ───────────────────────────────────────────────

@dataclass
class StandardMeasure:
    """
    Paper §'Tablets and Counting': state bureaucracy (~3000 BC) required
    standardized measure signs to replace informal container quantities.
    """
    sign_name:  str   # e.g. "ban", "bariga", "sila", "ikus", "eshe3", "bur"
    domain:     str   # "grain", "liquid", or "surface area"
    period:     str   # "3000 BC"

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_one_to_one_counting() -> None:
    # Paper: 3 jars of oil = 3 ovoid tokens (concrete, one-to-one correspondence)
    ovoid = Token(shape=TokenShape.OVOID, commodity="jar of oil")
    tokens = [ovoid, ovoid, ovoid]
    assert len(tokens) == 3
    assert all(t.shape == TokenShape.OVOID for t in tokens)

def test_example_impressed_tablet_33_oil() -> None:
    # Paper fig. 5: 33 jars of oil = 3×circle(10) + 3×wedge(1) + ovoid sketch
    # (grain signs repurposed as numerals)
    signs = (
        [Sign(SignGeneration.TOKEN_IMPRESSION, "circle", "numeral", numeric=10)] * 3
        + [Sign(SignGeneration.TOKEN_IMPRESSION, "wedge",  "numeral", numeric=1)]  * 3
        + [Sign(SignGeneration.PICTOGRAPH,      "ovoid_sketch", "jar of oil")]
    )
    total = sum(s.numeric for s in signs if s.numeric is not None)
    assert total == 33

def test_example_rebus_encoding() -> None:
    # Paper: the name 'Lucas' could be written lu (man) + ka (mouth)
    lucas = RebusPrinciple(syllables=[("man", "lu"), ("mouth", "ka")])
    phonetic = "".join(sound for _, sound in lucas.syllables)
    assert phonetic == "luka"

def test_example_abstraction_strides() -> None:
    # Paper §'Writing and Abstraction': three strides, ordered by year BC (descending)
    strides = [
        AbstractionStride(3100, "two-dimensional signs replace 3D tokens",
                          "intangible signs abstract tangible tokens"),
        AbstractionStride(3100, "abstract numerals replace one-to-one correspondence",
                          "numerals decouple from commodity type"),
        AbstractionStride(3000, "phonograms record personal names (rebus principle)",
                          "signs represent sounds, not only objects"),
    ]
    assert len(strides) == 3

def test_example_token_shape_growth() -> None:
    # Paper: ~12 shapes at 7500 BC → ~350 shapes by 3500 BC
    shapes_7500_bc = 12
    shapes_3500_bc = 350
    assert shapes_3500_bc > shapes_7500_bc * 10

def test_example_patterning_layout() -> None:
    # Paper: token columns organized festival budget
    layout = PatternLayout(
        columns_by_type=["grain", "oil", "animals", "labor"],
        direction_axis="entries vs. expenditures",
        party_axis="donors vs. recipients",
        value_order="large units above, small units below",
    )
    assert len(layout.columns_by_type) > 0

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full commodity-to-shape mapping table — implicit in TokenShape enum;
#   the complete 350-shape inventory is an archaeological catalogue, not modeled here
# uncovered: redistribution economy mechanics — economic/social context described
#   in prose; no algorithmic structure
# uncovered: standardized measure sign table (ban, bariga, sila, ikus …) — these are
#   enumerated in the paper but are a lexicon, not a computation
# uncovered: phonetic sign inventory for Sumerian — linguistic data, not the paper's
#   core contribution; the rebus principle itself is illustrated in the example above
