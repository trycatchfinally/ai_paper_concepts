"""
Pilgaonkar (2014) — "The Khipu-Based Numeration System"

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

# ── Physical structure ─────────────────────────────────────────────────────────

class Material(Enum):
    COTTON       = "cotton"       # most common extant material
    WOOL         = "wool"         # llama or alpaca fiber
    LLAMA        = "llama"
    ALPACA       = "alpaca"
    MIXED        = "mixed"        # llama/alpaca blend
    VEGETABLE    = "vegetable"
    HUMAN_HAIR   = "human_hair"   # rare; some known examples

class SpinDirection(Enum):
    S = "S"   # paper: S-twist; clockwise spin produces S-twist
    Z = "Z"   # paper: Z-twist; counter-clockwise spin produces Z-twist

class PlyDirection(Enum):
    S = "S"   # spinning and plying are always opposite
    Z = "Z"

class AttachmentMethod(Enum):
    RECTO = "recto"   # hitch loop faces front of primary cord
    VERSO = "verso"   # hitch loop faces back of primary cord

class KnotDirection(Enum):
    S = "S"   # axis slants in S direction
    Z = "Z"   # axis slants in Z direction

class ColorVariant(Enum):
    SOLID        = "solid"        # single solid color
    BARBER_POLE  = "barber_pole"  # two threads of different colors plied together
    MOTTLED      = "mottled"      # spun from two different-color fibers

# ── Knot types ─────────────────────────────────────────────────────────────────

class KnotType(Enum):
    LONG         = "long"         # paper: long knot; encodes units digit (turns = value)
    SIMPLE       = "simple"       # paper: simple/single knot; encodes digits above units
    FIGURE_EIGHT = "figure_eight" # paper: figure-eight knot; encodes the value 1 in units place

@dataclass
class Knot:
    knot_type:  KnotType        # determines which decimal place is encoded
    turns:      int             # for LONG: 2–9 turns; for SIMPLE: 1+ turns; FIGURE_EIGHT: always 1
    direction:  KnotDirection   # S or Z; one of the 7 binary features (§ Knot Directionality)
    position:   float           # distance from primary cord; lower = smaller decimal place

    def decimal_value(self) -> int:
        """
        Units place uses long knot (or figure-eight for value 1).
        Places above units use simple knot; number of turns = digit at that place.
        """
        if self.knot_type == KnotType.FIGURE_EIGHT:
            return 1
        return self.turns  # same logic for both LONG and SIMPLE

# ── Cord hierarchy ─────────────────────────────────────────────────────────────

@dataclass
class Cord:
    material:        Material
    color:           str                    # color name; coding significance unclear
    color_variant:   ColorVariant
    spin:            SpinDirection
    ply:             PlyDirection
    knots:           list[Knot] = field(default_factory=list)
    subsidiary:      list["Cord"] = field(default_factory=list)  # up to 10-12 levels deep

    def read_number(self) -> int:
        """
        Knots are read bottom-up: units at bottom, then tens, hundreds, etc.
        Returns the decimal number encoded on this cord (pendant or subsidiary).
        Knots are sorted by position: lowest position (farthest from primary) = units.
        """
        sorted_knots = sorted(self.knots, key=lambda k: k.position)
        total = 0
        for place, knot in enumerate(sorted_knots):
            total += knot.decimal_value() * (10 ** place)
        return total

@dataclass
class PendantCord(Cord):
    """Hangs downward from the primary cord. Primary data-bearing element."""
    attachment: AttachmentMethod = AttachmentMethod.RECTO

@dataclass
class TopCord(Cord):
    """Like a pendant but attached upward; paper: 'top chord'."""
    attachment: AttachmentMethod = AttachmentMethod.RECTO

@dataclass
class DanglingCord(Cord):
    """At one end of primary cord; structural / terminal role."""
    pass

@dataclass
class Khipu:
    """
    Paper: khipu (also quipu) — Quechua for 'knot'.
    Primary cord is horizontal or circular; pendants hang from it.
    Gary Urton's Harvard Khipu Database catalogues all extant examples.
    """
    primary_cord_material: Material
    primary_cord_form:     str                          # "horizontal" or "circular"
    pendants:              list[PendantCord] = field(default_factory=list)
    top_cords:             list[TopCord]     = field(default_factory=list)
    dangling_cord:         Optional[DanglingCord] = None

    def sum_all_pendants(self) -> int:
        """Paper §'Storing Numbers': values of all pendant cords are summed."""
        return sum(p.read_number() for p in self.pendants)

# ── Binary coding (Urton's 7-bit model) ───────────────────────────────────────

@dataclass
class BinaryFeatures:
    """
    Gary Urton (2003) proposes 7 binary features per cord knot,
    giving 2^7 = 128 possible cord-knot 'signs'. Each feature is a
    binary opposition in the sense of markedness relations. (§ Binary Coding)
    """
    material:        int  # 0=cotton, 1=wool
    color_class:     int  # 0=brown-shade, 1=other
    spin_ply:        int  # 0=S-spin/Z-ply, 1=Z-spin/S-ply
    attachment:      int  # 0=recto, 1=verso
    knot_direction:  int  # 0=S, 1=Z
    number_class:    int  # 0=decimal, 1=non-decimal
    unknown_bit:     int  # 7th binary dimension; exact referent debated

    def as_7bit_code(self) -> str:
        bits = [
            self.material, self.color_class, self.spin_ply,
            self.attachment, self.knot_direction, self.number_class,
            self.unknown_bit,
        ]
        return "".join(str(b) for b in bits)

# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_read_number() -> None:
    # Illustrates Fig.4: pendant with knots encoding the value 132
    # (units=2 via long knot with 2 turns; tens=3 via simple knot; hundreds=1 via simple knot)
    units_knot    = Knot(KnotType.LONG,   turns=2, direction=KnotDirection.S, position=0.1)
    tens_knot     = Knot(KnotType.SIMPLE, turns=3, direction=KnotDirection.S, position=0.5)
    hundreds_knot = Knot(KnotType.SIMPLE, turns=1, direction=KnotDirection.S, position=0.9)
    cord = PendantCord(
        material=Material.COTTON,
        color="brown",
        color_variant=ColorVariant.SOLID,
        spin=SpinDirection.S,
        ply=PlyDirection.Z,
        knots=[units_knot, tens_knot, hundreds_knot],
    )
    assert cord.read_number() == 132

def test_example_figure_eight_for_one() -> None:
    # Long knot with 1 turn is ambiguous (looks like simple knot),
    # so value 1 in units place uses figure-eight knot instead.
    knot = Knot(KnotType.FIGURE_EIGHT, turns=1, direction=KnotDirection.Z, position=0.1)
    assert knot.decimal_value() == 1

def test_example_binary_encoding() -> None:
    # Illustrates Urton's 7-bit code: a cord with all-zero features
    feats = BinaryFeatures(0, 0, 0, 0, 0, 0, 0)
    assert feats.as_7bit_code() == "0000000"
    feats2 = BinaryFeatures(1, 1, 0, 1, 0, 0, 1)
    assert len(feats2.as_7bit_code()) == 7

def test_example_khipu_sum() -> None:
    # Minimal khipu with two pendants encoding 132 and 45
    def make_pendant(value: int) -> PendantCord:
        hundreds = value // 100
        tens     = (value % 100) // 10
        units    = value % 10
        knots: list[Knot] = []
        if units == 1:
            knots.append(Knot(KnotType.FIGURE_EIGHT, 1, KnotDirection.S, 0.1))
        elif units > 1:
            knots.append(Knot(KnotType.LONG, units, KnotDirection.S, 0.1))
        if tens:
            knots.append(Knot(KnotType.SIMPLE, tens, KnotDirection.S, 0.5))
        if hundreds:
            knots.append(Knot(KnotType.SIMPLE, hundreds, KnotDirection.S, 0.9))
        return PendantCord(Material.COTTON, "brown", ColorVariant.SOLID,
                           SpinDirection.S, PlyDirection.Z, knots=knots)

    k = Khipu(Material.COTTON, "horizontal", pendants=[make_pendant(132), make_pendant(45)])
    assert k.sum_all_pendants() == 177

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: narrative khipu — no narrative khipu has been decoded; no structure to model
# uncovered: subsidiary cord hierarchy depth — up to 10-12 levels mentioned but logic unchanged
# uncovered: astronomical connections — referenced but out of scope of this survey paper
# uncovered: full Harvard Khipu Database schema — relational DB structure beyond paper scope
# uncovered: Urton markedness semantics — linguistic/semiotic argument; code doesn't add insight
