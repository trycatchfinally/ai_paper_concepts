"""
Powell (1981) — "Three Problems in the History of Cuneiform Writing:
Origins, Direction of Script, Literacy"

Published in Visible Language Vol. 15, No. 4 (1981), pp. 419–440.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Sequence


# ── Problem 1: Origins ────────────────────────────────────────────────────────
# Powell accepts Schmandt-Besserat's token-to-tablet model: counting tokens
# (3-D clay objects) were first pressed into envelope surfaces, then replaced
# by incised signs on flat tablets, producing the earliest pictographic
# cuneiform ~3000 BC at Uruk.

class TokenShape(Enum):
    CONE   = auto()   # small grain measure (Schmandt-Besserat type)
    SPHERE = auto()   # large grain measure
    OVOID  = auto()   # jar of oil
    DISK   = auto()   # one sheep / general livestock unit
    TETRAHEDRON = auto()  # unit of work / labour

@dataclass
class AccountingToken:
    """A 3-D clay counter used before writing (8000–3300 BC).

    paper: "plain tokens" — undecorated geometric forms encoding commodity + quantity.
    """
    shape: TokenShape
    quantity: int = 1   # each token = one unit; bundles encode larger counts

@dataclass
class EnvelopeSurface:
    """Clay bulla (hollow sphere) whose exterior carries token impressions.

    paper §Origins: when tokens were sealed inside an envelope, their shapes
    were pressed into the wet clay exterior so the tally stayed visible.
    This is the *critical intermediate step* between 3-D tokens and 2-D signs.
    """
    impressions: list[TokenShape] = field(default_factory=list)
    enclosed_tokens: list[AccountingToken] = field(default_factory=list)

    def press_token(self, token: AccountingToken) -> None:
        """Imprint token shape on surface before sealing it inside."""
        self.impressions.append(token.shape)
        self.enclosed_tokens.append(token)

@dataclass
class PictographicSign:
    """A 2-D incised sign on a clay tablet, descended from a token impression.

    paper: when scribes discovered the surface impression made the enclosed
    token redundant, the envelope flattened into a tablet and the impression
    became an incised pictograph (~3300–3000 BC).
    """
    shape: TokenShape       # retains the commodity identity of the parent token
    count: int              # numeric value — now written as strokes, not token bundles

def token_to_sign(tokens: Sequence[AccountingToken]) -> list[PictographicSign]:
    """Model the abstraction step from tokens to pictographs.

    paper §Origins: Powell emphasises this transition is *invention*, not gradual
    drift — it happened in a short period around 3000 BC in Uruk.
    """
    from collections import Counter
    tally: Counter[TokenShape] = Counter()
    for t in tokens:
        tally[t.shape] += t.quantity
    return [PictographicSign(shape=s, count=n) for s, n in tally.items()]


# ── Problem 2: Direction of Script ────────────────────────────────────────────
# Cuneiform was written top-to-bottom in vertical columns until ~2300 BC
# (Fara period and before).  The shift to left-to-right horizontal rows
# corresponded to a 90° counter-clockwise rotation of each sign.
# Powell argues the *stylus manipulation* — constrained by how a reed was
# gripped — was the mechanical driver of this rotation.

class WritingDirection(Enum):
    VERTICAL   = "top-to-bottom columns, right to left"   # archaic Uruk tablets
    HORIZONTAL = "left-to-right rows, top to bottom"      # post ~2300 BC standard

@dataclass
class ReedStylus:
    """Writing instrument cut from a reed (Phragmites).

    paper §Direction: the angle of the stylus relative to the tablet surface
    created asymmetric wedge impressions.  Writing in vertical columns required
    the scribe to tilt the tablet; horizontal rows allowed a more natural grip.
    Powell uses observed reed-mark patterns to reconstruct scribal posture.
    """
    tip_angle_deg: float = 45.0   # angle of cut relative to stylus axis
    held_in_right_hand: bool = True

    def natural_stroke_direction(self) -> str:
        """Direction of least-effort stroke given grip and tip geometry.

        paper: reed marks show that horizontal strokes were biomechanically
        easier once the tablet was placed flat, providing the *motive force*
        behind the rotation that Picchioni dated to the post-Fara period.
        """
        if self.held_in_right_hand:
            return "left-to-right horizontal"
        return "right-to-left horizontal"

@dataclass
class CuneiformSign:
    """A single sign as it appears on a tablet.

    paper §Direction: each pictograph was rotated 90° counter-clockwise when
    the writing direction changed.  The sign's *semantic value* was unchanged;
    only its orientation relative to the tablet edge shifted.
    """
    pictograph_id: str          # e.g. "SAG" (head), "NINDA" (bread)
    orientation_deg: float      # 0° = archaic vertical, 90° CCW = classical horizontal

    def rotate_for_horizontal_script(self) -> "CuneiformSign":
        """Apply the post-2300 BC orientation shift.

        paper: Powell + Picchioni argue tablets were physically turned by
        scribes during the transition period, making the rotation incremental
        rather than a conscious reform.
        """
        return CuneiformSign(
            pictograph_id=self.pictograph_id,
            orientation_deg=self.orientation_deg + 90.0,
        )

@dataclass
class Tablet:
    """A clay writing surface with direction metadata.

    paper: archaic Uruk tablets (3200–2900 BC) are laid flat with columns
    running right-to-left when read in modern orientation — only legible once
    you rotate the tablet 90° CW, restoring the original scribal viewpoint.
    """
    signs: list[CuneiformSign]
    direction: WritingDirection
    date_approx_bc: int         # e.g. 3100 for Uruk IV, 2100 for Ur III


# ── Problem 3: Literacy ───────────────────────────────────────────────────────
# Powell argues against the standard view that cuneiform's complexity kept
# literacy rare.  Key claims:
#   (a) The sign inventory was learnable; scribal schools (edubba) trained many.
#   (b) The shift to alphabetic writing did NOT demonstrably raise literacy rates.
#   (c) Functional literacy in cuneiform may have been comparable to alphabetic
#       societies at equivalent economic development levels.

@dataclass
class WritingSystem:
    """Abstract model of a writing system's cognitive load.

    paper §Literacy: Powell challenges the metric used to compare cuneiform
    and alphabetic scripts.  Raw sign-count overstates cuneiform's difficulty
    because a functional scribe needed far fewer signs than the full inventory.
    """
    name: str
    total_sign_inventory: int       # full set of signs/letters in the system
    functional_literacy_signs: int  # signs needed for everyday economic use
    years_formal_training: float    # typical scribal apprenticeship length

    @property
    def complexity_ratio(self) -> float:
        """Ratio of functional to total sign inventory.

        paper: for cuneiform, functional sign set for basic accounting was
        ~100–200 signs, not the 600+ in the full inventory — narrowing the
        gap with alphabetic systems considerably.
        """
        return self.functional_literacy_signs / self.total_sign_inventory

SUMERIAN_CUNEIFORM = WritingSystem(
    name="Sumerian Cuneiform (Ur III period)",
    total_sign_inventory=600,
    functional_literacy_signs=150,  # Powell's estimate for economic scribes
    years_formal_training=4.0,
)

PHOENICIAN_ALPHABET = WritingSystem(
    name="Phoenician Alphabet",
    total_sign_inventory=22,
    functional_literacy_signs=22,   # all letters needed for basic use
    years_formal_training=1.0,
)

@dataclass
class LiteracyRateEstimate:
    """Estimate of functional literacy in a historical society.

    paper §Literacy: Powell argues there is no evidence that the introduction
    of alphabetic writing caused a measurable jump in literacy.  Economic and
    institutional factors dominate; script complexity is secondary.
    """
    society: str
    writing_system: WritingSystem
    estimated_literate_fraction: float  # 0.0–1.0; rough historical estimate
    evidence_basis: str                 # qualitative source note

    def is_elite_only(self, threshold: float = 0.05) -> bool:
        """paper: the 'only scribes could read' assumption Powell contests."""
        return self.estimated_literate_fraction < threshold

MESOPOTAMIA_UR_III = LiteracyRateEstimate(
    society="Mesopotamia, Ur III dynasty (~2100–2000 BC)",
    writing_system=SUMERIAN_CUNEIFORM,
    estimated_literate_fraction=0.03,   # speculative; evidence sparse
    evidence_basis="scribal school (edubba) tablet counts; administrative records",
)

CLASSICAL_GREECE = LiteracyRateEstimate(
    society="Classical Greece (~400 BC, alphabetic)",
    writing_system=PHOENICIAN_ALPHABET,
    estimated_literate_fraction=0.10,   # Harris 1989 estimate for reference
    evidence_basis="ostraca counts, epigraphic evidence",
)


# ── Analytical helpers ────────────────────────────────────────────────────────

def compare_literacy(a: LiteracyRateEstimate, b: LiteracyRateEstimate) -> dict[str, object]:
    """Summarise the cross-system comparison Powell makes.

    paper §Literacy: the alphabetic advantage in raw sign count does not
    translate cleanly into a proportional literacy advantage.  Institutional
    context (schools, commerce, bureaucracy) matters more.
    """
    return {
        "society_a": a.society,
        "society_b": b.society,
        "sign_inventory_ratio": (
            a.writing_system.total_sign_inventory
            / b.writing_system.total_sign_inventory
        ),
        "functional_signs_ratio": (
            a.writing_system.functional_literacy_signs
            / b.writing_system.functional_literacy_signs
        ),
        "literacy_rate_ratio": a.estimated_literate_fraction / b.estimated_literate_fraction,
        "powell_claim": (
            "script complexity ratio >> literacy rate ratio; "
            "therefore script type is not the dominant cause of literacy level"
        ),
    }


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_token_to_pictograph() -> None:
    # illustrates Powell's acceptance of the Schmandt-Besserat token origin model
    tokens = [
        AccountingToken(shape=TokenShape.CONE,   quantity=3),
        AccountingToken(shape=TokenShape.SPHERE,  quantity=1),
        AccountingToken(shape=TokenShape.DISK,    quantity=5),
    ]
    signs = token_to_sign(tokens)
    assert len(signs) == 3
    commodity_shapes = {s.shape for s in signs}
    assert TokenShape.CONE in commodity_shapes
    assert TokenShape.DISK in commodity_shapes

def test_example_envelope_impression_step() -> None:
    # illustrates the bulla surface as the intermediate link between token and sign
    bulla = EnvelopeSurface()
    grain_token = AccountingToken(shape=TokenShape.SPHERE, quantity=2)
    bulla.press_token(grain_token)
    bulla.press_token(grain_token)
    assert len(bulla.impressions) == 2
    assert all(imp == TokenShape.SPHERE for imp in bulla.impressions)

def test_example_sign_rotation() -> None:
    # illustrates the 90° CCW rotation Powell attributes to stylus mechanics
    archaic_sign = CuneiformSign(pictograph_id="SAG", orientation_deg=0.0)
    classical_sign = CuneiformSign(pictograph_id="SAG", orientation_deg=90.0)
    assert classical_sign.orientation_deg - archaic_sign.orientation_deg == 90.0

def test_example_stylus_direction() -> None:
    # illustrates Powell's argument that natural reed grip favours horizontal strokes
    stylus = ReedStylus(tip_angle_deg=45.0, held_in_right_hand=True)
    direction = stylus.natural_stroke_direction()
    assert "horizontal" in direction

def test_example_functional_sign_set() -> None:
    # illustrates Powell's narrowing of the effective cuneiform learning burden
    assert SUMERIAN_CUNEIFORM.functional_literacy_signs < 200
    assert SUMERIAN_CUNEIFORM.complexity_ratio < 0.4  # far less than full inventory

def test_example_literacy_comparison() -> None:
    # illustrates Powell's core literacy claim: script complexity does not
    # predict literacy rate proportionally
    comparison = compare_literacy(MESOPOTAMIA_UR_III, CLASSICAL_GREECE)
    sign_ratio: float = comparison["sign_inventory_ratio"]   # type: ignore[assignment]
    literacy_ratio: float = comparison["literacy_rate_ratio"] # type: ignore[assignment]
    # cuneiform has ~27× more signs, but only ~3× lower literacy estimate —
    # supporting Powell's argument that the script type overstates difficulty
    assert sign_ratio > 10
    assert literacy_ratio < sign_ratio  # literacy gap is much smaller than sign gap


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific Uruk tablet corpus analysis — Powell cites particular
#   archaic tablet series to date the direction shift; modelling individual tablets
#   would require access to CDLI data and adds little conceptual clarity.
# uncovered: reed-mark pattern analysis — Powell's physical argument from stylus
#   tip geometry is primarily graphological (shape of individual wedge impressions);
#   a faithful model needs image data, not code.
# uncovered: edubba curriculum sequence — the Sumerian scribal school syllabi
#   (sign lists, literary texts, mathematical exercises) are documented but the
#   concepts here focus on the literacy-difficulty argument, not curriculum detail.
# uncovered: Picchioni's dating argument — Powell agrees with Picchioni on the
#   timing of the direction shift (post-Fara, ~2300 BC) but the philological
#   evidence is textual/epigraphic, not amenable to code illustration.
# uncovered: comparative sign inventory counts across cuneiform periods —
#   sign inventories shrank from ~1500 (proto-cuneiform) to ~600 (Ur III) to
#   ~400 (Neo-Babylonian); trending data would require a proper sign-list dataset.
