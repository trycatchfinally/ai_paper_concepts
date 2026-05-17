"""
Schmandt-Besserat (1977) — "An Archaic Recording System and the Origin of Writing"
NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""
from __future__ import annotations
# fmt: off

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple


# ── Token morphology (Section 3.1: Shapes) ────────────────────────────────────

class BaseShape(Enum):
    """Four broad token types (Chart 1). Shapes are globular — no cubes or triangles —
    because the prototype material was pliable clay (Section 3.2)."""
    SPHERE      = auto()   # Type I  — most common across all sites (e.g. 1153 at Jarmo)
    DISC        = auto()   # Type II — flat, tablet-like
    CONE        = auto()   # Type III — also tetrahedrons, pyramids, biconoids
    ROD         = auto()   # Type IV — fragile; few complete examples survive


class Marking(Enum):
    """Surface markings that differentiate subtypes within each base shape.
    Incisions + punches convert a plain token into a semantically distinct subtype
    (Sections 3.1, 4.2). The same distinction later maps to signs on early tablets."""
    NONE        = auto()
    INCISED     = auto()   # cut with fingernail, pointed stick, or bone awl
    PUNCHED     = auto()   # pressed with blunt end of stick
    BOTH        = auto()   # e.g. Type II.6 (incised + punched discs, Ganj-Dareh)


@dataclass(frozen=True)
class Token:
    """A single clay accounting counter (abnu in Akkadian; Section 4.1).
    Shape + size + marking together constitute its semantic value (Section 4.2)."""
    shape:     BaseShape
    subtype:   int          # numeric subtype within shape class (e.g. III.4 = cone with constriction)
    marking:   Marking = Marking.NONE
    size_cm:   float  = 1.5  # approximate longest dimension; size carries meaning for numerals
    site:      str    = ""   # find-spot; same shape found from Khartoum to Anau (Section 3.4)

    def __str__(self) -> str:
        return f"Token({self.shape.name} subtype={self.subtype}, {self.marking.name}, {self.size_cm}cm @ {self.site!r})"


# Tokens whose shapes match Sumerian numerical signs (Section 4.2)
# cone (III.1) → impressed conical mark → cuneiform sign for 1
# sphere/disc (I.2/II.3) → impressed circular mark → cuneiform sign for 10
# large cone (III.2) → 60; punched cone (III.6) → 600
# large sphere (I.3) → 3600; punched sphere (I.5) → 36000
SEXAGESIMAL_TOKEN_NUMERALS: dict[Token, int] = {
    Token(BaseShape.CONE,   1, Marking.NONE,    size_cm=1.5): 1,
    Token(BaseShape.SPHERE, 2, Marking.NONE,    size_cm=1.5): 10,
    Token(BaseShape.CONE,   2, Marking.NONE,    size_cm=4.0): 60,    # large cone
    Token(BaseShape.CONE,   6, Marking.PUNCHED, size_cm=1.5): 600,   # cone with punch
    Token(BaseShape.SPHERE, 3, Marking.NONE,    size_cm=4.0): 3600,  # large sphere
    Token(BaseShape.SPHERE, 5, Marking.PUNCHED, size_cm=4.0): 36000, # punched large sphere
}


# ── Bulla: the sealed envelope (Sections 3.5, 5.1) ────────────────────────────

@dataclass
class Bulla:
    """Hollow clay ball sealing a set of tokens for a single transaction (Section 3.5).
    Amiet (1966) first identified these at Susa; dated to the first half of the 4th
    millennium B.C. — slightly predating the earliest tablets.

    Key property: the bulla is a *syntactic* unit. Individual tokens are morphology;
    the bulla is syntax (Section 5.1). This is the critical step from counting objects
    to representing a multi-element transaction as a bounded record."""
    tokens:        list[Token] = field(default_factory=list)
    seal_impressions: bool = False   # cylinder or stamp seal applied for authentication
    exterior_marks: list[Token] = field(default_factory=list)
    # exterior_marks: impressed copies of interior tokens on the bulla's outer surface.
    # Circular mark → disc or sphere inside; conical mark → cone inside (Fig. 4, 8).
    # These marks are the pivot from 3-D tokens to 2-D signs (Section 5.2).

    def verify_shipment(self, received_tokens: list[Token]) -> bool:
        """Bill-of-lading check (Amiet's interpretation, Section 4.1): recipient breaks
        the bulla and compares interior tokens against the delivered goods.  The sealed
        bulla prevents tampering; the exterior marks allow inspection without breaking."""
        if len(received_tokens) != len(self.tokens):
            return False
        received_counts: dict[str, int] = {}
        for t in received_tokens:
            key = f"{t.shape.name}:{t.subtype}:{t.marking.name}"
            received_counts[key] = received_counts.get(key, 0) + 1
        expected_counts: dict[str, int] = {}
        for t in self.tokens:
            key = f"{t.shape.name}:{t.subtype}:{t.marking.name}"
            expected_counts[key] = expected_counts.get(key, 0) + 1
        return received_counts == expected_counts

    def can_read_without_breaking(self) -> bool:
        """Once exterior marks were added, the record was readable without destroying
        the envelope — the innovation that made tokens inside redundant (Section 5.2)."""
        return len(self.exterior_marks) > 0


# ── Four-stage developmental model (Section 5) ────────────────────────────────

class RecordingStage(Enum):
    """Schmandt-Besserat's proposed sequence from loose tokens to full writing.
    Each stage reduces dimensionality: 3-D objects → 2-D marks → incised signs."""
    LOOSE_TOKENS   = 1  # Neolithic: tokens kept loose (baskets, bags); IXth millennium onward
    SEALED_BULLA   = 2  # IVth millennium: tokens enclosed in clay envelope + seal impression
    MARKED_BULLA   = 3  # exterior impressed marks added; tokens inside become redundant
    CLAY_TABLET    = 4  # 2-D incised/impressed signs on flat clay; full writing system


class TokenSign(NamedTuple):
    """Correspondence between a 3-D token subtype and a 2-D tablet sign (Section 4.2).
    The abstract signs on early Warka tablets are not arbitrary pictographs of objects —
    they are pictographs of the *tokens* that previously represented those objects.
    New vocabulary (plough, chariot, metal) used true pictographs; commodity signs
    inherited token shapes (Section 5.2)."""
    token_type:  str   # e.g. "III.4" (cone with constriction above base)
    tablet_sign: str   # Falkenstein sign number, e.g. "139"
    meaning:     str   # decoded commodity


# Sample parallels compiled from Section 4.2 and Chart 7
TOKEN_TO_SIGN: list[TokenSign] = [
    TokenSign("III.4",  "139",  "pitcher"),          # cone with constriction ≈ sign 139
    TokenSign("III.7",  "535",  "bread"),             # cone with coil at base ≈ sign 535
    TokenSign("III.3",  "733",  "oil"),               # cone with rounded base ≈ sign 733
    TokenSign("I.4/II.4", "761", "sheep"),            # incised sphere/disc with cross ≈ sign 761
]


def stage_transition(current: RecordingStage) -> RecordingStage | None:
    """Each transition is driven by an efficiency gain, not deliberate invention (Section 5).

    LOOSE_TOKENS → SEALED_BULLA: clay envelope secures tokens and provides a surface for
        seal impressions (authentication), enabling transferable transaction records.
    SEALED_BULLA → MARKED_BULLA: exterior marks let the record be read without breaking
        the envelope; interior tokens become redundant.
    MARKED_BULLA → CLAY_TABLET: once marks are understood, the hollow bulla is unnecessary;
        a solid 'full bulla' bearing only the marks is a clay tablet. Incised signs then
        replace impressed marks for greater precision (spheres vs. discs, cones vs. tetrahedra).
    """
    next_stage = current.value + 1
    try:
        return RecordingStage(next_stage)
    except ValueError:
        return None  # already at CLAY_TABLET


# ── Nuzi bulla: epigraphic confirmation (Section 4.1) ─────────────────────────

class NuziBulla(NamedTuple):
    """The one bulla (ca. 1500 B.C.) whose cuneiform inscription decodes its contents.
    The inscription uses the Akkadian word *abnu* (pl. *abnū*) for each counter.
    Oppenheim (1958) showed the system used verbs 'deposit', 'transfer', 'remove'
    — exactly the operations a token-based ledger requires."""
    token_count: int     # 48 counters inside
    animals: dict[str, int]  # category → head count

    def total_animals(self) -> int:
        return sum(self.animals.values())

    def is_consistent(self) -> bool:
        """Tokens are one-to-one with animals; total must equal token count."""
        return self.total_animals() == self.token_count


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_example_bulla_verification() -> None:
    """Bill-of-lading: recipient breaks bulla and verifies shipment against tokens."""
    cone  = Token(BaseShape.CONE,   1, size_cm=1.5, site="Susa")
    disc  = Token(BaseShape.DISC,   3, size_cm=1.5, site="Susa")
    large = Token(BaseShape.CONE,   2, size_cm=4.0, site="Susa")
    b = Bulla(tokens=[large, cone, cone, cone, disc, disc, disc])  # Fig. 4 contents
    # exact same tokens arrive with the shipment
    assert b.verify_shipment([large, cone, cone, cone, disc, disc, disc])
    # one cone missing → mismatch
    assert not b.verify_shipment([large, cone, cone, disc, disc, disc])


def test_example_exterior_marks_make_tokens_redundant() -> None:
    """Once exterior marks exist the bulla need not be broken to read the record."""
    inner = Token(BaseShape.SPHERE, 2, site="Tepe Yahya")
    outer = Token(BaseShape.SPHERE, 2, site="Tepe Yahya")   # impressed circular mark
    b = Bulla(tokens=[inner, inner, Token(BaseShape.CONE, 1)],
              exterior_marks=[outer, outer, Token(BaseShape.CONE, 1)])
    assert b.can_read_without_breaking()


def test_example_nuzi_bulla_consistency() -> None:
    """Nuzi bulla (Section 4.1): 48 abnū match sum of all animal categories."""
    nb = NuziBulla(
        token_count=48,
        animals={
            "ewes_lambed": 21, "female_lambs": 6, "full_grown_rams": 8,
            "male_lambs": 4, "she_goats_lambed": 6, "he_goat": 1, "female_kids": 2,
        },
    )
    assert nb.is_consistent()
    assert nb.total_animals() == 48


def test_example_stage_progression() -> None:
    """Four stages proceed in order; no stage is skipped."""
    stage = RecordingStage.LOOSE_TOKENS
    sequence: list[RecordingStage] = [stage]
    while (nxt := stage_transition(stage)) is not None:
        sequence.append(nxt)
        stage = nxt
    assert sequence == [
        RecordingStage.LOOSE_TOKENS,
        RecordingStage.SEALED_BULLA,
        RecordingStage.MARKED_BULLA,
        RecordingStage.CLAY_TABLET,
    ]


def test_example_sexagesimal_numerals() -> None:
    """Token shapes map to the Sumerian sexagesimal number system (Section 4.2)."""
    values = list(SEXAGESIMAL_TOKEN_NUMERALS.values())
    # Six distinct values covering the full sexagesimal hierarchy
    assert len(values) == 6
    assert 1 in values and 10 in values and 3600 in values


def test_example_token_to_sign_parallelism() -> None:
    """Abstract tablet signs for common commodities are pictographs of tokens, not
    pictographs of the objects themselves (Section 5.2)."""
    sheep_entry = next(ts for ts in TOKEN_TO_SIGN if ts.meaning == "sheep")
    # Sign 761 (circle with cross) = token type I.4 or II.4 (incised sphere/disc with cross)
    assert sheep_entry.tablet_sign == "761"
    assert "I.4" in sheep_entry.token_type or "II.4" in sheep_entry.token_type


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: geographic diffusion map (Map 1) — spatial data for 30+ sites across
#   the Near East requires GIS or coordinate data not present in the extract; a
#   Python model would be a lookup table, not a meaningful illustration
# uncovered: DTA / scanning electron microscope firing analysis (Section 3.3) —
#   materials science methodology; firing temperatures (500–700 °C) are cited as
#   conclusions, not as a process a Python artifact can replicate
# uncovered: Chart 7 token-to-Falkenstein-sign matrix — only a partial set of the
#   940 Warka signs can be matched; full corpus not reproduced in the paper extract
# uncovered: Falkenstein sign inventory statistics (Section 1) — 107 circle variants,
#   96 cone/diamond variants, 42 rod variants out of 950 signs; illustrating this
#   requires the full Falkenstein catalog, unavailable here
