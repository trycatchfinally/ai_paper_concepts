"""
Robson (2000) — "Mesopotamian Mathematics: Some Historical Background"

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

# ── Tokens and proto-writing (§ "Counting with clay") ─────────────────────────
#
# Before writing, small clay objects ("tokens") encoded both quantity and commodity
# in a single object. Each token was context-bound: a cone-shaped token meant a
# specific number of a specific grain type, not "5" in the abstract.

class TokenShape(Enum):
    SPHERE   = auto()   # paper: sphere tokens — one semantic unit (number + commodity)
    CONE     = auto()   # paper: cone tokens
    DISK     = auto()   # paper: disk tokens
    CYLINDER = auto()   # paper: cylinder tokens

@dataclass
class Token:
    shape:     TokenShape   # encodes commodity type (not yet separated from quantity)
    quantity:  int          # standard group or count represented by this single token
    commodity: str          # e.g. "barley", "sheep", "dairy fat" — inseparable from quantity

# Bullae: clay envelopes sealed with a cylinder seal, containing tokens.
# The critical step: impressing tokens into the wet clay surface of the bulla
# before sealing made the envelope's contents readable without breaking it.
# This redundancy made envelopes obsolete — the impression was record enough.

@dataclass
class Bulla:
    tokens:      list[Token]   # contents inside the clay envelope
    impressions: list[Token]   # same tokens pressed into the outer surface (c. 3200 BCE)
    seal_owner:  str           # cylinder seal — marks individual responsibility/ownership

def impressed_to_tablet(bulla: Bulla) -> "ProtoTablet":
    """Simulate the conceptual leap: drop the envelope, keep the impression surface."""
    return ProtoTablet(
        numeric_impressions=[t for t in bulla.impressions],
        incised_object_signs=[],  # written signs for commodities come next
    )

# ── Proto-writing: separation of number from commodity (§ "Counting with clay") ──
#
# The paper's key claim: writing arose from the need to record mathematics and
# accounting. The decisive innovation was separating the counting system from the
# objects being counted (c. 3000 BCE).

@dataclass
class ProtoTablet:
    numeric_impressions:  list[Token]  # impressed signs — still represent quantity
    incised_object_signs: list[str]    # new: drawn/incised signs for the commodity

    def is_pre_writing(self) -> bool:
        # Pre-writing: number and commodity fused in a single token impression
        return len(self.incised_object_signs) == 0

    def is_proto_writing(self) -> bool:
        # Proto-writing: quantity (impressed) and commodity (incised) separated
        return len(self.incised_object_signs) > 0

# ── Multiple metrological systems (§ "Counting with clay") ────────────────────
#
# Berlin team identified 12+ distinct counting/measuring systems on Uruk tablets.
# Crucially, the *same* cuneiform sign could represent different values in different
# systems — the sign was context-dependent, not absolute.

class MetrologicalSystem(Enum):
    DISCRETE_OBJECTS_1    = auto()   # counting people, animals (→ later became sexagesimal)
    DISCRETE_OBJECTS_2    = auto()   # alternative discrete-count system
    DISCRETE_OBJECTS_3    = auto()
    DISCRETE_OBJECTS_4    = auto()
    AREA_MEASURES         = auto()   # land surveying
    CALENDAR              = auto()   # days, months, years
    CAPACITY_BARLEY       = auto()   # grain volume — barley
    CAPACITY_MALT         = auto()   # grain volume — malt
    CAPACITY_EMMER        = auto()   # grain volume — emmer
    CAPACITY_GROATS       = auto()   # grain volume — groats
    DAIRY_FAT_1           = auto()   # two systems for dairy products
    DAIRY_FAT_2           = auto()
    WEIGHTS               = auto()   # not yet fully deciphered (paper: "may have recorded weights")

@dataclass
class CuneiformSign:
    glyph:   str                        # the impressed or incised mark
    systems: dict[MetrologicalSystem, int]  # value differs by metrological context

def sign_value(sign: CuneiformSign, system: MetrologicalSystem) -> Optional[int]:
    """The same sign means different things in different accounting systems."""
    return sign.systems.get(system)

# ── Sexagesimal place-value system (§ "Third millennium") ─────────────────────
#
# The sexagesimal (base-60) place-value notation emerged gradually. The Akkadian
# reforms (c. 2350 BCE) linked metrological systems together with new base-60 units.
# By c. 2050 BCE the full system was in use for calculation, though administrative
# documents continued to use the older "mixed" notation.
#
# Key properties: only tens-and-units signs (unlike the earlier commodity-specific
# systems); positional — no absolute value marker; calculations done on temporary
# "scratch" tablets later discarded.

BASE = 60  # paper: "base 60" from which hours/minutes/seconds ultimately derive

@dataclass
class SexagesimalNumber:
    """Positional base-60 number with explicit integer/fractional split.

    int_digits:  digits before the sexagesimal point (most-significant first)
    frac_digits: digits after the sexagesimal point (sixty-ths, thirty-six-hundredths, ...)
    """
    int_digits:  list[int]   # integer part; each digit in [0, 59]
    frac_digits: list[int]   # fractional part; each digit in [0, 59]

    def to_decimal(self) -> float:
        result = 0.0
        for i, d in enumerate(self.int_digits):
            result += d * (BASE ** (len(self.int_digits) - 1 - i))
        for j, d in enumerate(self.frac_digits):
            result += d / (BASE ** (j + 1))
        return result

    def __repr__(self) -> str:
        # Cuneiform notation: semicolon separates integer from fractional digits
        # e.g. 1;24,51,10 ≈ sqrt(2) (paper endnote: YBC 7289)
        int_part  = ",".join(str(d) for d in self.int_digits)
        frac_part = ",".join(str(d) for d in self.frac_digits)
        return f"{int_part};{frac_part}" if frac_part else int_part

# Ur III scribes performed calculations in sexagesimal on disposable tablets,
# then converted back to mixed (metrological) notation for archival records.
# This is why so few sexagesimal school tablets survive — they were reused.

class NotationMode(Enum):
    SEXAGESIMAL = "sexagesimal"   # calculation medium; temporary; positional
    MIXED       = "mixed"         # archival; commodity-specific units; durable

@dataclass
class WorkingTablet:
    mode:    NotationMode
    content: str
    reused:  bool = False   # Ur III scratch tablets were routinely recycled

# ── Remarkable numbers and irregular division (§§ "Third millennium", "What happened next") ──
#
# "Remarkable numbers" (Høyrup 1993): integers that are irregular in base-60 —
# their prime factors include something other than 2, 3, or 5. Division by them
# cannot be expressed as a finite sexagesimal fraction.
# First attested c. 2500 BCE (Shuruppak); still a live topic in the Neo-Assyrian period.

def is_regular(n: int, base_primes: set[int] = frozenset({2, 3, 5})) -> bool:  # type: ignore[assignment]
    """A number is base-60-regular iff all its prime factors are in {2, 3, 5}."""
    if n <= 0:
        return False
    for p in [2, 3, 5]:
        while n % p == 0:
            n //= p
    return n == 1

REMARKABLE_NUMBERS = [n for n in range(2, 60) if not is_regular(n)]
# paper: "remarkable numbers such as 7, 11, 13, 17 and 19"
# → these are both irregular and prime, making division especially hard to express

# ── Old Babylonian school text taxonomy (§ "Math education in the early second millennium") ──
#
# Five types of school mathematical texts, each with a distinct pedagogical function
# (Robson 1999: 8–15). Each has antecedents in third-millennium tablets.

class SchoolTextType(Enum):
    TABLE_TEXT       = auto()  # memorisation of metrological/arithmetical relations; multiplication tables, reciprocals, squares, square roots, unit conversions
    HAND_TABLET      = auto()  # "scratch pad" — small round tablets for calculations, diagrams, rough notes; analogous to Ur III disposable calculation tablets
    PROBLEM_TEXT     = auto()  # teacher's "textbook": series of (often minimally different) problems + answers; sometimes model solutions + diagrams
    SOLUTION_LIST    = auto()  # alternative parameter sets all yielding integer answers (Friberg 1981); teacher's reference
    COEFFICIENT_LIST = auto()  # technical constants ("coefficient lists") — numerically continuous with Ur III bureaucratic work-rate constants (Kilmer 1960; Robson 1999)

@dataclass
class SchoolText:
    text_type:   SchoolTextType
    author:      str            # "teacher" or "student"
    site:        str            # findspot, e.g. "Nippur", "Sippar", "Susa"
    language:    str            # "Sumerian" or "Akkadian" (Akkadian = Semitic; same cuneiform script)
    content:     str

# ── Cut-and-paste geometry (§ "Math education") ───────────────────────────────
#
# Høyrup (1990, 1995): what textbooks call "quadratic equations" were actually
# geometric operations — physically moving ("cutting" and "pasting") areas of clay
# or sand. The method was self-evidently correct because the student could see it
# working; no formal proof was needed.
#
# This illustrates the paper's broader claim: Old Babylonian math was concerned
# with approximations that were "both good enough and mathematically pleasing",
# not with accurate mathematical modelling of the real world.

@dataclass
class Rectangle:
    length: float   # paper: "length" (Akkadian: uš)
    width:  float   # paper: "width"  (Akkadian: sag)

    @property
    def area(self) -> float:
        return self.length * self.width

def cut_and_paste_solve(sum_lw: float, diff_lw: float) -> Rectangle:
    """
    Solve: find length and width given their sum and difference.
    The geometric interpretation: start with a square of side (sum/2),
    'paste' the excess area back — the diagonal of the gnomon gives the solution.
    No algebra required; the student *sees* the answer.
    """
    half_sum  = sum_lw / 2
    half_diff = diff_lw / 2
    return Rectangle(length=half_sum + half_diff, width=half_sum - half_diff)

# ── Ur III labour-management constants (§ "Third millennium") ──────────────────
#
# The Ur III empire (c. 2100–2000 BCE) ran a hyper-centralised bureaucracy that
# predicted material and labour requirements for every state project using standard
# "work-rate constants". Surveyors' estimates were compared against actual output;
# shortfalls carried forward; credits did not.
# These same constants reappear numerically unchanged in Old Babylonian coefficient lists
# and — most strikingly — in a Hellenistic-period brick-size table (§ "What happened next").

@dataclass
class WorkRateConstant:
    task:        str    # e.g. "milling flour", "clearing fallow fields", "carrying bricks"
    rate:        float  # standard expected output per worker-day (in appropriate units)
    unit:        str    # e.g. "litres/day", "m²/day"
    period:      str    # "Ur III", "Old Babylonian", "Hellenistic" — same value, new context

BRICK_SIZE_CONTINUITY: dict[str, str] = {
    # paper's headline finding of §4: Akkadian brick sizes (c. 2350 BCE) are
    # *identical* to brick sizes in a Hellenistic coefficient list (~300 BCE),
    # spanning ~2000 years of mathematical tradition continuity
    "Akkadian reform (c. 2350 BCE)":   "brick dimensions standardised; density constants set",
    "Old Babylonian schools":           "same constants taught as 'coefficient lists'",
    "Hellenistic Babylon (c. 300 BCE)": "identical brick sizes in temple library tablet",
}

# ── Transmission gap and medium shift (§ "What happened next") ────────────────
#
# After c. 1600 BCE: a near-total absence of mathematical tablets for ~600 years.
# The paper argues this is an artefact of medium shift, not a collapse of mathematics:
#   1. Aramaic (alphabetic, written on perishable materials) replaced Akkadian cuneiform
#      as the everyday written language from the 12th century BCE onward.
#   2. Wax-covered wooden writing-boards replaced some clay-tablet uses; the wax
#      is gone, leaving only the boards' wooden frames in waterlogged deposits.
#   3. Few sites of the relevant period have been excavated or their tablets studied.

class WritingMedium(Enum):
    CLAY_TABLET    = auto()   # durable; survives millennia; dominant before 1600 BCE
    WAX_BOARD      = auto()   # "wax-covered ivory or wooden writing-boards" — perishable
    INK_ON_PAPYRUS = auto()   # Aramaic alphabetic tradition — perishable
    STONE          = auto()   # geometric decoration; non-literate mathematical concepts

@dataclass
class MathematicalEvidence:
    period:   str
    medium:   WritingMedium
    survived: bool   # False when medium is perishable and archaeological context is dry

def survival_bias(evidence: list[MathematicalEvidence]) -> list[MathematicalEvidence]:
    """Only clay-tablet evidence reliably reaches us; absence ≠ absence of practice."""
    return [e for e in evidence if e.survived and e.medium == WritingMedium.CLAY_TABLET]

# ── Chronological arc (Time-chart in paper) ───────────────────────────────────
#
# The paper's organising structure: ~5000-year arc from clay tokens (c. 4000 BCE)
# to Hellenistic astronomical-mathematical tables (c. 300 BCE).
# Mathematics is shown as fundamentally a product of societal organisation:
#   tokens → urban accounting → state bureaucracy → school aesthetics → temple astronomy

TIMELINE: list[tuple[str, str, str]] = [
    ("c. 4000–3000 BCE", "Uruk period",        "Clay tokens; bullae; proto-writing"),
    ("c. 3000–2350 BCE", "Early Dynastic",     "First math tables; 12+ metrological systems; Shuruppak problems"),
    ("c. 2350–2100 BCE", "Akkadian / Akkad",   "Metrological reform; base-60 units; brick standardisation"),
    ("c. 2100–2000 BCE", "Ur III",             "Sexagesimal in use for calculation; labour-management constants"),
    ("c. 2000–1600 BCE", "Old Babylonian",     "School text taxonomy; cut-and-paste geometry; 'remarkable numbers'"),
    ("c. 1600–300 BCE",  "Gap / medium shift", "Cuneiform→Aramaic; wax boards; peripheral metrological tables"),
    ("c. 330–127 BCE",   "Seleucid / Hellenistic", "Temple libraries; math-astronomy; identical Akkadian brick sizes"),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_token_to_tablet() -> None:
    # Illustrates the bulla→impressed surface→tablet transition (§ "Counting with clay")
    token = Token(shape=TokenShape.SPHERE, quantity=10, commodity="barley")
    bulla = Bulla(tokens=[token], impressions=[token], seal_owner="temple-overseer")
    tablet = impressed_to_tablet(bulla)
    assert tablet.is_pre_writing()
    tablet.incised_object_signs.append("BARLEY_SIGN")
    assert tablet.is_proto_writing()

def test_example_sign_context_dependence() -> None:
    # The same cuneiform sign means different values in different metrological systems
    d_shape = CuneiformSign(
        glyph="D",
        systems={
            MetrologicalSystem.DISCRETE_OBJECTS_1: 1,
            MetrologicalSystem.AREA_MEASURES:      60,  # hypothetical — illustrates principle
        },
    )
    assert sign_value(d_shape, MetrologicalSystem.DISCRETE_OBJECTS_1) == 1
    assert sign_value(d_shape, MetrologicalSystem.AREA_MEASURES) == 60

def test_example_sexagesimal() -> None:
    # 1;24,51,10 ≈ sqrt(2), the famous approximation on YBC 7289 (paper endnote)
    # int_digits=[1], frac_digits=[24,51,10] → 1 + 24/60 + 51/3600 + 10/216000
    approx_sqrt2 = SexagesimalNumber(int_digits=[1], frac_digits=[24, 51, 10])
    decimal = approx_sqrt2.to_decimal()
    import math
    assert abs(decimal - math.sqrt(2)) < 0.0001

def test_example_remarkable_numbers() -> None:
    # Irregular (non-regular) numbers that resist sexagesimal division
    assert not is_regular(7)
    assert not is_regular(11)
    assert     is_regular(12)   # 12 = 2² × 3  — regular
    assert     is_regular(60)   # 60 = 2² × 3 × 5 — regular (the base itself)
    assert REMARKABLE_NUMBERS[:4] == [7, 11, 13, 14]

def test_example_cut_and_paste() -> None:
    # Solve a "quadratic" by geometric cut-and-paste: length + width = 7, length - width = 1
    rect = cut_and_paste_solve(sum_lw=7.0, diff_lw=1.0)
    assert rect.length == 4.0
    assert rect.width  == 3.0
    assert abs(rect.area - 12.0) < 1e-9

def test_example_survival_bias() -> None:
    # Perishable media disappear; only clay survives — explains the ~600-year "gap"
    evidence = [
        MathematicalEvidence("1200 BCE", WritingMedium.WAX_BOARD,    survived=False),
        MathematicalEvidence("1200 BCE", WritingMedium.INK_ON_PAPYRUS, survived=False),
        MathematicalEvidence("900 BCE",  WritingMedium.CLAY_TABLET,   survived=True),
    ]
    surviving = survival_bias(evidence)
    assert len(surviving) == 1
    assert surviving[0].medium == WritingMedium.CLAY_TABLET

def test_example_brick_continuity() -> None:
    # The paper's headline: Akkadian brick sizes (~2350 BCE) identical in Hellenistic texts (~300 BCE)
    assert "Akkadian reform (c. 2350 BCE)" in BRICK_SIZE_CONTINUITY
    assert "Hellenistic Babylon (c. 300 BCE)" in BRICK_SIZE_CONTINUITY

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Plimpton 322 / Pythagorean triples — paper explicitly defers this ("you can read about it elsewhere"); it is background, not a contribution of this article
# uncovered: specific Uruk tablet VAT 14942 structure — paper cites it for illustration but does not present enough detail to model faithfully
# uncovered: trapezoid transversal problem (Nippur round tablet, Akkadian period) — integer-solution construction is mentioned but not worked through in the paper
# uncovered: grain-pile volume problems (Sippar problem text, 16 variants) — the 3D geometry is acknowledged as "cutting-edge" but the algorithm is not given
# uncovered: Neo-Assyrian geometric carpet patterns — visual/decorative; no mathematical formalism in the paper to encode
# uncovered: astronomical mathematical tables (Hellenistic period) — paper notes their existence and greater sophistication but provides no detail
# uncovered: metrological conversion tables (Ur III→Old Babylonian) — referenced as "many thousands of exemplars"; no specimen is detailed in the paper
