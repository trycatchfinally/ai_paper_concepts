"""
Høyrup (2010) — "Old Babylonian 'Algebra', and What It Teaches Us about Possible Kinds of Mathematics"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The paper argues that Old Babylonian "algebra" (c. 1800–1600 BCE) is neither mindless
recipe-following nor modern symbolic algebra in disguise. It is instead a geometric
cut-and-paste technique — analytical, naive (in the classical sense), and reasoned —
that operates directly on figures rather than on equations. Høyrup reconstructs the
technical vocabulary through "conformal translation": distinct Akkadian terms are always
rendered by distinct English (and here, Python) names.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from fractions import Fraction
from typing import Optional


# ── Sexagesimal place-value arithmetic ────────────────────────────────────────

# Old Babylonian texts use a floating-point sexagesimal (base-60) place-value
# system. There is no marker for the absolute magnitude; context determines it.
# Primes (´) denote 1/60, double-primes (´´) 1/3600, backticks (`) denote ×60.

def sexagesimal(whole: int, sixtieths: int = 0, thirty_sixhundredths: int = 0) -> Fraction:
    """Convert a sexagesimal number to an exact rational.

    Examples from the paper:
      45´        = sexagesimal(0, 45)      = 3/4   (BM 13901 #1 sum)
      1`40       = sexagesimal(100)        = 100   (VAT 8390 result)
      10´50´´    = sexagesimal(0, 10, 50)         (BM 13901 #12 moiety)
    """
    return Fraction(whole) + Fraction(sixtieths, 60) + Fraction(thirty_sixhundredths, 3600)


# ── The two additions ──────────────────────────────────────────────────────────

# Høyrup §"Interpretations": Neugebauer collapsed two distinct Akkadian terms
# for addition into one. The paper distinguishes them strictly.

class AppendResult(Enum):
    """Result of wasābum/DAH — "to append" (asymmetric, concrete)."""
    ENTITY_CONSERVED = auto()   # the receiver keeps its identity; like capital + interest

class AccumulateResult(Enum):
    """Result of kamārum/GAR.GAR — "to accumulate" (symmetric)."""
    SUM_OF_MEASURES = auto()    # collecting measuring numbers; magnitudes of different
                                # kinds (lengths + areas + workers) may be accumulated


def append(base: Fraction, addend: Fraction) -> Fraction:
    """wasābum: join addend onto base; base conserves identity. §"Interpretations" """
    return base + addend        # arithmetic is identical; the ontology differs

def accumulate(*magnitudes: Fraction) -> Fraction:
    """kamārum: symmetric collection of measuring numbers. §"Interpretations" """
    return sum(magnitudes, Fraction(0))


# ── The two subtractions ───────────────────────────────────────────────────────

def tear_out(whole: Fraction, part: Fraction) -> Fraction:
    """nasāhum/ZI: concrete removal of a part from a quantity that contains it.

    Inverse of append. The "part" must genuinely be inside the "whole" —
    this is the "norm of concreteness" (§YBC 6967).
    """
    assert part <= whole, "tear-out requires the part to be inside the whole"
    return whole - part

def goes_beyond(larger: Fraction, smaller: Fraction) -> Fraction:
    """eli ... watārum/UGU ... DIRIG: comparison / excess of one over another.

    Not the inverse of any addition; purely relational. Cannot compare
    magnitudes of different kinds (length cannot exceed an area). §"Interpretations"
    """
    return larger - smaller


# ── The four multiplications ───────────────────────────────────────────────────

# The paper's central empirical finding: what Neugebauer unified as "multiplication"
# is actually four distinct operations with different geometric meanings.

def steps_of(pure_number: Fraction, pure_number_2: Fraction) -> Fraction:
    """A.RÀ: multiplication of pure number by pure number (as in times-tables).

    "5 steps of 6" = 30. §"Interpretations"
    """
    return pure_number * pure_number_2

def raise_(base_measure: Fraction, scaling_factor: Fraction) -> Fraction:
    """našum/ÍL: "to raise" — scaling a concrete magnitude by a factor.

    Originally: raising a volume base from unit height to real height.
    Extended metaphorically to any proportional scaling. §"Interpretations"
    """
    return base_measure * scaling_factor

@dataclass
class Rectangle:
    """The fundamental geometric object in Old Babylonian 'algebra'.

    §"Some texts": all problems operate on rectangles (length × width)
    and their sides, not on abstract unknowns.
    """
    length: Fraction   # paper: UŠ (length)
    width:  Fraction   # paper: SAG (width / "front")

    @property
    def surface(self) -> Fraction:
        """eqlum/A.ŠÀ: the area ("field"). §"Interpretations" """
        return self.length * self.width

def make_hold(seg_a: Fraction, seg_b: Fraction) -> Rectangle:
    """šutakūlum/GU7.GU7: "to make [two segments] hold" a rectangle.

    Not a multiplication but a geometric construction — the two segments
    are caused to contain a rectangle between them. §"Interpretations"
    """
    return Rectangle(seg_a, seg_b)

def repeat(segment: Fraction, n: int) -> Fraction:
    """esēpum/TAB: "to repeat" — doubling or n-doubling a concrete figure (2 ≤ n ≤ 9).

    Example: doubling a right triangle produces a rectangle. §"Interpretations"
    """
    assert 2 <= n <= 9, "repeat is only defined for small, intuitively graspable n"
    return segment * n


# ── Halves ────────────────────────────────────────────────────────────────────

def normal_half(x: Fraction) -> Fraction:
    """1/2 as an ordinary fraction (same family as 1/3, 1/4). §"Interpretations" """
    return x * Fraction(1, 2)

def moiety(x: Fraction) -> Fraction:
    """bamtum / hepûm/GAZ: the "natural" or "necessary" half.

    The radius is the moiety of the diameter — it has a structural role
    distinct from a mere fraction. BM 13901 #1 uses moiety in the
    completing-the-square step. §"Interpretations"
    """
    return x * Fraction(1, 2)   # arithmetic identical; ontological role differs


# ── The square (confrontation) ─────────────────────────────────────────────────

@dataclass
class Confrontation:
    """mithartum: the square configuration, parametrized by its side.

    A confrontation IS its side (2 m), and HAS an area (4 m²) —
    the inverse of our modern convention where a square IS its area.
    §"Interpretations"
    """
    side: Fraction   # paper: the confrontation is "2 m"; our square would be "4 m²"

    @property
    def area(self) -> Fraction:
        """The surface contained by the confrontation."""
        return self.side * self.side

    def make_confront_itself(self) -> "Confrontation":
        """šutamhurum: "to make [the side] confront itself" — construct the square."""
        return Confrontation(self.side)


def equalside(area: Fraction) -> Fraction:
    """ÍB.SI8 as verb: "by Q, s is equal" — find the side of a square of area Q.

    Equivalent to square root, but expressed as a relational statement.
    §"Interpretations"
    """
    # The texts only use perfect squares; exact irrational roots never appear.
    # We compute the root of numerator and denominator separately so that
    # fractional perfect squares like 289/4 → 17/2 work correctly.
    from math import isqrt
    n, d = area.numerator, area.denominator
    rn, rd = isqrt(n), isqrt(d)
    if rn * rn == n and rd * rd == d:
        return Fraction(rn, rd)
    # Fallback for non-perfect-square areas (should not arise in school problems).
    return Fraction(float(area) ** 0.5).limit_denominator(1000)


# ── IGI (reciprocal) and division ─────────────────────────────────────────────

# The paper notes the Babylonians had no division operation. They multiplied
# by the IGI (reciprocal from memorized tables). §"Interpretations"

# Regular numbers: those whose reciprocal is a finite sexagesimal fraction,
# i.e., of the form 2^a * 3^b * 5^c. Technical constants were chosen regular.

def is_regular(n: int) -> bool:
    """Check whether n has a finite sexagesimal reciprocal (only factors 2, 3, 5)."""
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1

def detach_igi(divisor: Fraction) -> Fraction:
    """IGI: "detach" the reciprocal — the act of finding 1/divisor from the table.

    "Detaching" suggests conceptually pulling 1 out of a bundle of n parts.
    §"Interpretations"
    """
    return Fraction(1, 1) / divisor


# ── The projection / base ─────────────────────────────────────────────────────

@dataclass
class ProjectedLine:
    """wası̄tum / KI.GUB.GUB: a line segment given a default width of 1 length unit.

    This "projection" or "base" transforms a 1-D length into a thin rectangle
    so that it can be concretely added (appended) to a 2-D surface.
    BM 13901 #1 and TMS IX #1 both use this device. §BM 13901 #1
    """
    length: Fraction
    width:  Fraction = field(default_factory=lambda: Fraction(1))  # default breadth = 1

    @property
    def surface(self) -> Fraction:
        return self.length * self.width


# ── Completing the square (the Akkadian method) ────────────────────────────────

@dataclass
class GnomonPlusSquare:
    """Intermediate configuration in the cut-and-paste completion procedure.

    In BM 13901 #1, the projected rectangle is bisected; the outer half is
    moved to form a gnomon. The two halves then "hold" a completing square.
    This technique is called "the Akkadian method" in TMS IX #2. §TMS IX
    """
    gnomon_area:      Fraction
    completing_sq:    Fraction
    full_square_side: Fraction

def complete_square_bm13901(
    side_sum: Fraction,         # accumulated: area + projection length
    projection_width: Fraction, # always 1 in BM 13901 #1
) -> Fraction:
    """Geometric completing-the-square as described in BM 13901 #1.

    Problem: surface + confrontation = 45´ (= 3/4).
    Steps (§BM 13901 #1):
      1. Posit the projection (width = 1).
      2. Break the projection: moiety = 1/2.
      3. Make the two moieties hold a small square: area = (1/2)^2 = 1/4.
      4. Append to gnomon → full square area = 3/4 + 1/4 = 1.
      5. Equalside of 1 → side = 1.
      6. Tear out the moiety: confrontation = 1 − 1/2 = 1/2.
    """
    half_proj  = moiety(projection_width)               # step 2: break
    small_sq   = make_hold(half_proj, half_proj).surface # step 3: make hold
    full_sq    = append(side_sum, small_sq)              # step 4: append
    full_side  = equalside(full_sq)                      # step 5: equalside
    answer     = tear_out(full_side, half_proj)          # step 6: tear out
    return answer


# ── Positing and the "calculation board" ──────────────────────────────────────

# §VAT 8390 #1: numbers are "posited" — physically noted on a scratch surface
# (dust, sand, or a wax board), not merely held in memory. Posited values can
# be erased and replaced. This is why solution diagrams never appear on tablets.

@dataclass
class CalculationState:
    """A mutable register of posited values during a prescription.

    "Posit" (šakānum): take material note of a value so it can be retrieved.
    "Hold in your head": weaker alternative when memorization suffices.
    §VAT 8390 #1
    """
    registers: dict[str, Fraction] = field(default_factory=dict)

    def posit(self, name: str, value: Fraction) -> None:
        self.registers[name] = value

    def retrieve(self, name: str) -> Fraction:
        return self.registers[name]

    def erase(self, name: str) -> None:
        del self.registers[name]


# ── Average and deviation representation ──────────────────────────────────────

# §AO 8862 #3: Old Babylonian thought naturally works in terms of the average (a)
# and deviation (d) of two magnitudes, so that length = a + d, width = a − d.
# This "average/deviation" frame recurs across many problems.

@dataclass
class AverageDeviation:
    """Symmetric decomposition of a rectangle's sides into average and deviation.

    length = average + deviation
    width  = average − deviation
    §AO 8862 #3
    """
    average:   Fraction   # paper: "50" in AO 8862 #3 example
    deviation: Fraction   # paper: "10" — found as the excess

    @property
    def length(self) -> Fraction:
        return self.average + self.deviation

    @property
    def width(self) -> Fraction:
        return self.average - self.deviation

    @classmethod
    def from_sum_and_product(cls, s: Fraction, p: Fraction) -> "AverageDeviation":
        """Solve length + width = s, length × width = p via cut-and-paste.

        This is the "companion piece" to BM 13901 #1, solved in YBC 6967 and
        embedded as a subroutine in TMS IX #3. §YBC 6967
        """
        half_s    = moiety(s)
        small_sq  = make_hold(half_s, half_s).surface
        gnomon_sq = tear_out(small_sq, p)         # small_sq - p = completing sq
        deviation = equalside(gnomon_sq)
        return cls(average=half_s, deviation=deviation)


# ── Algebraic representation (non-geometric domains) ─────────────────────────

# §AO 8862 #5–7 and §YBC 6967: geometry of segments serves as a representation
# for entities of other kinds — reciprocal pairs (igûm/igibûm), workers ×
# working-days, etc. This is the "fundamental representation" of §"An algebra?".

@dataclass
class ReciprocalPair:
    """igûm and igibûm: the IGI and its IGI, represented as rectangle sides.

    YBC 6967: their product is stated as a "surface" (1` = 60), confirming
    that numeric pairs are treated as geometric lengths. §YBC 6967
    """
    igu:    Fraction   # paper: igûm — "the IGI"
    igibi:  Fraction   # paper: igibûm — "its IGI"

    @property
    def product(self) -> Fraction:
        """Treated as a "surface" even though the entities are pure numbers."""
        return self.igu * self.igibi

    @classmethod
    def from_difference_and_product(
        cls,
        difference: Fraction,   # igibûm − igûm = 7 in YBC 6967
        product:    Fraction,   # igu × igibi   = 60 in YBC 6967
    ) -> "ReciprocalPair":
        """Solve via the cut-and-paste procedure of YBC 6967.

        Steps (Rev. 1–5):
          half_diff  = moiety(7) = 3°30´
          small_sq   = make_hold(3°30´, 3°30´) = 12°15´
          full_sq    = append(product, small_sq) = 1`12°15´
          side       = equalside(1`12°15´) = 8°30´
          igibi      = append(side, half_diff)  = 12
          igu        = tear_out(side, half_diff) = 5
        """
        half_diff = moiety(difference)
        small_sq  = make_hold(half_diff, half_diff).surface
        full_sq   = append(product, small_sq)
        side      = equalside(full_sq)
        igibi     = append(side, half_diff)
        igu       = tear_out(side, half_diff)
        return cls(igu=igu, igibi=igibi)


# ── Change-of-variable (BM 13901 #14) ─────────────────────────────────────────

# §BM 13901 #14: two squares c1, c2 where c2 = (2/3)c1 + 5´. The text introduces
# a new "confrontation" c so that c1 = 1·c, c2 = (40´)c + 5´. This is a
# change of variable — the closest Old Babylonian technique to our substitution.

@dataclass
class LinearReparametrization:
    """Express two confrontations as linear functions of a new variable c.

    c1 = coeff1 * c + const1
    c2 = coeff2 * c + const2
    §BM 13901 #14
    """
    coeff1: Fraction
    const1: Fraction
    coeff2: Fraction
    const2: Fraction

    def c1(self, c: Fraction) -> Fraction:
        return raise_(self.coeff1, c) + self.const1

    def c2(self, c: Fraction) -> Fraction:
        return raise_(self.coeff2, c) + self.const2


# ── Norm of concreteness ───────────────────────────────────────────────────────

# §YBC 6967: the "norm of concreteness" (first identified by Vajman, 1961) holds
# that the same geometric piece must be torn-out before it can be appended —
# it must be physically available before it is placed. Early texts (AO 8862)
# do not observe this norm; it is a secondary, school-imposed constraint.

def norm_of_concreteness_satisfied(
    piece_torn_out_first: bool,
    same_piece_appended: bool,
) -> bool:
    """Check whether an operation sequence respects the norm of concreteness.

    The norm says: when the same piece is involved in both a tear-out and an
    append, the tear-out must come first. §YBC 6967
    """
    if same_piece_appended:
        return piece_torn_out_first   # must be freed before it can be placed
    return True                        # different pieces: order is free


# ── Bandûm (quotient without an operation) ────────────────────────────────────

# §BM 13901 #14: when the divisor is irregular (IGI cannot be detached from a
# table), the text asks "What to [divisor] may I posit which gives me [dividend]?"
# The answer is called bandûm — functionally a quotient, but found by insight
# rather than by a division algorithm.

@dataclass
class Bandum:
    """The bandûm: the number that must be "raised to" the divisor to give the dividend.

    bandûm × divisor = dividend   (i.e., a quotient found without dividing)
    "scribe of the bandûm" was a title for a calculator in early 1st-millennium BCE.
    §BM 13901 #14
    """
    value:   Fraction
    divisor: Fraction
    target:  Fraction

    def verify(self) -> bool:
        return raise_(self.value, self.divisor) == self.target


# ── Subroutine embedding vs. algorithmic thinking ─────────────────────────────

# §"An algorithmic type of mathematics?": Høyrup argues the texts embed subroutines
# but their authors think holistically, not algorithmically. BM 13901 #14 shows
# the scribe eliminating a "break" from the subroutine paired with a doubling in
# the embedding text — an optimization only visible from a higher vantage point.

@dataclass
class EmbeddedSubroutine:
    """Conceptual model of subroutine embedding in compound prescriptions.

    Ritter [2004] identifies the normalized-quadratic solution as a reusable
    subroutine. Høyrup observes that the Babylonian author modifies the
    subroutine-call boundary when doing so eliminates redundant steps,
    showing holistic rather than algorithmic understanding. §"An algorithmic…"
    """
    outer_step_doubled:   bool   # embedding text doubles a value
    inner_step_halved:    bool   # subroutine would break (halve) same value

    def steps_cancel(self) -> bool:
        """If outer doubles and inner halves the same quantity, both can be dropped."""
        return self.outer_step_doubled and self.inner_step_halved


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_bm13901_1_completing_square() -> None:
    # Illustrates the geometric completing-the-square procedure of BM 13901 #1.
    # Problem: surface + confrontation = 45´ (= 3/4). Find the confrontation.
    side_sum = sexagesimal(0, 45)          # 45´ = 3/4; paper: "accumulation of area + side"
    answer   = complete_square_bm13901(side_sum, Fraction(1))
    assert answer == Fraction(1, 2)        # 30´ = 1/2; paper: "30´ the confrontation"

def test_example_ybc6967_reciprocal_pair() -> None:
    # Illustrates the YBC 6967 procedure for finding igûm and igibûm.
    # Given: igibûm − igûm = 7, igûm × igibûm = 60 (= 1`).
    pair = ReciprocalPair.from_difference_and_product(
        difference=Fraction(7),
        product=Fraction(60),    # 1` in sexagesimal
    )
    assert pair.igibi == Fraction(12)   # "12 is the igibûm"
    assert pair.igu   == Fraction(5)    # "5 is the igûm"
    assert pair.product == Fraction(60)

def test_example_sexagesimal_conversion() -> None:
    # Verifies the sexagesimal helper against values from the paper.
    assert sexagesimal(0, 45)       == Fraction(3, 4)    # 45´ (BM 13901 #1 sum)
    assert sexagesimal(0, 30)       == Fraction(1, 2)    # 30´ (the confrontation result)
    assert sexagesimal(0, 15)       == Fraction(1, 4)    # 15´ (completing square)
    assert sexagesimal(100)         == Fraction(100)     # 1`40 (VAT 8390 result)

def test_example_four_multiplications_distinct() -> None:
    # Demonstrates that the four "multiplications" produce identical arithmetic
    # but carry distinct geometric meaning.
    a, b = Fraction(3), Fraction(2)
    assert steps_of(a, b)              == Fraction(6)   # pure × pure
    assert raise_(a, b)                == Fraction(6)   # scale concrete by factor
    assert make_hold(a, b).surface     == Fraction(6)   # construct rectangle
    assert repeat(a, 2)                == Fraction(6)   # double concrete figure

def test_example_average_deviation_from_sum_product() -> None:
    # Reconstructs AO 8862 #3 style: average/deviation from sum and product.
    # Rectangle: length=4, width=3; sum=7, product=12.
    ad = AverageDeviation.from_sum_and_product(Fraction(7), Fraction(12))
    assert ad.length == Fraction(4)
    assert ad.width  == Fraction(3)

def test_example_bandum_verify() -> None:
    # BM 13901 #14: 30´ is the bandûm of 1°26´40´´ for target 43´20´´.
    # (Using simplified fractions for illustration.)
    b = Bandum(
        value=Fraction(1, 2),
        divisor=Fraction(26, 18),   # approximate 1°26´40´´ for illustration
        target=Fraction(1, 2) * Fraction(26, 18),
    )
    assert b.verify()

def test_example_norm_of_concreteness() -> None:
    # YBC 6967 Rev.1–3: the moiety (3°30´) is first torn out, then appended.
    # The same piece is involved, so it must be freed before it is placed.
    assert norm_of_concreteness_satisfied(
        piece_torn_out_first=True,
        same_piece_appended=True,
    ) is True
    assert norm_of_concreteness_satisfied(
        piece_torn_out_first=False,
        same_piece_appended=True,
    ) is False

def test_example_subroutine_cancellation() -> None:
    # BM 13901 #14 §"An algorithmic type": outer text doubles; subroutine would halve.
    # The scribe eliminates both, showing holistic (non-algorithmic) understanding.
    sub = EmbeddedSubroutine(outer_step_doubled=True, inner_step_halved=True)
    assert sub.steps_cancel() is True

def test_example_two_additions_differ() -> None:
    # Both append() and accumulate() add 3 + 2, but their ontological roles differ:
    # append: asymmetric, concrete (receiver keeps identity)
    # accumulate: symmetric, can mix kinds (lengths + areas)
    assert append(Fraction(3), Fraction(2))       == Fraction(5)
    assert accumulate(Fraction(3), Fraction(2))   == Fraction(5)
    # Arithmetic identity, but the Babylonian scribe would never confuse them.

def test_example_reparametrization_bm13901_14() -> None:
    # BM 13901 #14: c2 = 2/3 * c1 + 5´. Reparametrize as c1=1·c, c2=(40´)c+5´.
    # At c = 30´ (= 1/2), c1 = 1/2, c2 = (2/3)(1/2) + 1/12 = 1/3 + 1/12 = 5/12.
    rp = LinearReparametrization(
        coeff1=Fraction(1),
        const1=Fraction(0),
        coeff2=Fraction(2, 3),   # 40´ = 2/3
        const2=Fraction(1, 12),  # 5´  = 5/60 = 1/12
    )
    c = Fraction(1, 2)   # 30´
    assert rp.c1(c) == Fraction(1, 2)
    assert rp.c2(c) == Fraction(2, 3) * Fraction(1, 2) + Fraction(1, 12)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: VAT 8390 #1 full procedure — the multi-step rectangle-and-scaling
#   solution involves too many intermediate posited values to encode cleanly without
#   a diagram; the key operations (posit, equalside, raise, tear-out) are all modeled above
# uncovered: TMS XVI #1 first-degree equation transformation — the coefficient-tracking
#   argument is fully verbal and diagram-dependent; a Python encoding adds little insight
# uncovered: TMS IX #3 full combined system — the reduction to (Λ, Ω) then to BM 13901
#   form is already captured via AverageDeviation.from_sum_and_product and EmbeddedSubroutine
# uncovered: AO 8862 #2 geometric determination of 1/2 − 1/3 — requires a figure;
#   the arithmetic is trivial, the geometric argument is irreducibly diagrammatic
# uncovered: BM 13901 #12 areas-as-sides representation — the move from square areas
#   as sides of a new rectangle is conceptually covered by LinearReparametrization;
#   a separate model would replicate the same structure
# uncovered: series texts / stenographic texts — mentioned in §"An algebra?" footnote 38
#   as using logographic abbreviations; they are catalogues, not procedural texts
# uncovered: the Akkadian origin hypothesis (surveyor riddle tradition) — §footnote 24;
#   historiographic claim with no computational content
# uncovered: conformal translation methodology — a scholarly interpretive principle,
#   not a computational structure; documented in module docstring and inline comments
# uncovered: mathematical proofs / deductive-chain analysis — §"A general characterization";
#   the paper's argument is that Babylonian texts have none; no code representation helpful
