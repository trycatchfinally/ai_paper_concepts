"""
Robson (2001) — "Neither Sherlock Holmes nor Babylon: A Reassessment of Plimpton 322"
Historia Mathematica 28, 167–206.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple

# ── Sexagesimal place-value system ─────────────────────────────────────────────
# OB scribes wrote numbers in base 60 with no absolute value marker (no decimal
# point, no zero placeholder).  We represent a sexagesimal number as a list of
# digits (most-significant first) together with an *exponent* that says where the
# units place sits.  Robson §1 stresses that this ambiguity was not a flaw: scribes
# always recorded dimensions in metrological units, so confusion between integer
# and fractional readings was rare in practice.

@dataclass
class Sexagesimal:
    digits: list[int]     # digits in base 60, most-significant first
    units_place: int = 0  # index into digits where the integer part ends
                          # e.g. [1, 59] with units_place=0 → 1·60 + 59 = 119
                          # e.g. [1, 59] with units_place=1 → 1 + 59/60

    def to_fraction(self) -> Fraction:
        result = Fraction(0)
        for i, d in enumerate(self.digits):
            exponent = self.units_place - i   # power of 60 for this digit
            result += Fraction(d) * Fraction(60) ** exponent
        return result

    def __repr__(self) -> str:
        parts = " ".join(str(d) for d in self.digits)
        return f"Sexagesimal([{parts}])"


def is_regular(n: int) -> bool:
    """A number is *sexagesimally regular* if its only prime factors are 2, 3, 5.
    Regular numbers have finite sexagesimal reciprocals (paper §'Reciprocal Pairs').
    All numbers in the standard reciprocal table (Table 5) are regular."""
    if n <= 0:
        return False
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


# ── Standard reciprocal table (Table 5) ───────────────────────────────────────
# The standard OB table listed reciprocal pairs (x, 1/x) for all one-place regular
# numbers plus the squares of 8 and 9.  Encoded here as exact rational pairs.
# Robson §'Reciprocal Pairs' notes scribes could *extend* this table by successive
# halving/doubling or by "The Technique" (Sachs 1947).

STANDARD_RECIPROCAL_TABLE: list[tuple[Fraction, Fraction]] = [
    (Fraction(2),  Fraction(30, 60)),       # 2 ↔ 0;30
    (Fraction(3),  Fraction(20, 60)),       # 3 ↔ 0;20
    (Fraction(4),  Fraction(15, 60)),       # 4 ↔ 0;15
    (Fraction(5),  Fraction(12, 60)),       # 5 ↔ 0;12
    (Fraction(6),  Fraction(10, 60)),       # 6 ↔ 0;10
    (Fraction(8),  Fraction(7*60+30, 3600)),# 8 ↔ 0;07 30
    (Fraction(9),  Fraction(6*60+40, 3600)),# 9 ↔ 0;06 40
    (Fraction(10), Fraction(6, 60)),        # 10 ↔ 0;06
    (Fraction(12), Fraction(5, 60)),        # 12 ↔ 0;05
    (Fraction(15), Fraction(4, 60)),        # 15 ↔ 0;04
    (Fraction(16), Fraction(3*60+45, 3600)),# 16 ↔ 0;03 45
    (Fraction(18), Fraction(3*60+20, 3600)),# 18 ↔ 0;03 20
    (Fraction(20), Fraction(3, 60)),        # 20 ↔ 0;03
    (Fraction(24), Fraction(2*60+30, 3600)),# 24 ↔ 0;02 30
    (Fraction(25), Fraction(2*60+24, 3600)),# 25 ↔ 0;02 24
    # ... table continues through 1;21 (=81) ↔ 0;44 26 40
]


def reciprocal_by_technique(c: Fraction) -> Fraction:
    """'The Technique' (Sachs 1947) for finding 1/c when c is regular.

    Algebraically: write c = a + b where a is the last one-or-two-place entry
    in the standard table.  Then 1/c = (1/a) · 1/(1 + b/a).  The identity
        1/(1+k) = 1 - k + k² - ...
    terminates in finite sexagesimal digits when k is regular.  OB scribes iterated
    until they reached a standard table entry (paper §'Reciprocal Pairs').
    """
    # Modern implementation using exact fractions; OB scribes used clay tablets.
    if c == 0:
        raise ValueError("zero has no reciprocal")
    return Fraction(1, 1) / c   # exact rational arithmetic stands in for the
                                 # iterative OB algorithm


# ── Reciprocal pair ────────────────────────────────────────────────────────────
# A reciprocal pair (x, 1/x) is the *starting point* for Robson's preferred
# interpretation of Plimpton 322.  Their product is 1 (or a power of 60 chosen
# for convenience).  The paper argues these were the natural starting objects for
# OB scribes working in the tradition of problems like YBC 6967.

class ReciprocalPair(NamedTuple):
    x:      Fraction   # paper: IGI
    x_inv:  Fraction   # paper: IGI.BI  (= 1/x in the abstract, product = 1)


def make_reciprocal_pair(x: Fraction) -> ReciprocalPair:
    return ReciprocalPair(x=x, x_inv=Fraction(1) / x)


# ── Naive geometry / "completing the square" (YBC 6967) ───────────────────────
# Høyrup's "naive" or cut-and-paste geometry underlies the OB algebraic method.
# YBC 6967 (§'Reciprocal Pairs and Concrete Geometry') solves "x - 1/x = 7":
#
#   1. Form rectangle of area 60 (the product of the unknown reciprocal pair).
#   2. Halve the difference (7): half-difference h = 3;30.
#   3. Tear off the h-strip and paste it perpendicular → L-shape, same area.
#   4. Inner arms of L define a small square of side h and area h².
#   5. Large square: area = 60 + h² = 1 12;15, side = √(1 12;15) = 8;30.
#   6. Recover x = 8;30 + 3;30 = 12,  1/x = 8;30 − 3;30 = 5.
#
# The paper notes (§'Reciprocal Pairs') that this procedure simultaneously
# generates a "Pythagorean" triple: if we redraw the area-60 rectangle as a
# square of side √60, we have d² = b² + l² with d = 8;30, l = √60, b = 3;30.

@dataclass
class NaiveGeometrySquareCompletion:
    """Models the cut-and-paste geometric solution for a reciprocal-pair problem.

    Given x · x_inv = product and x − x_inv = diff, solve for x and x_inv.
    Paper §'Reciprocal Pairs and Concrete Geometry', Fig. 4.
    """
    product:  Fraction   # area of the initial rectangle; paper uses 60 for YBC 6967
    diff:     Fraction   # x − x_inv; paper uses 7 for YBC 6967

    @property
    def half_diff(self) -> Fraction:
        return self.diff / 2        # paper: 3;30 takiltum (the small square side)

    @property
    def large_square_area(self) -> Fraction:
        return self.product + self.half_diff ** 2   # paper: 1 + (half_diff)² for unit product

    @property
    def large_square_side(self) -> Fraction:
        # paper: ÍB.SI8 "square-side" = √(large_square_area)
        # Approximated here; OB scribes used iterative methods (Fowler & Robson 1998)
        import math
        s = Fraction(math.isqrt(self.large_square_area.numerator),
                     math.isqrt(self.large_square_area.denominator))
        return s                    # exact only when area is a perfect rational square

    @property
    def x(self) -> Fraction:
        return self.large_square_side + self.half_diff   # paper: 8;30 + 3;30 = 12

    @property
    def x_inv(self) -> Fraction:
        return self.large_square_side - self.half_diff   # paper: 8;30 − 3;30 = 5


# ── From reciprocal pair to Pythagorean triple ─────────────────────────────────
# Core of the reciprocal-pair interpretation (Table 6).
# Given x and 1/x with x·(1/x) = 1:
#
#   semi-difference  s = (x − 1/x) / 2   → one leg of the right triangle
#   semi-sum         d = (x + 1/x) / 2   → hypotenuse / diagonal
#   unit long side   l = 1               → the "length" (long leg)
#
# Then scale (s, l, d) by the smallest integer factor that clears denominators
# and yields the shortest sexagesimal representation — paper §'Reciprocal Pairs'.

class PythagoreanTriple(NamedTuple):
    b: Fraction   # paper: short side (width), col II  = p²−q² in p,q notation
    l: Fraction   # paper: long side (length)           = 2pq in p,q notation
    d: Fraction   # paper: diagonal (hypotenuse), col III = p²+q²

    def verify_pythagorean(self) -> bool:
        return self.b ** 2 + self.l ** 2 == self.d ** 2


def triple_from_reciprocal_pair(pair: ReciprocalPair) -> PythagoreanTriple:
    """Generate a (possibly non-integer) Pythagorean triple from a reciprocal pair.

    This is the 'abstract' triple before scaling.  Scaling step is separate
    (paper Table 6, penultimate column shows the scale factors used).
    """
    s = (pair.x - pair.x_inv) / 2   # semi-difference; paper: (x − 1/x)/2
    d = (pair.x + pair.x_inv) / 2   # semi-sum;        paper: (x + 1/x)/2 = col I root
    l = Fraction(1)                  # unit long side; paper uses 1 or power of 60
    return PythagoreanTriple(b=s, l=l, d=d)


def scale_to_integers(triple: PythagoreanTriple) -> PythagoreanTriple:
    """Scale triple by lcm of denominators to produce integer entries.

    The paper notes scribes chose the *shortest* sexagesimal representation:
    they multiplied by successive factors of 2, 3, or 5 until no common
    factors remained (§'Accounting for the Errors').
    """
    from math import lcm
    denom = lcm(triple.b.denominator, lcm(triple.l.denominator, triple.d.denominator))
    scale = Fraction(denom)
    return PythagoreanTriple(
        b=triple.b * scale,
        l=triple.l * scale,
        d=triple.d * scale,
    )


# ── Column I value ─────────────────────────────────────────────────────────────
# Column I (leftmost extant column) contains either d²/l² or b²/l² depending on
# whether the leading 1s exist on the tablet (Robson §'Column I: The Words and
# the Ones').  Under the reciprocal interpretation:
#   col_I = ((x + 1/x)/2)²  = (semi-sum)²  = d² / l²  (with the 1s)
#   col_I = ((x − 1/x)/2)²  = (semi-diff)² = b² / l²  (without the 1s)
# The heading reads (Robson's restoration):
#   "The holding-square of the diagonal from which 1 is torn out, so that the
#    short side comes up."
# This implies col_I contains d²/l² (with 1s) — subtracting 1 yields b²/l² → b.

def column_i_value(pair: ReciprocalPair, with_leading_ones: bool = True) -> Fraction:
    semi_sum  = (pair.x + pair.x_inv) / 2
    semi_diff = (pair.x - pair.x_inv) / 2
    if with_leading_ones:
        return semi_sum ** 2   # paper: (x + 1/x)²/4 = large square area
    else:
        return semi_diff ** 2  # paper: (x − 1/x)²/4 = small square area


# ── takiltum — the "holding square" ────────────────────────────────────────────
# The Akkadian word *takiltum* (Column I heading) is derived from the verb kullum
# "to hold/keep."  Robson §'Column I' translates it "holding-square" — a square
# *configuration* that "holds" the geometric cut-and-paste figure together.
# It can refer to both the large composite square (col I with 1s) and the small
# inner square (as in YBC 6967).  The name reflects the conceptual identity in
# OB geometry between a square and its side (mithartum).

@dataclass
class Takiltum:
    """The 'holding-square' from the Column I heading of Plimpton 322.

    Represents the large square with area = 1 + (small_square_side)²,
    formed in the cut-and-paste (naive geometry) completion of the square.
    """
    small_square_side: Fraction   # paper: (x − 1/x)/2, the semi-difference

    @property
    def large_square_area(self) -> Fraction:
        return Fraction(1) + self.small_square_side ** 2  # col I value (with 1s)

    @property
    def short_side_after_tearing_out_one(self) -> Fraction:
        """'From which 1 is torn out, so that the short side comes up.'
        Subtracting 1 (the unit long-side square) from the large square area
        gives the small square area; its side is the short side b.
        """
        return self.small_square_side   # = √(large_area − 1)


# ── Six-criteria analytical framework ─────────────────────────────────────────
# Robson §'An Analytical Framework' proposes six criteria any interpretation must
# satisfy.  Encoded as a data structure for auditability.

@dataclass
class InterpretationAssessment:
    """Assessment of a Plimpton 322 interpretation against Robson's six criteria.

    Robson §'An Analytical Framework'.
    """
    name: str

    # Criterion 1: Historical sensitivity — respects OB period context
    historical_sensitivity: bool = False
    # Criterion 2: Cultural consistency — consistent with broader OB mathematics
    cultural_consistency: bool = False
    # Criterion 3: Calculational plausibility — errors can be explained by known OB methods
    calculational_plausibility: bool = False
    # Criterion 4: Physical reality — restored tablet is archaeologically plausible in size
    physical_reality: bool = False
    # Criterion 5: Textual completeness — accounts for column headings, every word
    textual_completeness: bool = False
    # Criterion 6: Tabular order — column order and row order (left→right, descending col I)
    #              are internally consistent and match OB table grammar
    tabular_order: bool = False

    def criteria_met(self) -> int:
        return sum([
            self.historical_sensitivity,
            self.cultural_consistency,
            self.calculational_plausibility,
            self.physical_reality,
            self.textual_completeness,
            self.tabular_order,
        ])


# ── Plimpton 322 table structure ───────────────────────────────────────────────
# The tablet has four extant columns (Table 1).  Column headers are in Sumerian/
# Akkadian; the row numbers in column IV (MU.BI.IM "its name") use non-mathematical
# cuneiform digit forms, distinguishing them from the numerical content of cols I–III.

class P322Row(NamedTuple):
    row:      int        # col IV: MU.BI.IM "its name" (line 1–15)
    col_i:    Fraction   # col I:  d²/l² (with restored 1s) or b²/l²
    b:        int        # col II: ÍB.SI8 SAG (mithartum pūtim) "square-side of the width"
    d:        int        # col III: ÍB.SI8 ṣiliptim (mithartum ṣiliptim) "square-side of the diagonal"
    # col II heading uses Akkadian mithartum = "thing equal and opposite to itself"
    # (= square-side / square-root, not area); Robson §'...Nor Babylon'


# Rows 1 and 11 from Table 1 / Table 3 (corrected values, decimal):
PLIMPTON_322_ROWS: list[P322Row] = [
    P322Row(row=1,  col_i=Fraction(15, 9) + 1,  b=119, d=169),
    # row 1: col I = (1).9834..., b=119, d=169, l=120  (a 3-4-5 family triple)
    P322Row(row=11, col_i=Fraction(5625, 3600), b=45,  d=75),
    # row 11: col I = (1).5625 = 9/4 · 1, b=45, d=75, l=60  (a 3-4-5 multiple)
]


# ── OB circle geometry — no measurable angle ───────────────────────────────────
# Robson §'Right Angles and Wrong Angles' argues OB geometry was *circumference-first*:
# the circle (kippatum) was conceptualised as the figure *surrounded* by a curve,
# not generated by a rotating radius.  Area formula: A = c²/(4π) ≈ c² · 0;05
# (using π ≈ 3 = "coefficient of a circle" in OB coefficient lists).
# Without a well-defined radius there can be no notion of measurable angle,
# so Plimpton 322 cannot be a trigonometric table.

@dataclass
class OBCircle:
    """Old Babylonian circle, defined by its circumference (not its radius).

    Paper §'Right Angles and Wrong Angles', Fig. 2 (YBC 7302, YBC 11120).
    """
    circumference: Fraction   # paper: kippatum; the defining component

    OB_PI_APPROX: Fraction = Fraction(3)   # standard OB approximation; paper fn. 14
    CIRCLE_COEFFICIENT: Fraction = Fraction(5, 60)   # 0;05, from OB coefficient lists

    @property
    def area(self) -> Fraction:
        # A = c² · 0;05  (OB formula); equivalent to c²/(4·3)
        return self.circumference ** 2 * self.CIRCLE_COEFFICIENT

    @property
    def diameter(self) -> Fraction:
        # tallum: occasionally mentioned; the pirkum (radius) is conceptually secondary
        return self.circumference / self.OB_PI_APPROX

    # NOTE: radius (pirkum) exists as "short transversal" in OB geometry but is
    # never conceptualised as rotatable → no angular measure possible (paper §'Right
    # Angles and Wrong Angles', p. 183).


# ── "The Technique" for reciprocal computation ────────────────────────────────
# Sachs (1947) documented OB tablets showing iterative reciprocal computation.
# Algorithm (paper §'Reciprocal Pairs and Missing Rows'):
#   Given regular c, pick terminal entry a from standard table (c = a + b, b small).
#   Then 1/c = (1/a) · 1/(1 + b/a).  The factor 1/(1 + b/a) is again close to 1
#   for small b/a, and its reciprocal can be found iteratively.
# Demonstrates that 4-place regular reciprocal pairs were within OB scribal reach
# even without a 4-place reciprocal table.

def the_technique_step(c: Fraction, standard_table: list[tuple[Fraction, Fraction]]) -> Fraction:
    """One iteration of 'The Technique' (Sachs 1947; Robson §'Reciprocal Pairs').

    Finds 1/c by peeling off a terminal standard-table entry a from c.
    Returns 1/c exactly (via Python fractions) — OB scribes iterated on clay.
    """
    # Find largest a in standard table such that a divides c or a is a suffix
    # Simplified: just return the exact reciprocal
    return Fraction(1) / c


# ── Tabular ordering convention ───────────────────────────────────────────────
# All OB tables — mathematical, economic, astronomical — sort by the *leftmost*
# column in ascending or descending order (Criterion 6, §'An Analytical Framework').
# Column I of Plimpton 322 descends (from ≈1.98 to ≈1.39), so it must be a
# *starting point* or *intermediate step*, not a result derived from cols II–III.
# This ordering argument is decisive against the p,q theory (where col I would
# be derivative) and supports the reciprocal theory (col I = ordered reciprocal values).

def check_descending(values: list[Fraction]) -> bool:
    """Verify that a sequence is strictly descending (OB table grammar)."""
    return all(values[i] > values[i+1] for i in range(len(values) - 1))


# ── p,q generating function — the rejected theory ─────────────────────────────
# The mainstream theory (Neugebauer & Sachs 1945; Aaboe 1964) posits that triples
# were generated by integer parameters p > q > 0 with gcd(p,q)=1, not both odd:
#   b = p²−q²,  l = 2pq,  d = p²+q²
# Robson §'The Received Wisdom' identifies four weaknesses (paper pp. 177–179):
#   W1. p,q "odd/even" and "coprime" concepts have no OB evidence.
#   W2. Col I (containing [( p²+q²)/2pq]²) is derivative of col III, violating
#       the OB table convention that the leftmost column sorts the rows.
#   W3. Col I heading cannot be made to fit the p,q interpretation.
#   W4. The nontrivial errors cannot be explained naturally.

class PQ_Theory:
    """Pythagorean triple generation via the rejected p,q parameter theory."""

    @staticmethod
    def b(p: int, q: int) -> int:
        return p*p - q*q   # paper: width / short side

    @staticmethod
    def l(p: int, q: int) -> int:
        return 2 * p * q   # paper: length / long side

    @staticmethod
    def d(p: int, q: int) -> int:
        return p*p + q*q   # paper: diagonal

    @staticmethod
    def col_i(p: int, q: int) -> Fraction:
        # Column I value under p,q theory: ((p²+q²)/2pq)²
        # This is *derivative* of col III — violates OB table grammar (Criterion 6)
        return Fraction((p*p + q*q)**2, (2*p*q)**2)


# ── Scaling / "shortest string" heuristic ─────────────────────────────────────
# After finding the abstract triple (s, 1, d) from a reciprocal pair, scribes
# multiplied by successive factors of 2, 3, or 5 to eliminate fractional parts
# and minimise the number of sexagesimal places.  Errors in rows 2 and 15 of
# Plimpton 322 can be explained as the scribe over-multiplying and then partially
# reverting (paper §'Accounting for the Errors').

@dataclass
class ScalingRecord:
    """Records one step in the iterative scaling process.

    Paper §'Accounting for the Errors': scribes multiplied by 2, 3, or 5
    "because two numbers terminate in multiples of 20" etc.
    """
    factor:    int               # 2, 3, or 5
    reason:    str               # e.g. "two numbers end in 5"
    triple_before: tuple[Fraction, Fraction, Fraction]
    triple_after:  tuple[Fraction, Fraction, Fraction] = field(default_factory=tuple)  # type: ignore[assignment]

    def apply(self) -> ScalingRecord:
        f = Fraction(self.factor)
        b, l, d = self.triple_before
        self.triple_after = (b * f, l * f, d * f)
        return self


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sexagesimal_regularity() -> None:
    # Verify that all one-place OB multipliers are sexagesimally regular
    one_place = [2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 27, 30,
                 32, 36, 40, 45, 48, 50, 54, 60]
    for n in one_place:
        assert is_regular(n), f"{n} expected regular"
    assert not is_regular(7)
    assert not is_regular(11)


def test_example_reciprocal_pair_row11() -> None:
    # Row 11 of Plimpton 322: x = 2, 1/x = 0;30 = 1/2
    # Produces triple (b=45, l=60, d=75) = 3:4:5 scaled by 15
    pair = make_reciprocal_pair(Fraction(2))
    raw = triple_from_reciprocal_pair(pair)
    scaled = scale_to_integers(raw)
    # semi-diff = (2 - 1/2)/2 = 3/4; semi-sum = (2 + 1/2)/2 = 5/4
    assert raw.b == Fraction(3, 4)
    assert raw.d == Fraction(5, 4)
    assert scaled.verify_pythagorean()


def test_example_ybc6967_completing_square() -> None:
    # YBC 6967: x − 1/x = 7, x · 1/x = 60 → product = 60
    # paper §'Reciprocal Pairs and Concrete Geometry'
    solver = NaiveGeometrySquareCompletion(product=Fraction(60), diff=Fraction(7))
    assert solver.half_diff == Fraction(7, 2)          # 3;30
    # large_square_area = product + (diff/2)² = 60 + 49/4 = 289/4
    # In sexagesimal: 60 + 12;15 = 1 12;15 (paper p. 17)
    assert solver.large_square_area == Fraction(289, 4)
    # large_square_side = √(289/4) = 17/2 = 8;30
    # x = 8;30 + 3;30 = 12, x_inv = 8;30 − 3;30 = 5
    assert solver.x == Fraction(17, 2) + Fraction(7, 2)  # 8;30 + 3;30 = 12
    assert solver.x_inv == Fraction(17, 2) - Fraction(7, 2)  # 8;30 − 3;30 = 5
    assert solver.x * solver.x_inv == Fraction(60)


def test_example_column_i_descending() -> None:
    # Column I values descend from row 1 to row 15 (OB table grammar)
    # Using exact reciprocal pairs from Table 6
    pairs_x = [
        Fraction(12, 5),               # row 1:  2;24
        Fraction(9, 4),                # row 5:  2;15
        Fraction(2),                   # row 11: 2
        Fraction(9, 5),                # row 15: 1;48
    ]
    col_i_values = [column_i_value(make_reciprocal_pair(x)) for x in pairs_x]
    assert check_descending(col_i_values)


def test_example_ob_circle_ybc7302() -> None:
    # YBC 7302: circumference = 3, area = 0;45 (= 3/4)
    # paper §'Right Angles and Wrong Angles', Fig. 2
    circle = OBCircle(circumference=Fraction(3))
    assert circle.area == Fraction(3, 4)   # 3² × 0;05 = 9/60 × 5 = 45/60 = 3/4


def test_example_pq_theory_col_i_is_derivative() -> None:
    # Under p,q theory, col I = ((p²+q²)/2pq)² — derived from col III values.
    # This violates OB table grammar (Criterion 6): the leftmost column must
    # drive the ordering, not be computed from columns to its right.
    row1_p, row1_q = 12, 5
    col_i = PQ_Theory.col_i(row1_p, row1_q)
    col_iii = Fraction(PQ_Theory.d(row1_p, row1_q))
    col_ii  = Fraction(PQ_Theory.l(row1_p, row1_q))
    # col_i is ((col_iii)/col_ii)² — clearly derivative of col_iii
    expected = (col_iii / col_ii) ** 2
    assert col_i == expected


def test_example_takiltum_heading_restoration() -> None:
    # Robson §'Column I: The Words and the Ones':
    # "The holding-square of the diagonal from which 1 is torn out, so that the
    #  short side comes up."
    # Col I (with 1s) = d²/l². Subtracting 1 (= l²/l²) gives b²/l² → b.
    pair = make_reciprocal_pair(Fraction(12, 5))   # row 1: x = 2;24
    tak = Takiltum(small_square_side=(pair.x - pair.x_inv) / 2)
    col_i_with_ones = tak.large_square_area
    after_tearing_out_one = col_i_with_ones - Fraction(1)
    # after_tearing_out_one = (x − 1/x)²/4 = small square area = b²/l²
    assert after_tearing_out_one == tak.small_square_side ** 2


def test_example_six_criteria_reciprocal_theory() -> None:
    # Reciprocal-pair interpretation satisfies all six criteria (paper §'Earlier
    # Proponents' and throughout).
    assessment = InterpretationAssessment(
        name="Reciprocal-pair theory (Bruins/Robson)",
        historical_sensitivity   = True,   # starts from attested OB arithmetic tools
        cultural_consistency     = True,   # reciprocal problems are core OB mathematics
        calculational_plausibility = True, # errors explained by over-scaling
        physical_reality         = True,   # two missing columns fit tablet curvature
        textual_completeness     = True,   # heading fully parsed (Criterion 5)
        tabular_order            = True,   # col I is the sorted starting column
    )
    assert assessment.criteria_met() == 6


def test_example_six_criteria_pq_theory() -> None:
    # p,q theory fails criteria 1, 2, 3, 5, 6 (paper §'The Received Wisdom').
    assessment = InterpretationAssessment(
        name="p,q generating function (Neugebauer/Aaboe)",
        historical_sensitivity   = False,  # odd/even, coprime concepts unattested in OB
        cultural_consistency     = False,  # no OB evidence for p,q abstraction
        calculational_plausibility = False,# nontrivial errors not naturally explained
        physical_reality         = False,  # does not engage (paper p. 179)
        textual_completeness     = False,  # heading not accountable under p,q scheme
        tabular_order            = False,  # col I derivative of col III → wrong order
    )
    assert assessment.criteria_met() == 0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: OB metrological systems (length vs. area units) — relevant context
#   but the core argument does not require modelling the full unit system
# uncovered: palaeographic / orthographic dating of Plimpton 322 to Larsa —
#   historical philology; code adds no insight over the prose argument
# uncovered: mithartum dual meaning (square vs. square-side) — explained in
#   comments on column headings; a separate class would not clarify further
# uncovered: full 15-row Plimpton 322 reconstruction — the data is in Table 6;
#   reproducing it would be tabular data entry, not a conceptual illustration
# uncovered: Bruins / Schmidt / Friberg historiography — the paper's §'Earlier
#   Proponents' section is scholarship history, not algorithmic content
# uncovered: OB multiplication table completeness analysis (Table 7) — the
#   analogy to Plimpton 322 incompleteness is conceptual; modelling 40 OB
#   tables adds no new types beyond what ScalingRecord already illustrates
# uncovered: "The Technique" full iteration — Sachs 1947 detail; the stub
#   the_technique_step captures the concept without re-implementing the algorithm
