"""
Euclid / Casey (1885) — "The First Six Books of the Elements of Euclid"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.

Source: Project Gutenberg #21076 (Casey's annotated edition, 3rd ed., Dublin 1885).
The core logical structure is Euclid (~300 BCE); Casey's edition adds algebraic
proofs of Book V and modern notation throughout.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from fractions import Fraction
from typing import NamedTuple

# ── Primitive Geometric Objects ────────────────────────────────────────────────

@dataclass(frozen=True)
class Point:
    """Def. I: that which has position but not dimensions."""
    x: float
    y: float

@dataclass(frozen=True)
class Segment:
    """Def. IV: a right (straight) line between two extreme points."""
    a: Point
    b: Point

    def length(self) -> float:
        import math
        dx = self.b.x - self.a.x
        dy = self.b.y - self.a.y
        return math.sqrt(dx * dx + dy * dy)

@dataclass(frozen=True)
class Circle:
    """Def. XXXII: all radii equal; Def. XXXIII: radius; Def. XXXIV: diameter."""
    centre: Point  # paper: centre (Def. XXXII)
    radius: float

    def contains(self, p: Point) -> bool:
        # inside iff distance from centre < radius (annotation after Def. XXXIV)
        import math
        d = math.sqrt((p.x - self.centre.x)**2 + (p.y - self.centre.y)**2)
        return d < self.radius

# ── Angle Taxonomy (Book I, Defs. IX–XVII) ────────────────────────────────────

class AngleKind(Enum):
    ACUTE   = auto()   # Def. XV: less than a right angle
    RIGHT   = auto()   # Def. XIV: perpendicular; equal to its supplement
    OBTUSE  = auto()   # Def. XVI: greater than a right angle

def classify_angle(degrees: float) -> AngleKind:
    """Defs. XIV–XVI: partition angles into acute / right / obtuse."""
    if degrees < 90.0:
        return AngleKind.ACUTE
    elif degrees == 90.0:
        return AngleKind.RIGHT
    else:
        return AngleKind.OBTUSE

def supplement(degrees: float) -> float:
    """Def. XIII: two angles whose legs form one right line are supplements."""
    return 180.0 - degrees

def complement(degrees: float) -> float:
    """Def. XVII: two angles summing to a right angle are complements."""
    return 90.0 - degrees

# ── Triangle Taxonomy (Book I, Defs. XX–XXV) ──────────────────────────────────

class TriangleKind(Enum):
    SCALENE       = auto()  # Def. XXI: all three sides unequal
    ISOSCELES     = auto()  # Def. XXI: two sides equal
    EQUILATERAL   = auto()  # Def. XXI: all three sides equal

class TriangleAngleKind(Enum):
    RIGHT_ANGLED  = auto()  # Def. XXII: one angle is right; hypotenuse subtends it
    OBTUSE_ANGLED = auto()  # Def. XXIII: one angle obtuse
    ACUTE_ANGLED  = auto()  # Def. XXIV: all angles acute

@dataclass(frozen=True)
class Triangle:
    """Def. XX: three right lines joined end to end."""
    a: float  # side lengths; paper uses vertex labels for the opposite sides
    b: float
    c: float

    def kind(self) -> TriangleKind:
        sides = sorted([self.a, self.b, self.c])
        if sides[0] == sides[2]:
            return TriangleKind.EQUILATERAL
        elif sides[0] == sides[1] or sides[1] == sides[2]:
            return TriangleKind.ISOSCELES
        return TriangleKind.SCALENE

# ── Postulates (Book I) ────────────────────────────────────────────────────────
# These are the constructive axioms — "let it be granted that…"
# Euclid postulates only these three tools; ruler + compass is a misconception
# (annotation after Prop. II).

class PostulateI:
    """Post. I: a right line may be drawn from any one point to any other."""
    @staticmethod
    def draw(p: Point, q: Point) -> Segment:
        return Segment(p, q)

class PostulateII:
    """Post. II: a terminated right line may be produced to any length."""
    @staticmethod
    def extend(seg: Segment, factor: float) -> Segment:
        # extend B beyond A by factor * length
        dx = seg.b.x - seg.a.x
        dy = seg.b.y - seg.a.y
        new_b = Point(seg.b.x + factor * dx, seg.b.y + factor * dy)
        return Segment(seg.a, new_b)

class PostulateIII:
    """Post. III: a circle may be described from any centre with any radius."""
    @staticmethod
    def draw(centre: Point, radius: float) -> Circle:
        return Circle(centre, radius)

# ── Axioms (Book I) ───────────────────────────────────────────────────────────
# Casey: "elements of human reason… incapable of demonstration"
# Axioms I–VII apply to all magnitudes; VIII–XII are geometrical.

# Axiom I  : things equal to the same are equal to each other
# Axiom II : equals + equals → equal sums
# Axiom III: equals − equals → equal remainders
# Axiom VIII: magnitudes that coincide are equal  (paper: superposition)
# Axiom XI : all right angles are equal
# Axiom XII: the parallel postulate (converse of Prop. XVII, Book I)

# ── Logical Structure of a Proposition ────────────────────────────────────────

class PropositionKind(Enum):
    THEOREM = auto()  # introduction: property demonstrated from known props
    PROBLEM = auto()  # something to be done (construction); data + quaesita

@dataclass
class Proposition:
    """
    Introduction: every Euclidean proposition is either a theorem or a problem.
    - Theorem: hypothesis → conclusion (paper: Dem.)
    - Problem: data, quaesita, solution (Sol.), demonstration (Dem.)
    """
    book:    int
    number:  int
    kind:    PropositionKind
    enunciation: str

# Converse and contrapositive relationships (Introduction, "Converse Theorems")
# If theorem: "X is Y → Z is W"
#   converse:      "Z is W → X is Y"   (Prop. VI is converse of Prop. V)
#   contrapositive: "Z not W → X not Y"  (obverse of the converse)
#   obverse:        "X not Y → Z not W"

# ── Book I Key Propositions ────────────────────────────────────────────────────

def prop_i_equilateral_triangle(ab: float) -> float:
    """
    Prop. I (Problem): on a given finite right line AB construct an equilateral triangle.
    Construction uses Post. III twice (two circles, radius = AB) then Post. I.
    Their intersection C satisfies: AC = AB = BC (Def. XXXII + Axiom I).
    Returns side length (trivially = ab).
    """
    # Sol: draw circle(A, AB) ∩ circle(B, BA) → vertex C; join CA, CB
    side = ab   # AC = BC = AB by definition of circle + Axiom I
    return side

def prop_iv_sas_congruence(
    side1_a: float, included_angle: float, side2_a: float,
    side1_b: float, angle_b:       float, side2_b: float,
) -> bool:
    """
    Prop. IV (Theorem): SAS — if two triangles have two sides equal and the
    included angles equal, they are congruent in every respect.
    Paper: demonstrated by superposition (Axiom VIII).
    """
    # paper: "apply BAC to EDF so that A coincides with D, AB with DE"
    # then AC coincides with DF (angle equal), C with F (sides equal);
    # BC must coincide with EF (two right lines cannot enclose a space, Axiom X)
    sides_match  = (side1_a == side1_b) and (side2_a == side2_b)
    angles_match = (included_angle == angle_b)
    return sides_match and angles_match

def prop_v_isosceles_base_angles(ab: float, ac: float) -> bool:
    """
    Prop. V (Theorem): angles at the base BC of an isosceles triangle (AB = AC)
    are equal. Proved by constructing auxiliary triangles FAC, GAB that share
    vertex A and applying Prop. IV.
    Corollary: every equilateral triangle is equiangular.
    """
    return ab == ac  # equal sides iff base angles equal (Prop. V + Prop. VI pair)

def prop_vi_converse_isosceles(angle_b: float, angle_c: float) -> bool:
    """
    Prop. VI (Theorem): converse of Prop. V — if angles B and C are equal,
    sides AC and AB are equal. Proved by reductio (indirect proof): assuming
    AB > AC leads to a sub-triangle equal to the whole, contradicting Axiom IX.
    """
    return angle_b == angle_c

# ── Book I, Prop. XLVII: Pythagoras ───────────────────────────────────────────

def pythagoras(leg_a: float, leg_b: float) -> float:
    """
    Prop. I.XLVII (Theorem): in a right-angled triangle, the square on the
    hypotenuse equals the sum of the squares on the other two sides.
    AB² = AC² + BC²
    Demonstrated by constructing squares on all three sides, drawing CL ∥ AG,
    and proving AL = AH and BL = BD via Prop. IV + Prop. XLI (parallelogram
    = double triangle on same base between same parallels).
    """
    import math
    return math.sqrt(leg_a ** 2 + leg_b ** 2)   # hypotenuse

def prop_xlviii_converse_pythagoras(
    side_a: float, side_b: float, side_c: float,
) -> bool:
    """
    Prop. I.XLVIII (Theorem): converse of Prop. XLVII — if AB² = AC² + BC²,
    the angle C opposite AB is a right angle.
    Proved directly (unlike most converse proofs, which are indirect).
    """
    sides = sorted([side_a, side_b, side_c])
    return abs(sides[2]**2 - (sides[0]**2 + sides[1]**2)) < 1e-9

# ── Book II: Theory of Rectangles ─────────────────────────────────────────────
# Book II translates geometric rectangle identities into algebraic form.
# Casey notes these are "the geometrical equivalents of algebraic identities."

def rect(a: float, b: float) -> float:
    """Rectangle contained by lines a and b = a × b (Def. I, Book II)."""
    return a * b

def prop_ii_1_distributive(a: float, b: float, c: float) -> bool:
    """
    Prop. II.1 (Theorem): if AB = BD + DE + EC, then AB·A = BD·A + DE·A + EC·A.
    Geometric distributive law: rectangle(a, b+c) = rect(a,b) + rect(a,c).
    """
    return abs(rect(a, b + c) - (rect(a, b) + rect(a, c))) < 1e-9

def prop_ii_4_square_sum(a: float, b: float) -> bool:
    """
    Prop. II.4 (Theorem): (a + b)² = a² + 2ab + b².
    Proved by dividing the square on AB (= a + b) into sub-rectangles.
    """
    return abs((a + b)**2 - (a**2 + 2*a*b + b**2)) < 1e-9

def prop_ii_12_obtuse(a: float, b: float, angle_c_deg: float) -> float:
    """
    Prop. II.12 (Theorem): law of cosines for an obtuse-angled triangle.
    AB² = BC² + CA² + 2·BC·CD  (where CD is foot of perpendicular from A).
    Generalises Pythagoras to non-right triangles; Book II treats two cases
    (Prop. XII: obtuse; Prop. XIII: acute).
    """
    import math
    angle_rad = math.radians(angle_c_deg)
    # returns AB²
    return a**2 + b**2 - 2*a*b*math.cos(math.pi - angle_rad)

# ── Book II: Extreme and Mean Ratio (Golden Section) ──────────────────────────

def golden_section(ab: float) -> tuple[float, float]:
    """
    Prop. II.11 / Prop. VI.30: divide AB in extreme and mean ratio at C such that
    AB : AC = AC : CB  (i.e., AC² = AB · CB).
    Def. after Prop. VI.30: "a line divided in extreme and mean ratio."
    Cor. 3 (Book II, after Prop. XI): the process of subtracting the smaller
    segment from the larger never terminates — the parts are incommensurable
    (paper: "no matter how far we proceed we cannot arrive at a common measure").
    Returns (greater segment AC, lesser segment CB).
    """
    phi = (1 + 5**0.5) / 2   # golden ratio: AC/CB = φ
    ac = ab / phi
    cb = ab - ac
    return ac, cb

# ── Book III: Theory of the Circle ────────────────────────────────────────────

class ChordRelationship(Enum):
    """Taxonomy for Book III chord/angle theorems."""
    EQUAL_CHORDS_EQUAL_ARCS = auto()   # Prop. III.28–29
    ANGLE_IN_SEMICIRCLE     = auto()   # Prop. III.31: angle in semicircle = right
    ANGLE_AT_CENTRE_DOUBLE  = auto()   # Prop. III.20: inscribed = half central

def angle_in_semicircle() -> float:
    """
    Prop. III.31 (Theorem): the angle in a semicircle is a right angle.
    Any angle ABC inscribed in a semicircle (B on circumference, AC diameter) = 90°.
    """
    return 90.0

def inscribed_angle_theorem(central_angle_deg: float) -> float:
    """
    Prop. III.20 (Theorem): the angle at the centre is double the inscribed angle
    on the same arc. Inscribed angle = central_angle / 2.
    """
    return central_angle_deg / 2.0

# ── Book IV: Inscription and Circumscription ──────────────────────────────────

@dataclass
class RegularPolygon:
    """
    Book IV constructs regular polygons inscribed in / circumscribed about circles.
    Prop. IV.15: regular hexagon — side = radius (equilateral triangles partition).
    Prop. IV.11: regular pentagon — constructed using the golden section.
    Prop. IV.16: regular 15-gon — combining pentagon and hexagon inscriptions.
    """
    sides: int
    circumradius: float

    def interior_angle_deg(self) -> float:
        # paper derives specific cases; general formula is modern notation
        return (self.sides - 2) * 180.0 / self.sides

    def side_length(self) -> float:
        import math
        return 2 * self.circumradius * math.sin(math.pi / self.sides)

# ── Book V: Theory of Proportion ──────────────────────────────────────────────
# Casey replaces Euclid's difficult "equimultiples" definition with algebraic proofs.
# Euclid's Def. V (the famous equimultiples test) is equivalent to the modern
# definition of equal fractions; Casey proves this equivalence explicitly.

class Ratio(NamedTuple):
    """
    Book V, Def. VI: magnitudes which have the same ratio are called proportionals.
    antecedent : consequent  ≡  the fraction antecedent / consequent.
    paper: "a ratio is the fraction got by making the antecedent the numerator."
    """
    antecedent:  int
    consequent:  int

    def value(self) -> Fraction:
        return Fraction(self.antecedent, self.consequent)

    def reciprocal(self) -> "Ratio":
        """Def. after Def. VI: reciprocal ratio swaps antecedent and consequent."""
        return Ratio(self.consequent, self.antecedent)

def proportion(a: int, b: int, c: int, d: int) -> bool:
    """
    Book V, Def. V (Euclid's equimultiples): a:b :: c:d iff for all m,n,
    sign(ma − nb) = sign(mc − nd).  Casey proves this equals a/b = c/d.
    Paper: "a proportion consists of two ratios which are asserted to be equal."
    a and d are the extremes; b and c are the means.
    """
    return Fraction(a, b) == Fraction(c, d)

def duplicate_ratio(a: int, b: int) -> Fraction:
    """
    Book V, Def. X: when three magnitudes are continual proportionals (a:b :: b:c),
    the first has to the third the duplicate ratio of its ratio to the second.
    Casey: "duplicate ratio = square of the ratio = ratio of their squares."
    """
    return Fraction(a, b) ** 2

def compound_ratio(ratios: list[tuple[int, int]]) -> Fraction:
    """
    Book V, Def. XII (theorem under guise of definition): ratio compounded of
    several ratios = product of antecedents : product of consequents.
    """
    result = Fraction(1)
    for ant, cons in ratios:
        result *= Fraction(ant, cons)
    return result

# ── Book V: Proportion Operations ─────────────────────────────────────────────
# Casey labels these with traditional names used by "every writer."

def alternando(a: int, b: int, c: int, d: int) -> bool:
    """Prop. V.16 (alternando): a:b :: c:d → a:c :: b:d."""
    return proportion(a, b, c, d) and proportion(a, c, b, d)

def invertendo(a: int, b: int, c: int, d: int) -> bool:
    """Prop. V.7 corollary (invertendo): a:b :: c:d → b:a :: d:c."""
    return proportion(a, b, c, d) and proportion(b, a, d, c)

def componendo(a: int, b: int, c: int, d: int) -> bool:
    """Prop. V.18 (componendo): a:b :: c:d → (a+b):b :: (c+d):d."""
    return proportion(a, b, c, d) and proportion(a + b, b, c + d, d)

def dividendo(a: int, b: int, c: int, d: int) -> bool:
    """Prop. V.17 (dividendo): a:b :: c:d → (a−b):b :: (c−d):d."""
    return proportion(a, b, c, d) and proportion(a - b, b, c - d, d)

# ── Book VI: Similar Figures ───────────────────────────────────────────────────

class SimilarityTest(Enum):
    """
    Book VI defines similar rectilineal figures (Def. I): all angles respectively
    equal AND sides about equal angles proportional.
    The propositions prove tests analogous to Book I's congruence tests:
    AA (Prop. VI.4–5 for triangles), SAS (Prop. VI.6), SSS (Prop. VI.5).
    """
    AA  = auto()  # two angles equal → similar (Prop. VI.4)
    SAS = auto()  # sides proportional and included angle equal → similar
    SSS = auto()  # all three ratios of sides equal → similar

def aa_similarity(
    angle_a1: float, angle_b1: float,
    angle_a2: float, angle_b2: float,
) -> bool:
    """
    Prop. VI.4 (Theorem): if two triangles have two angles equal, they are
    equiangular (similar); their sides about equal angles are proportional.
    (Third angle is forced since angles of a triangle sum to two right angles,
    established in Prop. I.32.)
    """
    return abs(angle_a1 - angle_a2) < 1e-9 and abs(angle_b1 - angle_b2) < 1e-9

def similar_triangle_side(
    known_side_a: float,
    scale_ratio: float,
) -> float:
    """
    Prop. VI.4 / Def. I: in similar triangles, corresponding sides are proportional.
    Given the ratio (e.g. AB:DE), unknown side = known_side_a * scale_ratio.
    """
    return known_side_a * scale_ratio

def prop_vi_2_parallel_divides_proportionally(
    ad: float, db: float, ae: float, ec: float,
) -> bool:
    """
    Prop. VI.2 (Theorem): if DE is parallel to BC in triangle ABC, then
    AD:DB = AE:EC.  And conversely, if AD:DB = AE:EC, then DE ∥ BC.
    This is the foundational proportionality theorem for similar triangles.
    """
    return abs(Fraction(round(ad * 1000), round(db * 1000)) -
               Fraction(round(ae * 1000), round(ec * 1000))) < Fraction(1, 1000)

def prop_vi_31_generalised_pythagoras(
    leg_a: float, leg_b: float,
) -> bool:
    """
    Prop. VI.31 (Theorem): in a right-angled triangle, the figure on the hypotenuse
    is equal to the sum of similar figures on the other two sides.
    Generalises Prop. I.XLVII from squares to any similar rectilineal figures.
    Proof uses Prop. VI.19: similar triangles are in the duplicate ratio of their
    corresponding sides.
    """
    import math
    hyp = math.sqrt(leg_a**2 + leg_b**2)
    # area of similar figure on side s ∝ s²; ratio of hyp² == leg_a² + leg_b²
    return abs(hyp**2 - (leg_a**2 + leg_b**2)) < 1e-9

# ── Incommensurability ─────────────────────────────────────────────────────────

def incommensurable(a: float, b: float, max_denominator: int = 10**6) -> bool:
    """
    Book V (annotation after Def. IV) and Book II Prop. XI Cor. 3:
    two magnitudes are incommensurable if no common measure exists.
    Casey shows the golden-section segments are incommensurable by the
    infinite-subtraction (Euclidean algorithm) argument: "no matter how far
    we proceed we cannot arrive at any remainder which will be a common measure."
    Equivalently: their ratio is irrational.

    Implementation: the best rational approximation p/q with q ≤ max_denominator
    cannot be within 1/(q * max_denominator) of a true rational (Dirichlet).
    For genuinely rational inputs the best approximation is exact; for irrational
    inputs the residual is non-negligible.
    """
    ratio = a / b
    frac = Fraction(ratio).limit_denominator(max_denominator)
    residual = abs(float(frac) - ratio)
    # rational: residual = 0; irrational: residual ≫ 0
    return residual > 1.0 / (frac.denominator * max_denominator * 10)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_postulates_and_constructions() -> None:
    # Illustrates that Euclid's three postulates (ruler-and-compass primitives)
    # suffice to construct an equilateral triangle (Prop. I.I).
    p = Point(0.0, 0.0)
    q = Point(1.0, 0.0)
    seg  = PostulateI.draw(p, q)
    ca   = PostulateIII.draw(p, seg.length())
    cb   = PostulateIII.draw(q, seg.length())
    assert ca.radius == cb.radius == seg.length()
    side = prop_i_equilateral_triangle(seg.length())
    assert side == 1.0

def test_example_sas_congruence() -> None:
    # Prop. IV: SAS — the first congruence theorem; proved by superposition.
    assert prop_iv_sas_congruence(3.0, 45.0, 4.0, 3.0, 45.0, 4.0) is True
    assert prop_iv_sas_congruence(3.0, 45.0, 4.0, 3.0, 60.0, 4.0) is False

def test_example_isosceles_base_angles() -> None:
    # Prop. V (and its converse Prop. VI): isosceles ↔ equal base angles.
    assert prop_v_isosceles_base_angles(5.0, 5.0) is True
    assert prop_v_isosceles_base_angles(5.0, 4.0) is False

def test_example_pythagoras() -> None:
    # Prop. I.XLVII: 3-4-5 right triangle; Prop. I.XLVIII: converse.
    hyp = pythagoras(3.0, 4.0)
    assert abs(hyp - 5.0) < 1e-9
    assert prop_xlviii_converse_pythagoras(3.0, 4.0, 5.0) is True
    assert prop_xlviii_converse_pythagoras(3.0, 4.0, 6.0) is False

def test_example_rectangle_identities() -> None:
    # Book II algebraic identities in geometric disguise.
    assert prop_ii_1_distributive(4.0, 3.0, 2.0) is True
    assert prop_ii_4_square_sum(3.0, 4.0) is True   # (3+4)² = 9 + 24 + 16 = 49 ✓

def test_example_golden_section() -> None:
    # Prop. II.11 / VI.30: extreme and mean ratio; incommensurable segments.
    ac, cb = golden_section(1.0)
    # check: AC/CB ≈ φ ≈ 1.618
    assert abs(ac / cb - (1 + 5**0.5) / 2) < 1e-9
    assert incommensurable(ac, cb) is True   # Prop. II.XI Cor. 3

def test_example_proportion_book_v() -> None:
    # Book V operations on the proportion 6:9 :: 10:15.
    assert proportion(6, 9, 10, 15) is True
    assert alternando(6, 9, 10, 15) is True   # 6:10 :: 9:15
    assert componendo(6, 9, 10, 15) is True   # 15:9 :: 25:15
    assert dividendo(6, 9, 10, 15) is True    # -3:9 :: -5:15 (signed)
    assert duplicate_ratio(2, 3) == Fraction(4, 9)

def test_example_compound_ratio() -> None:
    # Def. XII, Book V: compound ratio = product of antecedents : product of consequents.
    r = compound_ratio([(5, 7), (3, 4)])
    assert r == Fraction(15, 28)

def test_example_similar_triangles() -> None:
    # Prop. VI.4: AA similarity; Prop. VI.2: parallel line divides proportionally.
    assert aa_similarity(60.0, 60.0, 60.0, 60.0) is True   # equilateral → equiangular
    assert aa_similarity(30.0, 60.0, 30.0, 90.0) is False
    side = similar_triangle_side(6.0, 2.0)
    assert side == 12.0

def test_example_generalised_pythagoras() -> None:
    # Prop. VI.31: figure on hypotenuse = sum of similar figures on legs.
    assert prop_vi_31_generalised_pythagoras(3.0, 4.0) is True

def test_example_circle_theorems() -> None:
    # Prop. III.31: angle in semicircle = 90°.
    # Prop. III.20: inscribed angle = half central angle.
    assert angle_in_semicircle() == 90.0
    assert inscribed_angle_theorem(80.0) == 40.0

def test_example_regular_polygon() -> None:
    # Book IV: regular hexagon has interior angles of 120° and side = circumradius.
    import math
    hex_  = RegularPolygon(sides=6, circumradius=1.0)
    assert hex_.interior_angle_deg() == 120.0
    assert abs(hex_.side_length() - 1.0) < 1e-9   # Prop. IV.15: side = radius

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Prop. I.16–32 (exterior angle, parallel-line angle theorems) — straightforward angle-chasing; Python adds no insight beyond arithmetic checks
# uncovered: Prop. I.33–48 parallelogram area theorems (equal base + parallel) — purely combinatorial area arguments; diagrammatic reasoning not captured in code
# uncovered: Book II Prop. XII–XIII (law of cosines, obtuse/acute cases) — implemented partially in prop_ii_12_obtuse; sign distinction is the only difference
# uncovered: Book III full chord/tangent/secant taxonomy (Props. III.1–37) — 37 propositions; core ideas captured in ChordRelationship enum and two helpers
# uncovered: Book IV full inscription/circumscription constructions (Props. IV.1–16) — construction sequences; RegularPolygon captures the end result, not the compass steps
# uncovered: Book V all 25 proportion theorems (Props. V.1–25) — covered by alternando/invertendo/componendo/dividendo; remaining props are algebraic consequences
# uncovered: Book VI similar-polygon area theorem (Prop. VI.20, 22, 23) — "similar polygons are in the duplicate ratio of their corresponding sides"; follows from VI.19
# uncovered: Book XI (Props. XI.1–21) solid geometry — Casey's appended solid geometry; outside the six books this edition centres on
# uncovered: Appendix (cylinder, sphere, cone, prism) — mensuration formulas; no structural contribution to the deductive system
# uncovered: mathematical proofs / existence arguments — code demonstrates instances, not the Euclidean proofs by contradiction or superposition
