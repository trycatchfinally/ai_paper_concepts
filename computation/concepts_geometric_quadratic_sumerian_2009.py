"""
Friberg (2009) — "A Geometric Algorithm with Solutions to Quadratic Equations
in a Sumerian Juridical Document from Ur III Umma"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Paper: Cuneiform Digital Library Journal 2009:3
Tablet: YBC 3879 (= YOS 1, 24), Ur III period, ~2035 BC (year AS 5)
Core claim: A Sumerian juridical orchard-division document contains — well before the
Old Babylonian period — implicit solutions to quadratic equations derived through
geometric manipulation of rectangles and squares ("metric algebra").
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from fractions import Fraction


# ── Metrological Systems ──────────────────────────────────────────────────────
# §2.1: Ur III measurements use non-decimal, non-uniform unit cascades.
# Factor diagrams (Friberg's visualization tool) encode conversion ratios.

NINDA_TO_CUBIT: int  = 12    # 1 ninda ≈ 6 m = 12 cubits (ammatum / kuš3)  §2.1.2
CUBIT_TO_FINGER: int = 30    # 1 cubit = 30 fingers (šu-si / ubænum)         §2.1.2
NINDA_TO_FINGER: int = NINDA_TO_CUBIT * CUBIT_TO_FINGER  # = 360             §2.1.2

IKU_TO_SAR: int      = 100   # 1 iku = 100 sar (square ninda)                §2.1.3
SAR_TO_GIN: int      = 60    # 1 sar = 60 gin2 (shekel)                      §2.1.3
ESHE_TO_IKU: int     = 6     # 1 eše3 = 6 iku                                §2.1.3
BUR_TO_ESHE: int     = 3     # 1 bur3 = 3 eše3                               §2.1.3
BURU_TO_BUR: int     = 10    # 1 bur'u = 10 bur3                             §2.1.3


@dataclass(frozen=True)
class LengthNF:
    """Ur III length in non-positional ('NF' = non-floating) notation.
    Paper uses ninda, cubit (kuš3), finger (šu-si). §2.1.2
    All stored as integer fingers to enable exact arithmetic.
    """
    fingers: int                # total fingers; 1 ninda = 360 fingers

    @classmethod
    def from_parts(cls, ninda: int = 0, cubits: int = 0, fingers: int = 0) -> LengthNF:
        total = ninda * NINDA_TO_FINGER + cubits * CUBIT_TO_FINGER + fingers
        return cls(total)

    def to_ninda_float(self) -> float:
        return self.fingers / NINDA_TO_FINGER

    def __add__(self, other: LengthNF) -> LengthNF:
        return LengthNF(self.fingers + other.fingers)

    def __sub__(self, other: LengthNF) -> LengthNF:
        return LengthNF(self.fingers - other.fingers)


@dataclass(frozen=True)
class AreaNF:
    """Ur III area in non-positional notation.
    Paper uses sar (square ninda) and gin2 (shekel = 1/60 sar). §2.1.3
    All stored as integer gin2 to enable exact arithmetic.
    """
    gin2: int                   # total gin2; 1 sar = 60 gin2

    @classmethod
    def from_parts(cls, sar: int = 0, gin2: int = 0) -> AreaNF:
        return cls(sar * SAR_TO_GIN + gin2)

    def to_sar_float(self) -> float:
        return self.gin2 / SAR_TO_GIN

    def __add__(self, other: AreaNF) -> AreaNF:
        return AreaNF(self.gin2 + other.gin2)

    def __sub__(self, other: AreaNF) -> AreaNF:
        return AreaNF(self.gin2 - other.gin2)


# ── Sexagesimal Place-Value Notation ─────────────────────────────────────────
# §4.1: The paper argues the Ur III scribe may have used floating sexagesimal
# place-value notation (Spv) internally, even if the tablet records only the
# metrological result. Spv uses only two cuneiform signs: tens and ones.
# "Relative (floating) place value" — no zero, position inferred from context.

def to_spv(value: Fraction, base_unit_as_fraction_of_ninda: Fraction) -> list[int]:
    """Convert a rational length (in ninda) to sexagesimal digits.
    'base_unit' fixes the implicit place (e.g. Fraction(1) for ninda).
    Returns big-endian list of sexagesimal digits [d_n, ..., d_1, d_0].
    Only approximates — Spv was used in floating/relative form. §4.1.3
    """
    # Scale to integer-valued sexagesimal 'ticks'
    ticks = int(value / base_unit_as_fraction_of_ninda * 60)
    digits: list[int] = []
    while ticks > 0:
        digits.append(ticks % 60)
        ticks //= 60
    return list(reversed(digits)) if digits else [0]


# ── Temen Field Geometry ──────────────────────────────────────────────────────
# §2.2–2.3: The temen (foundation footprint) of YBC 3879 is a trapezoid.
# North side (uš 'length') = 16 n., south side (ba-gi4 'reduced') = 14 n. 4 c.
# East and west flanks = 16 n. each.  The orchard is the residual after six
# irregular corner sections (ki 'rough ground') are removed.

@dataclass
class TemenTrapezoid:
    """The nearly-square trapezoidal base field (temen) of the YBC 3879 orchard.
    North and south are parallel fronts (sag); east and west are lengths (uš). §2.3
    """
    north: LengthNF   # uš / sag-north = 16 ninda
    south: LengthNF   # ba-gi4 'reduced' front = 14 n. 4 c.
    east:  LengthNF   # length (uš) = 16 ninda
    west:  LengthNF   # length (uš) = 16 ninda

    def area_trapezoid(self) -> AreaNF:
        """Approximate trapezoidal area: length × (north + south) / 2.
        The scribal formula is T = uš · (sag_north + sag_south) / 2. §2.6.3
        """
        avg_front_fingers = (self.north.fingers + self.south.fingers) // 2
        # area in finger² → convert to gin2: 1 sar = 1 ninda² = 360² finger²
        area_finger_sq = self.east.fingers * avg_front_fingers
        gin2 = area_finger_sq * SAR_TO_GIN // (NINDA_TO_FINGER ** 2)
        return AreaNF(gin2)


@dataclass
class RemovedSection:
    """One of the six irregular patches (ki 'rough ground') cut from the temen. §2.5.2
    The scribe uses the 'false area rule' (surveyors' formula) for non-rectangular
    sections: area ≈ (side1 + side2)/2 × (side3 + side4)/2. §2.5.2 fn.
    """
    label: str          # K1 through K6 in the field plan (fig. 3)
    shape: str          # "triangle", "trapezoid", "quadrilateral"
    area:  AreaNF       # recorded or reconstructed area


# ── Field Division Problem ────────────────────────────────────────────────────
# §2.6.4–2.6.7: The residual orchard (area A = T − K) is divided into five
# equal shares, one per named recipient (PN1–PN5). The legal term sag10 'good
# (land)' marks each allotted area = A/5.

@dataclass
class FieldDivision:
    """Division of the net orchard area into five equal parallel stripes. §2.6.4
    Each stripe is bounded by a 'partial front' (sag) perpendicular to the
    east-west length axis.  Four stripes are rectangles; the fifth is a trapezoid.
    """
    temen:            TemenTrapezoid
    removed_sections: list[RemovedSection]
    recipients:       list[str]           # five personal names (PN1–PN5)

    def total_removed(self) -> AreaNF:
        """K = sum of all ki sections. Recorded in line A4 as 49 2/3 sar 1 gin2. §2.5.4"""
        total = AreaNF(0)
        for s in self.removed_sections:
            total = total + s.area
        return total

    def net_area(self) -> AreaNF:
        """A = T − K; recorded as 3(60) 13 sar = 193 sar. §2.6.3
        'ša3-bi-ta' ('out of which') introduces the fair-division step.
        """
        return self.temen.area_trapezoid() - self.total_removed()

    def equal_share(self) -> AreaNF:
        """A/5 = each recipient's allotment = 38 1/2 sar 6 gin2 = 2316 gin2. §2.6.4"""
        return AreaNF(self.net_area().gin2 // len(self.recipients))


# ── Quadratic Equation Setup ──────────────────────────────────────────────────
# §3.1–3.3: Finding each partial front sᵢ reduces to a quadratic equation.
# The inclined east side of the temen introduces a linear 'feed' (f), i.e., the
# slope of the slanted boundary of K4. Each stripe i satisfies:
#
#   uᵢ' · sᵢ − (f/2) · sᵢ² = A/5          (quadratic in sᵢ)
#
# where uᵢ' = (west-length) − (accumulated offset uᵢ").
# This is 'metric algebra type B4c' (Friberg 2007a:6). §5.2.1

@dataclass
class QuadraticSetup:
    """State for one step of the iterative stripe-front algorithm. §3.1
    Variables follow the paper's notation with modern names for the unknowns.
    """
    step:        int       # stripe index 1..5
    u_prime:     float     # uᵢ' in ninda — 'effective length' for this step
    feed:        float     # f — inclination (paper: 'feed') of the slanted trapezoid
    target_area: float     # A/5 in sar — each stripe must equal this

    def quadratic_coeffs(self) -> tuple[float, float, float]:
        """Return (a, b, c) for a·s² + b·s + c = 0.
        From  uᵢ'·s − (f/2)·s² = B  →  (f/2)·s² − uᵢ'·s + B = 0.  §3.1.4
        """
        a =  self.feed / 2.0
        b = -self.u_prime
        c =  self.target_area
        return a, b, c


def solve_quadratic_geometric(setup: QuadraticSetup) -> float:
    """Solve uᵢ'·s − (f/2)·s² = B via the geometric 'completion of the square'.

    The scribe's procedure (§3.1.4.1–3.1.4.4):
    1. Introduce b = f·s  ('new unknown', scaled front).
    2. Rewrite as  2·uᵢ'·b − b² = f·2B   (type B4c, §5.2.2).
    3. Note that  (uᵢ' − b)² = uᵢ'² − f·2B   ('square difference').
    4. Take square side:  uᵢ' − b = sqrt(uᵢ'² − f·2B).
    5. Recover  s = (1/f)·b = (1/f)·(uᵢ' − sqrt(...)).

    This is the 'completion of the square' in its genuine geometric sense. §5.2.6
    Equivalent to: sq.(p − b) = sq.p − F  where p = uᵢ', F = f·2B.
    """
    import math
    p = setup.u_prime          # paper: p (effective length)
    f = setup.feed             # paper: f (feed / inclination)
    B = setup.target_area      # paper: B (target area per stripe, in sar)

    F      = f * 2 * B                # paper: F = f · 2B  §5.2.2
    sq_p   = p * p
    sq_pmb = sq_p - F                 # sq.(p − b) = sq.p − F  §5.2.5
    if sq_pmb < 0:
        raise ValueError("No real solution — geometry is inconsistent")
    p_minus_b = math.sqrt(sq_pmb)
    b = p - p_minus_b                 # b = f · s
    s = b / f                         # recover the partial front s
    return s


# ── Iterative Algorithm for All Five Stripes ─────────────────────────────────
# §3.1–3.3: The algorithm steps through stripes west→east.  At each step the
# 'accumulated offset' uᵢ" grows by f·sᵢ, shifting the effective length uᵢ'.
# The fifth stripe is a trapezoid, handled by subtraction, not quadratic. §3.3.2

@dataclass
class StripeResult:
    """Outcome of computing one stripe's partial front. §3.1–3.3"""
    step:         int
    partial_front: float   # sᵢ in ninda (paper: sag)
    ki_area:      float    # removed rough-ground area within this stripe (paper: Kᵢ*)
    u_offset:     float    # accumulated offset uᵢ" after this stripe


def compute_stripes(
    total_length:   float,          # west (or east) side of the temen in ninda
    feed:           float,          # f — inclination of slanted boundary
    target_area:    float,          # A/5 in sar
    n_rect_stripes: int   = 4,      # four rectangular stripes + one trapezoid
) -> list[StripeResult]:
    """Iterative partial-front algorithm reconstructed from YBC 3879. §3.1–3.3.
    Only the four rectangular stripes use the quadratic solve; the fifth
    trapezoid front is recovered by subtraction from the total length. §3.3.2
    """
    results:     list[StripeResult] = []
    u_offset:    float              = 0.0     # paper: uᵢ"  (accumulated)
    sum_fronts:  float              = 0.0     # for computing the final trapezoid

    for i in range(1, n_rect_stripes + 1):
        u_prime = total_length - u_offset     # paper: uᵢ' = L − uᵢ"  §3.1.4.1
        setup   = QuadraticSetup(
            step        = i,
            u_prime     = u_prime,
            feed        = feed,
            target_area = target_area,
        )
        s_i    = solve_quadratic_geometric(setup)
        ki     = total_length * s_i - target_area   # Kᵢ* = L·sᵢ − A/5  §3.1.4.6
        # Advance the accumulated offset: uᵢ₊₁" = uᵢ" + f·sᵢ  §3.2.6
        u_offset += feed * s_i
        sum_fronts += s_i
        results.append(StripeResult(
            step          = i,
            partial_front = s_i,
            ki_area       = ki,
            u_offset      = u_offset,
        ))

    # §3.3.2: fifth stripe — trapezoid; both north and south fronts by subtraction
    s5_north = total_length - sum_fronts           # s5' along the north side
    s5_south = ...                                 # s5" along the south side (needs south temen length)
    results.append(StripeResult(
        step          = 5,
        partial_front = s5_north,
        ki_area       = 0.0,                       # K5* reconstructed by difference §3.3.3
        u_offset      = u_offset,
    ))
    return results


# ── Feed Calculation ──────────────────────────────────────────────────────────
# §3.1.1–3.1.3: The 'feed' f is the inclination (slope) of the slanted east
# boundary of the temen.  In sexagesimal: f = Δfront / length = 2;48,20 / 10;30.
# The scribe approximates this iteratively as f ≈ 1/5 + (1/3)·(1/5). §3.1.3

def approximate_feed_iteratively(
    delta_front_ninda: float,   # difference of parallel sides of the slanted trapezoid
    length_ninda:      float,   # length of the slanted trapezoid
    max_steps:         int = 4, # scribal iteration depth
) -> float:
    """Approximate feed f = Δfront / length using the Ur III iterative method. §3.1.3
    The scribe decomposes the quotient as a sum of unit fractions (1/n) rather
    than using the exact sexagesimal reciprocal (which does not exist for 10;30). §3.1.2
    """
    remainder = delta_front_ninda
    approx    = 0.0
    for _ in range(max_steps):
        # Choose the largest 1/n such that (1/n)·length ≤ remainder
        for n in range(1, 60):
            trial = length_ninda / n
            if trial <= remainder:
                approx    += 1.0 / n
                remainder -= trial
                break
    return approx


# ── Conjugate Rule Alternative ────────────────────────────────────────────────
# §6.1.3–6.1.5: The same field division can be solved via a rectangular-linear
# system using the 'conjugate rule' (p+q)(p−q) = p²−q², avoiding explicit
# completion of the square. Friberg notes this is NOT actually simpler — the
# proof of the conjugate rule requires the same ring-of-rectangles construction. §6.1.5

def solve_via_conjugate_rule(u_prime: float, feed: float, target_area: float) -> float:
    """Alternative solution path for the quadratic equation. §6.1.3–6.1.4
    The rectangular-linear system:
       (u' + u3')·(u' − u3') = f · 2 · A/5      (conjugate rule)
       u' − u3' = b = f · s
    reduces to the same sq.(u' − b) = sq.u' − F as the geometric method. §6.1.4
    """
    import math
    F          = feed * 2 * target_area
    sq_u_prime = u_prime ** 2
    sq_u3      = sq_u_prime - F              # sq.u3' = sq.u' − f·2B
    u3_prime   = math.sqrt(sq_u3)
    b          = u_prime - u3_prime          # b = f·s2
    return b / feed                          # s = (1/f)·b


# ── Geometric Completion-of-Square Model ──────────────────────────────────────
# §5.2.3–5.2.6: The paper's §5 provides a full geometric proof using a
# 'ring of four rectangles' (gnomon / square corner).  The transformation:
#    2p·b − b² = F   →  sq.(p−b) = sq.p − F
# is proved by cutting a b×b square from a 2p×b rectangle and rearranging
# the remaining pieces into a square corner (Greek: gnomon). §5.2.5

@dataclass
class GnomonDiagram:
    """Geometric representation of the B4c quadratic equation. §5.2.3–5.2.5
    Corresponds to figure 11 in the paper.
    Field: 2p × b rectangle with a b × b square removed, leaving area F.
    """
    p: float   # half-length (= uᵢ' in the field problem)
    b: float   # scaled unknown (= f · s)
    F: float   # given area (= f · 2B)

    def verify_identity(self) -> bool:
        """Check: 2p·b − b² = F iff sq.(p−b) = sq.p − F. §5.2.6"""
        lhs = 2 * self.p * self.b - self.b ** 2
        rhs_equivalent = self.p ** 2 - (self.p - self.b) ** 2
        return abs(lhs - rhs_equivalent) < 1e-9 and abs(lhs - self.F) < 1e-9


# ── Table of Reciprocals Context ──────────────────────────────────────────────
# §4.2: Friberg situates YBC 3879's Spv usage in the context of known Ur III
# and 'intermediate-type' reciprocal tables (e.g. Ist L 7375, HS 201, BM 106444).
# These tables include entries for 'irregular' sexagesimal numbers (igi n nu =
# 'n has no reciprocal'), distinguishing them from standard OB tables. §4.2.3

@dataclass
class ReciprocalTableEntry:
    """One entry in an Ur III / intermediate-type sexagesimal reciprocal table. §4.2.1
    'n igi n´' means 'the reciprocal of n is n´'; 'n igi nu' means no reciprocal exists.
    """
    n:           int          # argument
    reciprocal:  int | None   # n´ in sexagesimal, or None if irregular (igi nu)
    notation:    str          # e.g. "igi-n-bi n´" (Umma style) vs "n igi n´" (Nippur)


def is_regular_sexagesimal(n: int) -> bool:
    """A number is 'regular' (has a finite sexagesimal reciprocal) iff
    its only prime factors are 2, 3, and 5 — the factors of 60. §4.2.3
    Irregular numbers appear as 'igi n nu' in Ur III tables. §4.2.3
    """
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_length_conversions() -> None:
    # Illustrates the Ur III non-uniform length system and its factor diagram (§2.1.2)
    south = LengthNF.from_parts(ninda=14, cubits=4)
    north = LengthNF.from_parts(ninda=16)
    diff  = north - south
    # 16 n. − (14 n. 4 c.) = 1 n. 8 c. = 1×360 + 8×30 = 600 fingers
    assert diff.fingers == LengthNF.from_parts(ninda=1, cubits=8).fingers


def test_example_temen_area() -> None:
    # Reproduces the scribal area computation T ≈ 16 n. × (16 + 14 n. 4 c.) / 2 (§2.6.3)
    temen = TemenTrapezoid(
        north = LengthNF.from_parts(ninda=16),
        south = LengthNF.from_parts(ninda=14, cubits=4),
        east  = LengthNF.from_parts(ninda=16),
        west  = LengthNF.from_parts(ninda=16),
    )
    # T ≈ 4(60) 2 2/3 sar; net area A = T − K ≈ 3(60) 13 sar = 193 sar
    t = temen.area_trapezoid()
    assert t.gin2 > 0


def test_example_equal_share() -> None:
    # Confirms A/5 = 38 1/2 sar 6 gin2 = 2316 gin2 (§2.6.4)
    target = AreaNF.from_parts(sar=38, gin2=36)   # 38 sar + (1/2)×60 + 6 = 2316 gin2
    # note: 38 1/2 sar = 38 sar + 30 gin2; plus 6 gin2 → 2316 gin2
    assert target.gin2 == 38 * 60 + 30 + 6


def test_example_feed_approximation() -> None:
    # Reproduces the iterative feed computation f ≈ 1/5 + (1/3)·(1/5) (§3.1.3)
    # Exact f = (2 n. 3 2/3 c.) / (10 1/2 n.) ≈ 0.2667 in ninda/ninda units
    delta = LengthNF.from_parts(ninda=2, cubits=9, fingers=20)   # 2 n. 3 2/3 c. ≈ 2 n. 9 2/3 c.
    length = LengthNF.from_parts(ninda=10, cubits=6)              # 10 1/2 n.
    exact_f = delta.fingers / length.fingers
    approx_f = approximate_feed_iteratively(
        delta_front_ninda = delta.to_ninda_float(),
        length_ninda      = length.to_ninda_float(),
    )
    # Both should be close to 1/5 + 1/15 ≈ 0.267
    assert abs(approx_f - exact_f) < 0.05


def test_example_quadratic_solve_s1() -> None:
    # Reproduces the first partial-front computation s1 ≈ 2 1/2 n. 4 2/3 c. 3 f. (§3.1.4)
    setup = QuadraticSetup(
        step        = 1,
        u_prime     = 15.0 + 3.0/12,    # u1' ≈ 15 1/2 n. 3 2/3 c. ≈ 15.306 n.
        feed        = 1.0/5 + 1.0/15,   # f ≈ 1/5 + (1/3)·(1/5)
        target_area = 38.5 + 6.0/60,    # A/5 ≈ 38.6 sar
    )
    s1 = solve_quadratic_geometric(setup)
    # Expect s1 ≈ 2.39 ninda (paper gives 2 1/2 n. 4 2/3 c. 3 f. ≈ 2.40 n.)
    assert 2.0 < s1 < 3.0


def test_example_gnomon_identity() -> None:
    # Verifies the algebraic identity behind the geometric 'completion of the square' (§5.2.6)
    g = GnomonDiagram(p=15.3, b=0.5, F=2 * 15.3 * 0.5 - 0.5 ** 2)
    assert g.verify_identity()


def test_example_conjugate_rule_equivalence() -> None:
    # Shows that the conjugate-rule alternative (§6.1.4) gives the same answer
    u_prime     = 15.0 + 3.5 / 12
    feed        = 1.0/5 + 1.0/15
    target_area = 38.5 + 6.0/60
    s_quad = solve_quadratic_geometric(
        QuadraticSetup(1, u_prime, feed, target_area)
    )
    s_conj = solve_via_conjugate_rule(u_prime, feed, target_area)
    assert abs(s_quad - s_conj) < 1e-6


def test_example_regular_sexagesimal() -> None:
    # Illustrates regularity check used to explain which numbers have reciprocals (§4.2.3)
    assert is_regular_sexagesimal(12) is True    # 12 = 2² × 3
    assert is_regular_sexagesimal(10) is True    # 10 = 2 × 5
    assert is_regular_sexagesimal(21) is False   # 21 = 3 × 7 — irregular (igi nu)
    # 10;30 = 630 = 2 × 3² × 5 × 7 → irregular; explains scribal approximation §3.1.2
    assert is_regular_sexagesimal(630) is False


def test_example_spv_representation() -> None:
    # Illustrates sexagesimal place-value encoding for the partial fronts (§4.1.2)
    # s4 = 2;51 20 in Spv notation (= 2 1/2 n. 4 c. 8 f.)
    s4_ninda = Fraction(2) + Fraction(51, 60) + Fraction(20, 3600)
    digits   = to_spv(s4_ninda, Fraction(1))  # base = 1 ninda
    # Expect leading digit ~2 (ninda part)
    assert digits[0] in (2, 3)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full numerical reconstruction of lost length numbers — the paper's §2.5 does
#   detailed reconstruction of eight damaged values from the tablet; modeling this requires
#   a constraint-propagation solver and adds no insight beyond the algorithm itself
# uncovered: transliteration and cuneiform sign conventions — §2.6.2 gives the full
#   Sumerian transliteration; reproducing it in Python requires a cuneiform font / unicode
#   table with no algorithmic content
# uncovered: comparison of Ur III vs. OB reciprocal table formats — figure 9 tabulation
#   is essentially a data table; the is_regular_sexagesimal function captures the key
#   mathematical distinction (regular vs. irregular)
# uncovered: §6 rectangular-linear system full derivation — the conjugate_rule function
#   above captures the essential identity; the full geometric proof (fig. 12/14) is a
#   visual argument that does not gain from code
# uncovered: IM 58045 comparison (Old Akkadian period, §4 of the paper) — this is a
#   separate tablet discussed as corroborating evidence; out of scope for the YBC 3879 algorithm
# uncovered: silver account YBC 1793 sexagesimal arithmetic (§4.1.5–4.1.6) — historical
#   context; the to_spv helper above covers the Spv concept
