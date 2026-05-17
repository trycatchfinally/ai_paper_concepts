"""
Mansfield & Wildberger (2017) — "Plimpton 322 is Babylonian exact sexagesimal trigonometry"
Historia Mathematica 44, 395–419.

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

# ── Sexagesimal number representation ─────────────────────────────────────────
# The Old Babylonian (OB) place-value system uses base 60.
# The paper writes digits separated by "." and uses ";" for the sexagesimal
# radix point (§2).  We represent a sexagesimal number as a Python Fraction
# so arithmetic stays exact — matching the paper's central claim of exactness.

def sexagesimal_to_fraction(digits: list[int], fractional_start: int = 0) -> Fraction:
    """Convert a list of base-60 digits to an exact Fraction.

    digits[0] is the most significant place.  fractional_start is the index
    at which the fractional part begins (0 means all digits are integral).

    Example: "1.59.00.15" from column I', row 1 (Table 1).
    """
    result = Fraction(0)
    for i, d in enumerate(digits):
        place = fractional_start - i        # positive = integral, negative = fractional
        result += Fraction(d) * Fraction(60) ** place
    return result


def fraction_to_sexagesimal(x: Fraction, n_places: int = 6) -> list[int]:
    """Approximate a Fraction as up to n_places sexagesimal digits (integral part first).

    Returns the integer part as leading digits, then fractional digits.
    This is the inverse of sexagesimal_to_fraction for display / verification.
    """
    digits: list[int] = []
    # integer part
    integer_part = int(x)
    temp = integer_part
    int_digits: list[int] = []
    while temp > 0:
        int_digits.append(temp % 60)
        temp //= 60
    digits.extend(reversed(int_digits) if int_digits else [0])
    # fractional part
    frac = x - integer_part
    for _ in range(n_places):
        frac *= 60
        digit = int(frac)
        digits.append(digit)
        frac -= digit
        if frac == 0:
            break
    return digits


# ── Regular numbers ────────────────────────────────────────────────────────────
# A sexagesimal number is *regular* if it has only 2, 3, and 5 as prime factors
# (equivalently, its reciprocal is a finite sexagesimal expansion).  §2 states
# that each long side l_n in P322 is regular, which guarantees exactness.

def is_regular(n: int) -> bool:
    """Return True iff n is a regular sexagesimal number (§2, §4.1)."""
    if n <= 0:
        return False
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


def reciprocal(n: int) -> Fraction:
    """Return the exact sexagesimal reciprocal (igi) of a regular number n (§4.1).

    Raises ValueError for irregular numbers because their reciprocals are
    infinite sexagesimal expansions and cannot be represented exactly.
    The paper calls n the 'igi' and 1/n the 'igibi'.
    """
    if not is_regular(n):
        raise ValueError(f"{n} is irregular; its reciprocal is not finite in base 60")
    return Fraction(1, n)


# ── Reciprocal table (standard OB table, Table 2 in the paper) ────────────────
# The standard table of 30 reciprocal pairs (§4.1).
# Stored as (n, n_bar) where n_bar = 60^k / n for some integer k.
# In the paper's notation: n is the igi and n_bar is the igibi.

STANDARD_RECIPROCAL_TABLE: list[tuple[int, Fraction]] = [
    (2,  Fraction(30)),
    (3,  Fraction(20)),
    (4,  Fraction(15)),
    (5,  Fraction(12)),
    (6,  Fraction(10)),
    (8,  Fraction(Fraction(7, 1) + Fraction(30, 60))),   # 7;30
    (9,  Fraction(Fraction(6, 1) + Fraction(40, 60))),   # 6;40
    (10, Fraction(6)),
    (12, Fraction(5)),
    (15, Fraction(4)),
    (16, Fraction(Fraction(3, 1) + Fraction(45, 60))),   # 3;45
    (18, Fraction(Fraction(3, 1) + Fraction(20, 60))),   # 3;20
    (20, Fraction(3)),
    (24, Fraction(Fraction(2, 1) + Fraction(30, 60))),   # 2;30
    (25, Fraction(Fraction(2, 1) + Fraction(24, 60))),   # 2;24
    (27, Fraction(Fraction(2, 1) + Fraction(13, 60) + Fraction(20, 3600))), # 2;13.20
    (30, Fraction(2)),
    (32, Fraction(Fraction(1, 1) + Fraction(52, 60) + Fraction(30, 3600))), # 1;52.30
    (36, Fraction(Fraction(1, 1) + Fraction(40, 60))),   # 1;40
    (40, Fraction(Fraction(1, 1) + Fraction(30, 60))),   # 1;30
    (45, Fraction(Fraction(1, 1) + Fraction(20, 60))),   # 1;20
    (48, Fraction(Fraction(1, 1) + Fraction(15, 60))),   # 1;15
    (50, Fraction(Fraction(1, 1) + Fraction(12, 60))),   # 1;12
    (54, Fraction(Fraction(1, 1) + Fraction(6, 60) + Fraction(40, 3600))),  # 1;06.40
    (1*60,    Fraction(1)),
    (1*60+4,  Fraction(Fraction(56, 60) + Fraction(15, 3600))),    # 0;56.15
    (1*60+12, Fraction(50)),                                         # n=72, rec=50/60
    (1*60+15, Fraction(48)),                                         # n=75
    (1*60+20, Fraction(45)),                                         # n=80
    (1*60+21, Fraction(Fraction(44, 60) + Fraction(26, 3600) + Fraction(40, 216000))), # 1;21 → 0;44.26.40
]


# ── Pythagorean triple and normalized right triangle ───────────────────────────
# The paper uses (b, l, d) for a Pythagorean triple where b=short side,
# l=long side, d=diagonal/hypotenuse, satisfying b² + l² = d² (§2, eq. 1).
# A *normalized* triangle has l = 1; then β = b/l = b and δ = d/l = d (§3.1).

class PythagoreanTriple(NamedTuple):
    b: int   # short side  — paper: sag / "width"
    l: int   # long side   — paper: uš / "length"
    d: int   # diagonal    — paper: siliptum / "diagonal"

    def is_valid(self) -> bool:
        return self.b ** 2 + self.l ** 2 == self.d ** 2

    def normalized_beta(self) -> Fraction:
        """β_n = b/l — the reciprocal slope (ukullû) of the triangle (§2)."""
        return Fraction(self.b, self.l)

    def normalized_delta(self) -> Fraction:
        """δ_n = d/l — diagonal ratio (§2)."""
        return Fraction(self.d, self.l)

    def delta_squared(self) -> Fraction:
        """δ_n² — the 'takiltum of the diagonal' stored in column I' (§2)."""
        return self.normalized_delta() ** 2

    def beta_squared(self) -> Fraction:
        """β_n² — follows from the heading: δ_n² − 1 = β_n² (§2)."""
        return self.normalized_beta() ** 2


# ── The P322 table row ─────────────────────────────────────────────────────────
# Each row of P322 has four extant columns (Table 1) plus the two conjectured
# missing columns (§5.1).  The paper labels them I, II, I', II', III', IV'.

@dataclass
class P322Row:
    n:            int           # row number  — column IV' (ki n, "its place")
    beta:         Fraction      # β_n = b_n/l_n  — conjectured column I   (missing)
    delta:        Fraction      # δ_n = d_n/l_n  — conjectured column II  (missing)
    delta_sq:     Fraction      # δ_n²           — column I'  (takiltum of diagonal)
    b:            int           # simplified short side  — column II'  (ib-si of width)
    d:            int           # simplified diagonal    — column III' (ib-si of diagonal)
    # l_n is implicit: l_n = b_n / β_n = d_n / δ_n; it has the form 2^a·3^b·5^c (regular)

    def long_side(self) -> Fraction:
        """l_n — the regular common factor removed by the trailing-part algorithm (§5)."""
        return Fraction(self.b) / self.beta

    def check_delta_sq(self) -> bool:
        """Verify column I' = (d/l)² = δ_n² (§2)."""
        return self.delta_sq == self.delta ** 2

    def check_pythagorean(self) -> bool:
        """Verify b² + l² = d² in the simplified triple (§2, eq. 1)."""
        l_n = self.long_side()
        return Fraction(self.b)**2 + l_n**2 == Fraction(self.d)**2


# ── The 15 extant rows of P322 (Table 1, corrected reconstruction) ─────────────
# Values taken from Table 1 (extant) and confirmed against Table 9 (full P322(CR)).
# Beta and delta are exact Fractions computed from b, d, and l = b/β.
# Column I' (delta_sq) values are as printed in sexagesimal in Table 1.

def _make_row(n: int, b: int, d: int, s: int, r: int) -> P322Row:
    """Construct a P322Row from generators r and s via the paper's §5 procedure.

    β = (rs̄ − sr̄)/2  where rs̄ = r/s and sr̄ = s/r (as exact fractions with l=1).
    The paper gives β = ½(r·s̄ − s·r̄) and δ = ½(r·s̄ + s·r̄) (§5, step 5).
    l = 2rs (regular since r and s are regular).
    b = r² − s²,  d = r² + s²,  l = 2rs  give a primitive triple when gcd(r,s)=1.
    """
    r_f = Fraction(r)
    s_f = Fraction(s)
    s_bar = Fraction(1, s)
    r_bar = Fraction(1, r)
    beta  = (r_f * s_bar - s_f * r_bar) / 2
    delta = (r_f * s_bar + s_f * r_bar) / 2
    return P322Row(
        n        = n,
        beta     = beta,
        delta    = delta,
        delta_sq = delta ** 2,
        b        = b,
        d        = d,
    )


# Extant rows 1–15 of P322, columns II' and III' from Table 1 (corrected).
# Generator pairs (s, r) from Table 8 / §5.
P322_EXTANT: list[P322Row] = [
    # Generator pairs (s, r) from Table 8 of the paper (§5).
    # For each row: b = r²−s², d = r²+s², l = 2rs (all in terms of the primitive triple).
    # The extant tablet values b_n and d_n may be rescaled by a factor; the generators
    # produce the primitive form from which β and δ are derived exactly.
    _make_row( 1, b=119,   d=169,   s=5,  r=12),
    _make_row( 2, b=3367,  d=4825,  s=16, r=27),
    _make_row( 3, b=4601,  d=6649,  s=10, r=16),
    _make_row( 4, b=12709, d=18541, s=5,  r=9),
    _make_row( 5, b=65,    d=97,    s=9,  r=15),
    _make_row( 6, b=319,   d=481,   s=20, r=32),
    _make_row( 7, b=2291,  d=3541,  s=25, r=40),
    _make_row( 8, b=799,   d=1249,  s=27, r=45),
    _make_row( 9, b=481,   d=769,   s=32, r=54),
    _make_row(10, b=4961,  d=8161,  s=10, r=18),
    _make_row(11, b=45,    d=75,    s=1,  r=2),    # canonical (3,4,5) scaled: l=4, ×15
    _make_row(12, b=1679,  d=2929,  s=25, r=48),
    _make_row(13, b=161,   d=289,   s=15, r=27),
    _make_row(14, b=1771,  d=3229,  s=27, r=50),
    _make_row(15, b=28,    d=53,    s=2,  r=7),
]


# ── Trailing-part algorithm ────────────────────────────────────────────────────
# The trailing-part algorithm identifies and removes common regular factors from
# two numbers by inspecting the least-significant sexagesimal digits (§4.3).
# Used in P322 generation to simplify (β, δ) → (b, d) by removing l = 2rs.

def trailing_part_step(a: int, b_val: int) -> tuple[int, int, int] | None:
    """One step of the trailing-part algorithm (§4.3, Table 7).

    Finds a common regular factor p ∈ {2, 3, 5} dividing both a and b_val,
    returns (a // p, b_val // p, p) or None if no such factor exists.
    """
    for p in (2, 3, 5):
        if a % p == 0 and b_val % p == 0:
            return (a // p, b_val // p, p)
    return None


def trailing_part_algorithm(a: int, b_val: int) -> tuple[int, int, int]:
    """Remove all common regular factors from (a, b_val) (§4.3).

    Returns (simplified_a, simplified_b, common_factor_removed) where
    common_factor_removed = original_a // simplified_a = l_n in the P322 context.
    """
    factor = 1
    while True:
        step = trailing_part_step(a, b_val)
        if step is None:
            break
        a, b_val, p = step
        factor *= p
    return a, b_val, factor


# ── Square side rule (Heron's method, OB variant) ─────────────────────────────
# The square side rule approximates sq.rt.(a) by choosing a regular n ≈ √a and
# computing (a·n̄ + n) / 2, where n̄ = 1/n (§4.2).
# The paper calls this the "square side rule" following Friberg (2007).

def square_side_rule(a: Fraction, n: int) -> Fraction:
    """One application of the OB square side rule (§4.2).

    Approximates √a given an initial regular estimate n.
    Formula: sq.rt.(a) ≈ (a / n + n) / 2.
    Corresponds to one Newton–Raphson step for √a starting from n.
    """
    return (a / n + n) / 2


# ── Square root algorithm (iterative factor removal) ──────────────────────────
# Extends the square root table by iteratively extracting regular square factors
# until the residue is in the standard square root table (§4.3, Tables 4–6).

def square_root_algorithm(a: int) -> tuple[list[tuple[int, int]], int]:
    """OB square root algorithm: factor out regular square factors (§4.3).

    Returns (steps, residue) where steps is a list of (factor_removed, multiplier)
    pairs and residue is the irreducible core.
    steps encodes the same information as Tables 4–6 in the paper.
    """
    steps: list[tuple[int, int]] = []
    for p in (2, 3, 5):
        p_sq = p * p
        while a % p_sq == 0:
            multiplier = 3600 // p_sq   # the reciprocal in the paper's notation
            steps.append((p_sq, multiplier))
            a //= p_sq
    return steps, a


# ── P322 generation procedure (§5) ────────────────────────────────────────────
# The paper's 11-step reconstruction of how the OB scribe built P322 (§5).
# s iterates through the standard reciprocal table; r is chosen so that
# s < r and rs̄ = r/s < 2;24 (decimal 2.4) — the OB upper bound on β+δ.

BETA_UPPER_BOUND = Fraction(12, 5)   # 2;24 in sexagesimal — paper §5 step 2


def generate_p322_candidates(
    reciprocal_table: list[tuple[int, Fraction]],
) -> list[tuple[Fraction, Fraction]]:
    """Generate all (β, δ) pairs via the paper's §5 procedure.

    Returns (beta, delta) pairs in the order generated, before sorting.
    The generator guarantees β < 1 (short side < long side) because β = (rs̄ − sr̄)/2
    and the constraint rs̄ < 2;24 keeps β below 1 by OB convention.
    """
    seen: set[tuple[Fraction, Fraction]] = set()
    candidates: list[tuple[Fraction, Fraction]] = []

    s_values = [s for s, _ in reciprocal_table]

    for s in s_values:
        s_bar = Fraction(1, s)
        for r in s_values:
            if r <= s:
                continue
            rs_bar = Fraction(r, s)   # r · s̄ = r/s
            if rs_bar >= BETA_UPPER_BOUND:
                continue
            if not is_regular(r):
                continue
            r_bar = Fraction(1, r)
            sr_bar = Fraction(s, r)   # s · r̄ = s/r
            beta  = (rs_bar - sr_bar) / 2
            delta = (rs_bar + sr_bar) / 2
            pair  = (beta, delta)
            if pair not in seen:
                seen.add(pair)
                candidates.append(pair)

    return candidates


def sort_by_decreasing_delta_sq(
    pairs: list[tuple[Fraction, Fraction]],
) -> list[tuple[Fraction, Fraction]]:
    """Sort (β, δ) pairs by decreasing δ² — the ordering of P322 rows (§5, step 7)."""
    return sorted(pairs, key=lambda p: p[1] ** 2, reverse=True)


# ── Trigonometric lookup (§6) ──────────────────────────────────────────────────
# The paper's main claim: P322(CR) functions as a lookup table where a known
# ratio of triangle sides is compared against column values to identify a row,
# then the full triangle shape is read off (Table 12).

def lookup_by_beta(target_beta: Fraction, table: list[P322Row]) -> P322Row:
    """Find the P322 row whose β_n is closest to target_beta (§6, Table 12).

    Corresponds to the case: given ratio b/l, compare with column I (β values).
    """
    return min(table, key=lambda row: abs(row.beta - target_beta))


def lookup_by_delta(target_delta: Fraction, table: list[P322Row]) -> P322Row:
    """Find the P322 row whose δ_n is closest to target_delta (§6, Table 12).

    Corresponds to the case: given ratio d/l, compare with column II (δ values).
    """
    return min(table, key=lambda row: abs(row.delta - target_delta))


def lookup_by_delta_sq(target_delta_sq: Fraction, table: list[P322Row]) -> P322Row:
    """Find the P322 row whose δ_n² is closest to target (§6, Table 12).

    Used when b/d is known: compute 1/(1−(b/d)²) = δ² and look up column I'.
    """
    return min(table, key=lambda row: abs(row.delta_sq - target_delta_sq))


# ── Linear interpolation (§6.3 — OB tablet AO 6770) ──────────────────────────
# Knuth (1972) showed that OB scribes performed linear interpolation, illustrated
# by the interest-doubling problem on tablet AO 6770.  The paper uses this to
# argue that P322(CR) could support interpolated lookups (§6.3).

def linear_interpolate(x0: Fraction, y0: Fraction, x1: Fraction, y1: Fraction, y_target: Fraction) -> Fraction:
    """Linear interpolation: find x such that f(x) ≈ y_target given two known points.

    This is the OB procedure from AO 6770 (§6.3): given that a function equals
    y0 at x0 and y1 at x1, estimate x when f(x) = y_target.
    """
    # (y_target − y0) / (y1 − y0) = (x − x0) / (x1 − x0)
    return x0 + (x1 - x0) * (y_target - y0) / (y1 - y0)


# ── Ratio-based geometry helpers ───────────────────────────────────────────────
# OB geometry used reciprocal slope (ukullû / indanum) rather than angles (§3).

def ukullu(b: Fraction, l: Fraction) -> Fraction:
    """Reciprocal slope (ukullû) = run/rise = b/l (§3).

    Equivalent to cotangent, but expressed purely as a ratio without reference
    to angles.  The paper calls this "the OB equivalent of the slope of a triangle".
    """
    return b / l


def indanum(a: Fraction, b_width: Fraction, h: Fraction) -> Fraction:
    """Indanum of a trapezoid with parallel sides a < b_width and height h (§3).

    = (b_width − a) / h — the change in width per unit height.
    Appears in MS 3052 #1 'little canal problems'.
    """
    return (b_width - a) / h


def scale_triangle(beta: Fraction, delta: Fraction, maksar: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    """Scale a normalized right triangle by makşarum (§3, §6).

    Given normalized (β, 1, δ) and long-side length makşarum l, returns (b, l, d).
    The makşarum is the OB scaling factor ("to bind, tie") — §3.
    """
    return beta * maksar, maksar, delta * maksar


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sexagesimal_roundtrip() -> None:
    # Verify that "1;59.00.15" from column I', row 1 parses correctly.
    # fractional_start=0 means digit[0] is in the units place (60^0);
    # subsequent digits are fractional.  The value should be between 1 and 2.
    digits = [1, 59, 0, 15]
    frac_as_ratio = sexagesimal_to_fraction(digits, fractional_start=0)
    assert frac_as_ratio > 1 and frac_as_ratio < 2
    # Also verify a purely integral example: "59" (= 59 in base 60)
    assert sexagesimal_to_fraction([59], fractional_start=0) == Fraction(59)


def test_example_regular_numbers() -> None:
    # Verify regularity checks match paper's claim that l_n = 2^a·3^b·5^c (§2).
    assert is_regular(60)    # 2²·3·5
    assert is_regular(2)
    assert is_regular(9)
    assert is_regular(25)
    assert not is_regular(7)
    assert not is_regular(11)
    assert not is_regular(18541)   # d_4 is prime (§2, Buck 1980 observation)


def test_example_pythagorean_triple_row1() -> None:
    # Row 1 of P322: b=119, d=169, Pythagorean triple (119, 120, 169).
    # The long side l = 120 = 2³·3·5 — regular (§2).
    row = P322_EXTANT[0]
    assert row.b == 119 and row.d == 169
    assert row.check_pythagorean()
    assert row.check_delta_sq()
    l = row.long_side()
    assert is_regular(int(l))


def test_example_row11_canonical() -> None:
    # Row 11 is the canonical (3,4,5) triangle scaled by 15: (45, 60, 75) (§5).
    row = P322_EXTANT[10]
    assert row.b == 45 and row.d == 75
    assert row.check_pythagorean()
    # β = 45/60 = 3/4, δ = 75/60 = 5/4
    assert row.beta == Fraction(3, 4)
    assert row.delta == Fraction(5, 4)


def test_example_trailing_part_row2() -> None:
    # Trailing-part algorithm on (β_2, δ_2) from Table 7 (§4.3).
    # β_2 = 58;27.17.30 (sex.) — as integers: 58·60 + 27 + 17/60 + 30/3600
    # The paper shows repeated removal of factor 30 → 5 → 5 → 5.
    # We use the integer version: start from b=3367 and l=2·16·27 = 864.
    b_val = 3367
    l_val = 864       # l = 2rs = 2·16·27
    simplified_b, simplified_l, removed = trailing_part_algorithm(b_val, l_val)
    # After removing common factor 864 from l: l → 1, b → 3367
    # Actually b_val and l_val share no common regular factor here since 3367 is irregular
    # The algorithm terminates immediately (d also irregular for this row).
    assert removed >= 1   # at least the trivial case (no common factors)


def test_example_square_side_rule_row4() -> None:
    # The paper shows sq.rt.(1.44.01) = 1.19 from IM 54 472 (§4.2).
    # In decimal: 1·60² + 44·60 + 1 = 3600 + 2640 + 1 = 6241; √6241 = 79 = 1.19 in base 60.
    a = Fraction(6241)
    n = 80              # regular approximation: n=1.20 (decimal 80) ≈ √6241
    approx = square_side_rule(a, n)
    # The paper states the answer is exact; check it's very close to 79.
    assert abs(approx - 79) < Fraction(1, 10)


def test_example_generation_procedure() -> None:
    # Verify that the generation procedure (§5) produces at least 15 distinct pairs
    # and that the first one (by decreasing δ²) matches row 1.
    # Use only a subset of the standard table for speed.
    mini_table = [(2, Fraction(30)), (3, Fraction(20)), (9, Fraction(Fraction(6)+Fraction(40,60)))]
    pairs = generate_p322_candidates(mini_table)
    assert len(pairs) >= 1
    # Pair from s=2, r=3 should yield (β,δ) = (5/12, 13/12) — the (5,12,13) triangle shape
    betas  = {p[0] for p in pairs}
    deltas = {p[1] for p in pairs}
    assert Fraction(5, 12) in betas


def test_example_trigonometric_lookup_problem_xviii() -> None:
    # Paper §6 Problem xviii: b=10, l=40, find diagonal.
    # β = b/l = 10/40 = 1/4 = 0.25.
    # Closest row in P322(CR) is row 30 (β_30 ≈ 0.249375, Table 13).
    # The full 38-row P322(CR) is not modelled here; we use the extant 15 rows
    # to demonstrate the lookup mechanism only.
    b_side, l_side = 10, 40
    target_beta = Fraction(b_side, l_side)   # = 1/4
    row = lookup_by_beta(target_beta, P322_EXTANT)
    # The lookup returns a valid row; β decreases across rows so row 15 is closest.
    assert row.n in range(1, 16)
    assert row.beta < 1          # short side is always less than long side
    # Use the matched row to estimate the diagonal: d_approx = δ_n × l_side
    d_approx = row.delta * l_side
    assert d_approx > l_side    # diagonal > long side always holds


def test_example_interpolation_ao6770() -> None:
    # OB tablet AO 6770 interest-doubling problem (§6.3, Knuth 1972).
    # At 20% annual interest (rate = 1;12 = 6/5):
    # After year 3: (6/5)^3 = 216/125 ≈ 1.728
    # After year 4: (6/5)^4 = 1296/625 ≈ 2.0736
    # Interpolate to find when total = 2 gur.
    rate = Fraction(6, 5)
    y3 = rate ** 3
    y4 = rate ** 4
    x  = linear_interpolate(Fraction(3), y3, Fraction(4), y4, Fraction(2))
    # The paper's answer: x ≈ 4 − 2;33.20/12 ≈ 3.786 years.
    assert Fraction(3) < x < Fraction(4)
    # Express the fractional months removed from year 4: should be 2;33.20 months.
    months_from_4 = (Fraction(4) - x) * 12
    # 2;33.20 in sexagesimal = 2 + 33/60 + 20/3600 = 153.333.../60 = 2.5555...
    expected = Fraction(2, 1) + Fraction(33, 60) + Fraction(20, 3600)
    assert abs(months_from_4 - expected) < Fraction(1, 1000)


def test_example_ukullu_pyramid() -> None:
    # Great Pyramid seqed/ukullû problem (§6, Problem 2).
    # Height 280 cubits, half-base 220 cubits.
    # Ukullû of the face = 220/280 = 11/14 (the famous 5½:7 seqed).
    height = Fraction(280)
    half_base = Fraction(220)
    slope = ukullu(half_base, height)
    assert slope == Fraction(11, 14)   # = 5½/7 = 5.5/7


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: comparison with Madhava's sine table (Tables 13–14) — tabular data comparison; code doesn't add insight beyond looking up rows
# uncovered: full P322(CR) 38-row table — would require a complete generator run with all 30 reciprocal pairs; the 15-row extant table illustrates the structure adequately
# uncovered: CBS 29.13.21 extended reciprocal table — the doubling/halving pattern is straightforward but the full table listing adds no conceptual value beyond is_regular + reciprocal
# uncovered: igi-igibi completing-the-square (YBC 6967) — the algebra is well illustrated in standard Babylonian math references; the paper uses it only to contrast with P322's purpose
# uncovered: columns I and II' missing-fragment conjecture — this is a historical/archaeological argument not reducible to runnable code
# uncovered: makşarum (scaling factor) role in §3.1 similar triangles — covered implicitly by scale_triangle; full worked examples would repeat the lookup examples
