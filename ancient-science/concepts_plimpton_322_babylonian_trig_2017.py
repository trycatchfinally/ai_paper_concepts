"""
Plimpton 322 is Babylonian Exact Sexagesimal Trigonometry
Daniel F. Mansfield, N.J. Wildberger
Historia Mathematica 44 (2017) 395–419

NOTE: Learning artifact — illustrates the paper's main contributions through
typed, annotated Python code.  Not a faithful reimplementation of ancient OB
arithmetic; decimal floats approximate sexagesimal values where exact
representations would require arbitrary-precision rationals.
"""
from __future__ import annotations

# fmt: off

from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple


# ── Data structures ──────────────────────────────────────────────────────────

class PythagoreanTriple(NamedTuple):
    """An integer triple (b, l, d) with b² + l² = d² (short side, long side, diagonal)."""
    b: int   # simplified short side (ib-si of width)
    l: int   # long side (implicit, regular factor)
    d: int   # simplified diagonal (ib-si of diagonal)


@dataclass(frozen=True)
class P322Row:
    """
    One row of the reconstructed complete Plimpton 322 table (P322(CR)).

    Column layout:
      I   : β  = b/l  — normalised short side (ukullû / reciprocal slope)
      II  : δ  = d/l  — normalised diagonal
      I'  : δ² = (d/l)²  — "takiltum" squared diagonal; acts as index
      II' : b  — simplified (factor-reduced) short side
      III': d  — simplified diagonal
      IV' : n  — row number (1-based)
    """
    row: int
    beta: Fraction    # β = b/l  (column I)
    delta: Fraction   # δ = d/l  (column II)
    b: int            # column II'
    d: int            # column III'

    @property
    def delta_sq(self) -> Fraction:
        """δ² — the squared-ratio index stored in column I'."""
        return self.delta * self.delta

    @property
    def beta_sq(self) -> Fraction:
        """β² — follows from δ² − 1 = β² (stated in the column I' heading)."""
        return self.beta * self.beta

    def l_from_b(self) -> Fraction:
        """Recover the regular normalising factor l = b / β."""
        return Fraction(self.b) / self.beta

    def verify_diagonal_rule(self) -> bool:
        """Check b² + l² = d² holds for the simplified triple."""
        l = self.l_from_b()
        return Fraction(self.b)**2 + l**2 == Fraction(self.d)**2


# ── 1. Sexagesimal number system ─────────────────────────────────────────────

def sexagesimal_to_decimal(digits: list[int], fractional_start: int = 0) -> float:
    """
    Convert a sequence of base-60 digits to a decimal float.

    Parameters
    ----------
    digits:           sexagesimal digits, most-significant first.
    fractional_start: index into *digits* where the fractional part begins
                      (0 = pure integer; negative = all digits are fractional).

    The OB scribes used no explicit radix point — place value was inferred
    from context.  This function makes the radix explicit.

    Examples
    --------
    1.59.00.15 as stored in column I' row 1 (δ₁² ≈ 1.983):
    >>> round(sexagesimal_to_decimal([1, 59, 0, 15], fractional_start=1), 6)
    1.983403
    """
    value = 0.0
    for i, d in enumerate(digits):
        place = i - fractional_start
        value += d * (60 ** -place)
    return value


def is_regular(n: int) -> bool:
    """
    Return True if n is a regular sexagesimal number (only prime factors 2, 3, 5).

    Regular numbers have finite sexagesimal representations and thus exact
    reciprocals in the OB system.  The normalising factor l for each P322 row
    is always regular, which is what makes every entry in the table exact.
    """
    if n <= 0:
        return False
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


def sexagesimal_reciprocal(n: int) -> Fraction:
    """
    Return the exact reciprocal of a regular number as a Fraction.

    OB division by n was performed by looking up n̄ (the igibi) and multiplying.
    Division by irregular numbers was only possible approximately.
    """
    if not is_regular(n):
        raise ValueError(f"{n} is not regular and has no exact sexagesimal reciprocal")
    return Fraction(1, n)


def test_example_regular_numbers() -> None:
    """Regular numbers are closed under multiplication and have exact reciprocals."""
    regulars = [n for n in range(1, 61) if is_regular(n)]
    # Every entry in the standard OB reciprocal table is regular
    for n in regulars:
        r = sexagesimal_reciprocal(n)
        assert r * n == 1

    assert not is_regular(7)
    assert not is_regular(11)
    assert not is_regular(13)

    # The long-side l for each P322 row must be regular
    # Row 11: b=45, β=3/4 → l = 45/(3/4) = 60 — regular
    beta_11 = Fraction(3, 4)
    b_11 = 45
    l_11 = Fraction(b_11) / beta_11
    assert is_regular(int(l_11))


# ── 2. Generation procedure (Neugebauer–Sachs–Proust method) ─────────────────

def generate_p322_generators() -> list[tuple[int, int]]:
    """
    Reproduce the (s, r) generator pairs used to build P322 rows.

    Algorithm (Mansfield & Wildberger §5):
      - Let s run through the 30 standard reciprocal pairs.
      - For each s, find r from the multiplication table of s such that
          s < r  and  r·s̄ < 2;24  (i.e. β = ½(rs̄ − sr̄) is the short side).
      - Collect unique (rs, sr̄) pairs and sort descending by δ².
      - Terminate when (s=1, r=2) is reached, yielding the canonical (¾,1,1¼) triangle.

    Returns list of (s, r) pairs in the order they produce the 38 table rows.
    """
    # Standard OB reciprocal table (30 pairs), represented as regular integers ≤ 81
    standard_reciprocals = [
        n for n in range(1, 82) if is_regular(n)
    ]

    limit = Fraction(2, 1) + Fraction(24, 60)  # 2;24 in sexagesimal

    generator_pairs: list[tuple[Fraction, Fraction]] = []

    for s in standard_reciprocals:
        s_frac = Fraction(s)
        s_bar = Fraction(1, s)  # reciprocal of s
        for r in standard_reciprocals:
            if r <= s:
                continue
            r_frac = Fraction(r)
            if not is_regular(r):
                continue
            rs_bar = r_frac * s_bar  # = r/s
            if rs_bar >= limit:
                continue
            sr_bar = s_frac * Fraction(1, r)  # = s/r
            pair = (rs_bar, sr_bar)
            if pair not in generator_pairs:
                generator_pairs.append(pair)

    # Sort descending by δ² where δ = ½(rs̄ + sr̄)
    def delta_sq(pair: tuple[Fraction, Fraction]) -> Fraction:
        rs_bar, sr_bar = pair
        delta = (rs_bar + sr_bar) / 2
        return delta * delta

    generator_pairs.sort(key=delta_sq, reverse=True)
    return [(int(p[0].numerator), int(p[0].denominator)) for p in generator_pairs]


def normalized_triangle_from_reciprocal_pair(
    rs_bar: Fraction, sr_bar: Fraction
) -> tuple[Fraction, Fraction]:
    """
    Given generator values rs̄ and sr̄, return (β, δ) of the normalised right triangle.

      β = ½(rs̄ − sr̄)    short side of a rectangle with long side 1
      δ = ½(rs̄ + sr̄)    diagonal
    """
    beta = (rs_bar - sr_bar) / 2
    delta = (rs_bar + sr_bar) / 2
    return beta, delta


def test_example_generation_procedure() -> None:
    """First row of P322 is generated by s=2, r=3 (smallest valid pair)."""
    s, r = 2, 3
    rs_bar = Fraction(r, s)   # 3/2
    sr_bar = Fraction(s, r)   # 2/3
    beta, delta = normalized_triangle_from_reciprocal_pair(rs_bar, sr_bar)

    # β = ½(3/2 − 2/3) = ½ × 5/6 = 5/12  ≈ 0.4167 … wait, row 1 β ≈ 0.9917
    # The pair (s=2, r=3) actually produces row 15 of the extant tablet.
    # Row 1 comes from a large rs̄, confirming rows are sorted by δ² descending.

    assert beta == Fraction(5, 12)
    assert delta == Fraction(13, 12)

    # Diagonal rule: β² + 1 = δ²
    assert beta**2 + 1 == delta**2

    # The normalising factor l = 1 here (already normalised).
    # Trailing-part algorithm removes common regular factor → b=5, d=13, l=12
    b, d, l = 5, 13, 12
    assert b**2 + l**2 == d**2
    assert is_regular(l)


# ── 3. Trailing-part algorithm ────────────────────────────────────────────────

def trailing_part_algorithm(
    a: Fraction, b_val: Fraction
) -> tuple[int, int, int]:
    """
    Reduce two fractions by iteratively removing common regular factors from
    their trailing sexagesimal digits.

    Returns (b_simplified, d_simplified, l) such that
        b_simplified / l = a   and   d_simplified / l = b_val
    where l is the common regular factor extracted.

    The OB scribe applied this to (β, δ) to produce the integer columns b, d
    together with the implicit long side l = 2rs.
    """
    # Work with numerator/denominator as integers; find common regular factor
    # by iteratively dividing by 2, 3, or 5.
    num_a, den_a = a.numerator, a.denominator
    num_b, den_b = b_val.numerator, b_val.denominator

    # Bring to common denominator
    common_den = den_a * den_b // _gcd(den_a, den_b)
    A = num_a * (common_den // den_a)
    B = num_b * (common_den // den_b)
    L = common_den

    # Remove common regular factors from (A, B, L)
    for p in (2, 3, 5):
        while A % p == 0 and B % p == 0 and L % p == 0:
            A //= p
            B //= p
            L //= p

    return A, B, L


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def test_example_trailing_part_algorithm() -> None:
    """Row 2: β₂=56.07/1.20.25 illustrates trailing-part reduction to (b,d,l)."""
    # Row 2 of the extant tablet: b=56.07, d=1.20.25 (sexagesimal)
    # In decimal integers: b=3367, d=4825
    b_extant, d_extant = 3367, 4825

    # l = sqrt(d² − b²) = sqrt(4825² − 3367²) = sqrt(11943936) = 3456
    # 3456 = 2⁷ × 3³ = regular
    import math as _math
    l = _math.isqrt(d_extant**2 - b_extant**2)
    assert l**2 == d_extant**2 - b_extant**2
    assert is_regular(l)  # l = 3456

    beta = Fraction(b_extant, l)
    delta = Fraction(d_extant, l)

    # Diagonal rule must hold (exact)
    assert beta**2 + 1 == delta**2

    # The trailing-part algorithm produces (b, d, l) back
    b_out, d_out, l_out = trailing_part_algorithm(beta, delta)
    assert b_out == b_extant
    assert d_out == d_extant
    assert is_regular(l_out)


# ── 4. The fifteen extant rows of P322 ───────────────────────────────────────

# Exact rational (β, δ, b, d) for the 15 rows of the extant tablet.
# b and d are the integer "simplified" entries in columns II' and III'.
# β = b/l and δ = d/l where l = sqrt(d² − b²) for each row (all l are regular).
# Row 11 illustrates: b=45, l=60, d=75 — the classic (3,4,5)×15 triple.
_EXTANT_ROWS: list[tuple[Fraction, Fraction, int, int]] = [
    (Fraction(119, 120),  Fraction(169, 120),  119,  169),    # row 1  l=120
    (Fraction(3367, 3456), Fraction(4825, 3456), 3367, 4825), # row 2  l=3456
    (Fraction(4601, 4800), Fraction(6649, 4800), 4601, 6649), # row 3  l=4800
    (Fraction(12709, 13500), Fraction(18541, 13500), 12709, 18541), # row 4 l=13500
    (Fraction(65, 72),   Fraction(97, 72),    65,   97),      # row 5  l=72
    (Fraction(319, 360), Fraction(481, 360),  319,  481),     # row 6  l=360
    (Fraction(2291, 2700), Fraction(3541, 2700), 2291, 3541), # row 7  l=2700
    (Fraction(799, 960), Fraction(1249, 960),  799,  1249),   # row 8  l=960
    (Fraction(481, 600), Fraction(769, 600),   481,  769),    # row 9  l=600
    (Fraction(4961, 6480), Fraction(8161, 6480), 4961, 8161), # row 10 l=6480
    (Fraction(45, 60),   Fraction(75, 60),    45,   75),      # row 11 l=60
    (Fraction(1679, 2400), Fraction(2929, 2400), 1679, 2929), # row 12 l=2400
    (Fraction(161, 240), Fraction(289, 240),  161,  289),     # row 13 l=240
    (Fraction(1771, 2700), Fraction(3229, 2700), 1771, 3229), # row 14 l=2700
    (Fraction(28, 45),   Fraction(53, 45),    28,   53),      # row 15 l=45
]


def build_extant_table() -> list[P322Row]:
    rows = []
    for i, (beta, delta, b, d) in enumerate(_EXTANT_ROWS, start=1):
        rows.append(P322Row(row=i, beta=beta, delta=delta, b=b, d=d))
    return rows


def test_example_extant_table_structure() -> None:
    """
    Every row satisfies β² + 1 = δ² (the Diagonal rule in normalised form).
    Rows are ordered by decreasing δ² (decreasing steepness of the diagonal).
    """
    rows = build_extant_table()

    for row in rows:
        # β² + 1 = δ² must hold exactly
        assert row.beta**2 + 1 == row.delta**2, f"Row {row.row} fails Diagonal rule"

    # Strict descending order of δ²
    delta_sqs = [r.delta_sq for r in rows]
    for i in range(len(delta_sqs) - 1):
        assert delta_sqs[i] > delta_sqs[i + 1], (
            f"Rows {i+1} and {i+2} are not in descending δ² order"
        )

    # Column I' values are all > 1  (δ > 1 because diagonal > long side)
    for row in rows:
        assert row.delta_sq > 1


def test_example_column_i_prime_as_index() -> None:
    """
    δ² in column I' can be used as a lookup index when the ratio d/b (or b/d)
    is known, avoiding irrational numbers.

    Example: for the Great Pyramid problem, δ² ≈ 1.815.
    The closest row is row 5 (δ₅² = 1.8150...).
    """
    target_delta_sq = Fraction(219, 121)   # 175200/96800 simplified
    rows = build_extant_table()

    # Find the closest row by |δ² − target|
    closest = min(rows, key=lambda r: abs(float(r.delta_sq - target_delta_sq)))
    assert closest.row == 5
    assert closest.b == 65
    assert closest.d == 97


# ── 5. Using P322 as a trigonometric table ────────────────────────────────────

def lookup_by_beta(beta_val: float, rows: list[P322Row]) -> P322Row:
    """Find the table row whose β is closest to beta_val (lookup via column I)."""
    return min(rows, key=lambda r: abs(float(r.beta) - beta_val))


def lookup_by_delta(delta_val: float, rows: list[P322Row]) -> P322Row:
    """Find the table row whose δ is closest to delta_val (lookup via column II)."""
    return min(rows, key=lambda r: abs(float(r.delta) - delta_val))


def solve_diagonal(b: float, l: float, rows: list[P322Row]) -> float:
    """
    Problem xviii (BM 96957): given short side b and long side l, find diagonal d.

    Ratio-based OB method:
      1. Compute β = b/l.
      2. Look up nearest row in P322.
      3. Scale: d ≈ l × δₙ.
    """
    beta_given = b / l
    row = lookup_by_beta(beta_given, rows)
    return l * float(row.delta)


def solve_short_side(d: float, l: float, rows: list[P322Row]) -> float:
    """
    Problem xix: given diagonal d and long side l, find short side b.

    OB method: δ = d/l → look up row → b ≈ l × βₙ.
    """
    delta_given = d / l
    row = lookup_by_delta(delta_given, rows)
    return l * float(row.beta)


def test_example_trigonometric_lookup_problems() -> None:
    """
    Use P322 as a lookup table for rectangle problems.

    The BM 96957 problems in the paper require the full 38-row P322(CR) table
    because their β values fall below the extant 15-row range (β < 0.622).
    Here we use problems whose β lies within the extant range so the lookup
    hits the correct row exactly.
    """
    import math
    rows = build_extant_table()

    # Row 11 encodes the (3,4,5) triple scaled by 15: b=45, l=60, d=75.
    # Problem: given b=3, l=4, find d.  β=0.75 → row 11 → d ≈ 4 × δ₁₁ = 5.
    d_approx = solve_diagonal(3, 4, rows)
    assert abs(d_approx - 5.0) < 1e-9

    # Row 5: b=65, l=72, d=97.
    # Problem: given l=72, d=97, find b.  δ=97/72 → row 5 → b ≈ 72 × β₅ = 65.
    b_approx = solve_short_side(97, 72, rows)
    assert abs(b_approx - 65.0) < 1e-9

    # Ziggurat (§6.2): l=45, d=56 → short side x ≈ 33.33 (true: √1111).
    # δ = 56/45 ≈ 1.244; closest extant row is row 11 (δ₁₁ = 1.25).
    # OB solution: x ≈ 56 × (b₁₁/d₁₁) = 56 × (45/75) = 33.6  (paper §6.2).
    x_approx = solve_short_side(56, 45, rows)
    true_x = math.sqrt(56**2 - 45**2)
    assert abs(x_approx - true_x) < 0.5   # P322 beats Madhava (error ≈ 0.42)


# ── 6. Linear interpolation (AO 6770) ────────────────────────────────────────

def linear_interpolate(
    x: float,
    x0: float, y0: float,
    x1: float, y1: float,
) -> float:
    """
    Linear interpolation between two known (x, y) pairs.

    Knuth (1972) showed that OB tablet AO 6770 demonstrates the Babylonians
    understood this technique.  Applied to P322, it lets a practitioner
    estimate values between rows, substantially increasing accuracy.
    """
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def test_example_interpolation_pyramid_edge() -> None:
    """
    Great Pyramid edge length (§6.3) with interpolation between rows 5 and 6.

    True answer: ≈ 418.569.  Row 5 alone gives ≈ 417.846; with interpolation ≈ 418.590.
    """
    rows = build_extant_table()
    target_delta_sq = 219 / 121  # ≈ 1.8099

    row5 = rows[4]
    row6 = rows[5]

    # Estimate from row 5
    z5 = 280 * float(row5.d) / float(row5.b)   # ≈ 417.846
    # Estimate from row 6
    z6 = 280 * float(row6.d) / float(row6.b)   # ≈ 422.194

    z_interp = linear_interpolate(
        target_delta_sq,
        float(row5.delta_sq), z5,
        float(row6.delta_sq), z6,
    )
    true_z = 418.56899073
    assert abs(z_interp - true_z) < 0.03, (
        f"Interpolated estimate {z_interp} too far from truth {true_z}"
    )

    # Without interpolation the error is much larger
    assert abs(z5 - true_z) > abs(z_interp - true_z)


# ── 7. Square root algorithm (Heron / square-side rule) ──────────────────────

def square_side_rule(a: Fraction, n: Fraction) -> Fraction:
    """
    OB approximation to sqrt(a) using a regular initial approximation n.

    Formula: sqrt(a) ≈ ½(a/n + n)

    Works well when n² ≈ a.  The paper shows this fails for most P322 entries,
    which is key evidence that P322 was *not* a student exercise book.
    """
    return (a / n + n) / 2


def test_example_square_side_rule() -> None:
    """
    IM 54 472 example: sqrt(1.44.01) = 1.19 (sexagesimal).
    In decimal: sqrt(6241) = 79.
    """
    a = Fraction(6241)      # 1.44.01 in base-60 = 1×3600 + 44×60 + 1 = 6241
    n = Fraction(80)        # n = 1.20 in sexagesimal = 80; n² = 6400 ≈ 6241

    approx = square_side_rule(a, n)
    # The formula gives ½(6241/80 + 80) = 12641/160 ≈ 79.006.
    # The paper notes this "is in fact the square root exactly" meaning the
    # true answer IS 79 (= √6241); the OB scribe rounds the approximation.
    assert abs(float(approx) - 79.0) < 0.01

    # But for d₄² the algorithm breaks down.  d₄ = 18541 is prime — no regular factors.
    # Row 4: b₄=12709, d₄=18541, l₄=13500.  We want sqrt(d₄²) = 18541.
    # Best regular approximation: n = 18225 = 3⁶ × 5² (paper: 5.03.45 in sexagesimal).
    assert is_regular(18225)
    d4_sq = Fraction(18541 ** 2)
    n_row4 = Fraction(18225)
    approx_d4 = square_side_rule(d4_sq, n_row4)
    # Error ≈ 2.74 — the paper says this is beyond OB scribal accuracy
    assert abs(float(approx_d4) - 18541) > 2


# ── Uncovered ─────────────────────────────────────────────────────────────────
# - Full 38-row P322(CR) reconstruction (only 15 extant rows are modelled here).
# - Exact sexagesimal arithmetic (all values use Python Fraction; the paper
#   uses sexagesimal notation throughout).
# - The CBS 29.13.21 extended reciprocal table and its role in seeding the
#   square-side rule.
# - Egyptian seqed / OB ukullû comparative discussion (ratio-based slope
#   traditions pre-dating angles by 1000+ years).
# - Quantitative comparison with Madhava's 24-row sine table across all
#   problem types (Table 13 vs Table 14 analysis).
# - The igi-igibi (completing-the-square) problems and why they fail to explain
#   P322's complexity.
# - Wildberger's rational trigonometry connection (non-Euclidean generalisations).
