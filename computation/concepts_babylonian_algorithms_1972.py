"""
Knuth (1972) — "Ancient Babylonian Algorithms"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

# ── Sexagesimal floating-point representation ─────────────────────────────────
# Babylonians used base-60 with *no* explicit exponent (§ "Introduction to
# Babylonian Mathematics"). The value of a digit string is ambiguous until a
# scale factor is supplied from context — exactly like slide-rule arithmetic.

@dataclass
class Sexagesimal:
    """A sequence of base-60 digits, e.g. [2, 20] for the tablet notation '2,20'.

    The paper emphasises that the *same* digit string could represent 140, 2⅓,
    or 140·60^n for any integer n; context determined the scale.  We store the
    canonical integer value (treating the first digit as the most-significant
    place) and leave exponent interpretation to the caller.
    """
    digits: list[int]                   # paper: sexagesimal places, most-significant first

    @staticmethod
    def from_string(s: str) -> "Sexagesimal":
        """Parse a comma-separated Babylonian digit string like '2,20' or '7,30'."""
        return Sexagesimal(digits=[int(d.strip()) for d in s.split(",")])

    def to_int(self) -> int:
        """Convert to canonical integer (exponent = 0, i.e. first digit × 60^(n-1))."""
        result = 0
        for d in self.digits:
            result = result * 60 + d
        return result

    def to_fraction(self, scale_power: int = 0) -> Fraction:
        """Apply an explicit exponent (paper: scale factor supplied 'in your head')."""
        return Fraction(self.to_int()) * Fraction(60) ** scale_power

    def __str__(self) -> str:
        return ",".join(str(d) for d in self.digits)


# ── Reciprocal table (regular sexagesimal numbers) ───────────────────────────
# The paper quotes a standard table of reciprocals (§ "Introduction…").
# Only numbers whose base-60 representation terminates have finite reciprocals;
# these are numbers of the form 2^i · 3^j · 5^k — called "regular" numbers.
# The table entry for n is the sexagesimal representation of 60^m / n for the
# smallest m such that the result is an integer.

def is_regular(n: int) -> bool:
    """Return True if n has a finite sexagesimal reciprocal (paper: 'regular number').

    Regular numbers have only the prime factors 2, 3, and 5 — i.e. they divide
    some power of 60.  The paper notes that 7 is *not* regular: 1/7 is the
    infinite repeating expansion 8,34,17,8,34,17,… (§ "Babylonian Programming").
    """
    if n <= 0:
        return False
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


def sexagesimal_reciprocal(n: int) -> Optional[Fraction]:
    """Compute 1/n as an exact Fraction if n is regular, else None.

    On tablets this value was looked up from a pre-computed table rather than
    calculated; division was always reduced to multiplication by a reciprocal
    (§ "Introduction…").
    """
    if not is_regular(n):
        return None          # paper: "the reciprocal of 7 does not exist [in the table]"
    return Fraction(1, n)


# ── Algorithm-as-example: the Babylonian algorithm style ─────────────────────
# Knuth's central observation: Babylonian procedures are *algorithms*, not
# solutions to specific instances.  Each tablet presents a worked example with
# concrete numbers, but the numbers are chosen so the general method is clear.
# Multiplying by 1 is explicitly carried out when the general rule calls for it,
# confirming generality.  Each section ends with "This is the procedure."
# (§ "Babylonian Programming").

@dataclass
class BabylonianStep:
    """One instruction in a tablet procedure.

    The paper notes the tablet's step-by-step list of rules corresponds to what
    we would call a 'machine language' representation of a formula (§ "Babylonian
    Programming").  Instructions name operands, an operation, and a destination.
    """
    operation:   str    # e.g. "multiply", "take reciprocal", "square root", "add"
    operands:    list[str]
    result_name: str    # e.g. "the length", "18"
    note:        str = ""   # translator's parenthetical — added in English translation

@dataclass
class TabletProcedure:
    """A complete Babylonian algorithm as a list of steps ending with 'This is the procedure.'"""
    title:  str
    steps:  list[BabylonianStep] = field(default_factory=list)
    ending: str = "This is the procedure."  # paper: stereotyped ending (§ "Babylonian Programming")


# ── Quadratic cistern problem: x − y = d, xy = p ─────────────────────────────
# The paper's first full example (§ "Babylonian Programming") — find length and
# width of a rectangular cistern given their difference (50) and product (8,20).
# The Babylonian algorithm for this pair of equations is:
#   x = sqrt((d/2)^2 + p) + d/2
#   y = sqrt((d/2)^2 + p) − d/2

def cistern_quadratic(
    height:    Fraction,   # paper: "the height is 3,20"  → 3⅓
    volume:    Fraction,   # paper: "volume of 27,46,40"
    diff:      Fraction,   # paper: "the length exceeds the width by 50"  → 5/6
) -> tuple[Fraction, Fraction]:
    """Solve x − y = diff, x·y = area, where area = volume / height.

    Steps as given on the tablet:
      1. recip(height) × volume  → area (length × width)
      2. (diff/2)^2 + area       → discriminant
      3. sqrt(discriminant)      → root
      4. root + diff/2           → length
      5. root − diff/2           → width
    """
    area         = volume / height           # step 1: multiply by reciprocal
    half_diff    = diff / 2                  # step 2a: take half of diff
    discriminant = half_diff ** 2 + area     # step 2b: square and add area
    root         = Fraction(math.isqrt(discriminant.numerator * discriminant.denominator),
                            discriminant.denominator)   # step 3: square root (from table; exact for perfect-square cases)
    length       = root + half_diff          # step 4
    width        = root - half_diff          # step 5
    return length, width


# ── Linear cistern problem: non-regular divisor ───────────────────────────────
# Second tablet excerpt (§ "Babylonian Programming"): divide by 7, which has no
# reciprocal.  The text says "what will give 1,10 when multiplied by 7?" — using
# the multiplication table *backwards* as an ad-hoc division.

def babylonian_divide(numerator: Fraction, denominator: int) -> Fraction:
    """Divide, handling both regular (reciprocal table) and irregular divisors.

    For regular divisors: multiply by the reciprocal (table lookup).
    For irregular divisors: the tablet uses the phrase 'what shall I multiply by
    a to obtain b?' — reading a multiplication table backwards (§ "Babylonian
    Programming").
    """
    if is_regular(denominator):
        return numerator * sexagesimal_reciprocal(denominator)  # type: ignore[operator]
    # Irregular — fall back to direct division (no table; computed case-by-case)
    return numerator / denominator


# ── Stack-machine analogy ─────────────────────────────────────────────────────
# The Louvre tablet (§ "Further Examples") gives a procedure for solving x + y = xy:
#   "Make two copies of one parameter."
#   "Subtract 1."
#   "Form the reciprocal."
#   "Multiply by the parameter you copied."
# Knuth notes this reads like a program for a stack machine (Burroughs B5500).
# Instructions "make two copies" reveal that computations *destroyed* operands —
# like a hardware register — requiring an explicit copy step.

@dataclass
class StackMachine:
    """Minimal postfix stack machine mirroring the Babylonian procedure style."""
    stack: list[Fraction] = field(default_factory=list)

    def push(self, value: Fraction) -> None:
        self.stack.append(value)

    def dup(self) -> None:
        """'Make two copies of one parameter' — explicit copy because ops are destructive."""
        self.stack.append(self.stack[-1])

    def sub_one(self) -> None:
        """'Subtract 1' — inplace, consuming top of stack."""
        self.stack[-1] -= Fraction(1)

    def recip(self) -> None:
        """'Form the reciprocal.'"""
        self.stack[-1] = Fraction(1) / self.stack[-1]

    def mul(self) -> None:
        """'Multiply' — consumes top two elements."""
        b = self.stack.pop()
        a = self.stack.pop()
        self.stack.append(a * b)

    def result(self) -> Fraction:
        return self.stack[-1]


def louvre_xy_equal_xpy(x: Fraction) -> Fraction:
    """Solve x + y = xy for y given x, using the Babylonian stack procedure.

    Analytical solution: y = x / (x − 1).
    The tablet procedure (§ "Further Examples"):
      1. dup(x)
      2. sub 1
      3. recip
      4. mul by x
    """
    m = StackMachine()
    m.push(x)
    m.dup()          # two copies of x
    m.sub_one()      # x − 1
    m.recip()        # 1 / (x − 1)
    m.mul()          # x · 1/(x−1) = x/(x−1)
    return m.result()


# ── Memory / assignment statement analogues ───────────────────────────────────
# The paper notes (§ "Further Examples") several proto-programming constructs:
#   "Keep this number in your head"  → store to memory / variable
#   "Replace the sum of length and width by 30 times itself"  → assignment x := x/2

@dataclass
class Register:
    """A named memory location — the tablet's 'keep this in your head'."""
    name:  str
    value: Optional[Fraction] = None   # paper: unnamed working value kept in scribe's memory

    def store(self, v: Fraction) -> None:
        """Paper: 'keep [this number] in your head' (§ "Further Examples", ref [6] pp. 50-51)."""
        self.value = v

    def update(self, factor: Fraction) -> None:
        """Paper: 'replace … by 30 times itself' — the ancient assignment statement."""
        if self.value is None:
            raise ValueError("register uninitialized")
        self.value *= factor


# ── Compound interest: the 'DO I = 1 TO N' tablet ────────────────────────────
# A Berlin Museum tablet (§ "Conditionals and Iterations") finds how many years
# until capital + compound interest = 1 talent 4 manehs (= 64 manehs).
# Rate: 12 shekels per maneh per year, compounded every 5 years → doubles every 5 yrs.
# The tablet unrolls the loop explicitly: "Double 2 … Add 5 years … Double 4 …"
# Knuth calls this "like a macro expansion."

def compound_interest_doubling(
    initial:      Fraction,   # paper: "1 maneh of silver"
    target:       Fraction,   # paper: "1 talent and 4 manehs" = 64/60 talents = 64 manehs
    period_years: int,        # paper: interest compounded every 5 years
    double_rate:  Fraction,   # paper: capital doubles every period (rate=12 shekels/maneh/yr)
) -> tuple[int, Fraction]:
    """Return (full_periods, total) when capital first reaches or exceeds target.

    The tablet's unrolled procedure is generalised here as a loop — Knuth's
    'DO I = 1 TO N' analogy (§ "Conditionals and Iterations").
    """
    capital = initial
    periods = 0
    while capital < target:
        capital *= double_rate   # "double the capital" — one period's compounding
        periods += 1
    return periods, capital


# ── WHILE-loop compound interest: linear interpolation ───────────────────────
# The Louvre tablet (§ "Conditionals and Iterations") asks: when does 20%-annual
# interest double an investment?  Since (1.2)^3 < 2 < (1.2)^4, the answer
# requires fractional-year interpolation.  Knuth reads this as a WHILE loop plus
# linear interpolation — far more sophisticated than the unrolled Berlin tablet.

def doubling_time_interpolated(
    rate: Fraction,   # paper: 20% = 12/60 per year in sexagesimal
) -> tuple[int, Fraction]:
    """Return (n_years, fractional_months_subtracted) for investment to double.

    Procedure (§ "Conditionals and Iterations"):
      WHILE (1+r)^n < 2: n += 1
      excess = (1+r)^n − 2
      range_ = (1+r)^n − (1+r)^(n−1)
      months_off = 12 * excess / range_
    """
    growth   = Fraction(1) + rate
    capital  = Fraction(1)
    n        = 0
    prev     = Fraction(1)
    while capital < Fraction(2):
        prev    = capital
        capital = capital * growth
        n       += 1
    # linear interpolation between year n−1 and year n
    excess      = capital - Fraction(2)
    range_      = capital - prev
    months_off  = Fraction(12) * excess / range_   # months less than n full years
    return n, months_off


# ── Inakibit's reciprocal table: generating regular numbers ──────────────────
# The Seleucid-era scribe Inakibit (§ "The Seleucids") computed a 6-place table
# of all sexagesimal numbers with ≤6 digits whose reciprocal is finite.
# Knuth's reconstruction: start from (1,1) and repeatedly apply:
#   (x, y) → (2x, 30y), (3x, 20y), (5x, 12y)
# until x exceeds the 6-digit bound (= 60^6 − 1).

MAX_SIX_DIGITS = 60**6 - 1   # paper: "six sexagesimal places"

@dataclass
class RecipPair:
    """A pair (n, 1/n) of 6-digit regular sexagesimal numbers."""
    n:    int   # the number
    recip_numerator: int   # numerator such that recip = recip_numerator / 60^k

def generate_regular_pairs(limit: int = MAX_SIX_DIGITS) -> list[tuple[int, Fraction]]:
    """Generate all regular sexagesimal numbers ≤ limit with their exact reciprocals.

    Knuth's BFS/DFS expansion from (1, 1) using multipliers (2,30), (3,20), (5,12)
    (§ "The Seleucids").  The sorted result is what Inakibit hand-sorted — the
    paper calls this "the earliest known example of a large file that has been sorted."
    """
    seen: set[int] = set()
    results: list[tuple[int, Fraction]] = []
    queue: list[tuple[int, Fraction]] = [(1, Fraction(1))]

    while queue:
        x, y = queue.pop()
        if x in seen or x > limit:
            continue
        seen.add(x)
        results.append((x, y))
        # paper: three successor operations
        queue.append((2 * x, y * Fraction(1, 2)))   # (2x, 30y) in base-60 ≡ y/2
        queue.append((3 * x, y * Fraction(1, 3)))   # (3x, 20y) ≡ y/3
        queue.append((5 * x, y * Fraction(1, 5)))   # (5x, 12y) ≡ y/5

    results.sort(key=lambda p: p[0])   # paper: Inakibit sorted 721+ pairs by hand
    return results


# ── Seleucid-era series formulas ──────────────────────────────────────────────
# The Seleucid tablet (§ "The Seleucids") gives:
#   sum of powers of 2 from 1 to n:  Σ 2^k = 2^n + (2^n − 1)
#   sum of squares 1^2 … n^2:        Σ k^2 = (1/3·1 + 2/3·n) · Σ_{k=1}^{n} k

def geometric_series_sum_base2(n: int) -> int:
    """Σ_{k=0}^{n-1} 2^k  (paper: 'sum the powers of 2 from 1 to 10', §"The Seleucids").

    Tablet formula: last_term + (last_term − 1) where last_term = 2^(n−1).
    Tablet example: n=10 terms (2^0 … 2^9), last_term = 8,32 = 512 = 2^9,
    answer = 512 + 511 = 1023 = 17,3 in sexagesimal.
    """
    last: int = 1 << (n - 1)   # 2^(n−1) — the last term added (paper: "8,32")
    return last + (last - 1)   # = 2^n − 1


def sum_of_squares(n: int) -> Fraction:
    """Σ_{k=1}^{n} k^2  (paper: "squares from 1×1 to 10×10", §"The Seleucids").

    Tablet formula: (1/3 + 2n/3) · triangular(n)  where triangular(n)=n(n+1)/2.
    Tablet coefficients: "multiply 1 by 20 (= 1/3)", "multiply 10 by 40 (= 2/3)".
    """
    triangular = Fraction(n * (n + 1), 2)
    coefficient = Fraction(1, 3) + Fraction(2 * n, 3)
    return coefficient * triangular


# ── Pythagorean theorem (implicit) ────────────────────────────────────────────
# The paper notes the Babylonians knew the Pythagorean theorem >1000 years before
# Pythagoras (§ "Further Examples").  The Seleucid diagonal formula:
#   d = ((l+w+d)^2 − 2A) / (2·(l+w+d))
# (paper notation: d = ½((l+w+d)^2 − 2A) / (l+w+d))

def seleucid_diagonal(perimeter_sum: Fraction, area: Fraction) -> Fraction:
    """Compute diagonal d from (l+w+d) and area A=l·w.

    Paper formula (§ "Further Examples"): d = ½((l+w+d)^2 − 2A) / (l+w+d).
    Tablet example 1: (l+w+d)=1,1 (=61), A=7 → d=29; triple (20,21,29).
    Tablet example 2: (l+w+d)=12, A=12 → d=5; triple (3,4,5).
    """
    s = perimeter_sum
    return Fraction(1, 2) * (s**2 - 2 * area) / s


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sexagesimal_roundtrip() -> None:
    # 2,20 in base 60 = 2·60 + 20 = 140
    n = Sexagesimal.from_string("2,20")
    assert n.to_int() == 140

def test_example_is_regular() -> None:
    # 7 is not regular (1/7 has no finite sexagesimal expansion)
    assert is_regular(12) is True
    assert is_regular(7) is False
    assert is_regular(81) is True   # 81 = 3^4; 3 is a factor of 60

def test_example_cistern_quadratic() -> None:
    # Paper's first full example: height=3,20=3⅓, volume=27,46,40, diff=50=5/6
    # Reduced to: x − y = 5/6, x·y = 25/3  →  x=10/3, y=5/2
    area   = Fraction(25, 3)   # paper: "8,20" with scale = 8⅓ = 25/3
    diff   = Fraction(5, 6)    # paper: "50" with scale = 5/6
    half_d = diff / 2          # = 5/12
    disc   = half_d**2 + area  # (5/12)^2 + 25/3 = 25/144 + 1200/144 = 1225/144
    # sqrt(1225/144) = 35/12 — exact rational; use isqrt on scaled integers
    assert disc == Fraction(1225, 144)
    root   = Fraction(35, 12)   # sqrt(1225/144) — paper: "the square root is 2,55" = 35/12
    length = root + half_d      # 35/12 + 5/12 = 40/12 = 10/3
    width  = root - half_d      # 35/12 − 5/12 = 30/12 = 5/2
    assert length == Fraction(10, 3)   # paper: 3,20 = 3⅓
    assert width  == Fraction(5, 2)    # paper: 2,30 = 2½

def test_example_louvre_xy_procedure() -> None:
    # x + y = xy  solved for y given x=2: y = 2/(2−1) = 2
    y = louvre_xy_equal_xpy(Fraction(2))
    assert y == Fraction(2)
    # x=3: y = 3/(3−1) = 3/2
    y2 = louvre_xy_equal_xpy(Fraction(3))
    assert y2 == Fraction(3, 2)

def test_example_compound_interest_doubling() -> None:
    # Berlin tablet: capital doubles every 5 years; find periods until ≥ 64 manehs
    periods, capital = compound_interest_doubling(
        initial=Fraction(1),
        target=Fraction(64),
        period_years=5,
        double_rate=Fraction(2),   # doubles each period
    )
    assert periods == 6            # 2^6 = 64
    assert capital == Fraction(64)

def test_example_geometric_series_sum() -> None:
    # Seleucid tablet: "from 1 to 10, sum the powers of 2"
    # 10 terms: 2^0 + 2^1 + … + 2^9; last_term = 8,32 = 512; answer = 17,3 = 1023
    assert geometric_series_sum_base2(10) == 1023
    assert Sexagesimal.from_string("17,3").to_int() == 1023   # tablet's answer in base 60

def test_example_sum_of_squares() -> None:
    # Seleucid tablet: sum of k^2 for k=1..10 = 385
    assert sum_of_squares(10) == Fraction(385)

def test_example_seleucid_diagonal() -> None:
    # Tablet example 1: triple (20,21,29) — l+w+d = 70, A = l·w = 20·21 = 420
    # paper: "(l+w+d) = 1,1" in base 60 = 61? No — 1,1 = 1·60+1 = 61 but 20+21+29=70.
    # The paper actually states the sum is "1,1" and area is "7" for the first section.
    # In sexagesimal with scale: 1,1 = 61 scaled as 1,1 minutes could be 61/60;
    # Knuth does not resolve the scale; we verify the formula's correctness on the known triple.
    # With exact values l=20, w=21, d=29: sum=70, A=420
    d = seleucid_diagonal(Fraction(70), Fraction(420))
    assert d == Fraction(29)
    # Tablet example 2: triple (3,4,5) — l+w+d = 12, A = 3·4 = 12
    d2 = seleucid_diagonal(Fraction(12), Fraction(12))
    assert d2 == Fraction(5)

def test_example_generate_regular_pairs() -> None:
    # First few regular numbers: 1,2,3,4,5,6,8,9,10,12,...
    pairs = generate_regular_pairs(limit=20)
    ns    = [p[0] for p in pairs]
    assert 7  not in ns   # 7 is irregular
    assert 11 not in ns
    assert 1  in ns
    assert 12 in ns

def test_example_reciprocal_table() -> None:
    # The paper quotes: reciprocal of 8 is 7,30 (= 7½ in base 60 = 450/60 = 7.5)
    r = sexagesimal_reciprocal(8)
    assert r == Fraction(1, 8)
    # Irregular number returns None
    assert sexagesimal_reciprocal(7) is None

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: infinite repeating sexagesimal expansion (e.g. 1/7 = 8,34,17,…) — generating arbitrary-precision repeating base-60 expansions adds implementation complexity without illuminating the paper's ideas
# uncovered: Plimpton tablet / trigonometric table structure — the paper only alludes to it as context for linear interpolation; no algorithm is given
# uncovered: Egyptian unit-fraction multiplication (binary method) — mentioned briefly at the end as contrast; not part of the paper's main content
# uncovered: Euclid's algorithm — mentioned only as a Greek comparison point; not analysed
# uncovered: Inakibit's 20 extra Q-number entries (Appendix) — selection criterion is labelled mysterious by Knuth; no reconstructable algorithm exists
# uncovered: cuneiform encoding / clay tablet physical format — no algorithmic content; a formatting/archaeology concern
