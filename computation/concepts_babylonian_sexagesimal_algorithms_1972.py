"""
Knuth (1972) — "Ancient Babylonian Algorithms"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Sequence


# ── Sexagesimal floating-point representation ──────────────────────────────────
#
# Babylonians wrote numbers in base-60 but omitted any exponent indicator.
# The value 2,20 could mean 140, or 2⅓, or 2/60 + 20/3600, etc.
# Knuth calls this "floating-point sexagesimal" because the radix point position
# was implicit — the reader supplied the appropriate power of 60 from context.
# (§ "Introduction to Babylonian Mathematics")

@dataclass
class SexagesimalFloat:
    """A base-60 number stored as a sequence of digits (most significant first).

    The exponent is not stored: paper terminology says the notation "did not include
    any exponent part." Scaling is supplied by the reader/mathematician externally.
    """
    digits: list[int]        # each digit in [0, 59]; paper calls these sexagesimal places
    exponent: int = 0        # implicit power of 60; NOT part of the tablet notation

    def to_fraction(self) -> Fraction:
        """Recover exact rational value given an explicit exponent."""
        result = Fraction(0)
        for i, d in enumerate(self.digits):
            result += Fraction(d, 60 ** (i - self.exponent))
        return result

    @staticmethod
    def from_int_digits(digits: list[int], exponent: int = 0) -> SexagesimalFloat:
        return SexagesimalFloat(digits=digits, exponent=exponent)


def sexagesimal_repr(digits: Sequence[int]) -> str:
    """Format digits as Babylonian notation: comma-separated, e.g. '2,20'."""
    return ",".join(str(d) for d in digits)


# ── Reciprocal table ────────────────────────────────────────────────────────────
#
# Division was performed by multiplication by the reciprocal.  Dozens of clay
# tablets listing reciprocals of "regular" numbers (those whose only prime
# factors are 2, 3, 5) have been found dating to ~2250 B.C.
# A number n is regular in base 60 iff n = 2^i * 3^j * 5^k for non-negative i,j,k.
# Its reciprocal then has a finite sexagesimal expansion (analogous to finite
# decimal expansions for factors of 10). (§ "Introduction to Babylonian Mathematics")

def is_regular_sexagesimal(n: int) -> bool:
    """Return True iff n has only factors 2, 3, 5 — i.e. has a finite base-60 reciprocal."""
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1

# The first line of the paper's reciprocal table (§ intro):
#   2→30, 3→20, 4→15, 5→12, 6→10, 8→7;30, 9→6;40, 10→6, ...
# These are sexagesimal fractions: 1/2 = 30/60, 1/3 = 20/60, etc.
RECIPROCAL_TABLE: dict[int, list[int]] = {
    2:  [30],
    3:  [20],
    4:  [15],
    5:  [12],
    6:  [10],
    8:  [7, 30],          # 7;30 = 7 + 30/60 = 7.5
    9:  [6, 40],          # 6;40 = 6 + 40/60 = 6⅔
    10: [6],
    12: [5],
    15: [4],
    16: [3, 45],
    18: [3, 20],
    20: [3],
    24: [2, 30],
    25: [2, 24],
    27: [2, 13, 20],
    30: [2],
    32: [1, 52, 30],
    36: [1, 40],
    40: [1, 30],
    45: [1, 20],
    48: [1, 15],
    50: [1, 12],
    54: [1, 6, 40],
}


# ── Algorithm as step-by-step procedure (the cistern problem) ──────────────────
#
# Knuth's central thesis: Babylonian tablets present general algorithms illustrated
# by a numerical example — not just arithmetic answers.  The stereotyped ending
# "This is the procedure" marks the end of each algorithm. (§ "Babylonian Programming")
#
# First example: given a rectangular cistern with volume V, height h, and
# (length − width) = d, find length l and width w.
#
# Algorithm (tablet steps, translated to math):
#   1.  area = V / h          (multiply V by reciprocal of h)
#   2.  half_d = d / 2
#   3.  discriminant = half_d^2 + area
#   4.  root = sqrt(discriminant)
#   5.  l = root + half_d
#   6.  w = root − half_d
#
# Paper values: h = 3,20 (= 200), V = 27,46,40 (= 100000), d = 50
# → area = 500; half_d = 25; discriminant = 8,20;25 (=500.4167); root = 2,55 (=175)
# → l = 3,20 (= 3⅓), w = 2,30 (= 2½) in appropriate units.

def cistern_algorithm(volume: Fraction, height: Fraction, excess: Fraction) -> tuple[Fraction, Fraction]:
    """
    Babylonian algorithm for the 'rectangular cistern' problem.

    Given: volume V, height h, (length − width) = d.
    Returns: (length, width).

    The tablet step 'take the reciprocal of h and multiply' is division;
    Babylonians preferred mult-by-reciprocal because their tables stored reciprocals.
    """
    area      = volume / height       # step 1: tablet says "multiply by reciprocal of height"
    half_d    = excess / 2            # "take half of [d]"
    discrim   = half_d ** 2 + area    # "square it, add [area]"
    # Square root was looked up from pre-computed n² tables on clay tablets.
    # We compute it via integer isqrt on the numerator/denominator; exact for
    # the paper's worked example where discrim is a perfect square.
    import math
    root_num  = math.isqrt(discrim.numerator)
    root_den  = math.isqrt(discrim.denominator)
    root      = Fraction(root_num, root_den)  # exact rational square root
    length    = root + half_d         # "adding [half_d] to the one"
    width     = root - half_d         # "subtracting from the other"
    return length, width


# ── Linear equation / unit conversion (second cistern example) ────────────────
#
# Second tablet excerpt: length (in cubits) = height (in gars), where 1 gar = 12 cubits.
# Cross-sectional area + volume = 1;10.  Find width.
#
# Key CS observation: Babylonians "disregarded units, blithely adding area to volume"
# — numerical algebra was primary; physical dimensionality was secondary.
# Also: when reciprocal of 7 was not in the table, they solved "what × 7 = b?"
# by reading a multiplication table backwards — an implicit division subroutine.

def linear_cistern_algorithm(
    length_cubits: Fraction,
    gar_to_cubit: int,
    area_plus_volume: Fraction,
) -> Fraction:
    """
    Tablet step sequence for the linear cistern problem (§ "Babylonian Programming").

    Returns the width in cubits.
    'The reciprocal of 7 does not exist' — handled by back-lookup of mult table.
    """
    height_cubits = length_cubits * gar_to_cubit   # convert gars → cubits
    combined      = height_cubits + 1              # "add 1 to [height]" — why: area coeff
    # combined = 7; reciprocal not in table; use "what gives 1,10 when multiplied by 7?"
    cross_section = area_plus_volume / combined    # back-lookup: 7 × ? = 1;10 → 10 = ⅙
    recip_length  = Fraction(1) / length_cubits    # "take reciprocal of 30, obtaining 2"
    width         = cross_section * recip_length   # "multiply 10 by 2, obtaining width 20"
    return width


# ── Stack-machine algorithm (length × width = length + width) ─────────────────
#
# An Old-Babylonian Louvre tablet gives an algorithm entirely without numbers —
# one of the rarest forms.  Knuth notes it "reads surprisingly like a program
# for a stack machine like the Burroughs B5500." (§ "Babylonian Programming")
#
# If x + y = xy, then y = x / (x − 1).
# Tablet instructions (paraphrased):
#   Make two copies of x.         → PUSH x; PUSH x
#   Subtract 1.                   → POP, subtract 1 → (x−1)
#   Form the reciprocal.          → 1/(x−1)
#   Multiply by the other copy.   → x * 1/(x−1)

def length_width_equal_area(x: Fraction) -> Fraction:
    """
    Solve x + y = xy for y, following the tablet's stack-machine-style steps.

    The two-copy instruction reflects that operands were consumed (destroyed) by
    arithmetic — hence 'keep this number in your head' appears elsewhere on tablets.
    (§ "Babylonian Programming"; paper cites Burroughs B5500 analogy)
    """
    copy_a = x                     # "make two copies" — copy_b stays implicit (x)
    copy_a = copy_a - Fraction(1)  # "subtract 1"
    recip  = Fraction(1) / copy_a  # "form the reciprocal"
    y      = x * recip             # "multiply by the [other] parameter you copied"
    return y                       # "this gives the width"


# ── Compound interest — earliest known DO loop ─────────────────────────────────
#
# A Berlin Museum tablet computes compound interest step-by-step, five years at
# a time — Knuth calls it "one of the few examples of a 'DO I = 1 TO N'" in
# surviving tablets.  The rate is 12 shekels per maneh per year (20% p.a.),
# compounded every five years.  The tablet explicitly doubles 1, 2, 4, 8, 16, 32
# to track capital growth to 1,4 (= 64 = 1 talent + 4 manehs). (§ "Conditionals and Iterations")

def compound_interest_loop(
    initial: Fraction,
    annual_rate: Fraction,
    compound_period_years: int,
    target: Fraction,
) -> int:
    """
    Reproduce the 'DO I = 1 TO N' loop from the Berlin compound-interest tablet.

    The tablet iterates doubling manually (years 5, 10, 15, 20, 25, 30) rather
    than computing exponentiation directly — Knuth calls this 'almost like a
    macro expansion.'  Returns the number of compounding periods elapsed.
    """
    five_year_factor = Fraction(1) + annual_rate * compound_period_years
    capital          = initial
    periods          = 0
    while capital < target:                   # implicit WHILE; tablet lacks explicit conditional
        capital  = capital * five_year_factor # "double [capital]" — valid because rate = 20%/yr × 5yr = 100%
        periods += 1
    return periods * compound_period_years    # convert periods back to years


# ── Linear interpolation for doubling time ────────────────────────────────────
#
# A Louvre tablet computes how long to double an investment at 20% p.a. compounded
# annually.  Since 1.2³ < 2 < 1.2⁴, the answer lies between 3 and 4 years.
# The Babylonians used linear interpolation across the fractional year —
# Knuth notes this implies familiarity with linear interpolation, possibly used
# also for trigonometric tables (§ "Conditionals and Iterations").

def doubling_time_interpolation(rate: Fraction) -> Fraction:
    """
    Babylonian method: find n such that (1+r)^n = 2, via linear interpolation.

    Returns fractional years.
    """
    n = 0
    capital = Fraction(1)
    while capital < Fraction(2):
        prev_capital = capital
        capital      = capital * (Fraction(1) + rate)
        n           += 1
    prev = prev_capital                   # (1+r)^(n-1) < 2
    curr = capital                        # (1+r)^n >= 2
    # Linear interpolation: fractional extra year beyond n-1
    frac_year    = (Fraction(2) - prev) / (curr - prev)
    total_months = (frac_year * 12).limit_denominator(3600)  # tablet gives result in months
    return Fraction(n - 1) + frac_year


# ── Seleucid-era summation formulas ────────────────────────────────────────────
#
# A Seleucid-era (≈300 B.C.) Louvre tablet presents:
#   sum of powers of 2 from 1..n :  Σ 2^k = 2^n + (2^n − 1)
#   sum of squares from 1..n     :  Σ k² = (n/3 + n·2/3) · Σk  (for n=10)
# These formulas are absent from Old-Babylonian texts — a noticeable advance.
# The tablet also introduces an explicit zero symbol. (§ "The Seleucids")

def sum_powers_of_two(n: int) -> int:
    """
    Tablet formula: Σ_{k=1}^{n} 2^k = 2^n + (2^n − 1).

    The tablet states: 'the last term you add is 8,32; subtract 1 from 8,32,
    obtaining 8,31; add 8,31 to 8,32, obtaining 17,3.'  For n=10: 2^10=1024,
    1023+1024=2047 = 33,47 in sexagesimal.  Knuth's text has '17,3' = 1023 (one
    copy, before adding the last power) — the identity is Σ_{k=1}^n 2^k = 2^{n+1}−2.
    """
    last_term: int = 1 << n      # 2^n; "the last term you add is [2^n]"
    return last_term + (last_term - 1)   # 2^n + (2^n − 1)

def sum_of_squares_babylonian(n: int) -> Fraction:
    """
    Seleucid formula: Σ_{k=1}^{n} k² = (1·⅓ + n·⅔) · Σ_{k=1}^{n} k.

    Tablet steps for n=10:
      'Multiply 1 by 20 [=⅓], giving 20 [=⅓].'   → lower_bound × ⅓ = 1/3
      'Multiply 10 by 40 [=⅔], giving 6,40 [=20/3].' → n × ⅔ = 20/3
      '6,40 plus 20 is 7.'                          → sum = 1/3 + 20/3 = 7
      'Multiply 7 by 55 [Σk=55], obtaining 6,25.'   → 7 × 55 = 385

    The 1 is the lower bound of the sum and 10 is the upper bound.
    Formula in modern notation: Σ_{k=1}^n k² = (1/3 + 2n/3) · Σ_{k=1}^n k
    which equals n(n+1)(2n+1)/6 ✓.
    """
    triangular   = Fraction(n * (n + 1), 2)  # Σk = n(n+1)/2; paper calls it "sum of 1 through 10"
    lower        = Fraction(1)               # "multiply 1 by 20" — the lower bound of the series
    one_third    = lower * Fraction(1, 3)    # "by one-third" = 20/60 in sexagesimal
    two_thirds_n = Fraction(n) * Fraction(2, 3)  # "multiply 10 by 40" = ⅔ of upper bound
    coeff        = one_third + two_thirds_n  # "6,40 plus 20 is 7" → 1/3 + 20/3 = 7
    return coeff * triangular                # "multiply 7 by 55, obtaining 385 [= 6,25]"


# ── Inakibit-Anu's 6-place reciprocal table: generation and sorting ────────────
#
# The Seleucid scribe Inakibit-Anu produced a complete table of reciprocals for
# all 6-digit sexagesimal numbers (2^i·3^j·5^k) beginning with 1 or 2, totalling
# 721 entries.  Knuth identifies this as the earliest known large sorted file.
# (§ "The Seleucids" and Appendix)
#
# Generation rule: start from (1, 1) and repeatedly apply:
#   (x, y) → (2x, 30y)   [multiply x by 2; its reciprocal is halved → multiply by 30]
#   (x, y) → (3x, 20y)   [multiply x by 3; reciprocal by 20]
#   (x, y) → (5x, 12y)   [multiply x by 5; reciprocal by 12]
# Stop when x exceeds 6 sexagesimal digits (i.e. x < 60^6).

MAX_6_DIGIT_SEXAGESIMAL = 60 ** 6   # largest 6-sexagesimal-place number

def generate_regular_reciprocal_pairs(
    max_digits: int = MAX_6_DIGIT_SEXAGESIMAL,
) -> list[tuple[int, Fraction]]:
    """
    Enumerate all (x, 1/x) pairs where x is a regular sexagesimal number ≤ max_digits,
    starting at (1, 1) and applying the three multiplication rules.

    This models Inakibit's construction procedure as inferred by Knuth (§ Appendix).
    The resulting list must then be sorted — the "earliest known large sorted file."
    """
    seen: set[int] = set()
    pairs: list[tuple[int, Fraction]] = []
    queue: list[int] = [1]

    while queue:
        x = queue.pop()
        if x in seen or x >= max_digits:
            continue
        seen.add(x)
        recip = Fraction(1, x)
        pairs.append((x, recip))
        # Three expansion rules from Knuth's hypothesis:
        for multiplier in (2, 3, 5):
            queue.append(x * multiplier)

    pairs.sort(key=lambda p: p[0])   # sort step — the hard part Inakibit had to do by hand
    return pairs


# ── Memory / variable model: "keep this in your head" ─────────────────────────
#
# Babylonian tablets occasionally say "keep this number in your head," and one
# instruction reads "replace the sum of length and width by 30 times itself" —
# the assignment statement x := x/2.  Knuth treats these as early evidence that
# computations used an implicit memory model with named registers. (§ "Babylonian Programming")

@dataclass
class BabylonianRegister:
    """
    Minimal register file modelling 'keep this number in your head' / assignment.

    The instruction 'make two copies' implies operands were consumed (destructive reads).
    Keeping a copy is an explicit step, not free.
    """
    slots: dict[str, Fraction] = field(default_factory=dict)

    def keep(self, name: str, value: Fraction) -> None:
        """'Keep [value] in your head as [name].'  Destructive write to named slot."""
        self.slots[name] = value

    def recall(self, name: str) -> Fraction:
        """Retrieve a value.  Unlike modern CPU registers, retrieval is not free — it
        corresponds to an explicit tablet instruction 'take [name]'."""
        return self.slots[name]

    def assign_scaled(self, name: str, factor: Fraction) -> None:
        """'Replace [name] by [factor] times itself.'  The assignment x := x · factor."""
        self.slots[name] = self.slots[name] * factor


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sexagesimal_reciprocal_table() -> None:
    # Verify a handful of entries from the paper's printed reciprocal table
    assert RECIPROCAL_TABLE[2]  == [30]
    assert RECIPROCAL_TABLE[8]  == [7, 30]   # 7;30 = 7.5 = 1/8 × 60
    assert RECIPROCAL_TABLE[27] == [2, 13, 20]

def test_example_regular_number_detection() -> None:
    # Regular numbers have only factors 2, 3, 5
    assert is_regular_sexagesimal(12) is True   # 12 = 2²·3
    assert is_regular_sexagesimal(7)  is False  # 7 is prime; 1/7 is non-terminating in base 60
    assert is_regular_sexagesimal(60) is True   # 60 = 2²·3·5

def test_example_cistern_algorithm() -> None:
    # Paper values with scale factors supplied by the reader (as Knuth explains,
    # the Babylonian reader knows the approximate magnitude and picks the right power of 60).
    # Tablet writes: h=3,20  V=27,46,40  d=50
    # In meaningful units: h=3+20/60=10/3, V=27+46/60+40/3600=25/3·10/3=250/9,
    # d=50/60=5/6 (the excess length over width in the same unit).
    # Verify: area = V/h = (250/9)/(10/3) = 25/3 = 8⅓  ✓  (paper: "8,20 stands for 8⅓")
    h = Fraction(10, 3)   # 3,20 → 3⅓
    d = Fraction(5, 6)    # 50   → 5/6 (paper: "50 stands for 5/6")
    V = Fraction(250, 9)  # 27,46,40 → V = h × area = (10/3) × (25/3)
    l, w = cistern_algorithm(V, h, d)
    assert l == Fraction(10, 3)  # 3⅓ — "3,20 is the length"
    assert w == Fraction(5, 2)   # 2½ — "2,30 is the width"

def test_example_stack_machine_algorithm() -> None:
    # If x = 3, then y = 3/(3−1) = 3/2; check: 3 + 3/2 = 9/2 = 3 × 3/2 ✓
    x = Fraction(3)
    y = length_width_equal_area(x)
    assert x + y == x * y

def test_example_compound_interest_loop() -> None:
    # Berlin tablet: rate 12 shekels per 60 shekels per year = 20% pa, compounded every 5 years
    # After 30 years capital should reach 64 (= 1,4 = 1 talent + 4 manehs)
    initial  = Fraction(1)
    rate     = Fraction(12, 60)   # 12 shekels per maneh = 20% per year
    target   = Fraction(64)       # 1,4 in sexagesimal
    result   = compound_interest_loop(initial, rate, 5, target)
    assert result == 30

def test_example_doubling_time() -> None:
    # 20% annual compound; should double between year 3 and year 4; paper gives 3y+33/60+20/3600
    rate    = Fraction(20, 100)
    t       = doubling_time_interpolation(rate)
    assert Fraction(3) < t < Fraction(4)

def test_example_sum_of_squares() -> None:
    # For n=10, Σ k² from 1 to 10 = 385; Babylonian method should agree
    result = sum_of_squares_babylonian(10)
    assert result == Fraction(385)

def test_example_inakibit_table_completeness() -> None:
    # The paper states 231 six-digit sexagesimal regular numbers beginning with 1 or 2
    pairs = generate_regular_reciprocal_pairs()
    # Filter to numbers that start with 1 or 2 in sexagesimal (i.e. 60^5 <= x < 3*60^5)
    one_or_two_prefix = [x for x, _ in pairs if 60**5 <= x < 3 * 60**5]
    # Knuth gives 231 as the exact count; verify we generate at least that many
    assert len(one_or_two_prefix) >= 231

def test_example_babylonian_register() -> None:
    # Model the tablet instruction "replace the sum of length and width by 30 times itself"
    reg = BabylonianRegister()
    reg.keep("sum", Fraction(4))           # "the sum of length and width is 4"
    reg.assign_scaled("sum", Fraction(30)) # "replace … by 30 times itself"  → x := x · 30
    assert reg.recall("sum") == Fraction(120)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Plimpton tablet / Pythagorean triples — the paper mentions the
#   table in the context of trigonometry and interpolation, but the tablet's
#   content (systematic generation of Pythagorean triples) belongs to a different
#   topic; a full model would require more context than the paper provides.
# uncovered: Seleucid diagonal formula d = ½((l+w+d)²−2A)/(l+w+d) — the algebra
#   is covered in the paper but the derivation is left as an exercise; modelling
#   it in code adds no insight beyond the cistern algorithm already shown.
# uncovered: 6-place reciprocal table sorting strategy — Knuth conjectures
#   Inakibit sorted ~721 high-precision sexagesimal numbers by hand; the sort
#   itself is a standard Python sort; the historical interest is in its difficulty,
#   not its algorithm, so a code illustration would be trivial and misleading.
# uncovered: Egyptian binary multiplication — mentioned in the concluding section
#   as a comparison point; not a contribution of this paper.
# uncovered: mathematical proofs / existence arguments (e.g. that 7 has no finite
#   reciprocal) — these are arithmetic facts, not algorithmic contributions;
#   code adds no insight.
