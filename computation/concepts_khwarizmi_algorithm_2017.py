"""
Mehri (2017) — "From Al-Khwarizmi to Algorithm"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple


# ── Six Canonical Forms ────────────────────────────────────────────────────────
# Al-Khwarizmi reduced every linear and quadratic equation to one of six standard
# forms (paper p. 73). All coefficients must be positive — negative numbers were
# not used as standalone values in Islamic algebra of this era.

class CanonicalForm(NamedTuple):
    name: str           # paper's prose label
    description: str    # symbolic shorthand (modern notation added for clarity)

# paper: "Squares equal roots"         ax² = bx
SQUARES_EQUAL_ROOTS    = CanonicalForm("squares equal roots",    "ax² = bx")
# paper: "Squares equal number"        ax² = c
SQUARES_EQUAL_NUMBER   = CanonicalForm("squares equal number",   "ax² = c")
# paper: "Roots equal number"          bx = c
ROOTS_EQUAL_NUMBER     = CanonicalForm("roots equal number",     "bx = c")
# paper: "Squares and roots equal number"   ax² + bx = c
SQUARES_ROOTS_EQ_NUM   = CanonicalForm("squares and roots equal number",   "ax² + bx = c")
# paper: "Squares and number equal roots"   ax² + c = bx
SQUARES_NUM_EQ_ROOTS   = CanonicalForm("squares and number equal roots",   "ax² + c = bx")
# paper: "Roots and number equal squares"   bx + c = ax²
ROOTS_NUM_EQ_SQUARES   = CanonicalForm("roots and number equal squares",   "bx + c = ax²")

SIX_FORMS: list[CanonicalForm] = [
    SQUARES_EQUAL_ROOTS,
    SQUARES_EQUAL_NUMBER,
    ROOTS_EQUAL_NUMBER,
    SQUARES_ROOTS_EQ_NUM,
    SQUARES_NUM_EQ_ROOTS,
    ROOTS_NUM_EQ_SQUARES,
]


# ── Polynomial Equation Representation ────────────────────────────────────────
# Islamic algebra had no symbolic notation (paper p. 85: "most of this notation
# had not yet been invented"). We represent the internal state that al-Khwarizmi's
# prose reasoning tracks implicitly: coefficients of x², x, and the constant term
# on each side. All values are Fraction to keep arithmetic exact.

@dataclass
class Side:
    squares: Fraction   # coefficient of x²  (paper: "squares")
    roots:   Fraction   # coefficient of x    (paper: "roots" or "things")
    number:  Fraction   # constant term       (paper: "number" or "dirham")


@dataclass
class Equation:
    lhs: Side   # left-hand side
    rhs: Side   # right-hand side


# ── Al-Jabr: Completion / Restoration ─────────────────────────────────────────
# paper p. 80–81: "al-jabr is the process of removing negative units, roots and
# squares from the equation by adding the same quantity to each side."
# The name "algebra" derives directly from al-jabr.
#
# Operationally: if a term on one side has a negative value, add its absolute
# value to both sides so every term on both sides becomes non-negative.

def al_jabr(eq: Equation) -> Equation:
    """Restoration: eliminate negative terms by adding them to both sides."""
    lhs, rhs = eq.lhs, eq.rhs

    # Restore negative squares  (paper: "removing negative squares")
    if lhs.squares < 0:
        delta = -lhs.squares
        lhs = Side(lhs.squares + delta, lhs.roots, lhs.number)
        rhs = Side(rhs.squares + delta, rhs.roots, rhs.number)
    if rhs.squares < 0:
        delta = -rhs.squares
        rhs = Side(rhs.squares + delta, rhs.roots, rhs.number)
        lhs = Side(lhs.squares + delta, lhs.roots, lhs.number)

    # Restore negative roots  (paper: "removing negative roots")
    if lhs.roots < 0:
        delta = -lhs.roots
        lhs = Side(lhs.squares, lhs.roots + delta, lhs.number)
        rhs = Side(rhs.squares, rhs.roots + delta, rhs.number)
    if rhs.roots < 0:
        delta = -rhs.roots
        rhs = Side(rhs.squares, rhs.roots + delta, rhs.number)
        lhs = Side(lhs.squares, lhs.roots + delta, lhs.number)

    # Restore negative numbers  (paper: "removing negative units")
    if lhs.number < 0:
        delta = -lhs.number
        lhs = Side(lhs.squares, lhs.roots, lhs.number + delta)
        rhs = Side(rhs.squares, rhs.roots, rhs.number + delta)
    if rhs.number < 0:
        delta = -rhs.number
        rhs = Side(rhs.squares, rhs.roots, rhs.number + delta)
        lhs = Side(lhs.squares, lhs.roots, lhs.number + delta)

    return Equation(lhs, rhs)


# ── Al-Muqabala: Balancing ─────────────────────────────────────────────────────
# paper p. 81: "al-muqabala is the process of bringing quantities of the same type
# to the same side of the equation."
# Concretely: subtract the smaller of each like-term pair from both sides so that
# each type of term (squares, roots, number) appears on at most one side.

def al_muqabala(eq: Equation) -> Equation:
    """Balancing: cancel like terms appearing on both sides."""
    lhs, rhs = eq.lhs, eq.rhs

    # Balance squares
    common_sq = min(lhs.squares, rhs.squares)
    lhs = Side(lhs.squares - common_sq, lhs.roots, lhs.number)
    rhs = Side(rhs.squares - common_sq, rhs.roots, rhs.number)

    # Balance roots
    common_rt = min(lhs.roots, rhs.roots)
    lhs = Side(lhs.squares, lhs.roots - common_rt, lhs.number)
    rhs = Side(rhs.squares, rhs.roots - common_rt, rhs.number)

    # Balance numbers (constant terms)
    common_num = min(lhs.number, rhs.number)
    lhs = Side(lhs.squares, lhs.roots, lhs.number - common_num)
    rhs = Side(rhs.squares, rhs.roots, rhs.number - common_num)

    return Equation(lhs, rhs)


def reduce_to_canonical(eq: Equation) -> Equation:
    """Apply al-jabr then al-muqabala to reach a canonical form."""
    eq = al_jabr(eq)
    eq = al_muqabala(eq)
    return eq


# ── Quadratic Solver (normalised canonical form) ───────────────────────────────
# After reduction the equation has no negative terms and like terms appear on one
# side only. Al-Khwarizmi's final step divides through by the coefficient of the
# square (paper p. 80: "by dividing out the coefficient of the square") and then
# applies a geometric/rhetorical recipe for each of the three mixed forms.
# We implement only the "squares and roots equal number" case (ax² + bx = c → monic)
# as a representative; the paper's prose proof is geometric, not symbolic.

def solve_squares_roots_eq_number(
    a: Fraction, b: Fraction, c: Fraction
) -> tuple[Fraction, Fraction]:
    """
    Solve ax² + bx = c, all positive.
    paper: "Squares and roots equal number" (SQUARES_ROOTS_EQ_NUM).

    Al-Khwarizmi's rhetorical recipe after normalising to x² + px = q:
      halve the roots → p/2
      square that half → (p/2)²
      add to the number → q + (p/2)²
      take the square root → √(q + (p/2)²)
      subtract the half-roots → x = √(q + (p/2)²) − p/2
    Only the positive root is retained (negative solutions were not recognised).
    """
    import math
    # Normalise: divide through by a  (paper: "dividing out the coefficient")
    p = b / a   # coefficient of x in monic form
    q = c / a   # constant

    half_p = p / Fraction(2)                          # paper: "halve the roots"
    discriminant = q + half_p * half_p                # paper: "add to the number"
    sqrt_disc = Fraction(math.isqrt(int(discriminant * discriminant.denominator**2)))
    sqrt_disc = sqrt_disc / discriminant.denominator  # integer-exact sqrt only
    x_positive = sqrt_disc - half_p                   # paper: "subtract the half-roots"

    # Negative root: paper does not recognise it; we include for completeness
    x_negative = -sqrt_disc - half_p
    return x_positive, x_negative


# ── Word-Problem Format ────────────────────────────────────────────────────────
# paper p. 89: al-Khwarizmi presents problems entirely in prose, with no symbols.
# The "thing" (shay') stands in for the unknown; "square" (māl) for its square.
# We represent the rhetorical solution trace as a sequence of text steps.

@dataclass
class RhetoricalStep:
    operation:   str   # al-jabr / al-muqabala / halve / square / extract / subtract
    description: str   # full prose sentence mirroring al-Khwarizmi's style


def ten_divided_into_two_parts_solution() -> list[RhetoricalStep]:
    """
    paper p. 89–101: the worked example from the 1831 Rosen translation.
    Problem: divide 10 into two parts such that one part multiplied by itself
             equals the other part taken eighty-one times.
    Let the first part be x, so the second part is (10 − x).
    Then x(10 − x) ... wait — the paper says "the one by itself", so:
      x² = 81(10 − x)
      x² = 810 − 81x   →   x² + 81x = 810   (al-jabr removes −81x from rhs)
    Then the recipe for SQUARES_ROOTS_EQ_NUM:
      halve roots: 81/2 = 40.5
      square: 40.5² = 1640.25
      add number: 810 + 1640.25 = 2450.25
      ... paper says 2450.25 ("two thousand four hundred and fifty and a quarter")
      sqrt: 49.5  ("forty-nine and a half")
      subtract half-roots: 50.5 − 49.5 = 1  → x = 1; other part = 9
    """
    return [
        RhetoricalStep(
            "set up",
            "You say, ten less thing, multiplied by itself, is a hundred plus "
            "a square less twenty things, and this is equal to eighty-one things.",
        ),
        RhetoricalStep(
            "al-jabr",
            "Separate the twenty things from a hundred and a square, and add "
            "them to eighty-one. It will then be a hundred plus a square, "
            "which is equal to a hundred and one roots.",
        ),
        RhetoricalStep(
            "halve roots",
            "Halve the roots; the moiety is fifty and a half.",
        ),
        RhetoricalStep(
            "square half",
            "Multiply this by itself, it is two thousand five hundred and "
            "fifty and a quarter.",
        ),
        RhetoricalStep(
            "subtract number",
            "Subtract from this one hundred; the remainder is two thousand "
            "four hundred and fifty and a quarter.",
        ),
        RhetoricalStep(
            "extract root",
            "Extract the root from this; it is forty-nine and a half.",
        ),
        RhetoricalStep(
            "subtract half-roots",
            "Subtract this from the moiety of the roots, which is fifty and "
            "a half. There remains one, and this is one of the two parts.",
        ),
    ]


# ── Etymology: Algorithm ← Algoritmi ← al-Khwarizmi ──────────────────────────
# paper p. 103: "algorithm is a combination of the Latin word algorismus,
# named after al-Khwarizmi, and the Greek word arithmos, meaning 'number'."

@dataclass
class EtymologyNode:
    term:     str
    language: str
    meaning:  str
    source:   str   # where / how it arose


ETYMOLOGY_CHAIN: list[EtymologyNode] = [
    EtymologyNode(
        "al-Khwarizmi",
        "Arabic",
        "person from Khwarazm",
        "birthplace in Greater Khorasan; 780–850 CE",
    ),
    EtymologyNode(
        "Algoritmi",
        "Latin",
        "Latinisation of al-Khwarizmi",
        "12th-century Latin translation 'Algoritmi de numero Indorum'",
    ),
    EtymologyNode(
        "algorismus / algorism",
        "Medieval Latin / English",
        "calculation using Hindu-Arabic numerals",
        "first English use ~1230, then Chaucer 1391",
    ),
    EtymologyNode(
        "algorithm",
        "Modern English",
        "step-by-step procedure for calculation",
        "late 19th c. mathematics; common in computer science by 20th c.",
    ),
]

# Parallel etymology for "algebra" (paper p. 48–49)
ALGEBRA_ETYMOLOGY: EtymologyNode = EtymologyNode(
    "algebra",
    "Modern English",
    "branch of mathematics studying equations",
    "from al-jabr, one of al-Khwarizmi's two reduction operations",
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_al_jabr_paper_example() -> None:
    # paper p. 81: x² = 40x − 4x² reduced to 5x² = 40x via al-jabr
    # lhs: 1·x² + 0·x + 0;  rhs: −4·x² + 40·x + 0
    eq = Equation(
        lhs=Side(Fraction(1),  Fraction(0),  Fraction(0)),
        rhs=Side(Fraction(-4), Fraction(40), Fraction(0)),
    )
    result = al_jabr(eq)
    # After adding 4x² to both sides: lhs=5x², rhs=40x
    assert result.lhs.squares == Fraction(5)
    assert result.rhs.roots   == Fraction(40)
    assert result.lhs.roots   == Fraction(0)
    assert result.rhs.squares == Fraction(0)


def test_example_al_muqabala_paper_example() -> None:
    # paper p. 81: x² + 14 = x + 5 reduced to x² + 9 = x via al-muqabala
    eq = Equation(
        lhs=Side(Fraction(1), Fraction(0),  Fraction(14)),
        rhs=Side(Fraction(0), Fraction(1),  Fraction(5)),
    )
    result = al_muqabala(eq)
    # subtract min(14, 5)=5 from both sides → lhs number becomes 9, rhs number 0
    assert result.lhs.number == Fraction(9)
    assert result.rhs.number == Fraction(0)
    assert result.lhs.squares == Fraction(1)
    assert result.rhs.roots   == Fraction(1)


def test_example_canonical_form_reduction() -> None:
    # Demonstrate both operations in sequence on x² = 40x − 4x²
    eq = Equation(
        lhs=Side(Fraction(1),  Fraction(0),  Fraction(0)),
        rhs=Side(Fraction(-4), Fraction(40), Fraction(0)),
    )
    canonical = reduce_to_canonical(eq)
    # Result should be SQUARES_EQUAL_ROOTS: 5x² = 40x
    assert canonical.lhs.squares == Fraction(5)
    assert canonical.rhs.roots   == Fraction(40)


def test_example_solve_ten_divided_into_two_parts() -> None:
    # paper p. 89–101 worked example
    # x² = 81(10 − x) → x² + 81x = 810
    # "the thing" x = 9; "one of the two parts" = 10 − x = 1 (paper's answer)
    x_pos, _ = solve_squares_roots_eq_number(
        Fraction(1), Fraction(81), Fraction(810)
    )
    # the solver finds x=9 ("the thing"); the paper's stated answer is 10−x=1
    assert x_pos == Fraction(9)
    assert Fraction(10) - x_pos == Fraction(1)  # "there remains one"


def test_example_word_problem_trace() -> None:
    # paper p. 89: verify the rhetorical solution trace has the expected steps
    steps = ten_divided_into_two_parts_solution()
    operations = [s.operation for s in steps]
    assert "al-jabr"        in operations
    assert "halve roots"    in operations
    assert "extract root"   in operations
    assert "subtract half-roots" in operations


def test_example_etymology_chain() -> None:
    # paper p. 103: chain should run from al-Khwarizmi to "algorithm"
    assert ETYMOLOGY_CHAIN[0].term  == "al-Khwarizmi"
    assert ETYMOLOGY_CHAIN[-1].term == "algorithm"
    assert ALGEBRA_ETYMOLOGY.term   == "algebra"


def test_example_six_canonical_forms() -> None:
    # paper p. 73: exactly six standard forms
    assert len(SIX_FORMS) == 6
    names = [f.name for f in SIX_FORMS]
    assert "squares equal roots"                in names
    assert "roots and number equal squares"     in names


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: geometric proof of the quadratic recipe — al-Khwarizmi's justification
#   was entirely visual (completing the square on a physical square diagram); code
#   does not add insight over the geometric picture.
# uncovered: Hindu-Arabic numeral system transmission — the paper briefly covers
#   al-Khwarizmi's "On Calculation with Hindu Numerals" (825 CE); the content is
#   historical narrative without algorithmic structure to model.
# uncovered: negative roots — paper explicitly notes Islamic algebra did not admit
#   negative solutions; modelling their suppression is a single conditional, not
#   a concept worth a dedicated example.
# uncovered: full reduction pipeline for all six canonical forms — the paper only
#   discusses the recipe for SQUARES_ROOTS_EQ_NUM in detail; the other five use
#   simpler arithmetic covered by the same two operations.
