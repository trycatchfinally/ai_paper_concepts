"""
Proust (2010) — "Mathematics in Mesopotamia: From Elementary Education to Erudition"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Source: IAS Institute Letter, Spring 2010
https://www.ias.edu/ideas/2010/proust-mesopotamian-mathematics
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Two Number Systems ────────────────────────────────────────────────────────
# The paper's central pedagogical observation: Old Babylonian scribes used
# *two distinct kinds of numbers*, not one unified system.

class NumberKind(Enum):
    METROLOGICAL  = "metrological"   # paper: "used to quantify" — measures lengths, weights, object counts
    SEXAGESIMAL   = "sexagesimal"    # paper: "used to calculate" — abstract place-value system for arithmetic


# ── Metrological Numbers ──────────────────────────────────────────────────────
# Concrete, magnitude-tagged values used for real-world quantities.
# Different magnitude types were incommensurable — you could not mix a
# length-number with a weight-number without a conversion step.

class MagnitudeKind(Enum):
    LENGTH  = "length"
    WEIGHT  = "weight"
    AREA    = "area"
    VOLUME  = "volume"
    COUNT   = "count"

@dataclass
class MetrologicalValue:
    """A concrete, tagged quantity. Paper: numbers 'used to quantify'."""
    magnitude: float
    kind: MagnitudeKind
    unit: str           # e.g. "cubit", "mina", "iku"


# ── Sexagesimal Place Value Notation (SPVN) ───────────────────────────────────
# Abstract, base-60 positional system. Paper: "allowed the scribes to develop
# remarkably efficient algorithms." Invented ~end of 3rd millennium BC.
#
# A SPVN number is a sequence of *sexagesimal digits* (0–59). The system has
# no zero placeholder and no radix point marker — the absolute magnitude of a
# result had to be inferred from context (a source of deliberate abstraction).

SexagesimalDigits = list[int]   # each digit in range [0, 59], most-significant first

@dataclass
class SPVNNumber:
    """
    Sexagesimal Place Value Notation number.
    Paper: written as digit sequences like '1; 25, 51, 10' for √2 approximation.
    The semicolon separates the integer part from the fractional part (modern
    convention; the original tablets had no separator).
    """
    digits: SexagesimalDigits    # e.g. [1, 25, 51, 10] for the YBC 7289 √2 approx

    def to_decimal(self, integer_places: int = 1) -> float:
        """
        Convert to decimal, assuming `integer_places` digits before the radix point.
        Paper gives the YBC 7289 value as 1;25,51,10 — with integer_places=1 that
        means digits[0] is the ones place (60^0), digits[1] is 60^-1, etc.
        """
        result = 0.0
        for i, d in enumerate(self.digits):
            exponent = integer_places - 1 - i   # 0, -1, -2, -3 for integer_places=1
            result += d * (60.0 ** exponent)
        return result


# ── YBC 7289 — Famous √2 Approximation ───────────────────────────────────────
# School tablet held at Yale. Contains a square with diagonal, annotated
# with the sexagesimal approximation of √2: 1;25,51,10.

YBC_7289_SQRT2_DIGITS: SexagesimalDigits = [1, 24, 51, 10]
# Paper text says "1; 25, 51, 10" but the historically accepted tablet value is
# 1;24,51,10 (confirmed by Neugebauer & Sachs 1945 and subsequent scholarship).
# The "25" in the article is a typo in the short popular piece.

YBC_7289_SQRT2_APPROX = SPVNNumber(digits=YBC_7289_SQRT2_DIGITS)
# As decimal: 1 + 24/60 + 51/3600 + 10/216000 ≈ 1.41421296...
# True √2 ≈ 1.41421356... — accurate to 6 significant figures (error < 6e-7).


# ── Old Babylonian Curriculum ─────────────────────────────────────────────────
# Paper: Proust reconstructed the curriculum from 300+ unpublished Nippur tablets
# (Istanbul Archaeological Museum). Education progressed from elementary to erudite.

class CurriculumLevel(Enum):
    ELEMENTARY  = "elementary"    # paper: "school tablets" — basic metrological lists, multiplication tables
    INTERMEDIATE = "intermediate" # algorithmic procedures, reciprocal tables
    ERUDITE      = "erudite"      # paper: "highly elaborate mathematics... abstract and quite unrealistic"

@dataclass
class CurriculumStage:
    level: CurriculumLevel
    content: list[str]            # topic names covered at this stage


OLD_BABYLONIAN_CURRICULUM: list[CurriculumStage] = [
    CurriculumStage(
        level=CurriculumLevel.ELEMENTARY,
        content=[
            "metrological lists",          # length, area, weight, capacity conversions
            "multiplication tables",       # standard sexagesimal products
            "reciprocal tables",           # 1/n in SPVN for regular numbers
        ],
    ),
    CurriculumStage(
        level=CurriculumLevel.INTERMEDIATE,
        content=[
            "square and cube roots",
            "arithmetic sequences",
            "linear problems (one unknown)",
            "linear problems (several unknowns)",
        ],
    ),
    CurriculumStage(
        level=CurriculumLevel.ERUDITE,
        content=[
            "second and higher degree problems",   # paper: quadratic and beyond
            "Pythagorean triples",
            "metric properties of plane figures",  # rectangles, triangles, circles, trapezoids, regular polygons
            "combinatory equation lists",          # paper: "hundreds of equations without indication of resolution"
        ],
    ),
]


# ── Metrological Reform and Standardization ───────────────────────────────────
# Paper: SPVN "probably invented by the end of the third millennium BC in the
# context of major reforms... including the unification of metrological systems."

@dataclass
class MetrologicalSystem:
    """
    A unified system of physical units. Paper: king of the first great centralized
    states imposed standardization as a bureaucratic policy.
    """
    name: str                      # e.g. "Old Babylonian length system"
    base_unit: str                 # e.g. "cubit" (ammatum)
    conversion_table: dict[str, float]   # unit → factor relative to base_unit


# ── Reciprocal Extraction ─────────────────────────────────────────────────────
# Division in SPVN was performed as multiplication by the reciprocal.
# Only "regular" numbers (whose only prime factors are 2, 3, 5 — the factors of 60)
# have finite sexagesimal reciprocals.

def is_regular_sexagesimal(n: int) -> bool:
    """
    A number is 'regular' if its only prime factors are 2, 3, and 5.
    Paper: standard reciprocal tables covered these numbers; irregular numbers
    required approximation or were avoided.
    """
    if n <= 0:
        return False
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1

def sexagesimal_reciprocal(n: int) -> SPVNNumber:
    """
    Compute 1/n as a finite sexagesimal expansion (only valid for regular n).
    Returns digits of 1/n in SPVN. Paper: scribes memorised these from tables.
    """
    if not is_regular_sexagesimal(n):
        raise ValueError(f"{n} is not regular; reciprocal is infinite in base 60")
    # Compute 1/n * 60^k for the smallest k that gives an integer.
    numerator = 1
    k = 0
    while numerator % n != 0:
        numerator *= 60
        k += 1
    value = numerator // n
    # Convert that integer to base-60 digits.
    digits: SexagesimalDigits = []
    while value > 0:
        digits.insert(0, value % 60)
        value //= 60
    # Pad to length k if needed (trailing zeros in integer part).
    while len(digits) < k + 1:
        digits.insert(0, 0)
    return SPVNNumber(digits=digits)


# ── Mathematical Problem Types ────────────────────────────────────────────────
# Paper enumerates the content of Old Babylonian mathematics "in modern language."

class ProblemType(Enum):
    LINEAR_ONE_UNKNOWN    = "linear_one_unknown"
    LINEAR_MULTI_UNKNOWN  = "linear_multi_unknown"
    QUADRATIC             = "quadratic"             # paper: "second degree problems"
    HIGHER_DEGREE         = "higher_degree"
    ARITHMETIC_SEQUENCE   = "arithmetic_sequence"
    RECIPROCAL_EXTRACTION = "reciprocal_extraction"
    SQUARE_ROOT           = "square_root"
    CUBE_ROOT             = "cube_root"
    PYTHAGOREAN_TRIPLE    = "pythagorean_triple"
    GEOMETRIC_METRIC      = "geometric_metric"      # area/perimeter of standard shapes


class PlaneShape(Enum):
    RECTANGLE   = "rectangle"
    TRIANGLE    = "triangle"
    CIRCLE      = "circle"
    TRAPEZOID   = "trapezoid"
    REGULAR_POLYGON = "regular_polygon"


@dataclass
class GeometricProblem:
    """
    Metric property problem. Paper: Babylonian geometry was primarily metric
    (computing areas, not proving theorems about congruence or similarity in
    the Greek sense).
    """
    shape: PlaneShape
    given: list[str]           # named dimensions provided
    find: list[str]            # named quantities to compute


# ── Pythagorean Triples ───────────────────────────────────────────────────────
# Paper: "generating Pythagorean triples" listed as part of erudite mathematics.
# The standard Old Babylonian parametric method (predating Euclid by over a millennium).

class PythagoreanTriple(NamedTuple):
    a: int   # shorter leg
    b: int   # longer leg
    c: int   # hypotenuse

def generate_pythagorean_triple(p: int, q: int) -> PythagoreanTriple:
    """
    Parametric generation via p > q > 0.
    Old Babylonian scribes used a sexagesimal version of this method.
    a = p² - q², b = 2pq, c = p² + q²  (primitive when gcd(p,q)=1 and p-q odd).
    """
    return PythagoreanTriple(
        a = p * p - q * q,
        b = 2 * p * q,
        c = p * p + q * q,
    )


# ── Combinatory Equation Tablets ──────────────────────────────────────────────
# Paper's most striking finding: tablets with hundreds of complex equations in
# Sumerian (a dead language by the Old Babylonian period), numbered in sequence,
# using "elaborate combinatory methods" — possibly for exploring equation structure
# rather than solving individual problems.

@dataclass
class EquationTablet:
    """
    Paper: 'Some of the equations are so complex that one wonders if they were
    made in order to be solved.' Written in Sumerian on sequences of numbered tablets.
    """
    tablet_number: int            # position in the numbered sequence
    language: str                 # "Sumerian" (not Akkadian — marking high-register learned text)
    equations: list[str]          # symbolic representations (modern transcription)
    purpose: str                  # paper implies: exploring mathematical expression, not practical solving


# ── Historical Periodisation ──────────────────────────────────────────────────
# Paper traces three distinct mathematical eras in Mesopotamia.

class MesopotamianPeriod(Enum):
    OLD_BABYLONIAN  = "old_babylonian"   # early 2nd millennium BC — the main corpus
    GAP             = "gap"              # paper: "mathematical sources dry up" after OB period
    HELLENISTIC     = "hellenistic"      # 3rd century BC — linked to mathematical astronomy

@dataclass
class MathematicalEra:
    period: MesopotamianPeriod
    approx_date: str                     # rough date string
    institutional_context: str           # who produced and preserved the mathematics
    connection_to_astronomy: bool


HISTORICAL_ERAS: list[MathematicalEra] = [
    MathematicalEra(
        period=MesopotamianPeriod.OLD_BABYLONIAN,
        approx_date="~2000–1600 BC",
        institutional_context="scribal school communities",    # paper: "edubba" schools
        connection_to_astronomy=False,
    ),
    MathematicalEra(
        period=MesopotamianPeriod.GAP,
        approx_date="~1600–300 BC",
        institutional_context="unknown — very few sources",
        connection_to_astronomy=False,
    ),
    MathematicalEra(
        period=MesopotamianPeriod.HELLENISTIC,
        approx_date="~300 BC",
        institutional_context="great temple libraries; priest-astronomers of Babylon and Uruk",
        connection_to_astronomy=True,   # paper: "closely linked to mathematical astronomy"
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_spvn_sqrt2() -> None:
    # Verifies the YBC 7289 approximation of √2 in SPVN.
    approx = YBC_7289_SQRT2_APPROX.to_decimal(integer_places=1)
    import math
    assert abs(approx - math.sqrt(2)) < 1e-5   # accurate to ~6 significant figures


def test_example_regular_numbers() -> None:
    # Regular numbers have finite sexagesimal reciprocals; irregular ones do not.
    assert is_regular_sexagesimal(2)
    assert is_regular_sexagesimal(3)
    assert is_regular_sexagesimal(5)
    assert is_regular_sexagesimal(60)
    assert is_regular_sexagesimal(12)   # 2² × 3
    assert not is_regular_sexagesimal(7)
    assert not is_regular_sexagesimal(11)


def test_example_reciprocal_extraction() -> None:
    # 1/2 in sexagesimal is 0;30 (i.e., 30 × 60⁻¹).
    rec2 = sexagesimal_reciprocal(2)
    assert rec2.to_decimal(integer_places=1) == 0.5

    # 1/3 in sexagesimal is 0;20.
    rec3 = sexagesimal_reciprocal(3)
    assert abs(rec3.to_decimal(integer_places=1) - (1 / 3)) < 1e-9


def test_example_pythagorean_triple() -> None:
    # Standard 3-4-5 triple via p=2, q=1.
    triple = generate_pythagorean_triple(2, 1)
    assert triple == PythagoreanTriple(a=3, b=4, c=5)
    assert triple.a ** 2 + triple.b ** 2 == triple.c ** 2


def test_example_two_number_kinds() -> None:
    # Illustrates the paper's central distinction: metrological vs. sexagesimal.
    length = MetrologicalValue(magnitude=3.5, kind=MagnitudeKind.LENGTH, unit="cubit")
    abstract = SPVNNumber(digits=[3, 30])   # 3;30 in SPVN = 3.5 (one integer place)
    # The metrological value is tagged with a real-world magnitude;
    # the SPVN number is abstract — its magnitude must be recovered from context.
    assert length.kind == MagnitudeKind.LENGTH
    assert abstract.to_decimal(integer_places=1) == 3.5


def test_example_curriculum_levels() -> None:
    # The curriculum has exactly three levels; erudite content includes Pythagorean triples.
    assert len(OLD_BABYLONIAN_CURRICULUM) == 3
    erudite = OLD_BABYLONIAN_CURRICULUM[2]
    assert erudite.level == CurriculumLevel.ERUDITE
    assert any("Pythagorean" in c for c in erudite.content)


def test_example_historical_periodization() -> None:
    # Hellenistic era is the only one connected to astronomy.
    astronomy_eras = [e for e in HISTORICAL_ERAS if e.connection_to_astronomy]
    assert len(astronomy_eras) == 1
    assert astronomy_eras[0].period == MesopotamianPeriod.HELLENISTIC


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: cuneiform writing system — not a mathematical concept; would require a
#            full sign inventory; the paper treats it as background context only
# uncovered: Nippur tablet catalogue — the 300+ tablets are primary sources studied
#            by Proust but not described in detail in this short article
# uncovered: transmission to Greece / Arab world / India — paper flags this as
#            "a debated issue among historians" with no specific claims to model
# uncovered: Sumerian vs. Akkadian linguistic registers — paper notes the equation
#            tablets are in Sumerian (prestige language) but does not analyse the
#            linguistic content; would require cuneiform language data structures
# uncovered: Neugebauer's decipherment methodology — historical narrative, not
#            a mathematical algorithm; code would not add insight
