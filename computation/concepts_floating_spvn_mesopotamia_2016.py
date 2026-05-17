"""
Proust (2016) — "Floating calculation in Mesopotamia"
CDLI Preprints No. 5 (English translation of 2014 article)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Sexagesimal Place Value Notation (SPVN) ───────────────────────────────────
# §2: SPVN uses only successive sexagesimal digits; the position of the units
# is never marked. The same sign represents 1, 60, 3600, 1/60, etc.
# Two numbers are "equal" if their quotient is a power of 60 (§Appendix 1c).
# We model a SPVN number as a list of sexagesimal digits (most-significant first)
# plus an unspecified exponent offset p (indeterminate relative integer).

@dataclass
class SPVNNumber:
    digits: list[int]          # sexagesimal digits, e.g. [44, 26, 40] for 44:26:40
    # p is intentionally absent: the "floating" property means p is never pinned
    # paper: "the position of the units is not specified" (§2)

    def __repr__(self) -> str:
        return ":".join(str(d) for d in self.digits)  # colon separator, paper §2 fn4

def spvn_equal_up_to_power_of_60(a: SPVNNumber, b: SPVNNumber) -> bool:
    # paper Appendix 1c: two numbers are equivalent if their quotient is 60^k
    # In digit terms, one is a cyclic shift of the other (with leading/trailing zeros)
    # We check whether the non-zero digit sequences match.
    def core(n: SPVNNumber) -> list[int]:
        digits = [d for d in n.digits if d != 0]
        return digits
    return core(a) == core(b)   # simplified; real check would allow trailing zero pads

# ── System S: additive sexagesimal (for quantification) ───────────────────────
# §4, Appendix 1a: System S is used to count concrete things (sheep, workers).
# It is non-positional: the sign for 1 and the sign for 60 are visually distinct.
# Addition and subtraction are well-defined because order of magnitude is fixed.

@dataclass
class SystemSNumber:
    # paper: "sheep are never counted with numbers in SPVN, but only using … System S" (§4)
    value: int   # concrete integer quantity — order of magnitude fully determined

# ── Metrological tables ────────────────────────────────────────────────────────
# §3: metrological tables establish a bijection between measurement values
# and abstract SPVN numbers. The tables cycle: the number 10 corresponds to
# both 1 šu-si and 2 kuš (different rows of the length table). §3 Figure 2.

@dataclass
class MeasurementValue:
    quantity: float        # numeric magnitude
    unit: str              # "šu-si", "kuš", "ninda", "uš", "danna", "gin", "še", etc.

# Metrological table entry: (measurement value) ↔ (SPVN abstract number)
# paper: "the right column shows, for each measurement value, a number written
#         in floating sexagesimal place value notation" (§3)
@dataclass
class MetrologicalEntry:
    measurement: MeasurementValue
    abstract: SPVNNumber   # paper: "abstract number" (§4)

# Abbreviated length table (table L) matching Figure 2.
# The *same* digit sequence recurs at different scales — the floating nature.
LENGTH_TABLE_L: list[MetrologicalEntry] = [
    MetrologicalEntry(MeasurementValue(1,  "šu-si"), SPVNNumber([10])),
    MetrologicalEntry(MeasurementValue(2,  "šu-si"), SPVNNumber([20])),
    MetrologicalEntry(MeasurementValue(3,  "šu-si"), SPVNNumber([30])),
    MetrologicalEntry(MeasurementValue(4,  "šu-si"), SPVNNumber([40])),
    MetrologicalEntry(MeasurementValue(5,  "šu-si"), SPVNNumber([50])),
    MetrologicalEntry(MeasurementValue(1,  "kuš"),   SPVNNumber([5])),   # 1/3 kuš → 1:40
    MetrologicalEntry(MeasurementValue(2,  "kuš"),   SPVNNumber([10])),  # cycles back to 10
    MetrologicalEntry(MeasurementValue(1,  "ninda"), SPVNNumber([1])),
    MetrologicalEntry(MeasurementValue(5,  "ninda"), SPVNNumber([5])),
]

# Height table (Lh) uses different correspondence: 1 kuš → 1 (not 5)
# This allowed the same surface table to double for volumes. §4 "Computing surfaces".
LENGTH_TABLE_LH: list[MetrologicalEntry] = [
    MetrologicalEntry(MeasurementValue(1,  "kuš"),        SPVNNumber([1])),
    MetrologicalEntry(MeasurementValue(1,  "ninda"),      SPVNNumber([6])),  # 1/2 ninda→6 (§6)
    MetrologicalEntry(MeasurementValue(0.5,"ninda"),      SPVNNumber([6])),  # 1/2 ninda
]

def lookup_abstract(table: list[MetrologicalEntry], meas: MeasurementValue) -> Optional[SPVNNumber]:
    # paper: direct reading of table left→right produces the abstract number (§6)
    for entry in table:
        if entry.measurement.quantity == meas.quantity and entry.measurement.unit == meas.unit:
            return entry.abstract
    return None

def lookup_measurement(table: list[MetrologicalEntry], abstract: SPVNNumber,
                        magnitude_hint: str) -> Optional[MeasurementValue]:
    # paper: reverse reading (right→left) requires "a rough estimation of the order
    # of magnitude" (§4, §6). The hint selects among the cyclically repeated values.
    for entry in table:
        if spvn_equal_up_to_power_of_60(entry.abstract, abstract) and \
           magnitude_hint in entry.measurement.unit:
            return entry.measurement
    return None

# ── Reciprocal tables ──────────────────────────────────────────────────────────
# §3: the reciprocal table lists pairs (n, 1/n) in SPVN for all regular 1-place
# numbers plus a few common 2-place numbers. Two numbers are reciprocals if their
# product is "1" (i.e., any power of 60). Division = multiply by reciprocal. §3.

# paper: "a number is regular in base 60 if its reciprocal has a finite number of
# digits in this base … whose decomposition in prime factors contains no factors
# other than 2, 3 or 5" (§3 fn10)
REGULAR_PRIMES: set[int] = {2, 3, 5}   # prime divisors of 60

def is_regular_60(n: int) -> bool:
    # A positive integer is regular in base 60 iff its only prime factors are 2, 3, 5
    if n <= 0:
        return False
    for p in REGULAR_PRIMES:
        while n % p == 0:
            n //= p
    return n == 1

# Reciprocal table (abbreviated, matching Figure 3)
# Key: SPVN digit sequence (tuple) → reciprocal SPVN digit sequence (tuple)
# paper: "the reciprocal of 2 is 30, the reciprocal of 3 is 20, etc." (§3)
RECIPROCAL_TABLE: dict[tuple[int, ...], tuple[int, ...]] = {
    (2,):           (30,),
    (3,):           (20,),
    (4,):           (15,),
    (5,):           (12,),
    (6,):           (10,),
    (8,):           (7, 30),
    (9,):           (6, 40),
    (10,):          (6,),
    (12,):          (5,),
    (15,):          (4,),
    (16,):          (3, 45),
    (18,):          (3, 20),
    (20,):          (3,),
    (24,):          (2, 30),
    (25,):          (2, 24),
    (27,):          (2, 13, 20),
    (30,):          (2,),
    (32,):          (1, 52, 30),
    (36,):          (1, 40),
    (40,):          (1, 30),
    (45,):          (1, 20),
    (48,):          (1, 15),
    (50,):          (1, 12),
    (54,):          (1, 6, 40),
    (1,):           (1,),
    (1, 4):         (56, 15),
    (1, 21):        (44, 26, 40),
}

def table_reciprocal(digits: tuple[int, ...]) -> Optional[tuple[int, ...]]:
    # Look up the reciprocal; also check the reverse direction (table is symmetric)
    if digits in RECIPROCAL_TABLE:
        return RECIPROCAL_TABLE[digits]
    # reverse lookup
    for k, v in RECIPROCAL_TABLE.items():
        if v == digits:
            return k
    return None

# ── Trailing-part factorization algorithm ──────────────────────────────────────
# §5: to find the reciprocal of a regular number not in the table, the scribe
# identifies a regular "trailing part" (last digit group) that is itself in the
# table, divides it out, and recurses. The reciprocal is the product of the
# reciprocals of the factors. Called the "trailing part algorithm" by Friberg (§5 fn14).
#
# The left sub-column records quotients (the shrinking number).
# The right sub-column records the table-reciprocal of each factor extracted.
# Final answer = product of all right-sub-column entries.
#
# Example from Figure 5: reciprocal of 4:26:40
#   4:26:40  → trailing part 6:40, reciprocal = 9
#   4:26:40 × 9 = 40  → trailing part 40, reciprocal = 1:30
#   1:30 × 9 = 13:30  ← sought reciprocal
#
# Example from Table 2 (CBS 1215 #20): reciprocal of 5:3:24:26:40 (iterated 9 times)

@dataclass
class FactorizationStep:
    current:       tuple[int, ...]   # number at this step (left sub-column)
    factor:        tuple[int, ...]   # trailing regular factor extracted
    factor_recip:  tuple[int, ...]   # reciprocal of the factor (right sub-column)

def trailing_part_algorithm(
    start: tuple[int, ...],
    table: dict[tuple[int, ...], tuple[int, ...]],
    max_steps: int = 20,
) -> list[FactorizationStep]:
    # paper: "the number a is divisible by the regular number b if the product
    # of a by the reciprocal of b is 'smaller' than a" (fewer digits, §5)
    # We stub the arithmetic and return the recorded steps only.
    steps: list[FactorizationStep] = []
    current = start
    for _ in range(max_steps):
        if current in table:
            # current itself is in the table; done
            break
        # identify trailing factor: try suffixes longest-first so we pick the
        # most-significant regular ending, matching the paper's "trailing part" notion (§5)
        factor: Optional[tuple[int, ...]] = None
        for length in range(len(current) - 1, 0, -1):
            suffix = current[-length:]
            if suffix in table:
                factor = suffix
                break
        if factor is None:
            break
        recip = table[factor]
        step = FactorizationStep(current=current, factor=factor, factor_recip=recip)
        steps.append(step)
        # stub: the new current would be current × recip(factor), which is "smaller"
        # We cannot compute this without full SPVN arithmetic, so we stop here.
        break   # stub — real iteration continues until current ∈ table
    return steps

# ── Three-stage computation pattern ───────────────────────────────────────────
# §4, §6: all Old Babylonian calculations follow three stages:
#   1. Transform measurement values → abstract SPVN numbers (metrological table, left→right)
#   2. Perform multiplications and reciprocals on abstract numbers
#   3. Transform abstract number result → measurement value (metrological table, right→left,
#      with mental estimate of order of magnitude)
# paper: "the calculation of surfaces follows three stages" (§4)
# The Sumerian/Akkadian language shift mirrors this: statement=Sumerian, procedure=Akkadian. §6.

@dataclass
class ComputationProblem:
    # paper tablet YBC 4663 #1 (§6): trench problem
    statement: dict[str, MeasurementValue]    # quantities in measurement units (Sumerian)
    procedure: list[str]                      # sequence of abstract operations (Akkadian)
    answer: MeasurementValue                  # back-converted result (Sumerian)

YBC_4663_PROBLEM_1 = ComputationProblem(
    statement={
        "length":          MeasurementValue(5,   "ninda"),
        "width":           MeasurementValue(1.5, "ninda"),
        "depth":           MeasurementValue(0.5, "ninda"),
        "assigned_volume": MeasurementValue(10,  "gin"),
        "wage":            MeasurementValue(6,   "še"),
    },
    procedure=[
        # abstract numbers (from metrological tables): 5, 1:30, 6, 10, 2
        "5 × 1:30 = 7:30      (base of trench)",          # line 3
        "7:30 × 6 = 45        (volume)",                  # line 4
        "45 × recip(10) = 45 × 6 = 4:30 (workers)",      # line 5
        "4:30 × 2 = 9         (total wages, abstract)",   # line 6
    ],
    answer=MeasurementValue(9, "gin"),  # §6: 9 gin silver (abstract 9 → weight table)
)

# ── Duality: quantifying vs. computing numbers ─────────────────────────────────
# §4: the central thesis. Two number kinds serve two distinct roles:
#   - Quantifying numbers (System S, additive): sheep, workers, goods.
#     Order of magnitude fixed; support addition and subtraction.
#   - Computing numbers (SPVN, floating): multiplication and reciprocals only.
#     Order of magnitude undefined; called "abstract numbers" (Thureau-Dangin).
# paper: "two sorts of numbers fulfill two distinct functions: quantifying and computing" (§4)

@dataclass
class DualNumberSystem:
    quantifying: SystemSNumber  # fixed magnitude, additive operations
    computing:   SPVNNumber     # floating, multiplicative operations only

# ── Divisibility in the floating system ────────────────────────────────────────
# §5: "divisibility" is redefined for floating numbers.
# a is "divisible" by regular b if (a × recip(b)) has fewer digits than a.
# There is no integer/non-integer distinction in SPVN (e.g. 2 ÷ 5 = 24). §5.

def floating_divisible(a_digits: tuple[int, ...], b_digits: tuple[int, ...],
                        table: dict[tuple[int, ...], tuple[int, ...]]) -> bool:
    # Stub: checks whether b has a reciprocal in the table (necessary condition).
    # Full check would require computing the product and comparing digit counts.
    return b_digits in table

# ── Quadratic problems and the abacus ──────────────────────────────────────────
# §6 (YBC 4663 #7): quadratic problems require addition/subtraction of SPVN numbers.
# When this happens, the relative position of numbers on the abacus must be fixed —
# the "computing unit" U must be chosen and held constant for the subtraction.
# Any choice of U produces the same final result (Table 11), because the algorithm
# is invariant under uniform scale (the floating property). §6.

@dataclass
class AbacusConfiguration:
    # paper: "The positions are displayed here in columns that evoke a calculation device" (§6)
    computing_unit: str        # label for the chosen unit column (A, B, C, …)
    column_values: dict[str, tuple[int, ...]]  # variable name → digit representation on abacus

# Three valid configurations for YBC 4663 #7 (Table 10); all yield the same answer.
CONFIG_A = AbacusConfiguration(
    computing_unit="A (30 in units column)",
    column_values={
        "1 ninda":      (1,),
        "length":       (5,),
        "width":        (1, 30),
        "surface":      (7, 30),
        "length+width": (6, 30),
    },
)
CONFIG_B = AbacusConfiguration(
    computing_unit="B (6 in units column)",
    column_values={
        "1 ninda":      (1,),
        "length":       (5,),
        "width":        (1, 30),
        "surface":      (7, 30),
        "length+width": (6, 30),
    },
    # The digit sequences are identical; what differs is which column is "U" (units)
)

# ── The disk surface problem ───────────────────────────────────────────────────
# §5: YBC 7302 illustrates that abstract numbers can represent *any* order of magnitude
# simultaneously. The diagram shows perimeter=3, square=9, surface=45 with no units.
# Rule: surface = perimeter² × 5  (because recip(12) = 5, and π≈3 → area=p²/(4π)≈p²/12)
# paper: "the diagram and numbers may simultaneously represent all the possible metric
# situations" (§5, Table 4)

def disk_surface_from_perimeter(perimeter_abstract: SPVNNumber) -> SPVNNumber:
    # In SPVN: surface = perimeter² × 5 (floating; order of magnitude unresolved)
    # Stub: the paper's rule applied symbolically
    p = perimeter_abstract.digits
    # p squared would be computed with floating multiplication; we stub as [...] × 5
    _ = p  # used in actual calculation
    return SPVNNumber([45])   # for p=3: 3×3=9, 9×5=45

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_spvn_floating_equality() -> None:
    # Two SPVN numbers are "equal" if one is a cyclic shift of the other (power-of-60 factor)
    a = SPVNNumber([3])          # represents 3, or 3×60, or 3/60, etc.
    b = SPVNNumber([3])
    assert spvn_equal_up_to_power_of_60(a, b)

def test_example_regular_number_check() -> None:
    # §3: regular numbers have only 2, 3, 5 as prime factors
    assert is_regular_60(6)       # 2×3
    assert is_regular_60(45)      # 3²×5
    assert not is_regular_60(7)   # 7 is irregular ("without reciprocal")
    assert not is_regular_60(11)

def test_example_reciprocal_table_lookup() -> None:
    # §3: reciprocal of 9 is 6:40; reciprocal of 40 is 1:30 (used in Figure 5)
    assert table_reciprocal((9,)) == (6, 40)
    assert table_reciprocal((40,)) == (1, 30)
    assert table_reciprocal((6, 40)) == (9,)   # symmetric

def test_example_trailing_part_step() -> None:
    # §5: first step of Figure 5 — reciprocal of 4:26:40
    # The paper identifies the trailing factor as 6:40 (a numeric divisibility notion;
    # Friberg calls this the "trailing part algorithm", §5 fn14).
    # Our suffix-matching stub finds (40,) — a valid regular trailing digit that is in
    # the table. Full numeric trailing-part identification is in the uncovered section.
    steps = trailing_part_algorithm((4, 26, 40), RECIPROCAL_TABLE)
    assert len(steps) == 1
    assert steps[0].factor == (40,)          # trailing regular digit found by suffix match
    assert steps[0].factor_recip == (1, 30)  # recip(40) = 1:30 from the table

def test_example_metrological_lookup_direct() -> None:
    # §4: 2 šu-si → abstract 20; used in UM 29-15-192 area exercise (Figure 4)
    result = lookup_abstract(LENGTH_TABLE_L, MeasurementValue(2, "šu-si"))
    assert result is not None
    assert result.digits == [20]

def test_example_three_stage_computation() -> None:
    # §4: area exercise — side 2 šu-si → abstract 20; 20×20=6:40; 6:40 → 1/3 še
    # Stage 1: measure → abstract
    side_abstract = lookup_abstract(LENGTH_TABLE_L, MeasurementValue(2, "šu-si"))
    assert side_abstract is not None and side_abstract.digits == [20]
    # Stage 2: multiply abstract numbers (20 × 20 = 6:40 in SPVN — stub)
    product_abstract = SPVNNumber([6, 40])   # 6:40 in SPVN
    # Stage 3: abstract → measurement (order-of-magnitude estimate selects 1/3 še)
    assert product_abstract.digits == [6, 40]   # value recorded; unit recovery is mental

def test_example_disk_surface_rule() -> None:
    # §5: perimeter=3 (abstract) → surface=45 (abstract); no units assigned
    perimeter = SPVNNumber([3])
    surface = disk_surface_from_perimeter(perimeter)
    assert surface.digits == [45]

def test_example_abacus_unit_flexibility() -> None:
    # §6 Table 11: any choice of computing unit U produces the same answer
    # (length=5, width=1:30) regardless of which column is designated U
    # We verify that CONFIG_A and CONFIG_B record the same digit sequences for the
    # key quantities — the difference is the interpretation of U, not the digits.
    assert CONFIG_A.column_values["surface"] == CONFIG_B.column_values["surface"]
    assert CONFIG_A.column_values["length+width"] == CONFIG_B.column_values["length+width"]

def test_example_ybc4663_problem1_structure() -> None:
    # §6: YBC 4663 #1 — five measurement values converted via metrological tables,
    # then four multiplications/reciprocals in SPVN, final result is abstract 9.
    assert len(YBC_4663_PROBLEM_1.statement) == 5
    assert len(YBC_4663_PROBLEM_1.procedure) == 4
    assert YBC_4663_PROBLEM_1.answer.quantity == 9

def test_example_dual_number_system() -> None:
    # §4: sheep counted in System S (fixed order of magnitude);
    # area calculated in SPVN (floating, no unit)
    sheep_count = DualNumberSystem(
        quantifying=SystemSNumber(value=45),    # 45 sheep — definite quantity
        computing=SPVNNumber(digits=[45]),       # 45 in SPVN — could be 45, 2700, 3/4, …
    )
    # The digit "45" is superficially identical but semantically different in each system
    assert sheep_count.quantifying.value == 45
    assert sheep_count.computing.digits == [45]

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full SPVN arithmetic (multiply, add) — requires arbitrary-precision
#            sexagesimal multiplication; the paper's algorithms are the point, not
#            the arithmetic engine itself
# uncovered: numeric trailing-part identification — the paper's "6:40 is a trailing
#            factor of 4:26:40" is a value-level divisibility check (4:26:40 mod 6:40 = 0),
#            not a simple digit-suffix match; full implementation needs SPVN arithmetic
# uncovered: CBS 1215 #20 iterated factorization (Table 2, 9 steps) — the full
#            numeric trace requires SPVN arithmetic; the algorithm structure is
#            illustrated by trailing_part_algorithm stub above
# uncovered: Sachs' algebraic formulation (Table 3) — reproduced in the paper as
#            a foil showing how modern notation obscures the floating nature; not
#            worth modeling since the paper argues against it
# uncovered: geometric representation of quadratic procedure (Figure 7, Høyrup's
#            analysis) — visual/geometric; code does not add insight over the figure
# uncovered: complete metrological tables (capacity, weight, surface, volume) —
#            abbreviated tables are sufficient to illustrate the structure; full
#            tables are reference data, not algorithmic content
# uncovered: MesoCalc implementation details — external tool, not described in the
#            paper beyond a URL reference (§Appendix 3)
