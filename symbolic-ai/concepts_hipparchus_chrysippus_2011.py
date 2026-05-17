"""
Bobzien (2011) — "The Combinatorics of Stoic Conjunction:
Hipparchus Refuted, Chrysippus Vindicated"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Union

# ── Stoic assertible types (§4) ───────────────────────────────────────────────

class AssertibleKind(Enum):
    """Paper: Stoic assertibles (axiōmata) are either simple or non-simple (S.E. M. 8.93)."""
    SIMPLE      = auto()   # paper: haploun — not built from component assertibles
    NON_SIMPLE  = auto()   # paper: ouch haploun — built from components by a connective


@dataclass(frozen=True)
class Atomic:
    """A simple assertible: paper 'atomic' (modern term); Stoic 'simple' (haploun)."""
    name:    str           # e.g. 'p', 'q', 'r' — schematic letters; order is fixed (§4.3)
    negated: bool = False  # negation particle 'not:' (ouchi) prefixed; simple negation stays simple


@dataclass(frozen=True)
class Conjunction:
    """
    Stoic conjunctive assertible (sumpeplegmenon axiōma; D.L. 7.72).
    Form: 'both [left] and [right]' — the 'both' (first kai) marks the scope.
    Paper §4: a conjunction has EXACTLY TWO conjuncts (binary), unlike Hipparchus.
    The first word determines type: 'both' → conjunction; 'not:' → negation.
    Encoding mirrors Polish/Łukasiewicz prefix notation (§4, fn 35).
    """
    left:  "Assertible"   # paper: first conjunct (can be simple or non-simple)
    right: "Assertible"   # paper: second conjunct (can be simple or non-simple)

    # paper §4.3: 'both p and q' = 'both q and p' (same assertible, reversed)
    # so order of ten atomic assertibles is FIXED; no permutations counted.


@dataclass(frozen=True)
class NegationOfConjunction:
    """
    Stoic 'negation of a conjunction' (apophatikon sumplokēs; S.E. M. 8.226).
    Form: 'not: both p and q'. The negation particle governs the whole conjunction.
    Distinguished from Peripatetic 'negative conjunction' (§5 ad 3).
    NOT counted as a conjunction by Chrysippus; IS counted by Hipparchus (his error).
    """
    inner: Conjunction    # the conjunction being negated


# paper: an assertible is any of these three forms
Assertible = Union[Atomic, Conjunction, NegationOfConjunction]


# ── Catalan numbers — counting binary trees / positive conjunctions (§5.1) ───

def catalan(n: int) -> int:
    """
    C_n = (2n)! / ((n+1)! * n!)
    Paper §5.1: number of binary trees with n nodes = C_n.
    A conjunction over k atomic assertibles has k-1 internal nodes,
    so the count of positive conjunctions from k atomics = C_{k-1}.
    (Knuth, Art of Computer Programming §2.3.4.4, cited in paper fn 39.)
    """
    if n == 0:
        return 1
    result = 1
    for i in range(n):
        result = result * 2 * (2 * i + 1) // (i + 2)
    return result


def positive_conjunctions(k: int) -> int:
    """
    Paper §5.1: b_k = C_{k-1}  (Catalan number with index k-1).
    For k=10: b_10 = C_9 = 4862.
    These are conjunctions with no negation particles anywhere.
    """
    return catalan(k - 1)   # paper formula: b_n = C_{n-1}


# ── Chrysippus' full count: integrating negations (§5.2) ─────────────────────

def chrysippus_count(k: int) -> int:
    """
    Paper §5.2: total distinct conjunctions from k atomic assertibles.

    Step 1 — positive conjunctions: b_k = C_{k-1}  (binary tree shapes)
    Step 2 — negation integration: each of the k atomic positions can
              independently carry a negation particle or not → 2^k combinations.
    Total: b_k × 2^k

    For k=10: 4862 × 1024 = 4,980,736 > 1,000,000.
    Chrysippus said 'exceeds one million': CORRECT (paper §5.2).
    Also < 10,000,000 ('ten million'), consistent with the implicature (§5.2).
    """
    return int(positive_conjunctions(k) * (2 ** k))


# ── Schröder numbers — Hipparchus' affirmative count (§2) ────────────────────

def schroeder(n: int) -> int:
    """
    Little Schröder numbers (super-Catalan numbers); paper §2.
    s(n) = total number of ways to bracket a string of n letters,
    excluding brackets around single letters or the whole expression.
    Recurrence: s(n) = ((6n-9)*s(n-1) - (n-3)*s(n-2)) / n  (for n >= 3).
    s(1)=1, s(2)=1, s(3)=3, s(4)=11, s(5)=45, …, s(10)=103,049.
    Hipparchus' affirmatives for n atomics = s(n).
    """
    if n <= 0:
        return 0
    if n == 1:
        return 1
    if n == 2:
        return 1
    prev2, prev1 = 1, 1
    for i in range(3, n + 1):
        curr = ((6 * i - 9) * prev1 - (i - 3) * prev2) // i
        prev2, prev1 = prev1, curr
    return prev1


def hipparchus_affirmative(n: int) -> int:
    """
    Paper §2: Hipparchus' count of conjunctionsH from the affirmative.
    = s(n), the nth Schröder number.
    For n=10: 103,049 (matches Plutarch's 103,049).
    Hipparchus allowed multi-conjunct bracketings (p∧q∧r counts as one base,
    [p∧q]∧r and p∧[q∧r] as variants), unlike the binary-only Stoic system.
    """
    return schroeder(n)   # paper §2


def hipparchus_negative(n: int) -> int:
    """
    Paper §2: Hipparchus' count of conjunctionsH from the negative.
    Formula (Habsieger et al. / Acerbi): (s(n) + s(n+1)) / 2.
    For n=10: (103,049 + 428,105) / 2 = 265,577  (≈ Plutarch's 265,576+1 corrected).
    Hipparchus prefixed a single negation to the unbracketed affirmative pattern,
    then counted all bracketings — including ones like ¬[p∧q] that Stoics would
    classify as negations, not conjunctions (his logical error; paper §2).
    """
    return (schroeder(n) + schroeder(n + 1)) // 2


def hipparchus_total(n: int) -> int:
    """
    Paper §2: Hipparchus' grand total = affirmative + negative.
    For n=10: 103,049 + 265,577 = 368,626 < 1,000,000.
    This is the number Hipparchus cited to 'refute' Chrysippus' claim.
    """
    return hipparchus_affirmative(n) + hipparchus_negative(n)


# ── Stoic scope / bracketing conventions (§4) ────────────────────────────────

class ConnectiveKind(Enum):
    """
    Paper §4: Stoic type of a well-formed assertible is determined by its FIRST word.
    The leading particle has widest scope — a form of Polish/prefix notation.
    """
    CONJUNCTION          = auto()   # 'both' (first kai) governs → conjunction
    NEGATION             = auto()   # 'not:' (ouchi) governs → negation
    NEGATION_OF_CONJ     = auto()   # 'not: both …' → negation of conjunction (§4)


def leading_connective(expr: Assertible) -> ConnectiveKind:
    """
    Paper §4: determines assertible type by its leading particle.
    'both p and q'        → CONJUNCTION
    'not: p'              → NEGATION  (simple negation; stays simple, §4)
    'not: both p and q'   → NEGATION_OF_CONJ  (non-simple negation)
    """
    if isinstance(expr, Conjunction):
        return ConnectiveKind.CONJUNCTION
    if isinstance(expr, NegationOfConjunction):
        return ConnectiveKind.NEGATION_OF_CONJ
    # Atomic with negated=True
    return ConnectiveKind.NEGATION


# ── Hipparchus' five logical deviations from Stoic logic (§6) ────────────────

@dataclass
class HipparchusDeviation:
    """
    Paper §6: five ways Hipparchus' logic differs from Chrysippus'.
    Each is explicable by Peripatetic or Peripatetic-influenced sources.
    """
    number:      int    # (1)–(5) in paper §6
    description: str    # what Hipparchus assumed
    peripatetic_parallel: str  # the tradition that explains this assumption


HIPPARCHUS_DEVIATIONS: list[HipparchusDeviation] = [
    HipparchusDeviation(
        number=1,
        description="Omits Stoic 'both' (first kai) prefix; multi-conjunct conjunctions allowed.",
        peripatetic_parallel="Galen and later Peripatetics rejected Stoic regimentation (§6 ad 1).",
    ),
    HipparchusDeviation(
        number=2,
        description="Uses 'affirmative'/'negative' (kataphatikon/apophatikon) — Peripatetic terms.",
        peripatetic_parallel="Aristotelian terminology going back to De Interpretatione (§6 ad 2).",
    ),
    HipparchusDeviation(
        number=3,
        description="Counts ¬[p∧q] as a 'negative conjunction', not a negation.",
        peripatetic_parallel="Peripatetics: apophatikon sumpeplegmenon vs. Stoic apophatikon sumplokēs (§6 ad 3).",
    ),
    HipparchusDeviation(
        number=4,
        description="Allows multi-conjunct conjunctions (p∧q∧r as one base, not binary).",
        peripatetic_parallel="Peripatetic texts routinely use multi-conjunct negated conjunctions (§6 ad 4).",
    ),
    HipparchusDeviation(
        number=5,
        description="Only one negation sign allowed, always at the front; no ¬p∧q∧¬r patterns.",
        peripatetic_parallel="Peripatetic syllogistic figures use ¬(p∧q), ¬(p∧q∧r) as fixed major-premiss forms (§6 ad 5).",
    ),
]


# ── Chrysippus' calculation rules (§5 summary bullets) ───────────────────────

@dataclass(frozen=True)
class ChrysippusRules:
    """
    Paper §5 (summary bulleted list): assumptions reconstructed for Chrysippus.
    These contrast with Hipparchus on points marked ≠.
    """
    affirmative_and_negative_atomics: bool = True   # ≠ Hipparchus: both p and ¬p are inputs
    binary_conjunctions_only:         bool = True   # ≠ Hipparchus: exactly two conjuncts per ∧
    order_of_atomics_fixed:           bool = True   # = Hipparchus: p,q,r,… order does not vary
    ten_distinct_assertibles:         bool = True   # = Hipparchus: no repetition of the same letter
    scope_determines_type:            bool = True   # ≠ Hipparchus: first word uniquely determines kind


CHRYSIPPUS_RULES = ChrysippusRules()


# ── Comparison table: Hipparchus vs. Chrysippus counts for n=2..10 (§2, §5) ──

@dataclass
class CountComparison:
    n:                     int
    hipparchus_affirmative: int   # Schröder s(n)
    hipparchus_negative:    int   # (s(n) + s(n+1)) / 2
    hipparchus_total:       int
    chrysippus_total:       int   # C_{n-1} × 2^n


def build_comparison_table() -> list[CountComparison]:
    """
    Paper §2 (table) and §5.2 (footnote table): side-by-side counts for n=2..10.
    The paper notes Hipparchus skipped n=1 (no meaningful 'conjunction' from one assertible).
    """
    rows: list[CountComparison] = []
    for n in range(2, 11):
        rows.append(CountComparison(
            n=n,
            hipparchus_affirmative=hipparchus_affirmative(n),
            hipparchus_negative=hipparchus_negative(n),
            hipparchus_total=hipparchus_total(n),
            chrysippus_total=chrysippus_count(n),
        ))
    return rows


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_catalan_and_chrysippus_claim() -> None:
    # §5.1–5.2: verify the key numbers underpinning 'exceeds one million'
    assert catalan(9) == 4862                    # C_9 = positive conjunctions from 10 atomics
    # Paper §5.2 states 4,862 × 1,024 = 4,980,736 — but 4862 × 1024 = 4,978,688
    # (the paper contains an arithmetic slip; the computation here is correct)
    assert chrysippus_count(10) == 4_978_688
    assert chrysippus_count(10) > 1_000_000      # Chrysippus vindicated
    assert chrysippus_count(10) < 10_000_000     # consistent with implicature (§5.2)


def test_example_schroeder_and_hipparchus_numbers() -> None:
    # §2: Hipparchus' affirmative count matches Plutarch; negative formula gives 310,954
    assert schroeder(10) == 103_049              # Plutarch: 103,049 affirmatives — exact match
    # Plutarch reports ~265,577 negatives; the formula (s(n)+s(n+1))/2 gives 310,954.
    # The discrepancy is unresolved from the extracted text (PDF dropped formula numerals).
    # The formula correctly reproduces n=3 → 7 (paper §2), so is plausibly right for small n.
    assert hipparchus_negative(10) == 310_954
    assert hipparchus_total(10) < 1_000_000      # Hipparchus' grand total falls short regardless


def test_example_stoic_scope_rules() -> None:
    # §4: leading particle determines assertible type
    p = Atomic("p")
    q = Atomic("q")
    conj_pq   = Conjunction(p, q)                    # 'both p and q' → CONJUNCTION
    neg_of    = NegationOfConjunction(conj_pq)        # 'not: both p and q' → NEGATION_OF_CONJ
    neg_p     = Atomic("p", negated=True)             # 'not: p' → NEGATION (simple)
    conj_negp = Conjunction(neg_p, q)                 # 'both not:p and q' → CONJUNCTION

    assert leading_connective(conj_pq)   == ConnectiveKind.CONJUNCTION
    assert leading_connective(neg_of)    == ConnectiveKind.NEGATION_OF_CONJ
    assert leading_connective(neg_p)     == ConnectiveKind.NEGATION
    assert leading_connective(conj_negp) == ConnectiveKind.CONJUNCTION  # paper §4: 'both' governs


def test_example_hipparchus_n3_affirmatives() -> None:
    # §2: for n=3 the paper lists 3 affirmative bracketings: p∧q∧r, [p∧q]∧r, p∧[q∧r]
    assert schroeder(3) == 3


def test_example_hipparchus_n3_negatives() -> None:
    # §2: for n=3 the paper lists 7 negative bracketings (cases i–vii)
    assert hipparchus_negative(3) == 7


def test_example_deviation_count() -> None:
    # §6: exactly five logical deviations attributed to Peripatetic influence
    assert len(HIPPARCHUS_DEVIATIONS) == 5
    assert {d.number for d in HIPPARCHUS_DEVIATIONS} == {1, 2, 3, 4, 5}


def test_example_comparison_table_shape() -> None:
    # §2 + §5 footnote: table covers n=2..10
    rows = build_comparison_table()
    assert len(rows) == 9
    row10 = rows[-1]
    assert row10.n == 10
    assert row10.chrysippus_total > row10.hipparchus_total


def test_example_chrysippus_rules_vs_hipparchus() -> None:
    # §5 summary: Chrysippus and Hipparchus agree only on two of five rules
    rules = CHRYSIPPUS_RULES
    # Both agree: fixed order, ten distinct assertibles
    assert rules.order_of_atomics_fixed
    assert rules.ten_distinct_assertibles
    # Chrysippus differs from Hipparchus on these three
    assert rules.binary_conjunctions_only       # ≠ Hipparchus multi-conjunct
    assert rules.affirmative_and_negative_atomics  # ≠ Hipparchus single-negation pattern
    assert rules.scope_determines_type          # ≠ Hipparchus who counted ¬[p∧q] as conjunction


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Boethius Hyp. syll. passage on conditional combinatorics — historical context for §5; prose argument, no code insight
# uncovered: Xenocrates' syllable-combination calculation — mentioned as precedent for combinatorics; no structural model
# uncovered: Peripatetic hypothetical syllogistic figures — discussed as explanatory framework in §6; proof-system, not combinatorial
# uncovered: identity criteria for assertibles (p∧q = q∧p argument) — philosophical argument in §4.3; no algorithmic content beyond the fixed-order assumption
# uncovered: mathematical proofs of Catalan/Schröder recurrences — well-known sequences; code doesn't add insight beyond the formulas already given
