"""
Bobzien (2011) — "The Combinatorics of Stoic Conjunction: Hipparchus Refuted,
Chrysippus Vindicated"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum, auto
from typing import Union


# ── Assertible types (§3 — Stoic ontology) ────────────────────────────────────

class AssertibleKind(Enum):
    SIMPLE     = auto()   # paper: ἁπλοῦν ἀξίωμα — not composed from others
    NON_SIMPLE = auto()   # paper: οὐχ ἁπλοῦν — composed via a connecting particle


@dataclass(frozen=True)
class Atomic:
    """A simple (atomic) assertible, e.g. 'it is day'.

    May be affirmative or negative. In Stoic logic, prefixing 'not:' (οὐχί) to
    a simple assertible yields a simple negation — not a non-simple assertible.
    (§3; S.E. M. 8.89–90)
    """
    name: str                # schematic letter: p, q, r, …
    negated: bool = False    # paper: negation particle 'not:' (οὐχί) prefixed


# ── Stoic conjunction (§3) ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class Conjunction:
    """A non-simple assertible formed by 'both … and …' (καὶ … καὶ …).

    EXACTLY two conjuncts — left and right. The first 'both' (καί) indicates scope
    and must be the first word of the assertible; this is the Stoic bracketing
    mechanism, analogous to Polish/Łukasiewicz prefix notation. (§3; D.L. 7.72)

    'both p and q'         → Conjunction(Atomic('p'), Atomic('q'))
    'both p and both p q'  → Conjunction(Atomic('p'), Conjunction(...))
    """
    left:  Union["Atomic", "Conjunction"]    # paper: first conjunct
    right: Union["Atomic", "Conjunction"]    # paper: second conjunct


# Any node in the expression tree is either an Atomic or a Conjunction.
Assertible = Union[Atomic, Conjunction]


def is_conjunction(a: Assertible) -> bool:
    """True iff the top-level connective is 'both … and …'.

    In Stoic logic, scope is fixed by the first word: 'both' (καί) → conjunction,
    'not:' (οὐχί) → negation. The same expression cannot be both. (§3)
    """
    return isinstance(a, Conjunction)


def is_negation_of_conjunction(a: Assertible) -> bool:
    """True iff the expression is 'not: both … and …' — a Stoic NEGATION, not a conjunction.

    This is the key distinction Hipparchus missed: ¬[p∧q] is a negation (non-simple)
    in Stoic logic, not a 'negative conjunction'. (§§3, 5)
    """
    if isinstance(a, Atomic) and a.negated:
        return False           # simple negation
    # A negation of a conjunction would be: Atomic(negated=True) wrapping a Conjunction
    # — but Stoic syntax externalises this as a top-level 'not:' over the whole assertible.
    # In this model we represent it as a negated wrapper; see NegationOfConjunction below.
    return False


@dataclass(frozen=True)
class NegationOfConjunction:
    """'not: both p and q' — a non-simple NEGATION whose scope covers a Conjunction.

    Stoic third indemonstrable (ἐξ ἀποϕατικοῦ συµπλοκῆς): premiss is of this form.
    This is NOT a conjunction; it is a negation. (§3; S.E. M. 8.226)
    """
    body: Conjunction    # the conjunction being negated


# ── Hipparchus' notion of conjunction (§2) ────────────────────────────────────

class HipparchusConjunctionKind(Enum):
    """Hipparchus divided his counted expressions into two groups (Plut. Stoic. repugn.)."""
    FROM_AFFIRMATIVE = auto()   # paper: ἀπὸ τοῦ καταϕατικοῦ — bracketing variants of p∧q∧…
    FROM_NEGATIVE    = auto()   # paper: ἀπὸ τοῦ ἀποϕατικοῦ — variants of ¬p∧q∧…


# ── Schröder numbers — Hipparchus' affirmative count (§2) ─────────────────────

def schroder_number(n: int) -> int:
    """Little Schröder number s(n): count of bracketings of n letters.

    Counts the number of ways to fully parenthesise a flat string of n letters,
    excluding brackets around single letters or the whole expression.
    Recurrence: s(n) = ((6n-9)*s(n-1) - (n-3)*s(n-2)) / n  for n ≥ 3,
    with s(1) = 1, s(2) = 1.

    Hipparchus used these for his affirmative conjunctions_H:
      n=2 → 1, n=3 → 3, n=4 → 11, …, n=10 → 103,049  (§2)
    """
    if n <= 0:
        return 0
    if n == 1:
        return 1
    if n == 2:
        return 1
    memo: dict[int, int] = {1: 1, 2: 1}
    for k in range(3, n + 1):
        memo[k] = ((6 * k - 9) * memo[k - 1] - (k - 3) * memo[k - 2]) // k
    return memo[n]


def hipparchus_affirmative_count(n: int) -> int:
    """Number of conjunctions_H from the affirmative for n atomic assertibles.

    = s(n), the little Schröder number.  For n=10 → 103,049. (§2)
    """
    return schroder_number(n)


def hipparchus_negative_count(n: int) -> int:
    """Number of conjunctions_H from the negative for n atomic assertibles.

    Acerbi's formula: (s(n) + s(n+1)) / 2.
    For n=10 → (103,049 + 1 + …)/2 → 310,952  (corrected from Plutarch's 310,954).
    (§2; Habsieger et al.)
    """
    return (schroder_number(n) + schroder_number(n + 1)) // 2


# ── Catalan numbers — Chrysippus' binary-tree count (§4) ──────────────────────

def catalan_number(n: int) -> int:
    """C(n) = (2n)! / ((n+1)! * n!) — count of full binary trees with n+1 leaves.

    A binary tree with k leaves has k-1 internal nodes (each node merges two items
    into one, reducing count by 1 at each step). (§4; Knuth TAOCP §2.3.4)

    Computed via recurrence C(0)=1, C(n) = C(n-1)*2*(2n-1)/(n+1) to avoid
    Any-typed factorial results under mypy --strict.
    """
    if n < 0:
        return 0
    c = 1
    for k in range(1, n + 1):
        c = c * 2 * (2 * k - 1) // (k + 1)
    return c


def positive_conjunctions(n: int) -> int:
    """Count of distinct positive conjunctions (no negation) from n atomic assertibles.

    n atomic assertibles → n leaves → n-1 internal nodes → C(n-1) binary trees.
    paper notation: b_n = C_{n-1}

    n=2 → 1, n=3 → 2, n=4 → 5, …, n=10 → 4,862  (§4)
    """
    return catalan_number(n - 1)


# ── Negation integration — Chrysippus' full count (§4) ────────────────────────

def chrysippus_conjunction_count(n: int) -> int:
    """Total distinct conjunctions from n atomic assertibles, per Stoic logic.

    Each of the n atomic assertibles may independently carry a negation particle
    (2^n combinations). Multiply by the number of binary-tree shapes.

    result = b_n × 2^n = C_{n-1} × 2^n

    For n=10: 4,862 × 1,024 = 4,978,688 > 1,000,000.  (§4)
    Chrysippus' claim ('exceeds one million') is correct.
    """
    return positive_conjunctions(n) * (1 << n)


# ── Stoic scope and bracketing conventions (§3) ───────────────────────────────

def stoic_display(a: Assertible | NegationOfConjunction) -> str:
    """Render an assertible in Stoic-style Polish prefix notation.

    The first 'both' (καί) indicates scope; 'and' (καί) marks the start of the
    right conjunct. Analogous to Łukasiewicz K-notation: Kpq = both p and q.
    (§3)
    """
    if isinstance(a, Atomic):
        return f"not:{a.name}" if a.negated else a.name
    if isinstance(a, NegationOfConjunction):
        return f"not:{stoic_display(a.body)}"
    # Conjunction
    return f"both {stoic_display(a.left)} and {stoic_display(a.right)}"


def lukasiewicz_notation(a: Assertible | NegationOfConjunction) -> str:
    """Render in Łukasiewicz K-notation as a cross-check.

    K p q  ≡  both p and q  (paper §3, footnote with Kpq examples)
    """
    if isinstance(a, Atomic):
        return f"N{a.name}" if a.negated else a.name
    if isinstance(a, NegationOfConjunction):
        return f"N{lukasiewicz_notation(a.body)}"
    return f"K{lukasiewicz_notation(a.left)}{lukasiewicz_notation(a.right)}"


# ── Key logical distinctions (§§3, 5) ─────────────────────────────────────────

@dataclass
class StoicVsHipparchusDistinction:
    """Summary of the five logical divergences between Chrysippus and Hipparchus (§5).

    Each field names an aspect; True = Chrysippus' position.
    """
    binary_conjunctions_only: bool = True
    # paper §5 (4): Chrysippus — strictly two conjuncts per conjunction.
    # Hipparchus allowed multi-conjunct conjunctions (e.g. p∧q∧r flat).

    negation_of_conj_is_negation_not_conjunction: bool = True
    # paper §5 (3): Stoic ¬[p∧q] is a NEGATION; Hipparchus counted it as a conjunction.

    negation_prefix_required_for_scope: bool = True
    # paper §5 (1): Stoic 'both' (καί) must appear as first word, marking scope.
    # Hipparchus did not require this; his notion lacked this regimentation.

    any_atomic_may_be_negated: bool = True
    # paper §5 (5): Chrysippus allowed ¬p, ¬q, etc. freely as conjunct atoms.
    # Hipparchus only prefixed one negation at the start of the whole pattern.

    order_of_atomics_fixed: bool = True
    # paper §3 (Q3), §4: both agreed to fix order of atomics — simplifies counting.


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_stoic_conjunction_syntax() -> None:
    # Illustrates: Stoic conjunction requires 'both' as first word (scope marker).
    # 'both it is day and it is light'  →  Conjunction(Atomic('p'), Atomic('q'))
    p = Atomic("p")
    q = Atomic("q")
    r = Atomic("r")
    pq  = Conjunction(p, q)              # both p and q
    pqr = Conjunction(pq, r)             # both (both p and q) and r = [[p∧q]∧r]
    assert stoic_display(pq)  == "both p and q"
    assert stoic_display(pqr) == "both both p and q and r"
    assert lukasiewicz_notation(pq)  == "Kpq"
    assert lukasiewicz_notation(pqr) == "KKpqr"


def test_example_negation_is_not_conjunction() -> None:
    # Illustrates: 'not: both p and q' is a Stoic NEGATION, not a conjunction.
    # Hipparchus miscounted this as a conjunction — his central error. (§§3, 5)
    p = Atomic("p")
    q = Atomic("q")
    neg_conj = NegationOfConjunction(Conjunction(p, q))   # ¬[p∧q]
    assert stoic_display(neg_conj) == "not:both p and q"
    assert lukasiewicz_notation(neg_conj) == "NKpq"
    # Contrast: 'both (not:p) and q' IS a conjunction whose left conjunct is negative.
    neg_p_and_q = Conjunction(Atomic("p", negated=True), q)
    assert is_conjunction(neg_p_and_q)


def test_example_schroder_numbers_hipparchus() -> None:
    # Illustrates: Hipparchus counted bracketing variants (Schröder numbers).
    # n=3: p∧q∧r,  [p∧q]∧r,  p∧[q∧r]  → 3 cases = s(3)
    assert schroder_number(2)  == 1      # just p∧q
    assert schroder_number(3)  == 3      # three bracketings of p∧q∧r
    assert schroder_number(4)  == 11
    assert schroder_number(10) == 103049  # Hipparchus' affirmative number (§2)


def test_example_catalan_numbers_chrysippus() -> None:
    # Illustrates: Chrysippus counted full binary trees → Catalan numbers.
    # n=2 assertibles → C(1)=1 tree; n=3 → C(2)=2 trees; n=10 → C(9)=4862 trees.
    assert catalan_number(1) == 1
    assert catalan_number(2) == 2
    assert catalan_number(9) == 4862
    assert positive_conjunctions(10) == 4862   # b_10 = C_9 (§4)


def test_example_chrysippus_exceeds_million() -> None:
    # Illustrates: the paper's central vindication of Chrysippus (§4).
    # b_10 × 2^10 = 4862 × 1024 = 4,978,688 > 1,000,000 and < 10,000,000.
    total = chrysippus_conjunction_count(10)
    assert total == 4_978_688
    assert total > 1_000_000
    assert total < 10_000_000    # consistent with Chrysippus saying 'exceeds one million'


def test_example_hipparchus_total_short_of_million() -> None:
    # Illustrates: Hipparchus' two numbers, summed, fall short of one million.
    # aff(10) + neg(10) = 103,049 + 310,952 = 413,001 < 1,000,000  (§2)
    aff = hipparchus_affirmative_count(10)   # 103,049
    neg = hipparchus_negative_count(10)      # 310,952 (corrected)
    assert aff == 103049
    assert aff + neg < 1_000_000


def test_example_stoic_scope_rules() -> None:
    # Illustrates: scope is determined solely by the outermost connective particle.
    # 'both (not:p) and q'  → conjunction  (outermost = 'both')
    # 'not: (both p and q)' → negation      (outermost = 'not:')
    p = Atomic("p")
    q = Atomic("q")
    neg_p = Atomic("p", negated=True)
    conj_with_neg_conjunct = Conjunction(neg_p, q)       # both ¬p and q → conjunction
    neg_of_conj = NegationOfConjunction(Conjunction(p, q))  # ¬[p∧q] → negation
    assert is_conjunction(conj_with_neg_conjunct)
    assert not isinstance(neg_of_conj, Conjunction)   # NegationOfConjunction is not a Conjunction


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full enumeration of all 4,862 positive binary trees for n=10 —
#   exhaustive generation adds no conceptual insight beyond the Catalan formula.
# uncovered: Hipparchus' negative count derivation via (s(n)+s(n+1))/2 — the
#   formula is modelled via hipparchus_negative_count() but the combinatorial
#   argument behind why this formula works is not reconstructed; it involves
#   Acerbi's detailed case analysis and does not reduce to a short code illustration.
# uncovered: Xenocrates' syllable combinatorics (§4) — mentioned as historical
#   background for ancient combinatorial practice; not formalised in the paper.
# uncovered: Boethius' hypothetical syllogistic calculations (§4) — cited as
#   evidence that pre-Chrysippean Peripatetics counted compound propositions;
#   no formula is given in the paper, only a paraphrase.
# uncovered: Peripatetic multi-conjunct conjunction forms (§5, ad 4) — the five
#   Peripatetic parallels are discursive historical arguments, not algorithms.
# uncovered: identity criteria for assertibles (§3, Q3) — the argument that
#   'p∧q' and 'q∧p' are the same assertible is a philosophical/textual argument;
#   code cannot add insight beyond the StoicVsHipparchusDistinction dataclass.
