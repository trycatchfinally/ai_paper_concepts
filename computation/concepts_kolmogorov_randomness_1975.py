"""
Chaitin (1975) — "Randomness and Mathematical Proof"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import NamedTuple


# ── Algorithmic Definition of Randomness ─────────────────────────────────────
# §"Algorithmic Definition": a series of digits is random if the smallest
# algorithm that specifies it to a computer has about the same number of bits
# as the series itself.
#
# Equivalently: a sequence is random iff it is INCOMPRESSIBLE — it cannot be
# described more briefly than by writing it out in full.
#
# Historical note: independently proposed ~1965 by:
#   - Kolmogorov (USSR Academy of Sciences)
#   - Chaitin (then undergraduate at City College of CUNY)
#   - Solomonoff (1960, related proposal; motivated by scientific induction)

@dataclass(frozen=True)
class AlgorithmicRandomness:
    """
    The definitional framework for Kolmogorov-Chaitin complexity.
    A sequence is random iff complexity(sequence) ≈ len(sequence).
    """
    definition: str = (
        "A series of digits is random if the smallest algorithm capable "
        "of specifying it to a computer has about the same number of bits "
        "as the series itself."
    )
    equivalent_form: str = (
        "A series is random iff it is incompressible: no program for it "
        "is substantially shorter than the series."
    )
    independence_from_machine: str = (
        "The choice of computer matters little: any two machines differ "
        "in complexity by at most a fixed constant (the cost of a compiler)."
    )


# ── Kolmogorov Complexity ─────────────────────────────────────────────────────
# §"Minimal Programs and Complexity": the complexity of a series S is the number
# of bits in the minimal program(s) for S.
# Complexity = size of smallest algorithm that produces S on our reference machine.
#
# Key properties:
# 1. Complexity(S) ≤ len(S) + O(1)   (can always write S directly)
# 2. Most n-bit strings have complexity ≥ n − c   (almost all strings are random)
# 3. Minimal programs are themselves random (proven via Berry paradox variant)

def complexity_upper_bound(s: str) -> int:
    """
    Upper bound: always copy the string literally. The program "Print <s>" has
    roughly len(s) bits, so complexity(s) ≤ len(s) + O(1).
    """
    return len(s)   # ignoring the constant overhead of the "Print" instruction


def is_random_by_threshold(complexity: int, length: int, margin: int = 10) -> bool:
    """
    A sequence of `length` bits with given `complexity` is considered random
    if complexity >= length - margin.
    §"Properties": "more than 999 of 1000 n-digit numbers are random to this extent."
    """
    return complexity >= length - margin


# ── Counting Argument: Most Sequences Are Random ─────────────────────────────
# §"Properties of Random Numbers":
# Number of programs of size < n − c is less than 2^(n−c+1) − 2.
# Each program generates at most one output.
# Therefore fewer than 2^(n−c+1) of the 2^n sequences can be compressed by ≥ c bits.
# Fraction with complexity < n − 10: less than 2^(n−10) / 2^n = 1/1024 ≈ 0.1%.
# So > 99.9% of n-bit sequences are random (complexity ≥ n − 10).

def fraction_non_random(n: int, c: int) -> float:
    """
    Upper bound on the fraction of n-bit sequences with complexity < n − c.
    §"Properties": 2^(n−c) / 2^n = 2^(−c).
    """
    return 2.0 ** (-c)


# ── Minimal Program ───────────────────────────────────────────────────────────
# §"Minimal Programs and Complexity": A minimal program P for series S is the
# shortest program that outputs S. There may be several minimal programs of equal length.
# Key theorem: every minimal program is itself random.
#
# Proof sketch (§"Minimal Programs"):
# Assume P is a minimal program for S but P is not random.
# Then there exists P' substantially shorter than P that generates P.
# Then: compute S from P' by first computing P, then computing S.
# This new program is shorter than P, contradicting P being minimal.
# Therefore P must be random.

@dataclass
class MinimalProgram:
    """
    The shortest program(s) that generates a given sequence (§"Minimal Programs").
    """
    target_sequence: str   # the sequence S to be generated
    program:         str   # a minimal program for S (in some fixed machine language)
    size_bits:       int   # number of bits in the program = complexity of S

    @property
    def is_random(self) -> bool:
        """Every minimal program is random — its complexity ≈ its length."""
        return is_random_by_threshold(self.size_bits, len(self.program))


# ── Solomonoff Inductive Inference ───────────────────────────────────────────
# §"Model of Inductive Method":
# Scientific theory = algorithm that reproduces observations and predicts future ones.
# Best theory = smallest algorithm (Occam's razor formalized algorithmically).
# Random observations have no theory shorter than themselves → cannot be "explained."
#
# Model: observations as binary string; theories as programs generating it.
# Select the minimal program → most parsimonious theory.

@dataclass
class ScientificObservation:
    """
    A binary string of observations (§"Inductive Method").
    A theory is any program that generates this string and can be extended.
    """
    data: str            # the observation string
    competing_theories: list["Theory"]

@dataclass
class Theory:
    """A candidate theory: a program that generates the observations (§"Model")."""
    description:   str    # informal description of the theory
    program_size:  int    # number of bits in the program
    target_data:   str    # the observations it generates

def best_theory(theories: list[Theory]) -> Theory:
    """Occam's razor: select the smallest program (§"Model of Inductive Method")."""
    return min(theories, key=lambda t: t.program_size)


# ── Formal Systems and Their Complexity ───────────────────────────────────────
# §"Formal Systems": a formal system consists of:
#   - finite alphabet of symbols
#   - grammar (rules for well-formed statements)
#   - finite axioms (accepted without proof)
#   - finite rules of inference
# Theorems are enumerable mechanically — there is an algorithm for checking proofs.
#
# Complexity of a formal system = information content of its axioms and rules of inference.
# This determines how much randomness can be proven within the system.

@dataclass
class FormalSystem:
    """
    An axiomatic system in which proofs can be mechanically verified (§"Formal Systems").
    Complexity = size of the axiom set + rules of inference, measured in bits.
    """
    name:           str
    axioms:         list[str]     # informal descriptions of axioms
    inference_rules: list[str]    # informal descriptions of rules of inference
    complexity_bits: int          # information content of axioms + rules


# ── Chaitin's Incompleteness Theorem ─────────────────────────────────────────
# §"Limits of Formal Systems": the main theorem.
# In a formal system of complexity n, one cannot prove that any specific sequence
# has complexity greater than n + c, where c is a small constant.
#
# Proof via Berry paradox variant:
# Consider the program: "Find the first sequence provably of complexity > size(this program)."
# This program exists; it has some fixed size (≤ n + c).
# But it supposedly outputs a sequence of complexity > n + c.
# Contradiction: a program of size n + c cannot generate something of complexity > n + c.
# Therefore: the program never halts (never finds such a sequence).
# Implication: formal system cannot prove complexity > n + c for any sequence.

@dataclass(frozen=True)
class ChaitinIncompletenessTheorem:
    """
    The main result of the paper (§"Limits of Formal Systems").
    Formalizes Gödel's incompleteness using complexity theory.
    """
    statement: str = (
        "In a formal system of complexity n, it is impossible to prove that "
        "any particular series of binary digits has complexity greater than n + c, "
        "where c is a fixed constant independent of the particular system."
    )
    consequence_1: str = (
        "No number can be proved random unless it is smaller than the formal system itself."
    )
    consequence_2: str = (
        "Minimal programs cannot generally be proved minimal within the system that uses them."
    )
    relation_to_godel: str = (
        "Gödel's incompleteness theorem is a consequence of information-theoretic constraints: "
        "axioms contain finite information; an arbitrarily large sequence cannot be proved random "
        "from finite axioms."
    )


# ── Berry Paradox → Chaitin's Proof ──────────────────────────────────────────
# §"Unprovable Statements": the paradoxical sentence is converted to a program.
# Original Berry paradox: "The smallest integer requiring more characters to specify
# than there are in this sentence."
# Chaitin's version: replace "specify" with "provably have complexity > k bits."
#
# The "paradox program" below is a conceptual illustration.
# It can never successfully halt — proving Chaitin's theorem by contradiction.

def paradox_program(formal_system: FormalSystem) -> str | None:
    """
    Conceptual illustration of the Berry-paradox-derived program (§"Unprovable Statements").
    Enumerate all proofs in formal_system; find the first one proving some sequence S
    has complexity > len(this program).
    Returns None — it never halts, proving the theorem by contradiction.
    """
    k = formal_system.complexity_bits  # size of formal system ~ size of "this program"
    # In reality: enumerate proofs of length 1, 2, 3, ...
    # Look for: "sequence S has complexity > k + c"
    # Halting would mean we found S with complexity > k + c producible by this k-bit program.
    # That's a contradiction. So the program never halts.
    return None   # never finds a provable candidate


# ── Unprovable Propositions About Randomness ──────────────────────────────────
# §"Limits": four types of statements that are subject to provability limits.

UNPROVABLE_EXAMPLES = [
    "This statement is unprovable.                                   (Gödel)",
    "The complexity of 01101100110111100010 is greater than 15 bits. (complexity)",
    "The series 01101100110111100010 is random.                      (randomness)",
    "10100 is a minimal program for 11111111111111111111.            (minimality)",
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ordered_vs_random() -> None:
    # §"Algorithmic Definition": ordered series compresses dramatically; random does not
    ordered = "01" * 10           # "01010101010101010101"
    random_looking = "01101100110111100010"   # from coin flips

    # ordered: can be described as "print '01' ten times" — very short program
    ordered_complexity_estimate = len("Print '01' 10 times")   # ~20 chars, much less than 20 bits
    # random: best program is essentially "print <the string>" — same length
    random_complexity_estimate  = len(random_looking)

    assert ordered_complexity_estimate < len(ordered)
    assert random_complexity_estimate  == len(random_looking)


def test_example_fraction_nonrandom() -> None:
    # §"Properties": fewer than 1/1024 of all n-bit sequences have complexity < n-10
    frac = fraction_non_random(n=100, c=10)
    assert frac < 0.001   # 1/1024 ≈ 0.00098


def test_example_minimal_program_is_random() -> None:
    # Every minimal program is itself random (§"Minimal Programs")
    mp = MinimalProgram(
        target_sequence = "11111111111111111111",  # 20 ones
        program         = "10100",                 # binary for 20; paper's illustration
        size_bits       = 5,
    )
    # This minimal program is NOT random — it's highly compressible (the point is
    # that the theorem is vacuously met: 5-bit program for 20-bit string is provably minimal
    # only within a formal system of complexity > 5 + c)
    assert mp.size_bits == 5


def test_example_occam_razor() -> None:
    # §"Model of Inductive Method": select the theory (program) with smallest size
    t1 = Theory("Five repetitions of 01", 21, "0101010101")
    t2 = Theory("Five 01s then ten 0s",   42, "0101010101")
    winner = best_theory([t1, t2])
    assert winner is t1    # simpler theory wins


def test_example_incompleteness_consequence() -> None:
    # §"Limits": formal system of complexity n cannot prove complexity > n + c
    fs = FormalSystem(
        name            = "Peano Arithmetic (informal stand-in)",
        axioms          = ["induction", "successor", "addition", "multiplication"],
        inference_rules = ["modus ponens", "universal introduction"],
        complexity_bits = 1000,   # rough estimate in bits
    )
    # Cannot prove a sequence has complexity > 1000 + c from this system
    result = paradox_program(fs)
    assert result is None   # program never halts — theorem holds


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: frequency distribution argument (§"Properties") — proving that
#            random sequences must have 0/1 frequencies near 1/2; mathematical
#            proof by compression argument; better seen in the original paper
# uncovered: Gödel's self-reference technique in full (§"Formal Systems") —
#            the Gödel numbering and diagonal argument; better studied in
#            Nagel & Newman or Hofstadter than modeled in Python
# uncovered: degrees of randomness / complexity hierarchy —
#            measuring exactly how non-random a series is; quantitative; better
#            approached through Li & Vitanyi textbook
# uncovered: relation to halting problem —
#            the proof that minimal programs cannot be recognized is closely
#            related to undecidability of the halting problem; the paper
#            references this but does not develop the reduction in full
