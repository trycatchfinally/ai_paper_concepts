"""
Reddy (2010) — "Fuzzy Modeling and Natural Language Processing for Panini's Sanskrit Grammar"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

# ── Panini's grammar background ───────────────────────────────────────────────

PANINI_RULE_COUNT = 4000         # approximately 4000 sutras (rules) for Sanskrit; §1, §3
PANINI_CENTURY    = "5th-6th BC" # traditional dating; §1
SYADVADA_COUNT    = 7            # number of possibilities in the Syadvada set; §3


# ── Fuzzy set fundamentals ────────────────────────────────────────────────────

@dataclass
class FuzzySet:
    """
    Fuzzy set A on universe X characterised by membership function μ_A(x) ∈ [0,1]; §2.
    Zadeh (1965) introduced fuzzy sets to model imprecise, inconsistent, inexact info.
    """
    name:      str
    domain:    str  # universe of discourse X

    @staticmethod
    def membership(value: float) -> float:
        """μ_A(x): maps x to [0,1]; exact function is domain-specific."""
        return 0.0


# Scalar example from §2: "Tall" as a fuzzy set
TALL_EXAMPLE = {
    "x1": 0.56,
    "x2": 0.60,
    "x3": 0.65,
    "x4": 0.67,
    "x5": 0.69,
}


def fuzzy_and(mu_a: float, mu_b: float) -> float:
    """AΛB = min{μ_A(x), μ_B(x)}  — disjunction in Zadeh notation; §2."""
    return min(mu_a, mu_b)

def fuzzy_or(mu_a: float, mu_b: float) -> float:
    """AVB = max{μ_A(x), μ_B(x)}  — conjunction in Zadeh notation; §2."""
    return max(mu_a, mu_b)

def fuzzy_not(mu_a: float) -> float:
    """A' = 1 - μ_A(x)  — negation; §2."""
    return 1.0 - mu_a

def fuzzy_implication(mu_a: float, mu_b: float) -> float:
    """A→B = max{1 - μ_A(x), μ_B(x)}; §2."""
    return max(1.0 - mu_a, mu_b)


def concentration(mu_a: float) -> float:
    """
    'Very' / 'most' modifier — square operator: μ_very_A(x) = μ_A(x)²; §2.
    Reduces the membership grade, concentrating the set.
    """
    return mu_a ** 2

def diffusion(mu_a: float) -> float:
    """
    'More or less' modifier — square-root operator: μ_more_or_less_A(x) = μ_A(x)^(1/2); §2.
    Raises the membership grade, diffusing the set.
    """
    return math.sqrt(mu_a)


# ── Fuzzy inference rules ─────────────────────────────────────────────────────

class FuzzyRule(NamedTuple):
    """
    Modus-ponens-style fuzzy inference rule; §2.
    The paper enumerates R1-R5 (and more) as the basis for reasoning about Sanskrit.
    """
    name:       str
    premises:   tuple[str, ...]
    conclusion: str


# Selected rules from §2:
FUZZY_RULES: list[FuzzyRule] = [
    FuzzyRule("R1", ("x is A", "x and y are B"),    "y is AΛB"),
    FuzzyRule("R2", ("x is A", "x or y is B"),      "y is AVB"),
    FuzzyRule("R3", ("x and y are A", "y and z are B"), "y and z are B"),
    FuzzyRule("R4", ("x or y are A",  "y or z are B"),  "x or z are B"),
    FuzzyRule("R5", ("x is A", "if x is A then y is B"), "y is A ∘ (A→B)"),
]


# ── Syadvada: Panini's seven-valued logic ─────────────────────────────────────

@dataclass
class SyadvadaRule:
    """
    The Syadvada (Jaina) set of seven epistemic possibilities used in Sanskrit grammar; §3.
    Each rule has a Sanskrit name and fuzzy membership representation.
    Uncertainty is encoded as partial membership rather than Boolean true/false.
    """
    index:       int
    sanskrit:    str
    description: str
    fuzzy_repr:  str   # fuzzy expression from §3


SYADVADA_RULES: list[SyadvadaRule] = [
    SyadvadaRule(1, "Syadasti",            "May be, it is",
                 "μ_Syadasti(x) → [0,1]"),
    SyadvadaRule(2, "Syad nasti",          "May be, it is not",
                 "1 - μ_Syadasti(x)"),
    SyadvadaRule(3, "Syad asti-nasti",     "May be it is, and it is not at different times",
                 "μ_Syadasti(x) Λ (1 - μ_Syadasti(x)) at t"),
    SyadvadaRule(4, "Syad avaktavya",      "May be it is and it is not at the same time and is indescribable",
                 "μ_Syadasti(x) Λ (1 - μ_Syadasti(x) ∘ μ_different_times(x,t))"),
    SyadvadaRule(5, "Syad asti avaktavya", "May be it is, and yet indescribable",
                 "μ_Syadasti(x) Λ μ_different_times(x)^(1/2)"),   # ^1/2 = diffusion
    SyadvadaRule(6, "Syad asti nasti avaktavya (i)",
                 "May be it is not, and also indescribable",
                 "(1 - μ_Syadasti(x)) Λ μ_different_times(x)"),
    SyadvadaRule(7, "Syad asti nasti avaktavya (ii)",
                 "May be it is, and it is not and also indescribable",
                 "μ_Syadasti(x) Λ (1 - μ_Syadasti(x)) Λ μ_different_times(x)"),
]
assert len(SYADVADA_RULES) == SYADVADA_COUNT


def syadvada_membership(rule_index: int, mu_is: float, mu_time: float) -> float:
    """
    Compute the fuzzy truth value for a Syadvada rule given base memberships; §3.
    mu_is   — μ_Syadasti(x): degree of 'it is'
    mu_time — μ_different_times(x): degree of temporal indeterminacy
    """
    if rule_index == 1:
        return mu_is
    elif rule_index == 2:
        return fuzzy_not(mu_is)
    elif rule_index == 3:
        return fuzzy_and(mu_is, fuzzy_not(mu_is))
    elif rule_index == 5:
        return fuzzy_and(mu_is, diffusion(mu_time))
    elif rule_index == 6:
        return fuzzy_and(fuzzy_not(mu_is), mu_time)
    elif rule_index == 7:
        return fuzzy_and(fuzzy_and(mu_is, fuzzy_not(mu_is)), mu_time)
    else:
        # Rule 4 requires composition (∘); stub
        return 0.0


# ── Fuzzy composition ─────────────────────────────────────────────────────────

def fuzzy_composition(mu_a: float, mu_relation: float) -> float:
    """
    A ∘ R = max{μ_A(x), μ_R(x,y)} — composition operator used in R5 and rule 4; §2.
    Here simplified to the scalar case; full relation form requires 2-D arrays.
    """
    return max(mu_a, mu_relation)


# ── Sanskrit language processing context ─────────────────────────────────────

@dataclass
class SanskritNLPApproach:
    """
    §4: Proposes representing Sanskrit characters via English alphabetic encoding
    (OM SETUP) for computer processing. PROLOG and FLISP are suggested implementation
    targets for reasoning with the resulting fuzzy-encoded rules.
    """
    encoding:     str = "English alphabetic via OM SETUP"  # §4
    flisp:        str = "fuzzy-set operations language for implementing fuzzy control algorithms; §4"
    prolog:       str = "logic programming target for Sanskrit reasoning; §4"
    paninian_nlp: str = "generative rules and meta-rules for NLP advances; §1, §4"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_fuzzy_complement() -> None:
    assert abs(fuzzy_not(0.7) - 0.3) < 1e-9
    assert abs(fuzzy_not(0.0) - 1.0) < 1e-9


def test_example_concentration_reduces() -> None:
    # "very tall" should have lower membership than "tall" for partial membership
    mu = 0.6
    assert concentration(mu) < mu


def test_example_diffusion_raises() -> None:
    mu = 0.6
    assert diffusion(mu) > mu


def test_example_syadvada_count() -> None:
    assert len(SYADVADA_RULES) == 7


def test_example_syadvada_rule1_passthrough() -> None:
    # Syadasti = mu_is unchanged
    assert abs(syadvada_membership(1, 0.75, 0.5) - 0.75) < 1e-9


def test_example_syadvada_rule2_negation() -> None:
    # Syad nasti = 1 - mu_is
    assert abs(syadvada_membership(2, 0.75, 0.5) - 0.25) < 1e-9


def test_example_fuzzy_implication_boundary() -> None:
    # if A is fully true (1.0), implication is B
    assert fuzzy_implication(1.0, 0.6) == 0.6


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full inventory of 4000 Panini sutras — data, not a modelable concept
# uncovered: FLISP language internals — implementation detail cited as future work; §4
# uncovered: Prolog encoding of Sanskrit grammar — sketched as possibility, not developed; §4
# uncovered: comparison with Paninian approach survey (Kak 1987) — literature review; §1
# uncovered: OM SETUP character encoding table — encoding convention, not a concept
