"""
Grunwald and Vitanyi (2004) — "Shannon Information and Kolmogorov Complexity"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


# ── Two Theories of Information ───────────────────────────────────────────────
# §Introduction: Shannon (1948) vs. Kolmogorov/Chaitin/Solomonoff (1960–1969).
# Both measure information in bits; both interpret "information" as description length.
# Key difference: Shannon = probabilistic / ensemble-based;
#                 Kolmogorov = deterministic / algorithmic / individual-object-based.

@dataclass(frozen=True)
class TheoryComparison:
    name:               str
    domain:             str   # what kind of objects it applies to
    information_unit:   str   # how information is measured
    requires_ensemble:  bool  # does it need a probability distribution?

SHANNON_THEORY = TheoryComparison(
    name             = "Shannon information theory",
    domain           = "Probability distributions over ensembles",
    information_unit = "Expected description length under optimal prefix-free code",
    requires_ensemble= True,
)

KOLMOGOROV_THEORY = TheoryComparison(
    name             = "Kolmogorov complexity (algorithmic information theory)",
    domain           = "Individual objects (strings, sequences)",
    information_unit = "Length of shortest program on a universal Turing machine",
    requires_ensemble= False,
)


# ── Shannon Entropy vs. Kolmogorov Complexity ─────────────────────────────────
# §2 (implied from abstract): the paper's first comparison is entropy vs. complexity.
#
# Shannon entropy H(X) = -∑ p(x) log2 p(x)
#   = expected code length under optimal prefix-free code
#   = defined for a random variable X with known distribution p
#
# Kolmogorov complexity K(x) = length of shortest program that outputs string x
#   = defined for an individual string x (no distribution needed)
#   = machine-independent up to a fixed additive constant
#
# Relationship: if x is drawn from distribution p, then E[K(x)] ≈ H(X) (up to O(log n)).
# This is the expected-complexity/entropy relationship — the bridge between the theories.

def shannon_entropy(probs: np.ndarray) -> float:
    """
    H(X) = -∑ p(x) log2 p(x) in bits.
    Shannon entropy of a discrete distribution (§abstract context).
    """
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def kolmogorov_complexity_upper_bound(x: str) -> int:
    """
    Upper bound on K(x): the program "print(x)" has length ≈ len(x) + O(1).
    Actual K(x) is uncomputable; this bound always holds.
    """
    return len(x)   # the self-delimiting description of x


# ── Prefix-Free Codes and Universal Coding ────────────────────────────────────
# §abstract: "the relation of both to universal coding."
# Shannon: optimal prefix-free code for distribution p has expected length H(p).
#   Huffman / arithmetic coding achieve this.
# Kolmogorov: the minimal program is the ultimate prefix-free code for an individual string.
#   Universal codes (e.g., Lempel-Ziv) approach K(x) for compressible strings.
#
# Key: Shannon codes are distribution-specific (optimized for p);
#      universal codes work without knowing p in advance.

@dataclass(frozen=True)
class PrefixFreeCode:
    """
    A prefix-free (instantaneous) code mapping symbols to binary codewords.
    Expected length = ∑ p(x) len(codeword(x)) ≥ H(X) (Shannon's source coding theorem).
    """
    symbol_to_codeword: dict[str, str]   # x → binary codeword

    def expected_length(self, dist: dict[str, float]) -> float:
        """Expected codeword length = ∑ p(x) * len(code(x))."""
        return sum(dist[s] * len(self.symbol_to_codeword[s])
                   for s in dist if s in self.symbol_to_codeword)

    def is_prefix_free(self) -> bool:
        """Verify no codeword is a prefix of another (Kraft inequality is necessary)."""
        codewords = list(self.symbol_to_codeword.values())
        for i, c1 in enumerate(codewords):
            for j, c2 in enumerate(codewords):
                if i != j and c2.startswith(c1):
                    return False
        return True


# ── Shannon Mutual Information vs. Algorithmic Mutual Information ─────────────
# §abstract: "Shannon mutual information versus Kolmogorov ('algorithmic') mutual information."
#
# Shannon: I(X; Y) = H(X) + H(Y) - H(X, Y)
#   = expected information that Y provides about X (for random variables with joint dist)
#
# Kolmogorov: I(x : y) = K(x) + K(y) - K(x, y) (up to O(log n) terms)
#   = information that individual string y provides about individual string x
#   = symmetric: I(x : y) ≈ I(y : x)
#   = defined for pairs of strings without any distribution assumption

def shannon_mutual_information(p_xy: np.ndarray) -> float:
    """
    I(X; Y) = H(X) + H(Y) - H(X, Y) in bits.
    The distributional analog of algorithmic mutual information.
    """
    h_x  = shannon_entropy(p_xy.sum(axis=1))
    h_y  = shannon_entropy(p_xy.sum(axis=0))
    h_xy = shannon_entropy(p_xy.flatten())
    return h_x + h_y - h_xy


def algorithmic_mutual_information_bound(k_x: int, k_y: int, k_xy: int) -> int:
    """
    Algorithmic (Kolmogorov) mutual information I(x:y) ≈ K(x) + K(y) - K(x,y).
    Here k_x, k_y, k_xy are upper bounds on the respective complexities.
    Paper: this is symmetric (up to O(log n)) and distribution-free.
    """
    return k_x + k_y - k_xy


# ── Sufficient Statistics ─────────────────────────────────────────────────────
# §abstract: "probabilistic sufficient statistic versus algorithmic sufficient statistic."
#
# Probabilistic sufficient statistic: a function T(x) is sufficient for parameter θ
# if p(x|T(x), θ) = p(x|T(x)) — T captures all information about θ contained in x.
# (Fisher; related to lossy compression in Shannon theory)
#
# Algorithmic sufficient statistic: a program S is an algorithmic sufficient statistic
# for string x if K(x|S) is small — S captures the "meaningful" (non-random) part of x.
# Separates the "structure" (captured by S) from the "noise" (random residual).
#
# The paper claims: algorithmic sufficient statistics relate to "meaningful information"
# in the Kolmogorov theory analogously to how probabilistic ones relate to lossy compression.

@dataclass
class AlgorithmicSufficientStatistic:
    """
    A model class S for string x such that:
    (1) K(x | S) is small — S "explains" x almost completely
    (2) K(S) is small — S itself is simple/compressible
    These two together define a "two-part" description of x: S + noise.
    Paper §abstract: related to "meaningful information."
    """
    model_program:        str   # the program S (the "structure")
    model_complexity:     int   # K(S) — how complex the model itself is
    conditional_complexity: int # K(x | S) — residual "noise" not explained by S

    @property
    def total_description_length(self) -> int:
        """Two-part description: len(S) + len(x | S). Minimizing this trades structure for fit."""
        return self.model_complexity + self.conditional_complexity


# ── Rate-Distortion vs. Kolmogorov Structure Function ────────────────────────
# §abstract: "rate distortion theory versus Kolmogorov's structure function."
#
# Rate-distortion: trade-off between description length (rate) and reconstruction
#   accuracy (distortion). For a distribution, the R-D curve gives achievable pairs.
#
# Kolmogorov structure function: for an individual string x and complexity bound k,
#   h_x(k) = min {K(p) : p is a set, x ∈ p, log|p| ≤ k} (informally)
#   = the minimum log-size of the "random" component when the model uses k bits.
#   This is the individual-string analog of the R-D curve.

class StructureFunctionPoint(NamedTuple):
    model_complexity: int   # K(S) = bits used for the "model" / structure
    random_component: int   # log|S| = bits needed for "noise" given the model


# ── The Invariance Theorem ────────────────────────────────────────────────────
# §Introduction: the choice of universal Turing machine (UTM) affects K(x) by
# at most a fixed additive constant c_U (the size of the "translator" program).
# Therefore K(x) is machine-independent up to O(1).
# This justifies speaking of THE complexity of a string, not "complexity on machine M."

@dataclass(frozen=True)
class InvarianceTheorem:
    """
    For any two universal Turing machines U and V:
    K_U(x) ≤ K_V(x) + c_{UV}     for some constant c_{UV}
    |K_U(x) - K_V(x)| ≤ c_{UV}   by symmetry.
    This constant c is the size of the "interpreter" for V written in U's language.
    """
    statement: str = (
        "|K_U(x) - K_V(x)| ≤ c_{UV} for all x, "
        "where c_{UV} = size of U-program that simulates V."
    )
    implication: str = (
        "Kolmogorov complexity is machine-independent up to an additive constant. "
        "For long strings, the constant is negligible."
    )


# ── Correspondence: When Theories Agree ───────────────────────────────────────
# §Introduction and throughout: the two theories agree in the following sense:
# If x is drawn from computable distribution p, then K(x) ≈ -log2 p(x) on average.
# Individual vs. expected: Shannon gives expectations; Kolmogorov gives individual values.
#
# Example: for a fair coin sequence of length n,
#   Shannon: H = n bits (per flip: 1 bit)
#   Kolmogorov: K(x) ≈ n bits for most x (most n-bit strings are random)

@dataclass(frozen=True)
class TheoryCorrespondence:
    """
    Where Shannon and Kolmogorov theories agree (§Introduction area).
    """
    expected_complexity_equals_entropy: str = (
        "E_{x ~ p}[K(x)] ≈ H(p) for any computable distribution p "
        "(up to O(log n) terms)"
    )
    individual_vs_expected: str = (
        "Shannon gives expected code length; Kolmogorov gives complexity of each individual string. "
        "For typical x drawn from p: K(x) ≈ -log2 p(x)."
    )
    divergence_point: str = (
        "For atypical x (e.g., all-zeros), Shannon gives -log2 p(0^n) = n bits, "
        "but Kolmogorov gives K(0^n) ≈ log(n) bits (highly compressible)."
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_entropy_vs_complexity() -> None:
    # For a uniform distribution, H(X) = log2(|X|)
    # For individual strings, K varies: all-zeros has K ≈ log2(n); random string K ≈ n
    uniform_probs = np.array([0.25, 0.25, 0.25, 0.25])
    h = shannon_entropy(uniform_probs)
    assert abs(h - 2.0) < 1e-9   # H(uniform over 4 outcomes) = 2 bits

    # Kolmogorov: upper bound via self-description
    random_string = "01101100110111100010"
    k_upper = kolmogorov_complexity_upper_bound(random_string)
    assert k_upper == len(random_string)  # always achievable by writing it out


def test_example_prefix_free_code() -> None:
    # Simple prefix-free code for 4-symbol alphabet
    code = PrefixFreeCode({"a": "0", "b": "10", "c": "110", "d": "111"})
    assert code.is_prefix_free()
    dist = {"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}
    expected_len = code.expected_length(dist)
    h = shannon_entropy(np.array(list(dist.values())))
    # Optimal code: expected length = H(X) for dyadic distributions
    assert abs(expected_len - h) < 1e-9


def test_example_mutual_information() -> None:
    # Shannon MI between two correlated binary variables
    p_xy = np.array([[0.4, 0.1], [0.1, 0.4]])
    i_xy = shannon_mutual_information(p_xy)
    assert i_xy > 0.0


def test_example_algorithmic_mi() -> None:
    # Algorithmic MI is symmetric: K(x) + K(y) - K(x,y) ≈ K(y) + K(x) - K(y,x)
    k_x, k_y, k_xy = 100, 80, 120
    i_x_y = algorithmic_mutual_information_bound(k_x, k_y, k_xy)
    # K(x,y) ≤ K(x) + K(y) (can describe pair by describing each); MI ≥ 0
    assert i_x_y >= 0


def test_example_two_part_description() -> None:
    # The two-part description trades model complexity against fit
    simple_model = AlgorithmicSufficientStatistic(
        model_program          = "all zeros",
        model_complexity       = 5,
        conditional_complexity = 90,
    )
    complex_model = AlgorithmicSufficientStatistic(
        model_program          = "specific polynomial",
        model_complexity       = 50,
        conditional_complexity = 20,
    )
    # Trade-off: simpler model + more residual vs. complex model + less residual
    assert simple_model.total_description_length == 95
    assert complex_model.total_description_length == 70


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Kolmogorov structure function in detail (§5 area) — the paper's
#            new contribution; the formal definition requires more machinery
#            (enumerable sets, universal Turing machines) than illustratable concisely
# uncovered: MDL (minimum description length) and its relation to Bayesian inference —
#            strongly related to both theories; covered in Grunwald's MDL book
# uncovered: computability distinctions between Shannon and Kolmogorov —
#            Shannon quantities are computable; Kolmogorov complexity is not;
#            the paper explores this gap but code cannot simulate uncomputability
# uncovered: Blum's complexity measures and other axiomatic approaches —
#            §Introduction mentions these; highly theoretical, not algorithmic
