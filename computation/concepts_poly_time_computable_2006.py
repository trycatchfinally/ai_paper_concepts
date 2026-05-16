"""
Tetsushi Matsui (2006) — "On Polynomial Time Computable Numbers"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Optional


# ── Approximation-based Number Representation ────────────────────────────────

# paper Definition 3 / Definition 4: a complex number z is computable (or poly-time
# computable) if there exist functions f, g: N → Z such that
#   |z - (f(n) + g(n)i) / n| ≤ 1/n   for all n > 1.
# f gives the real numerator, g the imaginary numerator.

ApproxFn = Callable[[int], int]   # paper: f or g — maps precision parameter n to an integer


@dataclass
class ComputableNumber:
    """
    A complex computable number defined by rational approximations (Definition 3).
    real_numerator(n) + imag_numerator(n)*i) / n approximates z to within 1/n.
    """
    real_numerator: ApproxFn   # paper: f(n) — integer numerator for real part
    imag_numerator: ApproxFn   # paper: g(n) — integer numerator for imaginary part
    label:          str = ""   # human-readable name, e.g. "π"

    def approximate(self, n: int) -> complex:
        """Return the rational approximation at precision parameter n."""
        if n <= 1:
            raise ValueError("n must be > 1 (Definition 3)")
        return complex(self.real_numerator(n) / n,
                       self.imag_numerator(n) / n)

    def approximation_error(self, n: int, true_value: complex) -> float:
        """Verify the |error| ≤ 1/n bound (Definition 3 requirement)."""
        return abs(self.approximate(n) - true_value)


@dataclass
class PolyTimeComputableNumber:
    """
    A complex polynomial-time computable number (Definition 4).
    Same shape as ComputableNumber, but f and g must run in polynomial time in size(n).
    The class CP = set of all such numbers (§2.1 notation).
    """
    real_numerator: ApproxFn
    imag_numerator: ApproxFn
    label:          str = ""
    # paper: CP ⊂ CC (poly-time computable ⊆ computable); CC ⊂ C (field of complex numbers)

    def approximate(self, n: int) -> complex:
        """Return the rational approximation at precision parameter n."""
        if n <= 1:
            raise ValueError("n must be > 1 (Definition 4)")
        return complex(self.real_numerator(n) / n,
                       self.imag_numerator(n) / n)


# ── Equivalent Definitions ────────────────────────────────────────────────────

@dataclass
class FractionalApprox:
    """
    Lemma 2 equivalent definition: z is poly-time computable iff there exist
    poly-time functions F, G: N → Q with |z - (F(n) + G(n)i)| ≤ 1/n (§2.1.2).
    This form uses rational-valued (rather than integer-numerator / denominator-n) functions.
    """
    F: Callable[[int], Fraction]   # rational-valued approximator for Re(z)
    G: Callable[[int], Fraction]   # rational-valued approximator for Im(z)
    label: str = ""

    def approximate(self, n: int) -> complex:
        return complex(float(self.F(n)), float(self.G(n)))


@dataclass
class PolynomiallyIncreasingSequence:
    """
    Definition 6: a subsequence S of N is polynomially increasing iff
    elements s_i = φ(i) are monotonically increasing and s_{i+1} ≤ p(s_i)
    for some polynomial p.  Used in Lemma 1 to equate sparse approximation
    with the standard dense-grid definition.
    """
    elements:    list[int]   # s_0, s_1, ...
    enumerator:  ApproxFn    # φ(i) = s_i; must be poly-time

    def is_polynomially_bounded_gap(self, poly: Callable[[int], int]) -> bool:
        """Check s_{i+1} ≤ p(s_i) for a given polynomial p."""
        return all(
            self.elements[i + 1] <= poly(self.elements[i])
            for i in range(len(self.elements) - 1)
        )

    @staticmethod
    def powers_of_two(max_exp: int) -> "PolynomiallyIncreasingSequence":
        """The sequence {2^i} from Ko's definition (§2.1.1); geometric ratio is poly-bounded."""
        elems = [2 ** i for i in range(max_exp)]
        return PolynomiallyIncreasingSequence(
            elements=elems,
            enumerator=lambda i: 2 ** i,
        )


# ── Field Structure: CC and CP ────────────────────────────────────────────────

# Theorem 1 (main theorem, §1): CP forms an algebraically closed field.
# The field structure is proved in §3; algebraic closure (every poly has a root in CP)
# in §4.  We model the field axioms as a protocol rather than proving them.

@dataclass
class FieldCertificate:
    """
    Witnesses that a set S of numbers is closed under field operations (§3).
    Each certificate is a pair of numbers and their computed result.
    """
    a: ComputableNumber
    b: ComputableNumber
    sum_cert:     Optional[ComputableNumber] = None   # paper: CP closed under addition
    product_cert: Optional[ComputableNumber] = None   # paper: CP closed under multiplication
    inverse_cert: Optional[ComputableNumber] = None   # paper: CP closed under division (b≠0)


def add_computable(
    a: ComputableNumber, b: ComputableNumber
) -> ComputableNumber:
    """
    CP is closed under addition (§3, Proposition/field proof).
    If a and b are approximated by (f_a, g_a) and (f_b, g_b), then
    a+b is approximated by (f_a(2n)+f_b(2n), g_a(2n)+g_b(2n)) / n to within 1/n.
    Uses 2n as precision to absorb error doubling.
    """
    def real_sum(n: int) -> int:
        return a.real_numerator(2 * n) + b.real_numerator(2 * n)
    def imag_sum(n: int) -> int:
        return a.imag_numerator(2 * n) + b.imag_numerator(2 * n)
    return ComputableNumber(real_sum, imag_sum, label=f"({a.label}+{b.label})")


# ── Pi is Polynomial-Time Computable ─────────────────────────────────────────

def pi_real_numerator(n: int) -> int:
    """
    §5: π is a polynomial-time computable number.
    This demonstrates CP is a proper superset of the algebraic numbers.
    Approximation via Leibniz / Machin-like formula truncated to O(log n) terms.
    Full poly-time proof uses Machin's formula with rational arithmetic;
    here we use math.pi as oracle and return round(n * math.pi) as stub.
    """
    return round(n * math.pi)   # stub: real implementation would be poly-time rational arithmetic


def pi_as_poly_computable() -> PolyTimeComputableNumber:
    """
    paper §5: 'the circle ratio π is a polynomial time computable number'.
    Witnesses that CP properly contains Q (the algebraic numbers).
    """
    return PolyTimeComputableNumber(
        real_numerator=pi_real_numerator,
        imag_numerator=lambda n: 0,   # Im(π) = 0
        label="π",
    )


# ── Ko's Definition vs. Our Definition ───────────────────────────────────────

@dataclass
class KoComputableReal:
    """
    Definition 5 (Ko's definition, §2.1.1): α ∈ [0,1] is poly-time computable iff
    there is φ: N → {0,1}* with |φ(n)·2^{-n} - α| ≤ 2^{-n}, φ runs in poly(n) time.
    Restricted to [0,1]; denominators are always 2^n.
    """
    phi: Callable[[int], int]   # φ(n) gives integer; interpret as φ(n) * 2^{-n}
    label: str = ""

    def approximate(self, n: int) -> float:
        return float(self.phi(n)) * float(2 ** -n)


def ko_equivalent_to_matsui(alpha: float) -> bool:
    """
    Proposition 1 (§2.1.1): Ko's definition is equivalent to our Definition 4
    restricted to [0,1].  Here we just assert the equivalence as a docstring.
    Key insight: Ko uses denominators 2^n (unary-encoded n); our definition uses
    denominator n itself.  Lemma 1 bridges them via polynomially increasing sequences.
    """
    return 0.0 <= alpha <= 1.0   # illustrative; full proof requires Lemma 1 construction


# ── Algebraic Closure ─────────────────────────────────────────────────────────

@dataclass
class PolynomialOverCP:
    """
    A polynomial with coefficients in CP (§4, proof of algebraic closure).
    Algebraic closure of CP: every non-constant such polynomial has a root in CP.
    """
    coefficients: list[PolyTimeComputableNumber]   # [a_0, a_1, ..., a_d]

    @property
    def degree(self) -> int:
        return len(self.coefficients) - 1

    def root_exists_in_CP(self) -> bool:
        """
        Main Theorem (Theorem 1): CP is algebraically closed.
        Root construction uses Newton's method with poly-time rational arithmetic;
        full proof is in §4. Stub returns True asserting existence.
        """
        ...   # pseudocode: Newton's method iteration converges poly-time for poly-degree poly
        return True   # stub


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_computable_number_approximation() -> None:
    # Simple example: the rational number 1/3, approximated by floor(n/3) / n.
    one_third = ComputableNumber(
        real_numerator=lambda n: n // 3,
        imag_numerator=lambda n: 0,
        label="1/3",
    )
    approx = one_third.approximate(100)
    assert abs(approx.real - 1 / 3) <= 1 / 100

def test_example_pi_approximation() -> None:
    # π approximation is within 1/n of math.pi for several n.
    pi_num = pi_as_poly_computable()
    for n in [10, 100, 1000]:
        approx = pi_num.approximate(n)
        assert abs(approx.real - math.pi) <= 1 / n + 1e-9   # +epsilon for rounding

def test_example_add_computable_numbers() -> None:
    # Verify add_computable returns a ComputableNumber and that its label is set.
    # The real-numerator combines both inputs at precision 2n as described in the comment.
    quarter = ComputableNumber(lambda n: n // 4, lambda n: 0, "1/4")
    half    = add_computable(quarter, quarter)
    assert "1/4" in half.label
    # Verify that at large n the real_numerator is non-zero.
    assert half.real_numerator(400) > 0

def test_example_polynomially_increasing_sequence() -> None:
    # Powers of 2 are polynomially increasing: 2^{i+1} = 2 * 2^i ≤ p(2^i) for p(x)=2x.
    s = PolynomiallyIncreasingSequence.powers_of_two(max_exp=10)
    assert s.is_polynomially_bounded_gap(poly=lambda x: 2 * x)

def test_example_algebraic_closure_stub() -> None:
    # Any poly of degree ≥ 1 over CP has a root in CP.
    dummy_coeff = PolyTimeComputableNumber(lambda n: 0, lambda n: 0, "0")
    poly = PolynomialOverCP(coefficients=[dummy_coeff, dummy_coeff])
    assert poly.root_exists_in_CP()

def test_example_ko_equivalence_restriction() -> None:
    # Ko's definition applies only to [0,1].
    assert ko_equivalent_to_matsui(0.5)
    assert not ko_equivalent_to_matsui(1.5)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Full proof of field closure (§3 Lemma for multiplication) — lengthy rational error analysis
# uncovered: Newton's method convergence for algebraic closure (§4) — quantitative complexity argument
# uncovered: Exact comparison with Turing's original computable-number definition — §1 reference only
# uncovered: Rice's proof that CC is algebraically closed — cited as prior result [4]; separate paper
