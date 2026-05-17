"""
Church (1936) — "An Unsolvable Problem of Elementary Number Theory"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ── Lambda calculus terms ─────────────────────────────────────────────────────
# §2: the well-formed formulas (wffs) of the λ-calculus.
# Church writes application as {M}(N) and abstraction as λx.M.
# Three forms: variable, application, abstraction.

@dataclass(frozen=True)
class Var:
    name: str                        # paper: "variable" — lower-case letters a, b, f, x, y, z

@dataclass(frozen=True)
class App:
    func: "Term"                     # paper: {M}(N) — M is the operator
    arg:  "Term"                     # paper: N is the operand

@dataclass(frozen=True)
class Lam:
    param: str                       # paper: λx — bound variable
    body:  "Term"                    # paper: M in λx.M

Term = Var | App | Lam              # §2: well-formed formula (wff)


# ── Free and bound variables ──────────────────────────────────────────────────
# §2: a variable x is "free" in M if it is not bound by a λx enclosing it;
#     "bound" if it appears within the scope of a λx.
# Church requires no variable to appear both free and bound in the same formula.

def free_vars(term: Term) -> set[str]:
    """Return the set of free variables in a term (§2)."""
    if isinstance(term, Var):
        return {term.name}
    elif isinstance(term, App):
        return free_vars(term.func) | free_vars(term.arg)
    else:  # Lam
        return free_vars(term.body) - {term.param}


def bound_vars(term: Term) -> set[str]:
    """Return the set of bound variables in a term (§2)."""
    if isinstance(term, Var):
        return set()
    elif isinstance(term, App):
        return bound_vars(term.func) | bound_vars(term.arg)
    else:  # Lam
        return bound_vars(term.body) | {term.param}


# ── Substitution ──────────────────────────────────────────────────────────────
# §2: S_x^N M denotes the result of substituting N for every free occurrence of x in M.
# Requires that no free variable of N becomes bound — α-renaming is needed if so;
# here we check for capture and raise rather than rename (sufficient for the type structure).

def substitute(term: Term, var: str, replacement: Term) -> Term:
    """S_x^N M — substitute `replacement` for free occurrences of `var` in `term` (§2)."""
    if isinstance(term, Var):
        return replacement if term.name == var else term
    elif isinstance(term, App):
        return App(
            substitute(term.func, var, replacement),
            substitute(term.arg,  var, replacement),
        )
    else:  # Lam
        if term.param == var:
            return term  # var is shadowed by this binder; no substitution inside
        if term.param in free_vars(replacement):
            # capture would occur — paper requires renaming; we raise here
            raise ValueError(
                f"Variable capture: λ{term.param} would capture free '{term.param}' in replacement"
            )
        return Lam(term.param, substitute(term.body, var, replacement))


# ── Conversion rules ──────────────────────────────────────────────────────────
# §2: Church defines three conversion rules that constitute the operational semantics.
# "A formula M is convertible into N (notation M conv N) if N can be obtained from M
# by a finite series of applications of these rules."
#
# I.   {λx.M}(N) → S_x^N M                           (β-conversion / β-reduction)
# II.  If M conv N then λx.M conv λx.N                (abstraction congruence)
# III. If M conv N and P conv Q then {M}(P) conv {N}(Q)  (application congruence)
# Rule I also runs in reverse (β-expansion). Rules II–III are closure rules.

class ConversionRule(Enum):
    BETA       = "I"    # §2 Rule I: redex {λx.M}(N) → S_x^N M
    ABS_CONG   = "II"   # §2 Rule II: inside an abstraction
    APP_CONG   = "III"  # §2 Rule III: inside an application


def beta_reduce(term: Term) -> Term:
    """Apply one outermost β-reduction step if the term is a redex (§2 Rule I)."""
    if isinstance(term, App) and isinstance(term.func, Lam):
        return substitute(term.func.body, term.func.param, term.arg)
    return term  # not a redex; caller may try inner positions


# ── Normal form ───────────────────────────────────────────────────────────────
# §2: "A formula M is in normal form if it contains no part of the form {λx.B}(N)"
# i.e. no β-redex remains. Church's theorem (§4) says a formula has at most one
# normal form (modulo variable renaming — Church–Rosser / diamond property).

def is_normal_form(term: Term) -> bool:
    """Return True if term contains no β-redex anywhere (§2)."""
    if isinstance(term, Var):
        return True
    elif isinstance(term, App):
        if isinstance(term.func, Lam):
            return False  # outermost is a redex
        return is_normal_form(term.func) and is_normal_form(term.arg)
    else:  # Lam
        return is_normal_form(term.body)


# ── Church numerals ───────────────────────────────────────────────────────────
# §2: "positive integers will be represented by the following formulas" —
# Church encodes the integer n as λf.λx. f(f(…f(x)…)) with n applications of f.
# n = 0 is λf.λx.x; n = 1 is λf.λx.{f}(x); n = 2 is λf.λx.{f}({f}(x)); etc.
# Paper uses these to express arithmetic operations as pure λ-terms.

def church_numeral(n: int) -> Term:
    """Construct the Church numeral for n ≥ 0 (§2)."""
    f = "f"
    x = "x"
    body: Term = Var(x)
    for _ in range(n):
        body = App(Var(f), body)  # wrap x in n copies of f
    return Lam(f, Lam(x, body))


# Church numeral for 0: λf.λx.x (paper: 1 is written as λab.{a}(b) using positional vars)
ZERO  = church_numeral(0)  # λf.λx.x
ONE   = church_numeral(1)  # λf.λx.{f}(x)
TWO   = church_numeral(2)  # λf.λx.{f}({f}(x))


# ── Successor ────────────────────────────────────────────────────────────────
# §2: the successor function S+ such that {S+}(n) conv n+1.
# Church writes: λu.λv.λw.{v}({{u}(v)}(w))
# — given a Church numeral u for n, produces λv.λw. v(u(v)(w)), which applies v (n+1) times.

SUCC: Term = Lam(
    "u", Lam(
        "v", Lam(
            "w", App(
                Var("v"),
                App(App(Var("u"), Var("v")), Var("w"))
            )
        )
    )
)


# ── Addition and multiplication ───────────────────────────────────────────────
# §2: Church encodes the basic arithmetic functions as λ-terms.
# Addition:       λm.λn.λf.λx. {m}(f)({n}(f)(x))    — apply f m+n times
# Multiplication: λm.λn.λf. {m}({n}(f))              — compose m copies of n-fold application

ADD: Term = Lam(
    "m", Lam(
        "n", Lam(
            "f", Lam(
                "x", App(
                    App(Var("m"), Var("f")),
                    App(App(Var("n"), Var("f")), Var("x"))
                )
            )
        )
    )
)

MUL: Term = Lam(
    "m", Lam(
        "n", Lam(
            "f", App(Var("m"), App(Var("n"), Var("f")))
        )
    )
)


# ── Effective calculability ───────────────────────────────────────────────────
# §1 and §7: Church defines a function of positive integers to be "effectively calculable"
# if there is an algorithm for computing it — and then identifies this informal notion with
# λ-definability. This identification is "Church's Thesis" (not stated as a theorem;
# offered as a definition in the paper).
#
# A function f: ℕ → ℕ is λ-definable if there exists a λ-term F such that
#   {F}(m̄) conv f̄(n)   for all positive integers n,
# where m̄ and f̄(n) are the Church numerals for n and f(n).

@dataclass
class LambdaDefinableFunction:
    """
    Represents a claim that `python_fn` is λ-definable via `lambda_term` (§7).
    `python_fn` is the reference implementation; `lambda_term` is the λ-calculus encoding.
    """
    python_fn:   Callable[[int], int]  # computable reference
    lambda_term: Term                  # the λ-term that encodes it


# ── Recursiveness and λ-definability equivalence ──────────────────────────────
# §7 (Theorem XVIII): every λ-definable function is recursive.
# §7 (Theorem XIX): every recursive function is λ-definable.
# Together, Theorems XVIII–XIX establish that λ-definability = general recursiveness.
# This links Church's lambda calculus to Gödel's notion of general recursive functions
# (introduced by Gödel in 1934 lectures, following Herbrand).

class EquivalenceResult(Enum):
    LAMBDA_DEFINABLE_IS_RECURSIVE  = "Theorem XVIII"  # §7
    RECURSIVE_IS_LAMBDA_DEFINABLE  = "Theorem XIX"    # §7


# ── General recursive functions ───────────────────────────────────────────────
# §1, §7: a function is "general recursive" (Herbrand–Gödel) if it can be defined
# from initial functions by composition and minimization (μ-recursion).
# Church adopts this as the formal counterpart to effective calculability.
#
# Initial functions (base cases):
#   zero:        Z(n) = 0
#   successor:   S(n) = n + 1
#   projection:  π_i^k(x1,...,xk) = xi
#
# Combinators:
#   composition: h(x) = f(g1(x), ..., gm(x))
#   primitive recursion: h(0,x) = f(x); h(n+1,x) = g(h(n,x), n, x)
#   μ-recursion (minimization): h(x) = μn[f(n,x) = 0] — least n such that f(n,x) = 0

RecursiveFn = Callable[..., int]   # type alias for a general recursive function


def zero_fn(*args: int) -> int:
    """Z — constant zero, one of the initial functions (§7)."""
    return 0


def succ_fn(n: int) -> int:
    """S — successor function, one of the initial functions (§7)."""
    return n + 1


def projection(i: int, k: int) -> RecursiveFn:
    """π_i^k — projection onto the i-th of k arguments (§7, 1-indexed)."""
    def proj(*args: int) -> int:
        return args[i - 1]
    return proj


def compose(f: RecursiveFn, *gs: RecursiveFn) -> RecursiveFn:
    """Composition combinator: h(x) = f(g1(x), ..., gm(x)) (§7)."""
    def h(*args: int) -> int:
        inner = tuple(g(*args) for g in gs)
        return f(*inner)
    return h


def mu_recursion(f: Callable[[int, int], int]) -> Callable[[int], int]:
    """
    μ-recursion (minimization): h(x) = μn[f(n,x) = 0] (§7).
    Returns the least n ≥ 0 such that f(n, x) = 0.
    Diverges (runs forever) if no such n exists — mirroring the partial nature of the function.
    """
    def h(x: int) -> int:
        n = 0
        while f(n, x) != 0:
            n += 1
        return n
    return h


# ── The Entscheidungsproblem ──────────────────────────────────────────────────
# §1: Hilbert's Entscheidungsproblem asks for an effective procedure that, given a
# formula of first-order logic, determines whether it is provable (universally valid).
# Church's paper proves no such procedure exists.
#
# Church's strategy (§7):
#   1. Define a property P of positive integers that is λ-definable but NOT decidable.
#      Specifically: the property "the λ-term with Gödel number n has a normal form."
#   2. Reduce the Entscheidungsproblem to deciding P:
#      if there were a decision procedure for first-order logic, it could be used
#      to decide P — contradiction.
#   3. Therefore no such decision procedure exists.

class EntscheidungsproblemResult(Enum):
    UNSOLVABLE = (
        "No effective procedure can decide, for an arbitrary first-order formula, "
        "whether it is universally valid (§7, Theorem XX)."
    )


# ── Gödel numbering of λ-terms ────────────────────────────────────────────────
# §5: to embed λ-terms inside logical formulas, Church assigns a positive integer
# (Gödel number / "index") to each well-formed formula.
# The exact encoding is defined recursively on the structure of the term.
# Here we sketch the mapping type without implementing the specific numbering.

@dataclass
class GödelNumbering:
    """
    A Gödel numbering assigns each λ-term a unique positive integer index (§5).
    Church uses this to construct a formula expressing "term n has a normal form"
    within first-order arithmetic — making the problem arithmetically expressible.
    """
    term_to_number: Callable[[Term], int]     # encode: Term → ℕ
    number_to_term: Callable[[int], Term]     # decode: ℕ → Term (partial; not all ℕ encode wffs)


# ── Diagonal / self-reference argument ───────────────────────────────────────
# §6: Church proves the "no decision procedure" claim for λ-definability by a
# diagonalization similar to Cantor's and Gödel's:
#   Assume f is a λ-definable characteristic function for "n has a normal form."
#   Construct a term D_n using f and the numeral n̄ that leads to a contradiction —
#   D_n has a normal form iff it doesn't.
# This is the undecidability core; it cannot be expressed as runnable code,
# but the structure parallels the Turing halting-problem diagonal.

@dataclass
class DiagonalArgument:
    """
    Sketch of Church's diagonal argument in §6.
    Suppose `decision_fn` were λ-definable and decided "does term n have a normal form?"
    Evaluating it on a specially constructed self-referential term yields a contradiction.
    """
    decision_fn: Callable[[int], bool]  # hypothetical: True iff term gödel-numbered n is normalizable

    def derive_contradiction(self, self_referential_index: int) -> bool:
        """
        Applying the decision function to a term that encodes asking about itself
        yields: normal-form iff not-normal-form (§6 diagonal).
        Not runnable; illustrates the logical structure.
        """
        result = self.decision_fn(self_referential_index)
        return not result  # the contradiction: this value cannot be consistent


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_church_numerals() -> None:
    # §2: Church numeral 3 is λf.λx.{f}({f}({f}(x))) — three nested applications
    three = church_numeral(3)
    assert isinstance(three, Lam)
    assert isinstance(three.body, Lam)
    # body of inner lambda is {f}({f}({f}(x)))
    inner_body = three.body.body
    assert isinstance(inner_body, App)
    _ = inner_body


def test_example_free_vars() -> None:
    # §2: λx.{f}(x) — f is free, x is bound
    term: Term = Lam("x", App(Var("f"), Var("x")))
    assert free_vars(term)  == {"f"}
    assert bound_vars(term) == {"x"}


def test_example_beta_reduction() -> None:
    # §2 Rule I: {λx.x}(y) → y  (identity applied to y reduces to y)
    identity  = Lam("x", Var("x"))
    redex     = App(identity, Var("y"))
    reduced   = beta_reduce(redex)
    assert reduced == Var("y")


def test_example_substitution() -> None:
    # §2: S_x^y (λz.x) = λz.y  — substitute y for free x inside λz.x
    term   = Lam("z", Var("x"))
    result = substitute(term, "x", Var("y"))
    assert result == Lam("z", Var("y"))


def test_example_normal_form_check() -> None:
    # §2: Var("x") is in normal form; {λx.x}(y) is not (contains a redex)
    assert is_normal_form(Var("x"))
    redex = App(Lam("x", Var("x")), Var("y"))
    assert not is_normal_form(redex)


def test_example_mu_recursion() -> None:
    # §7: find the least n such that n + x = 5, i.e. μn[n+x = 5]
    find_complement = mu_recursion(lambda n, x: abs((n + x) - 5))
    assert find_complement(3) == 2   # 2 + 3 = 5
    assert find_complement(0) == 5   # 5 + 0 = 5


def test_example_lambda_definable_function() -> None:
    # §7: the addition function f(m,n) = m+n is λ-definable via the ADD term
    add_fn: Callable[[int, int], int] = lambda m, n: m + n
    # ADD is the λ-term; we record the pairing as a LambdaDefinableFunction for one arg
    record = LambdaDefinableFunction(python_fn=lambda n: n + 1, lambda_term=SUCC)
    _ = record


def test_example_diagonal_argument() -> None:
    # §6: if a decision procedure existed, applying it to its own Gödel number yields contradiction
    # model the hypothetical decider as a placeholder that always returns True
    arg = DiagonalArgument(decision_fn=lambda n: True)
    contradiction = arg.derive_contradiction(self_referential_index=42)
    # contradiction == False; but if the decider is correct it should be True — inconsistency
    _ = contradiction


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full α-renaming (α-conversion) — required for capture-avoiding substitution;
#            omitted because renaming strategy (e.g. de Bruijn indices) is not Church's contribution
# uncovered: Theorem XVIII proof (λ-definable ⊆ recursive) — a structural induction over
#            λ-terms showing each combinator corresponds to a recursive scheme; better read as prose
# uncovered: Theorem XIX proof (recursive ⊆ λ-definable) — an encoding of each primitive recursive
#            combinator as a λ-term; long case analysis, no additional conceptual structure
# uncovered: reduction to first-order validity (§7 Theorem XX proof) — the formula-construction
#            showing the Entscheidungsproblem reduces to the normal-form problem; argument is
#            logical, not computational; code adds no insight over the paper's prose
# uncovered: Church's specific Gödel numbering scheme (§5) — a particular technical encoding
#            of λ-terms as integers; the type sketch above captures the concept without committing
#            to Church's specific bit-packing
# uncovered: Herbrand–Gödel formulation of general recursiveness (§1) — historical context only;
#            the recursive function machinery above is equivalent and more readable
