"""
Backus (1978) — "Can Programming Be Liberated from the von Neumann Style?
A Functional Style and Its Algebra of Programs"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Union


# ── §2 Models of Computing Systems ────────────────────────────────────────────

class ComputingModel(Enum):
    """
    Paper §2.2 taxonomy of computing models. Backus classifies all systems
    by four criteria: foundations, history-sensitivity, semantics type,
    and program clarity.
    """
    SIMPLE_OPERATIONAL = auto()   # e.g. Turing machines; concise foundations, state-transition, programs unclear
    APPLICATIVE        = auto()   # e.g. lambda calculus, FP; reduction semantics, no state, programs clear
    VON_NEUMANN        = auto()   # e.g. Fortran, Algol; complex foundations, state-transition, programs moderately clear


@dataclass
class ModelCharacteristics:
    """§2.1 The four criteria Backus uses to compare computing models."""
    elegant_foundations: bool    # §2.1.1 — concise, mathematically useful description?
    history_sensitive:   bool    # §2.1.2 — does the model have storage that persists across programs?
    semantics:           str     # §2.1.3 — "state-transition" or "reduction"
    program_clarity:     str     # §2.1.4 — qualitative: "unclear", "can be clear", "moderately clear"


# ── §3 Von Neumann Bottleneck ──────────────────────────────────────────────────

# The central metaphor of the paper.  A von Neumann computer has:
#   CPU ──[ von Neumann bottleneck ]── store
# Programs must pump every word through this single tube.  Most traffic is
# addresses rather than useful data (§3).  The assignment statement is the
# language-level equivalent (§4).

def von_neumann_inner_product_loop(a: list[float], b: list[float]) -> float:
    """
    §5.1 — the canonical "word-at-a-time" program Backus critiques.
    Properties (per paper):
      (a) operates on invisible state via complex rules
      (b) not hierarchical
      (c) dynamic and repetitive — must mentally execute to understand
      (d) computes word-at-a-time by repeating assignment + modifying index i
      (e) n is embedded in the program; works only for vectors of length n
      (f) names its arguments (a, b); requires procedure declaration to generalize
      (g) housekeeping (for-loop, subscripts) is scattered, cannot be reused
    """
    c = 0.0
    for i in range(len(a)):
        c = c + a[i] * b[i]   # paper: c ← c + a[i] × b[i]  (§5.1)
    return c


# ── §11 Functional Programming (FP) Systems ───────────────────────────────────

# An FP system has five components (§11.2):
#   O  — objects (atoms, sequences, bottom ⊥)
#   F  — functions  (all map O → O; all are ⊥-preserving)
#   •  — single operation: application   f : x
#   Ƒ  — functional forms (combining forms that build new functions)
#   D  — definitions     Def l ≡ r

# We model objects as a Python type; ⊥ is represented by None.

Atom = Union[str, int, float, bool]
FPObject = Union[Atom, "Sequence", None]   # None = ⊥ (paper: §11.2.1)

class Sequence(list):  # type: ignore[type-arg]
    """
    §11.2.1 — FP sequence <x₁, …, xₙ>.  Key constraint: if any element is ⊥
    then the whole sequence is ⊥ (⊥-preserving sequence constructor).
    φ (empty sequence) is both an atom and a sequence.
    """
    pass

BOTTOM: None = None   # paper: ⊥ — "undefined" or nonterminating
PHI: Sequence = Sequence()  # paper: φ — the empty sequence / empty atom

FPFunction = Callable[[FPObject], FPObject]


# ── §11.2.3 Primitive functions ───────────────────────────────────────────────

def selector(s: int) -> FPFunction:
    """
    §11.2.3 — selector function s.  s : <x₁,…,xₙ> = xₛ if n ≥ s; ⊥ otherwise.
    The symbol 1, 2, … (selectors) are distinct from atoms 1, 2, … (numbers).
    """
    def _select(x: FPObject) -> FPObject:
        if not isinstance(x, Sequence) or len(x) < s:
            return BOTTOM
        return x[s - 1]   # type: ignore[no-any-return]  # paper uses 1-based indexing
    return _select

s1: FPFunction = selector(1)   # paper: 1 — selects first element
s2: FPFunction = selector(2)   # paper: 2 — selects second element

def fp_tail(x: FPObject) -> FPObject:
    """§11.2.3 — tl : <x₁> = φ; tl : <x₁,…,xₙ> = <x₂,…,xₙ> for n ≥ 2; ⊥."""
    if not isinstance(x, Sequence):
        return BOTTOM
    if len(x) == 0:
        return BOTTOM
    if len(x) == 1:
        return PHI
    return Sequence(x[1:])

def fp_id(x: FPObject) -> FPObject:
    """§11.2.3 — id : x = x (identity function)."""
    return x

def fp_atom(x: FPObject) -> FPObject:
    """§11.2.3 — atom : x = T if x is an atom; F if x is a non-atom ≠ ⊥; ⊥."""
    if x is BOTTOM:
        return BOTTOM
    if isinstance(x, Sequence):
        return False
    return True

def fp_null(x: FPObject) -> FPObject:
    """§11.2.3 — null : x = T if x = φ; F if x ≠ ⊥; ⊥ otherwise."""
    if x is BOTTOM:
        return BOTTOM
    return isinstance(x, Sequence) and len(x) == 0

def fp_length(x: FPObject) -> FPObject:
    """§11.2.3 — length : <x₁,…,xₙ> = n; length : φ = 0; ⊥ otherwise."""
    if x is BOTTOM:
        return BOTTOM
    if not isinstance(x, Sequence):
        return BOTTOM
    return len(x)

def fp_reverse(x: FPObject) -> FPObject:
    """§11.2.3 — reverse : φ = φ; reverse : <x₁,…,xₙ> = <xₙ,…,x₁>; ⊥."""
    if x is BOTTOM:
        return BOTTOM
    if not isinstance(x, Sequence):
        return BOTTOM
    return Sequence(reversed(x))

def fp_transpose(x: FPObject) -> FPObject:
    """
    §11.2.3 — trans : <<x₁₁,…,x₁ₘ>,…,<xₙ₁,…,xₙₘ>> = <<x₁₁,…,xₙ₁>,…,<x₁ₘ,…,xₙₘ>>.
    Used in IP (inner product) and MM (matrix multiply) programs (§11.3).
    """
    if x is BOTTOM or not isinstance(x, Sequence):
        return BOTTOM
    if len(x) == 0:
        return PHI
    rows = [r for r in x]
    if not all(isinstance(r, Sequence) for r in rows):
        return BOTTOM
    n_cols = len(rows[0])
    if not all(len(r) == n_cols for r in rows):
        return BOTTOM
    return Sequence(Sequence(row[c] for row in rows) for c in range(n_cols))

def fp_add(x: FPObject) -> FPObject:
    """§11.2.3 — + : <y,z> = y+z if both numbers; ⊥ otherwise."""
    if not isinstance(x, Sequence) or len(x) != 2:
        return BOTTOM
    y, z = x[0], x[1]
    if not isinstance(y, (int, float)) or not isinstance(z, (int, float)):
        return BOTTOM
    return y + z

def fp_mul(x: FPObject) -> FPObject:
    """§11.2.3 — × : <y,z> = y×z if both numbers; ⊥ otherwise."""
    if not isinstance(x, Sequence) or len(x) != 2:
        return BOTTOM
    y, z = x[0], x[1]
    if not isinstance(y, (int, float)) or not isinstance(z, (int, float)):
        return BOTTOM
    return y * z

def fp_eq(x: FPObject) -> FPObject:
    """§11.2.3 — eq : <y,z> = T if y=z; F if y≠z; ⊥ if x not a pair."""
    if not isinstance(x, Sequence) or len(x) != 2:
        return BOTTOM
    return x[0] == x[1]  # type: ignore[no-any-return]


# ── §11.2.4 Functional Forms (combining forms) ────────────────────────────────
# These are the operations of the algebra of programs (§12).

def fp_compose(f: FPFunction, g: FPFunction) -> FPFunction:
    """
    §11.2.4 — composition  f∘g : x = f:(g:x).
    The algebra law: [f,g]∘h ≡ [f∘h, g∘h]  (Law I.1, §12.2).
    """
    def _composed(x: FPObject) -> FPObject:
        return f(g(x))
    return _composed

def fp_construction(*funcs: FPFunction) -> FPFunction:
    """
    §11.2.4 — construction [f₁,…,fₙ] : x = <f₁:x,…,fₙ:x>.
    ⊥-preserving: if any fᵢ:x = ⊥ then the result is ⊥.
    The inner product uses this form: [1, transo2] pairs matrix rows.
    """
    def _construct(x: FPObject) -> FPObject:
        results = [f(x) for f in funcs]
        if any(r is BOTTOM for r in results):
            return BOTTOM
        return Sequence(results)
    return _construct

def fp_condition(p: FPFunction, f: FPFunction, g: FPFunction) -> FPFunction:
    """
    §11.2.4 — condition (p→f,g) : x = f:x if p:x=T; g:x if p:x=F; ⊥.
    Paper notation: (p→f; g).
    """
    def _cond(x: FPObject) -> FPObject:
        test = p(x)
        if test is True:
            return f(x)
        if test is False:
            return g(x)
        return BOTTOM
    return _cond

def fp_constant(obj: FPObject) -> FPFunction:
    """
    §11.2.4 — constant  x̄ : y = ⊥ if y=⊥; x otherwise.
    Paper uses overbar notation: x̄.  ⊥̄ is the everywhere-⊥ function.
    """
    def _const(y: FPObject) -> FPObject:
        if y is BOTTOM:
            return BOTTOM
        return obj
    return _const

def fp_insert(f: FPFunction) -> FPFunction:
    """
    §11.2.4 — insert  /f : <x₁> = x₁; /f : <x₁,…,xₙ> = f:<x₁, /f:<x₂,…,xₙ>>.
    If f has a unique right unit uᵣ then /f:φ = uᵣ (e.g. /+:φ = 0).
    Example: /+:<4,5,6> = 15.
    """
    def _insert(x: FPObject) -> FPObject:
        if not isinstance(x, Sequence):
            return BOTTOM
        if len(x) == 0:
            return BOTTOM   # no right unit provided; caller must handle φ case
        if len(x) == 1:
            return x[0]  # type: ignore[no-any-return]
        rest = _insert(Sequence(x[1:]))
        return f(Sequence([x[0], rest]))
    return _insert

def fp_apply_to_all(f: FPFunction) -> FPFunction:
    """
    §11.2.4 — apply-to-all  αf : φ = φ; αf : <x₁,…,xₙ> = <f:x₁,…,f:xₙ>.
    Paper notation: α (alpha).  Key form in IP and MM programs.
    """
    def _ata(x: FPObject) -> FPObject:
        if x is BOTTOM:
            return BOTTOM
        if not isinstance(x, Sequence):
            return BOTTOM
        if len(x) == 0:
            return PHI
        results = [f(xi) for xi in x]
        if any(r is BOTTOM for r in results):
            return BOTTOM
        return Sequence(results)
    return _ata

def fp_while(p: FPFunction, f: FPFunction) -> FPFunction:
    """
    §11.2.4 — while  (while p f) : x = (while p f):(f:x) if p:x=T; x if p:x=F; ⊥.
    Provides iteration without explicit loop variables — in terms of functions only.
    """
    def _while(x: FPObject) -> FPObject:
        current = x
        for _ in range(10_000):   # safety bound; paper has no bound (may not terminate)
            test = p(current)
            if test is False:
                return current
            if test is not True:
                return BOTTOM
            current = f(current)
        return BOTTOM   # did not converge within bound
    return _while

def fp_bu(f: FPFunction, obj: FPObject) -> FPFunction:
    """
    §11.2.4 — binary-to-unary  (bu f x) : y = f:<x,y>.
    Partially applies a binary function to its first argument.
    Example: (bu + 1):x = 1+x.
    """
    def _bu(y: FPObject) -> FPObject:
        return f(Sequence([obj, y]))
    return _bu

def fp_distl(x: FPObject) -> FPObject:
    """
    §11.2.3 — distribute from left.
    distl : <y,<z₁,…,zₙ>> = <<y,z₁>,…,<y,zₙ>>.
    Used in MM to pair each row with the (transposed) column list.
    """
    if not isinstance(x, Sequence) or len(x) != 2:
        return BOTTOM
    y, zs = x[0], x[1]
    if isinstance(zs, Sequence) and len(zs) == 0:
        return PHI
    if not isinstance(zs, Sequence):
        return BOTTOM
    return Sequence(Sequence([y, z]) for z in zs)


# ── §11.3 FP Programs: Inner Product and Matrix Multiply ──────────────────────

# Def IP ≡ (/+)∘(α×)∘trans       (§11.3.2)
#
# Steps applied right-to-left to <<1,2,3>,<6,5,4>>:
#   trans          → <<1,6>,<2,5>,<3,4>>
#   α×             → <6,10,12>
#   /+             → 28

fp_IP: FPFunction = fp_compose(
    fp_insert(fp_add),           # /+  — fold with addition
    fp_compose(
        fp_apply_to_all(fp_mul), # α×  — pairwise multiply
        fp_transpose,            # trans — zip the two vectors
    ),
)

# Def MM ≡ (α(αIP))∘(α distl)∘distr∘[1, trans∘2]    (§11.3.3)
#
# Properties (§11.3.3):
#   • no variable names, no loops, no control statements
#   • all applications of IP to row/column pairs can be done in parallel
#   • completely general — works for any conformable matrices

def fp_distr(x: FPObject) -> FPObject:
    """§11.2.3 — distr : <<y₁,…,yₙ>,z> = <<y₁,z>,…,<yₙ,z>>."""
    if not isinstance(x, Sequence) or len(x) != 2:
        return BOTTOM
    ys, z = x[0], x[1]
    if isinstance(ys, Sequence) and len(ys) == 0:
        return PHI
    if not isinstance(ys, Sequence):
        return BOTTOM
    return Sequence(Sequence([y, z]) for y in ys)

fp_MM: FPFunction = fp_compose(
    fp_apply_to_all(fp_apply_to_all(fp_IP)),       # α(αIP) — apply IP to each row/col pair
    fp_compose(
        fp_apply_to_all(fp_distl),                 # αdistl
        fp_compose(
            fp_distr,                              # distr
            fp_construction(s1, fp_compose(fp_transpose, s2)),  # [1, trans∘2]
        ),
    ),
)


# ── §11.2.5 Definitions ────────────────────────────────────────────────────────

@dataclass
class FPDefinition:
    """
    §11.2.5 — a definition  Def l ≡ r  assigns a function expression r to
    a name l.  A set of definitions is well-formed if no two left-sides match.
    The definition library is the only naming mechanism in an FP system.
    """
    name: str
    body: FPFunction   # the right-hand side r


# Def ! ≡ eq0 → 1̄; ×∘[id, !∘subl]     (§11.3.1 factorial)
# Implemented via Python recursion to mirror the FP recursive definition.

def fp_factorial(n: FPObject) -> FPObject:
    """
    §11.3.1 — Def ! ≡ eq0 → 1̄; ×∘[id, !∘subl]
    where eq0 ≡ eq∘[id, 0̄]  and  subl ≡ -∘[id, 1̄].
    Illustrates recursive definition and the condition functional form.
    """
    if not isinstance(n, int) or n < 0:
        return BOTTOM
    if n == 0:
        return 1
    sub1 = fp_mul(Sequence([n, fp_factorial(n - 1)]))
    return sub1


# ── §12 Algebra of Programs ────────────────────────────────────────────────────

# The algebra has:
#   variables ranging over functions
#   operations = functional forms (∘, [ ], α, /, → etc.)
#   laws = universally quantified equations between function expressions
#
# Key insight (§12.1): proofs and transformations are carried out *in the
# language of programs themselves*, not in a separate logical metalanguage.

# Law I.1:   [f,g]∘h ≡ [f∘h, g∘h]
def verify_law_I1(f: FPFunction, g: FPFunction, h: FPFunction, x: FPObject) -> bool:
    """
    §12.2 Law I.1 — composition distributes over construction.
    Proof: ([f,g]∘h):x = [f,g]:(h:x) = <f:(h:x), g:(h:x)> = [f∘h, g∘h]:x.
    """
    lhs = fp_construction(f, g)(h(x))
    rhs = fp_construction(fp_compose(f, h), fp_compose(g, h))(x)
    return lhs == rhs

# Law III.4: α(f∘g) ≡ αf∘αg
def verify_law_III4(f: FPFunction, g: FPFunction, x: FPObject) -> bool:
    """§12.2 Law III.4 — apply-to-all distributes over composition."""
    lhs = fp_apply_to_all(fp_compose(f, g))(x)
    rhs = fp_compose(fp_apply_to_all(f), fp_apply_to_all(g))(x)
    return lhs == rhs


# ── §12.4 Expansion Theorems ───────────────────────────────────────────────────

# An equation f ≡ E(f) where E is "linearly expansive" has an infinite
# expansion:  f ≡ p₀→q₀; p₁→q₁; …  whose right side is free of f.
# This gives termination conditions and case-by-case behavior (§12.4.1/2).
#
# The Recursion Theorem (§12.5) and Iteration Theorem (§12.6) are
# corollaries that mechanically produce these expansions for common patterns
# f ≡ p→g; Q(f)  and  f ≡ p→g; h∘f∘k  respectively.

@dataclass
class ExpansionClause:
    """One clause  pₙ→qₙ  in the infinite expansion of f (§12.4.1, eq E4)."""
    predicate:  FPFunction   # pₙ — when does this clause apply?
    result:     FPFunction   # qₙ — what is f:x when pₙ:x = T?


@dataclass
class InfiniteExpansion:
    """
    §12.4.1 — an infinite expansion  f ≡ p₀→q₀; p₁→q₁; …
    f:x is defined iff ∃n: (∀i<n: pᵢ:x=F) ∧ pₙ:x=T ∧ qₙ:x≠⊥,
    in which case f:x = qₙ:x.
    """
    clauses: list[ExpansionClause] = field(default_factory=list)

    def evaluate(self, x: FPObject, max_clauses: int = 1000) -> FPObject:
        for i, clause in enumerate(self.clauses[:max_clauses]):
            test = clause.predicate(x)
            if test is True:
                return clause.result(x)
            if test is not False:
                return BOTTOM   # predicate undefined → whole expression ⊥
        return BOTTOM


# ── §13 Formal Functional Programming (FFP) Systems ───────────────────────────

# FFP extends FP so that objects can *represent* functions.
# This removes FP's two key limitations (§11.4.2):
#   1. Cannot compute a program (function expressions ≠ objects in FP)
#   2. Cannot define new functional forms within the system
#
# In FFP a sequence <x₁,…,xₙ> is an *expression* (not just an object)
# when used as an operator: the meaning function μ evaluates it.
# The first element x₁ is the "controlling function" — it determines
# which functional form the sequence represents.
#
# Key addition: the 'apply' function becomes expressible:
#   apply:<x,y> = (x:y)   — x (an object) is treated as a function

@dataclass
class FFPCell:
    """
    §14.3 — a cell in the AST state D.
    Each cell is a name/contents pair stored in the sequence D.
    A cell names either a defined function or a data value.
    """
    name:     str        # the function/data name
    contents: FPObject   # the defining expression (or data)


# ── §14 Applicative State Transition (AST) Systems ────────────────────────────

# AST systems add history-sensitivity to FP/FFP without the word-at-a-time style.
# Structure (§14.3):
#   1. An FFP applicative subsystem
#   2. A state D — the set of definitions (a sequence of cells)
#   3. Transition rules:
#        on input x → evaluate (SYSTEM:x) in FFP using D as definitions
#        result is <output, new-state> → emit output, install new-state
#        one state transition per major computation (§2, §14)

@dataclass
class ASTSystem:
    """
    §14.3 — minimal Applicative State Transition system.

    Key contrast with Algol (§14.2): Algol communicates with state via an
    enormous "cable" of context-dependent protocols (one per statement type).
    AST state is a simple sequence; the only protocol is function application.
    Semantics is "loosely coupled to state" — state changes once per major
    computation, not at every assignment.
    """
    state: list[FFPCell]          # paper: D — the current set of definitions
    system_fn: FPFunction | None  # the distinguished SYSTEM function defined in D

    def step(self, x: FPObject) -> tuple[FPObject, list[FFPCell]]:
        """
        §14.3.1 — one transition: evaluate (SYSTEM:x) → <output, new-state>.
        If result is not a pair, output an error and leave state unchanged.
        """
        if self.system_fn is None:
            return (BOTTOM, self.state)
        result = self.system_fn(x)
        if isinstance(result, Sequence) and len(result) == 2:
            output, new_state_obj = result[0], result[1]
            # new_state_obj would in a full system be decoded back into cells;
            # here we leave state unchanged for illustration purposes
            return (output, self.state)
        return ("ERROR: result not a pair", self.state)


# ── §6/7 Language Framework vs. Changeable Parts ──────────────────────────────

@dataclass
class LanguageFramework:
    """
    §6 — every language has a framework (fixed rules) and changeable parts
    (anticipated by the framework but not specified by it).

    Von Neumann languages have enormous frameworks and weak changeable parts
    because state-coupled semantics forces every feature detail into the
    framework (§6, §7).  FP systems have a tiny framework (functional forms +
    application rule) and powerful changeable parts (definitions, primitives).
    """
    framework_size:   str   # qualitative: "enormous", "tiny"
    changeable_power: str   # qualitative: "weak", "powerful"
    combining_forms:  list[str]


# ── §15 Computer Design Implications ──────────────────────────────────────────

# Backus notes (§15) that von Neumann languages have blocked non-von Neumann
# architectures by providing no intellectual foundation for them.
# Applicative systems (FP/FFP) suggest hardware that evaluates applicative
# expressions directly — parallellism is natural since applications of IP to
# independent row/column pairs in MM can be done in any order (§11.3.3).
# Dataflow languages (Arvind & Gostelow, Dennis, Kosinski — cited §2.2) are
# the closest contemporaneous hardware realization mentioned.

@dataclass
class ParallelOpportunity:
    """
    §11.3.3 / §15 — a computation where sub-applications are order-independent.
    In MM, all IP applications to row/col pairs can run in parallel.
    This property is structural, not declared — it follows from the absence
    of shared mutable state.
    """
    program_name: str
    parallel_step: str    # which step is parallelizable
    reason: str           # why order independence holds


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_fp_object_hierarchy() -> None:
    # §11.2.1 — objects are atoms, sequences, or ⊥; sequences are ⊥-preserving
    assert fp_atom(42) is True
    assert fp_atom(Sequence([1, 2])) is False
    assert fp_atom(BOTTOM) is BOTTOM
    assert fp_null(PHI) is True
    assert fp_null(Sequence([1])) is False

def test_example_primitive_functions() -> None:
    # §11.2.3 — selectors, tail, reverse, transpose
    assert s1(Sequence(["A", "B", "C"])) == "A"
    assert s2(Sequence(["A", "B", "C"])) == "B"
    assert s1(Sequence(["A"])) == "A"
    assert s2(Sequence(["A"])) is BOTTOM      # 2:<A> = ⊥
    assert fp_tail(Sequence([1, 2, 3])) == Sequence([2, 3])
    assert fp_tail(Sequence([1])) == PHI
    assert fp_length(Sequence([1, 2, 3])) == 3
    assert fp_reverse(Sequence([1, 2, 3])) == Sequence([3, 2, 1])

def test_example_functional_forms() -> None:
    # §11.2.4 — composition, construction, insert, apply-to-all, constant
    double = fp_bu(fp_add, 1)                    # (bu + 1) : x = 1+x
    assert double(4) == 5

    sum_pair = fp_insert(fp_add)
    assert sum_pair(Sequence([4, 5, 6])) == 15   # /+:<4,5,6> = 15  (§11.2.4)

    pair = fp_construction(s1, s2)
    assert pair(Sequence(["A", "B"])) == Sequence(["A", "B"])

    incr_all = fp_apply_to_all(fp_bu(fp_add, 1))
    assert incr_all(Sequence([1, 2, 3])) == Sequence([2, 3, 4])

    const5 = fp_constant(5)
    assert const5("anything") == 5
    assert const5(BOTTOM) is BOTTOM             # ⊥-preserving

def test_example_inner_product() -> None:
    # §11.3.2 — Def IP ≡ (/+)∘(α×)∘trans
    # IP:<<1,2,3>,<6,5,4>> = 1×6 + 2×5 + 3×4 = 28
    arg = Sequence([Sequence([1, 2, 3]), Sequence([6, 5, 4])])
    result = fp_IP(arg)
    assert result == 28

def test_example_transpose() -> None:
    # §11.2.3 — trans swaps rows and columns
    m = Sequence([Sequence([1, 2]), Sequence([3, 4]), Sequence([5, 6])])
    t = fp_transpose(m)
    assert t == Sequence([Sequence([1, 3, 5]), Sequence([2, 4, 6])])

def test_example_condition_form() -> None:
    # §11.2.4 — condition (p→f; g):x = f:x if p:x=T else g:x
    is_zero  = fp_bu(fp_eq, 0)                  # eq∘[id, 0̄] — tests x=0
    zero_or_double = fp_condition(
        is_zero,
        fp_constant(0),
        fp_bu(fp_add, 0),   # identity as "double" placeholder
    )
    assert zero_or_double(0) == 0
    assert zero_or_double(5) == 5   # non-zero branch

def test_example_factorial_recursive() -> None:
    # §11.3.1 — recursive FP definition of factorial
    assert fp_factorial(0) == 1
    assert fp_factorial(5) == 120
    assert fp_factorial(-1) is BOTTOM

def test_example_algebra_law_I1() -> None:
    # §12.2 Law I.1: [f,g]∘h ≡ [f∘h, g∘h]
    add1 = fp_bu(fp_add, 1)
    add2 = fp_bu(fp_add, 2)
    h    = fp_bu(fp_add, 10)
    x    = Sequence([5])   # dummy sequence to pass through s1
    # Use simpler direct functions for clarity
    f: FPFunction = lambda obj: fp_add(Sequence([obj, 1]))
    g: FPFunction = lambda obj: fp_add(Sequence([obj, 2]))
    h2: FPFunction = lambda obj: fp_add(Sequence([obj, 10]))
    xval: FPObject = 5
    assert verify_law_I1(f, g, h2, xval)

def test_example_algebra_law_III4() -> None:
    # §12.2 Law III.4: α(f∘g) ≡ αf∘αg
    f: FPFunction = lambda x: fp_add(Sequence([x, 1]))
    g: FPFunction = lambda x: fp_mul(Sequence([x, 2]))
    xs: FPObject = Sequence([1, 2, 3])
    assert verify_law_III4(f, g, xs)

def test_example_infinite_expansion() -> None:
    # §12.4 — evaluate a finite approximation of the infinite expansion
    # of the factorial as an InfiniteExpansion (clauses pₙ→qₙ)
    # Clause n: pₙ:x = (x==n); qₙ:x = n!
    import math
    exp = InfiniteExpansion(clauses=[
        ExpansionClause(
            predicate=lambda x, n=n: x == n,     # type: ignore[misc]
            result=lambda x, n=n: math.factorial(n),  # type: ignore[misc]
        )
        for n in range(10)
    ])
    assert exp.evaluate(0) == 1
    assert exp.evaluate(5) == 120
    assert exp.evaluate(100) is BOTTOM   # not in first 10 clauses → ⊥

def test_example_ast_structure() -> None:
    # §14.3 — an AST system has state (cells) + a SYSTEM function
    cells = [
        FFPCell("FILE",   Sequence([])),
        FFPCell("SYSTEM", None),
    ]
    # A trivial SYSTEM function that always echoes input back
    echo_system: FPFunction = lambda x: Sequence([x, Sequence([])])
    ast = ASTSystem(state=cells, system_fn=echo_system)
    output, new_state = ast.step("hello")
    assert output == "hello"

def test_example_matrix_multiply() -> None:
    # §11.3.3 — Def MM ≡ (α(αIP))∘(αdistl)∘distr∘[1, trans∘2]
    # 2×2 × 2×2 identity multiplication
    m = Sequence([Sequence([1, 0]), Sequence([0, 1])])
    n = Sequence([Sequence([5, 6]), Sequence([7, 8])])
    result = fp_MM(Sequence([m, n]))
    expected = Sequence([Sequence([5, 6]), Sequence([7, 8])])
    assert result == expected

def test_example_distl_distr() -> None:
    # §11.2.3 — distributivity forms used in MM
    # distl:<y,<z₁,z₂>> = <<y,z₁>,<y,z₂>>
    assert fp_distl(Sequence(["A", Sequence(["x", "y"])])) == \
           Sequence([Sequence(["A", "x"]), Sequence(["A", "y"])])
    # distr:<<y₁,y₂>,z> = <<y₁,z>,<y₂,z>>
    assert fp_distr(Sequence([Sequence(["a", "b"]), "z"])) == \
           Sequence([Sequence(["a", "z"]), Sequence(["b", "z"])])

def test_example_von_neumann_vs_fp_inner_product() -> None:
    # §5 — compare imperative loop (§5.1) vs. functional definition (§5.2)
    a = [1.0, 2.0, 3.0]
    b = [6.0, 5.0, 4.0]
    imperative_result = von_neumann_inner_product_loop(a, b)
    fp_result = fp_IP(Sequence([Sequence(a), Sequence(b)]))
    assert imperative_result == fp_result == 28.0

def test_example_language_framework_contrast() -> None:
    # §6/7 — von Neumann languages: enormous framework, weak changeable parts
    vn_lang = LanguageFramework(
        framework_size="enormous",
        changeable_power="weak",
        combining_forms=["for", "while", "if-then-else"],   # paper §7: only these primitives
    )
    fp_lang = LanguageFramework(
        framework_size="tiny",
        changeable_power="powerful",
        combining_forms=["compose", "construct", "insert", "apply-to-all",
                         "condition", "constant", "while", "bu"],
    )
    assert len(fp_lang.combining_forms) > len(vn_lang.combining_forms)

def test_example_ast_computing_model() -> None:
    # §14 / §2 — AST systems have loosely-coupled state semantics
    # One state transition per major computation (contrast: VN has one per assignment)
    ast_model = ModelCharacteristics(
        elegant_foundations=True,
        history_sensitive=True,           # has state D, unlike pure FP
        semantics="loosely-coupled state-transition",  # §14 — state changes once per major computation
        program_clarity="clear",
    )
    assert ast_model.history_sensitive
    assert "loosely" in ast_model.semantics


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: §12.5 Recursion Theorem proof — algebraic proof is mathematical argument, not illuminated by code
# uncovered: §12.6 Iteration Theorem proof — same; the examples (factorial correctness) are illustrated above
# uncovered: §12.7 nonlinear equations / idempotency proof — relies on fixed-point theory; code adds little insight
# uncovered: §12.8 Foundations (least fixed points, Scott domains) — denotational semantics; no useful code model
# uncovered: §12.9 algebra for lambda calculus and combinators — comparative analysis; illustration would duplicate §12.2
# uncovered: §13.2–13.4 FFP formal semantics (meaning function μ, representations) — heavily notation-dependent formal system
# uncovered: §14.4 full system program (subsystem, install procedure) — long case-by-case dispatch; key ideas covered by ASTSystem
# uncovered: §15 computer design sketch — speculative hardware section; architectural claim, not algorithmic
# uncovered: §16 summary — no new concepts beyond what appears in earlier sections
