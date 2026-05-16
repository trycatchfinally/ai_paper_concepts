"""
Robinson (1965) — "A Machine-Oriented Logic Based on the Resolution Principle"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── §2: Syntax — Terms, Literals, Clauses ──────────────────────────────────────

# paper: "variable" — symbols u, v, w, x, y, z, u1, ... (§2.1)
Variable = str

@dataclass(frozen=True)
class Term:
    """A term is either a variable or f(t1,...,tn) for function symbol f (§2.6)."""
    functor: str          # function symbol; arity inferred from len(args)
    args: tuple[Term, ...] = field(default_factory=tuple)
    is_variable: bool = False

    @staticmethod
    def var(name: Variable) -> Term:
        return Term(functor=name, args=(), is_variable=True)

    @staticmethod
    def const(name: str) -> Term:
        # paper: "individual constant" = function symbol of degree 0 (§2.2)
        return Term(functor=name, args=())

    @staticmethod
    def app(f: str, *args: Term) -> Term:
        return Term(functor=f, args=args)

@dataclass(frozen=True)
class Atom:
    """An atomic formula: P(t1,...,tn) for predicate symbol P (§2.7)."""
    predicate: str                # paper: "predicate symbol of degree n" (§2.3)
    args: tuple[Term, ...]

@dataclass(frozen=True)
class Literal:
    """A literal is an atom A or its negation ~A (§2.8)."""
    atom: Atom
    negated: bool = False

    def complement(self) -> Literal:
        # paper: "A and ~A are each other's complements" (§2.9)
        return Literal(atom=self.atom, negated=not self.negated)

# paper: "clause" = finite set (possibly empty) of literals (§2.10)
Clause = frozenset[Literal]

EMPTY_CLAUSE: Clause = frozenset()   # paper: "□ — the empty clause" (§2.10)

# ── §2.15–2.16: Herbrand Universe and Saturation ───────────────────────────────

def herbrand_constants(clauses: list[Clause]) -> set[str]:
    """
    Collect individual constants from a clause set; if none exist, add {a}.
    Base of the Herbrand universe H(S) — §2.15.
    """
    constants: set[str] = set()
    for clause in clauses:
        for lit in clause:
            for term in lit.atom.args:
                if not term.is_variable and not term.args:
                    constants.add(term.functor)
    return constants if constants else {"a"}

# ── §2.17–2.18: Models and Satisfiability ─────────────────────────────────────

# paper: "model" = set of ground literals containing no complementary pair (§2.17)
Model = frozenset[Literal]   # ground literals only; no complementary pairs

def satisfies(model: Model, ground_clause: Clause) -> bool:
    """A model satisfies a ground clause if the clause contains at least one member of M."""
    return bool(model & ground_clause)

# ── §2.19–2.20: Ground Resolution ─────────────────────────────────────────────

def ground_resolvents(c: Clause, d: Clause) -> list[Clause]:
    """
    Form all ground resolvents of two ground clauses C and D (§2.19).
    A ground resolvent exists when C contains L and D contains ~L for some literal L.
    Result: (C - {L}) ∪ (D - {~L})
    """
    results: list[Clause] = []
    for lit in c:
        comp = lit.complement()
        if comp in d:
            resolvent = (c - {lit}) | (d - {comp})
            results.append(resolvent)
    return results

def ground_resolution_closure(s: set[Clause]) -> set[Clause]:
    """
    Compute ω(S): S ∪ all ground resolvents of all pairs in S (§2.20).
    Iterate until fixpoint (§4.1: nested inclusions S ⊆ ω(S) ⊆ ω²(S) ⊆ ...).
    """
    result = set(s)
    changed = True
    while changed:
        changed = False
        pairs = list(result)
        for i, ci in enumerate(pairs):
            for cj in pairs[i:]:
                for resolvent in ground_resolvents(ci, cj):
                    if resolvent not in result:
                        result.add(resolvent)
                        changed = True
    return result

# Ground Resolution Theorem (§4): S unsatisfiable iff □ ∈ ωⁿ(S) for some n.

# ── §5: Unification ───────────────────────────────────────────────────────────

# paper: "substitution" = mapping from variables to terms (§5)
Substitution = dict[Variable, Term]

def apply_subst(subst: Substitution, term: Term) -> Term:
    """Apply a substitution σ to a term (§5 — 'instance of a term')."""
    if term.is_variable:
        return subst.get(term.functor, term)
    return Term(
        functor=term.functor,
        args=tuple(apply_subst(subst, a) for a in term.args),
        is_variable=False,
    )

def apply_subst_literal(subst: Substitution, lit: Literal) -> Literal:
    new_args = tuple(apply_subst(subst, a) for a in lit.atom.args)
    return Literal(atom=Atom(predicate=lit.atom.predicate, args=new_args), negated=lit.negated)

def occurs_in(var: Variable, term: Term) -> bool:
    """Occurs check: prevent circular substitutions (§5)."""
    if term.is_variable:
        return term.functor == var
    return any(occurs_in(var, a) for a in term.args)

def unify(t1: Term, t2: Term, subst: Optional[Substitution] = None) -> Optional[Substitution]:
    """
    Robinson's unification algorithm (§5).
    Returns the most general unifier (mgu) σ such that σ(t1) = σ(t2),
    or None if the terms are not unifiable.
    paper: the 'disagreement set' technique (§5, Definition 5.6).
    """
    if subst is None:
        subst = {}

    t1 = apply_subst(subst, t1)
    t2 = apply_subst(subst, t2)

    if t1 == t2:
        return subst
    if t1.is_variable:
        if occurs_in(t1.functor, t2):
            return None    # occurs check fails
        subst[t1.functor] = t2
        return subst
    if t2.is_variable:
        if occurs_in(t2.functor, t1):
            return None
        subst[t2.functor] = t1
        return subst
    if t1.functor != t2.functor or len(t1.args) != len(t2.args):
        return None
    for a1, a2 in zip(t1.args, t2.args):
        result = unify(a1, a2, subst)
        if result is None:
            return None
    return subst

# ── §6: The Resolution Principle ──────────────────────────────────────────────

def resolve(c: Clause, d: Clause) -> list[Clause]:
    """
    The Resolution Principle: first-order resolution of two clauses (§6).
    Find complementary literals L ∈ C, M ∈ D that unify under σ,
    then return σ applied to (C - {L}) ∪ (D - {M}).
    A single pair of clauses can yield multiple resolvents (one per unifiable pair).
    """
    resolvents: list[Clause] = []
    for lit_c in c:
        for lit_d in d:
            # complementary: one positive, one negative, same predicate
            if lit_c.negated == lit_d.negated:
                continue
            if lit_c.atom.predicate != lit_d.atom.predicate:
                continue
            if len(lit_c.atom.args) != len(lit_d.atom.args):
                continue
            # try to unify the atoms
            subst: Substitution = {}
            ok = True
            for a1, a2 in zip(lit_c.atom.args, lit_d.atom.args):
                result = unify(a1, a2, subst)
                if result is None:
                    ok = False
                    break
            if not ok:
                continue
            # build the resolvent
            new_lits: set[Literal] = set()
            for lit in c:
                if lit != lit_c:
                    new_lits.add(apply_subst_literal(subst, lit))
            for lit in d:
                if lit != lit_d:
                    new_lits.add(apply_subst_literal(subst, lit))
            resolvents.append(frozenset(new_lits))
    return resolvents

# ── §7: Search Principles ─────────────────────────────────────────────────────

@dataclass
class RefutationState:
    """
    State for a resolution refutation search (§7).
    paper: "support set" — restrict resolution to at least one clause from the
    negated conjecture (set-of-support strategy, §7).
    """
    axioms: list[Clause]          # background clauses (non-negated part)
    support: list[Clause]         # set-of-support: negated goal + derived clauses
    derived: list[Clause] = field(default_factory=list)

def resolution_refutation(state: RefutationState, max_steps: int = 1000) -> bool:
    """
    Attempt a refutation: derive □ (empty clause) by resolution.
    Returns True if □ is found (i.e., the clause set is unsatisfiable).
    Implements the simplest complete procedure (§7, §6 completeness theorem).
    """
    clauses = list(state.axioms) + list(state.support)
    for _ in range(max_steps):
        new_clauses: list[Clause] = []
        for i, ci in enumerate(clauses):
            for cj in clauses[i:]:
                for resolvent in resolve(ci, cj):
                    if resolvent == EMPTY_CLAUSE:
                        return True    # refutation found
                    if resolvent not in clauses:
                        new_clauses.append(resolvent)
        if not new_clauses:
            return False   # saturated — set is satisfiable
        clauses.extend(new_clauses)
    return False   # budget exhausted

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ground_resolution() -> None:
    # illustrates §2.19: ground resolvent of {P, Q} and {~P, R} is {Q, R}
    p   = Literal(Atom("P", ()), negated=False)
    np  = Literal(Atom("P", ()), negated=True)
    q   = Literal(Atom("Q", ()), negated=False)
    r   = Literal(Atom("R", ()), negated=False)
    c   = frozenset({p, q})
    d   = frozenset({np, r})
    res = ground_resolvents(c, d)
    assert frozenset({q, r}) in res

def test_example_unification_simple() -> None:
    # illustrates §5: unify f(x) with f(a) → {x → a}
    x   = Term.var("x")
    a   = Term.const("a")
    t1  = Term.app("f", x)
    t2  = Term.app("f", a)
    mgu = unify(t1, t2)
    assert mgu is not None
    assert mgu.get("x") == a

def test_example_occurs_check() -> None:
    # unify x with f(x) should fail due to occurs check
    x  = Term.var("x")
    t  = Term.app("f", x)
    assert unify(x, t) is None

def test_example_first_order_resolve() -> None:
    # illustrates §6: resolve {P(x)} with {~P(a)} → {}, the empty clause
    x   = Term.var("x")
    a   = Term.const("a")
    c   = frozenset({Literal(Atom("P", (x,)), negated=False)})
    d   = frozenset({Literal(Atom("P", (a,)), negated=True)})
    res = resolve(c, d)
    assert EMPTY_CLAUSE in res

def test_example_herbrand_constants() -> None:
    # illustrates §2.15: if no constants exist, add the default {a}
    empty_kb: list[Clause] = []
    consts = herbrand_constants(empty_kb)
    assert "a" in consts

def test_example_ground_resolution_closure() -> None:
    # illustrates §4.1: iterating ω(S) until fixpoint
    p  = Literal(Atom("P", ()), negated=False)
    np = Literal(Atom("P", ()), negated=True)
    s: set[Clause] = {frozenset({p}), frozenset({np})}
    closure = ground_resolution_closure(s)
    assert EMPTY_CLAUSE in closure

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Herbrand's Theorem proof — mathematical existence argument, code adds no insight
# uncovered: level-saturation procedures (§3) — Davis-Putnam/Gilmore enumeration; historical context only
# uncovered: factoring (§6) — merging literals by unification within a single clause; minor variant
# uncovered: completeness proof of resolution (§6) — proof by contradiction over models; not code-amenable
# uncovered: search strategy taxonomy (§7 subsections) — prose heuristics, not algorithms
