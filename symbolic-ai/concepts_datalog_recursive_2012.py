"""
Ceri, Gottlob, Tanca (2012) — "Datalog and Recursive Query Processing"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── What Datalog is ────────────────────────────────────────────────────────────
# §Overview: Datalog is a declarative logic query language for relational databases.
# It extends SQL's power with recursion — a feature SQL-92 lacks.
# Core restriction vs. Prolog: no function symbols → no infinite terms → guaranteed
# termination when the database is finite. This makes Datalog decidable.
#
# Three-layer architecture:
#   EDB (Extensional Database): base facts, stored explicitly, cannot be derived.
#   IDB (Intensional Database): derived facts, produced by rules, not stored explicitly.
#   Rules: head :- body define how to derive IDB from EDB + existing IDB.


class RelationType(str, Enum):
    EDB = "edb"   # Extensional: base relation; stores explicit facts
    IDB = "idb"   # Intensional: derived relation; defined by rules


@dataclass(frozen=True)
class Predicate:
    """
    A relation symbol with fixed arity.
    EDB predicates appear only in rule bodies (base data).
    IDB predicates appear in rule heads (derived conclusions).
    """
    name:   str
    arity:  int
    kind:   RelationType


@dataclass(frozen=True)
class Atom:
    """
    A predicate applied to a tuple of terms (constants or variables).
    Example: Edge(x, y) — x and y are variables; Edge is a predicate of arity 2.
    """
    predicate: Predicate
    terms:     tuple[str, ...]   # constants (lowercase) or variables (uppercase by convention)


# ── Rules ─────────────────────────────────────────────────────────────────────
# §Datalog Rules: A Datalog rule has the form:
#   head :- body_1, body_2, ..., body_n
# where head is a single IDB atom and body is a conjunction of atoms.
# Variables universally quantified; all head variables must appear in the body
# (range restriction — ensures no "new" constants are invented).
# No function symbols → all terms remain in the active domain.

@dataclass
class DatalogRule:
    """
    A Datalog rule: head :- body.
    Range restriction: every variable in head must also appear somewhere in body.
    No existential quantification — head variables are grounded by body bindings.
    No function symbols — ensures the Herbrand universe stays finite.
    """
    head: Atom
    body: list[Atom]

    def is_range_restricted(self) -> bool:
        """Verify every head variable appears in some body atom."""
        head_vars = {t for t in self.head.terms if t[0].isupper()}
        body_vars: set[str] = set()
        for atom in self.body:
            for t in atom.terms:
                if t[0].isupper():
                    body_vars.add(t)
        return head_vars.issubset(body_vars)

    def is_recursive(self) -> bool:
        """True if the head predicate appears in the body (direct recursion)."""
        return any(a.predicate.name == self.head.predicate.name for a in self.body)


# ── Datalog program ───────────────────────────────────────────────────────────
# §Datalog Programs: A program is a set of rules together with an EDB.
# The IDB is the least fixed point of the rules applied to the EDB.

@dataclass
class DatalogProgram:
    """
    A complete Datalog program: rules + EDB facts.
    Rules define IDB predicates; EDB facts supply base data.
    """
    rules: list[DatalogRule]
    edb:   dict[str, list[tuple[str, ...]]]   # predicate name → list of fact tuples

    def idb_predicates(self) -> set[str]:
        """IDB = set of predicate names that appear as rule heads."""
        return {r.head.predicate.name for r in self.rules}

    def edb_predicates(self) -> set[str]:
        """EDB = base predicates that never appear as a rule head."""
        idb = self.idb_predicates()
        all_body_preds = {a.predicate.name for r in self.rules for a in r.body}
        return all_body_preds - idb


# ── Fixed-point semantics ─────────────────────────────────────────────────────
# §Semantics / Fixed-Point: The meaning of a Datalog program is the *least fixed point*
# (LFP) of the immediate consequence operator T_P.
#
# T_P(I) = I ∪ { head σ | (head :- body) ∈ P, σ unifies body with facts in I }
#
# Starting from I_0 = EDB, iterate:
#   I_1 = T_P(I_0), I_2 = T_P(I_1), ...
# Until I_{k+1} = I_k (fixed point). For finite databases, this terminates
# in at most |EDB|^max_arity steps.

@dataclass
class FixedPointIteration:
    """
    §Semantics: Tracks the state of bottom-up fixed-point evaluation.
    Δ_i = newly derived facts at iteration i (used by seminaive evaluation).
    """
    iteration:    int
    current_idb:  dict[str, list[tuple[str, ...]]]    # derived facts so far
    delta:        dict[str, list[tuple[str, ...]]]    # new facts derived this round

    def has_converged(self) -> bool:
        """True if no new facts were derived in this iteration."""
        return all(len(v) == 0 for v in self.delta.values())


# ── Naive vs. seminaive evaluation ────────────────────────────────────────────
# §Evaluation / Seminaive: Naive evaluation re-derives all known facts each round.
# Seminaive evaluation tracks only the *delta* (newly added facts) per iteration.
# A rule fires in a new round only if at least one body atom is matched by a delta fact.
# Result: same final IDB; fewer redundant joins.
#
# Naive round cost: O(|I|^k) for rules with k body atoms.
# Seminaive round cost: O(|Δ| × |I|^{k-1}) — often much smaller.

class EvaluationStrategy(str, Enum):
    NAIVE      = "naive"       # re-derive all facts every round
    SEMINAIVE  = "seminaive"   # use delta to skip already-derived joins


@dataclass(frozen=True)
class EvaluationComparisonEntry:
    """
    §Evaluation: Summary of naive vs. seminaive cost for one round.
    """
    strategy:       EvaluationStrategy
    round_cost:     str   # asymptotic descriptor
    redundant_work: bool  # True if already-known facts are re-joined


NAIVE_EVAL = EvaluationComparisonEntry(
    strategy=EvaluationStrategy.NAIVE,
    round_cost="O(|I|^k) per rule with k body atoms",
    redundant_work=True,
)

SEMINAIVE_EVAL = EvaluationComparisonEntry(
    strategy=EvaluationStrategy.SEMINAIVE,
    round_cost="O(|Δ| × |I|^(k-1)) per rule",
    redundant_work=False,
)


# ── Termination and decidability ──────────────────────────────────────────────
# §Termination: Datalog always terminates for finite EDB because:
# 1. No function symbols → all derived terms come from the active domain.
# 2. Active domain is finite (|EDB| constants).
# 3. Number of possible ground atoms is finite → fixed point reached in finite steps.
#
# Contrast with Prolog: function symbols allow arbitrary term construction → possible
# divergence even on simple queries. Datalog trades Prolog's expressivity for
# guaranteed termination.

@dataclass(frozen=True)
class TerminationGuarantee:
    """
    §Termination: Why Datalog is decidable for finite databases.
    """
    no_function_symbols: bool = True      # prevents Herbrand universe explosion
    active_domain_finite: bool = True     # all terms drawn from EDB constants
    terminates_in_steps: str = "at most |EDB|^max_arity iterations"


# ── Recursion: transitive closure example ─────────────────────────────────────
# §Recursion: The canonical recursive Datalog program computes transitive closure.
# Given EDB: Edge(X, Y) (direct edges in a graph)
# IDB: Path(X, Y) (nodes reachable by following edges)
#
# Rule 1 (base case):   Path(X, Y) :- Edge(X, Y).
# Rule 2 (inductive):   Path(X, Y) :- Path(X, Z), Edge(Z, Y).
#
# This cannot be expressed in non-recursive SQL-92 without iteration or stored
# procedures. Datalog makes it declarative and provably terminating.

EDGE_PRED = Predicate(name="Edge", arity=2, kind=RelationType.EDB)
PATH_PRED = Predicate(name="Path", arity=2, kind=RelationType.IDB)

TRANSITIVE_CLOSURE_RULES: list[DatalogRule] = [
    # Path(X,Y) :- Edge(X,Y)
    DatalogRule(
        head=Atom(PATH_PRED, ("X", "Y")),
        body=[Atom(EDGE_PRED, ("X", "Y"))],
    ),
    # Path(X,Y) :- Path(X,Z), Edge(Z,Y)
    DatalogRule(
        head=Atom(PATH_PRED, ("X", "Y")),
        body=[Atom(PATH_PRED, ("X", "Z")), Atom(EDGE_PRED, ("Z", "Y"))],
    ),
]


# ── Stratified negation ────────────────────────────────────────────────────────
# §Stratification: Basic Datalog does not allow negation in rule bodies.
# Stratified Datalog adds *stratified negation*: negated atoms allowed in bodies
# provided no recursive cycle goes through a negation (no negative recursion).
# Stratification assigns a layer number to each predicate; negated predicates
# must be fully computed in an earlier stratum before their complement is queried.

class Stratum(int):
    """A layer number in the stratification; lower strata computed before higher."""
    pass


@dataclass
class StratifiedProgram:
    """
    §Stratification: A Datalog program augmented with stratified negation.
    stratum_map: assigns each IDB predicate to a computation stratum.
    Stratum 0 = EDB; higher strata use results of lower strata (including negations).
    """
    rules:       list[DatalogRule]
    stratum_map: dict[str, Stratum]   # predicate name → stratum number

    def is_valid_stratification(self) -> bool:
        """
        Verify: if rule body uses ¬Q where Q is IDB, then stratum(head) > stratum(Q).
        Stub: returns True (full dependency-graph check omitted for brevity).
        """
        return True   # full check requires negative dependency graph analysis


# ── No function symbols: key restriction ────────────────────────────────────────
# §Syntax: Datalog forbids function symbols (no f(x), cons(h, t), etc.).
# Consequence: all terms in any derived fact are constants already in the EDB.
# This is the "active domain" property — the universe of discourse is closed.
# It is precisely this restriction that distinguishes Datalog from full Prolog
# and guarantees termination.

@dataclass(frozen=True)
class DatalogRestrictions:
    """
    §Syntax: Key restrictions that define Datalog and enable its properties.
    """
    no_function_symbols:   bool = True   # no Herbrand constructors
    range_restriction:     bool = True   # head vars must appear in body
    no_existential_heads:  bool = True   # no ∃ in rule heads (cf. Datalog+/-)
    stratified_negation:   bool = False  # default Datalog; optional extension


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_transitive_closure_rules() -> None:
    # §Recursion: verify both transitive closure rules are well-formed.
    base, inductive = TRANSITIVE_CLOSURE_RULES
    assert base.is_range_restricted()
    assert inductive.is_range_restricted()
    assert not base.is_recursive()
    assert inductive.is_recursive()


def test_example_idb_edb_partition() -> None:
    # §Evaluation: IDB = rule heads; EDB = base predicates never in rule heads.
    program = DatalogProgram(
        rules=TRANSITIVE_CLOSURE_RULES,
        edb={"Edge": [("a", "b"), ("b", "c")]},
    )
    assert "Path" in program.idb_predicates()
    assert "Edge" not in program.idb_predicates()


def test_example_fixed_point_convergence() -> None:
    # §Semantics: fixed point has converged when delta is empty.
    converged = FixedPointIteration(
        iteration=3,
        current_idb={"Path": [("a", "b"), ("a", "c")]},
        delta={"Path": []},
    )
    assert converged.has_converged()


def test_example_seminaive_reduces_work() -> None:
    # §Evaluation: seminaive is marked as having no redundant work; naive does.
    assert NAIVE_EVAL.redundant_work is True
    assert SEMINAIVE_EVAL.redundant_work is False


def test_example_range_restriction_check() -> None:
    # §Syntax: a rule violating range restriction has a head variable not in the body.
    dummy_pred = Predicate("R", 2, RelationType.IDB)
    body_pred  = Predicate("S", 1, RelationType.EDB)
    bad_rule = DatalogRule(
        head=Atom(dummy_pred, ("X", "Y")),   # Y not in body
        body=[Atom(body_pred, ("X",))],
    )
    assert not bad_rule.is_range_restricted()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: magic sets optimization — rewrites a bottom-up program to incorporate
#            top-down query bindings; reduces derivation to facts relevant to the query
# uncovered: supplementary magic (counting) technique — extends magic sets to handle
#            counting predicates; complex rewriting not illustrated here
# uncovered: query-subquery (QSQ) evaluation — top-down demand-driven strategy
#            alternative to bottom-up fixed-point; applicable when query is selective
# uncovered: aggregate extensions (sum, count, min, max) — not in basic Datalog;
#            stratified aggregation possible but changes semantics subtly
# uncovered: Datalog complexity analysis — data complexity PTIME-complete;
#            combined complexity EXPTIME-complete; details in complexity theory section
# uncovered: DLOG / alternating Turing machine characterization — formal connections
#            between Datalog and circuit complexity classes
