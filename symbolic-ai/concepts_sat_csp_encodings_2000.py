"""
Walsh (2000) — "SAT v CSP"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import FrozenSet, Mapping, NamedTuple, Sequence

# ── Core data structures ───────────────────────────────────────────────────────

# paper §2: "A CSP consists of a set of variables, each with a domain of values,
# and a set of constraints (relations) on the allowed values for specified subsets."

Literal  = str          # paper: literal  — e.g. "x1", "¬x1"
Clause   = FrozenSet[Literal]   # paper: clause   — disjunction of literals
Formula  = list[Clause]         # paper: propositional formula (CNF)

Value    = int          # domain element for a CSP variable
VarName  = str          # CSP variable identifier

@dataclass
class CSPVariable:
    name:   VarName
    domain: list[Value]         # paper §2: "domain of values"

Nogood = tuple[tuple[VarName, Value], ...]   # paper §2: tuple of (var, val) pairs that cannot co-occur

@dataclass
class BinaryCSP:
    """Binary CSP: only binary constraints (§2)."""
    variables:   list[CSPVariable]
    nogoods:     list[Nogood]           # paper: constraint relations expressed as nogoods


# ── SAT → CSP encodings (§3) ───────────────────────────────────────────────────

# Four encodings of a SAT formula into a CSP.
# Each trades off domain size vs. constraint arity vs. how much
# arc-consistency can infer compared to unit propagation.

@dataclass
class DualVariable:
    """
    Paper §3, dual encoding.
    One dual variable Di per clause ci.
    Domain = satisfying truth-value tuples for that clause.
    e.g. clause (x1 ∨ x3) → domain {(T,F),(F,T),(T,T)}
    """
    clause_index: int
    satisfying_tuples: Sequence[tuple[bool, ...]]   # O(2^k) entries for k-literal clause

@dataclass
class DualEncoding:
    """
    paper §3: dual encoding.
    Binary constraints between dual variables whose clauses share propositional variables.
    Constraint: shared variable must be assigned consistently across tuples.
    """
    dual_vars:    list[DualVariable]
    # constraints are pairs of (dual_var_index, dual_var_index) with the consistency rule
    constraints:  list[tuple[int, int]]


@dataclass
class HiddenVariableEncoding:
    """
    paper §3: hidden variable encoding.
    Like dual encoding but adds explicit propositional variables xi ∈ {T,F}.
    Binary constraints between each xi and any Di whose clause mentions xi.
    No direct constraints between dual variables.
    Topology: bipartite — propositional vars on one side, dual vars on the other.
    """
    prop_vars:  list[VarName]               # xi with domain {T, F}
    dual_vars:  list[DualVariable]
    # constraint: (prop_var_name, dual_var_index) — forces consistency
    links:      list[tuple[VarName, int]]


@dataclass
class LiteralEncoding:
    """
    paper §3: literal encoding.
    One variable Di per clause ci.
    Domain = those *literals* (not tuples) that satisfy ci.
    e.g. clause (x1 ∨ x3) → domain {x1, x3}.
    Domain size O(k) vs O(2^k) for dual — can matter significantly for runtime.
    Constraint between Di and Dj iff ci contains a literal whose complement is in cj.
    """
    clause_vars:  list[VarName]             # one per clause
    domains:      list[list[Literal]]       # domain[i] = literals satisfying clause i
    constraints:  list[tuple[int, int]]     # (i, j) where ci and cj have complementary literals


@dataclass
class NonBinaryEncoding:
    """
    paper §3: non-binary encoding.
    Variables xi ∈ {T, F} (propositional).
    One non-binary constraint per clause — its nogoods are assignments that fail the clause.
    e.g. clause (x1 ∨ x2 ∨ ¬x3) → single nogood (F, F, T).
    """
    prop_vars:  list[VarName]
    constraints: list[Nogood]      # one per clause; each nogood is a failing partial assignment


# ── CSP → SAT encodings (§5) ───────────────────────────────────────────────────

@dataclass
class DirectEncoding:
    """
    paper §5: direct encoding of a binary CSP into SAT.
    One propositional variable xij per (CSP variable Xi, domain value j).
    Three kinds of clauses:
      (a) at-least-one: xi1 ∨ … ∨ xim  (each variable must get some value)
      (b) at-most-one: ¬xij ∨ ¬xik for j≠k  (optional; not always added)
      (c) nogood clauses: ¬xij ∨ ¬xpq for each binary nogood (Xi=j, Xp=q)
    """
    at_least_one_clauses: list[Clause]      # (a) above
    at_most_one_clauses:  list[Clause]      # (b) above — optional
    nogood_clauses:       list[Clause]      # (c) above


import math

@dataclass
class LogEncoding:
    """
    paper §5: log encoding of a binary CSP into SAT.
    Uses ⌈log2(m)⌉ propositional variables per CSP variable (m = domain size).
    Variable xij is set iff CSP variable Xi is assigned a value with j-th bit set.
    No at-least-one or at-most-one clauses needed — every complete bit assignment
    corresponds to exactly one domain value.
    Clauses: one per (binary) nogood; plus optional spurious-value exclusion clauses.
    """
    bits_per_var:  int                          # = ceil(log2(m))
    nogood_clauses: list[Clause]                # one per binary nogood
    spurious_exclusions: list[Clause]           # needed when 2^bits > m


def bits_needed(domain_size: int) -> int:
    """paper §5: ⌈log₂(m)⌉ bits per CSP variable in the log encoding."""
    if domain_size <= 1:
        return 1
    return math.ceil(math.log2(domain_size))


# ── Propagation operators ──────────────────────────────────────────────────────

class PropagationResult(NamedTuple):
    """Outcome of a single propagation step."""
    forced_assignments: list[tuple[VarName, Value]]   # inferences made
    domain_wipeout:     bool                           # unsatisfiability detected

def unit_propagation(formula: Formula, assignment: dict[str, bool]) -> PropagationResult:
    """
    paper §2: Davis-Putnam unit propagation rule.
    A unit clause (single unassigned literal) forces that literal to true.
    Repeat until fixpoint or empty clause detected.
    Returns forced assignments and whether an empty clause was generated.
    """
    return PropagationResult([], False)  # stub — structural point is the interface

def arc_consistency(csp: BinaryCSP) -> PropagationResult:
    """
    paper §2: arc-consistency (AC).
    A binary CSP is AC iff every value in every domain has a support in each constraint.
    Removes values lacking support; triggers domain wipeout if any domain empties.
    MAC (Maintaining Arc-Consistency) runs this at every node during search (§2).
    """
    return PropagationResult([], False)  # stub — implementation elided

def generalized_arc_consistency(csp: "NonBinaryCSP") -> PropagationResult:
    """
    paper §2: generalized arc-consistency (GAC) for non-binary constraints.
    For any variable in a constraint and value assigned, compatible values must
    exist for ALL other variables in the constraint.
    nFC0 maintains GAC on constraints with one uninstantiated variable (§2).
    nFC1 also projects constraints and maintains GAC on projections (§2).
    """
    return PropagationResult([], False)  # stub — implementation elided

@dataclass
class NonBinaryCSP:
    """Non-binary CSP used by GAC and the non-binary encoding."""
    variables:   list[CSPVariable]
    constraints: list[Nogood]


# ── Dominance relation and key theorems ───────────────────────────────────────

class DominanceRelation(NamedTuple):
    """
    paper §4: algorithm A dominates algorithm B iff A visits no more branches
    than B under equivalent branching heuristics.
    Strict dominance: A dominates B and ∃ problem where A visits strictly fewer.
    Incomparable: neither dominates the other.
    """
    algorithm_a: str
    algorithm_b: str
    relation:    str    # "dominates" | "strictly_dominates" | "incomparable" | "equivalent"
    encoding:    str    # encoding on which the comparison holds


# Summary of all dominance results from the paper (Theorems 1–16):
DOMINANCE_TABLE: list[DominanceRelation] = [
    # §4.1 dual encoding
    DominanceRelation("DP",  "FC[dual]",  "strictly_dominates", "dual"),         # Thm 2
    DominanceRelation("DP",  "MAC[dual]", "incomparable",        "dual"),         # Thm 3
    # §4.2 hidden variable encoding
    DominanceRelation("MAC", "DP",        "equivalent",          "hidden_var"),   # Thm 5
    DominanceRelation("FC",  "DP",        "equivalent",          "hidden_var"),   # Thm 6
    # §4.3 literal encoding
    DominanceRelation("DP",  "MAC[lit]",  "strictly_dominates", "literal"),      # Thm 8
    # §4.4 non-binary encoding
    DominanceRelation("DP",  "nFC0",      "equivalent",          "non_binary"),   # Thm 10
    DominanceRelation("nFC1","DP",        "strictly_dominates", "non_binary"),   # Thm 11
    # §5.1 direct encoding
    DominanceRelation("DP",  "FC[direct]","equivalent",          "direct"),       # Thm 13
    DominanceRelation("MAC", "DP[direct]","strictly_dominates", "direct"),       # Thm 14
    # §5.2 log encoding
    DominanceRelation("FC",  "DP[log]",   "strictly_dominates", "log"),          # Thm 16
]


# ── AC vs UP strength comparison ──────────────────────────────────────────────

class ACvUPResult(NamedTuple):
    """
    paper §4: comparison of arc-consistency (AC/GAC) with unit propagation (UP).
    'same_inferences': AC iff UP (biconditional).
    'ac_stronger':     AC ⊇ UP strictly (AC catches strictly more unsatisfiability).
    """
    encoding:    str
    result:      str    # "same_inferences" | "ac_stronger"
    theorem:     str

AC_VS_UP: list[ACvUPResult] = [
    ACvUPResult("dual",       "ac_stronger",      "Thm 1"),   # §4.1
    ACvUPResult("hidden_var", "same_inferences",  "Thm 4"),   # §4.2
    ACvUPResult("literal",    "same_inferences",  "Thm 7"),   # §4.3
    ACvUPResult("non_binary", "ac_stronger",      "Thm 9"),   # §4.4 (GAC vs UP)
    ACvUPResult("direct",     "ac_stronger",      "Thm 12"),  # §5.1
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_dual_encoding_domain() -> None:
    # §3: domain of a dual variable for clause (x1 ∨ x3)
    # satisfying truth-value tuples for (x1, x3)
    satisfying = [(True, False), (False, True), (True, True)]
    d = DualVariable(clause_index=0, satisfying_tuples=satisfying)
    assert len(d.satisfying_tuples) == 3   # 2^2 - 1 (all but F,F)


def test_example_literal_encoding_smaller_domains() -> None:
    # §3: literal encoding has O(k) domain vs O(2^k) for dual
    k = 4
    dual_domain_size = 2**k - 1        # worst case satisfying tuples
    literal_domain_size = k            # one literal per satisfying position
    assert literal_domain_size < dual_domain_size


def test_example_log_encoding_bits() -> None:
    # §5: CSP variable with domain size 4 needs 2 bits; size 3 still needs 2 bits
    assert bits_needed(4) == 2
    assert bits_needed(3) == 2   # ⌈log2(3)⌉ = 2; spurious value must be excluded
    assert bits_needed(2) == 1


def test_example_direct_encoding_nogood_clause() -> None:
    # §5.1: nogood (X1=2, X3=1) → clause ¬x12 ∨ ¬x31
    nogood_clause: Clause = frozenset(["¬x12", "¬x31"])
    assert "¬x12" in nogood_clause
    assert "¬x31" in nogood_clause


def test_example_dominance_table_counts() -> None:
    # sanity: each of the 6 encodings appears at least once in the dominance table
    encodings_covered = {r.encoding for r in DOMINANCE_TABLE}
    expected = {"dual", "hidden_var", "literal", "non_binary", "direct", "log"}
    assert expected == encodings_covered


def test_example_ac_vs_up_hidden_var_biconditional() -> None:
    # §4.2 Theorem 4: hidden variable encoding makes AC ↔ UP (unique among encodings)
    hv = [r for r in AC_VS_UP if r.encoding == "hidden_var"]
    assert len(hv) == 1
    assert hv[0].result == "same_inferences"


def test_example_mac_dp_equivalence_hidden_var() -> None:
    # §4.2 Theorems 5–6: MAC ≡ FC ≡ DP on hidden variable encoding
    # both MAC and FC explore the same branches as DP under equivalent heuristics
    hidden_results = [r for r in DOMINANCE_TABLE if r.encoding == "hidden_var"]
    relations = {r.algorithm_a: r.relation for r in hidden_results}
    assert relations["MAC"] == "equivalent"
    assert relations["FC"]  == "equivalent"


def test_example_dp_strictly_dominates_fc_dual() -> None:
    # §4.1 Theorem 2: DP strictly dominates FC on dual encoding
    result = next(r for r in DOMINANCE_TABLE if r.encoding == "dual" and r.algorithm_b == "FC[dual]")
    assert result.relation == "strictly_dominates"
    assert result.algorithm_a == "DP"


def test_example_mac_dp_incomparable_dual() -> None:
    # §4.1 Theorem 3: MAC and DP are incomparable on dual encoding.
    # Each can outperform the other depending on k.
    # k=2: MAC proves unsat without search; k>2: MAC takes 2^(k-1) branches vs DP's 2^(k-1)
    result = next(r for r in DOMINANCE_TABLE if r.encoding == "dual" and r.algorithm_b == "MAC[dual]")
    assert result.relation == "incomparable"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal induction proofs (Thms 1–16) — proofs are mathematical arguments; code doesn't add insight
# uncovered: pure literal and tautology rules in DP — paper explicitly sets them aside as not needed (§2)
# uncovered: WalkSAT / GSAT local search comparison — raised in §7 as an open question, not analyzed in the paper
# uncovered: strong path consistency (Bennaceur's result) — mentioned in §6 related work, not the paper's own contribution
# uncovered: runtime complexity / empirical benchmarks — paper is purely theoretical (branch-count dominance only)
