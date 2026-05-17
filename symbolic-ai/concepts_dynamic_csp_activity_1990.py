"""
Mittal and Falkenhainer (1990) — "Dynamic Constraint Satisfaction"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional

# ── Core vocabulary ───────────────────────────────────────────────────────────

# A variable in the DCSP sense: may or may not be part of any given solution.
# paper: "A variable is called active when it must be part of the solution." (§3)
Domain = list[str]                          # paper: Di = {di1, ..., dik}  (§3)

@dataclass
class Variable:
    name:   str
    domain: Domain
    value:  Optional[str] = None            # None = unassigned; set iff active
    active: bool          = False           # paper: active:vi  (§3)

    # paper: "active:vi ↔ vi = di1 ∨ … ∨ vi = din"  (§3)
    # A variable is assigned a value if and only if it is active.

# ── Activity-constraint types (§4) ────────────────────────────────────────────
# The paper defines four dedicated types; separating them lets the search engine
# check them in decreasing scope order (§6.1): ARV → ARN → RV → RN → CC.

class ActivityKind(Enum):
    RV  = auto()   # Require Variable  (§4.1): P(v1..vj) → active:vk
    ARV = auto()   # Always Require Variable (§4.2): v1∧…∧vj ⇒ vk  (activity-only)
    RN  = auto()   # Require Not       (§4.3): P(v1..vn) ↠ vj  →  ¬active:vj
    ARN = auto()   # Always Require Not (§4.4): v1∧…∧vn ↠ vj  →  ¬active:vj

@dataclass
class ActivityConstraint:
    """paper: CA — constraints about variable activity (§3)."""
    kind:           ActivityKind
    # For RV/RN: antecedent is a predicate over variable assignments.
    # For ARV/ARN: antecedent is purely a set of variable names (activity only).
    antecedent_vars: list[str]              # variable names that form the condition
    antecedent_vals: dict[str, str]         # var → required value (empty for ARV/ARN)
    consequent:      str                    # variable name that becomes (not) active

    # paper: "A constraint is 'run' when it becomes active." (§6.1)
    # ARV/ARN have the largest scope and are checked first (§6.1).

@dataclass
class CompatibilityConstraint:
    """paper: Cc — standard CSP constraints over variable values (§3)."""
    # paper: "active:vi ∧ active:vj ∧ active:vk → P(vi, vj, vk)"
    # If any variable in the constraint is not active, the constraint is trivially
    # satisfied and never checked. (§3)
    variables: list[str]                    # scope of the constraint
    # Predicate represented as required assignment pairs (simplified encoding).
    required:  dict[str, str]               # var → value that must hold (or must not)
    negated:   bool = False                 # True = "must NOT equal"

# ── DCSP problem definition (§3) ──────────────────────────────────────────────

@dataclass
class DCSP:
    """
    paper: "A dynamic constraint satisfaction problem" (§3)

    V  — all variables that may potentially become active.
    VI — non-empty set of initial variables (must be active in every solution).
    Cc — compatibility constraints (standard CSP constraints on values).
    CA — activity constraints (RV, ARV, RN, ARN).

    A solution is a set of (variable, value) pairs such that:
      1. All assigned variables and their values satisfy Cc ∪ CA.
      2. No proper subset of the solution is itself a solution (minimality). (§3)
    """
    variables:               dict[str, Variable]          # V
    initial_variable_names:  list[str]                    # VI ⊆ V
    compatibility:           list[CompatibilityConstraint]  # Cc
    activity:                list[ActivityConstraint]       # CA

    def activate(self, name: str) -> None:
        """Mark a variable active (called when an activity constraint fires)."""
        self.variables[name].active = True

    def deactivate(self, name: str) -> None:
        """Mark a variable not active (ARN / RN consequence)."""
        self.variables[name].active = False

# ── Activity-constraint semantics (§4) ────────────────────────────────────────

def evaluate_rv(constraint: ActivityConstraint, state: dict[str, Variable]) -> bool:
    """
    Require Variable (§4.1): P(v1..vj) → active:vk
    Fires when all antecedent variables are active AND match their required values.
    """
    for var_name, required_val in constraint.antecedent_vals.items():
        var = state.get(var_name)
        if var is None or not var.active or var.value != required_val:
            return False
    return True

def evaluate_arv(constraint: ActivityConstraint, state: dict[str, Variable]) -> bool:
    """
    Always Require Variable (§4.2): v1∧…∧vj ⇒ vk
    Fires as soon as all antecedent variables become active, regardless of their values.
    paper: "make vk active as soon as v1 through vj become active" (§4.2)
    """
    for var_name in constraint.antecedent_vars:
        var = state.get(var_name)
        if var is None or not var.active:
            return False
    return True

def evaluate_rn(constraint: ActivityConstraint, state: dict[str, Variable]) -> bool:
    """
    Require Not (§4.3): P(v1..vn) ↠ vj  →  ¬active:vj
    Fires when antecedent predicate is satisfied; consequent variable must not be active.
    paper: "an inconsistency between an assignment … and another variable being active" (§4.3)
    Can be re-expressed as an ATMS NoGood: P(v1..vn) ∧ active:vj → ⊥
    """
    return evaluate_rv(constraint, state)  # same predicate check; consequence differs

def evaluate_arn(constraint: ActivityConstraint, state: dict[str, Variable]) -> bool:
    """
    Always Require Not (§4.4): v1∧…∧vn ↠ vj  →  ¬active:vj
    Fires on activity of antecedent variables alone, without checking their values.
    """
    return evaluate_arv(constraint, state)

# ── Constraint ordering for search efficiency (§6.1) ──────────────────────────

CONSTRAINT_CHECK_ORDER: list[ActivityKind] = [
    ActivityKind.ARV,   # largest scope: variable activity only
    ActivityKind.ARN,   # largest scope: variable activity only
    ActivityKind.RV,    # medium scope: activity + specific value assignment
    ActivityKind.RN,    # medium scope: activity + specific value assignment
    # CompatibilityConstraint checked last: only when all scoped vars are active
]
# paper: "Constraint checking is ordered to take advantage of the differing scope
# of each constraint type." (§6.1)

# ── ATMS integration (§6.1) ───────────────────────────────────────────────────

@dataclass
class NoGood:
    """
    An inconsistent set of assumptions maintained by the ATMS (§6.1).
    paper: "P(v1,..,vn) ∧ active:vj → ⊥" (§4.3)
    Generated when an RN or ARN constraint fires and the consequent variable is active.
    """
    assignments: dict[str, str]             # var → value assignments in the nogood
    active_vars: list[str]                  # variables that must be active

@dataclass
class ATMSNode:
    """
    Simplified ATMS node: each variable assignment is an assumption.
    paper: "we have implemented the dynamic CSP framework … integrated with an
    assumption-based truth maintenance system (ATMS)." (§6.1)
    ATMS caching: "each constraint need only be run once." (§6.1)
    """
    label:   str                            # the assumption (e.g. "Package=luxury")
    nogoods: list[NoGood] = field(default_factory=list)

# ── Two-level problem space (§6.1, Figure 2) ──────────────────────────────────

class ProblemLevel(Enum):
    ACTIVITY  = auto()   # problem space: which variables are relevant?
    SOLUTION  = auto()   # solution space: what values do active variables take?

# paper: "enabling constraints about variable activity (the problem space) to
# interact with constraints about variable values (the solution space),
# producing the two problem solving levels shown in Figure 2." (§6.1)
#
# ARV / ARN operate at ACTIVITY level.
# RV / RN bridge ACTIVITY → SOLUTION level.
# CC operates purely at SOLUTION level.

# ── Search algorithm sketch (§6.1, Figure 1) ──────────────────────────────────

@dataclass
class SearchState:
    """Mutable state threaded through the DCSP algorithm (Figure 1)."""
    active_queue:  list[str]        # V — unassigned active variables
    solution:      dict[str, str]   # var → assigned value
    backup_needed: bool = False     # paper: BACKUP? flag

def dcsp_step(
    state:   SearchState,
    problem: DCSP,
    nogoods: list[NoGood],
) -> Optional[dict[str, str]]:
    """
    One iteration of the main choose/propagate loop (Figure 1).

    paper algorithm outline:
      while V is not empty:
        if BACKUP? or CONTRADICTION(V, SOLUTION):
            backtrack; if fails → return fail
            BACKUP? ← false
        else if active ARV constraint ci: run ci, add newly activated vars to V
        else if active ARN constraint ci: run ci
        else if active RV constraint ci:  run ci, add newly activated vars to V
        else if active RN constraint ci:  run ci
        else if active CC constraint ci:  run ci
        else:
            vi ← SELECT&DELETE(V)
            value(vi) ← CHOOSE(vi)
            if value(vi) is NULL: BACKUP? ← true
            else: add value(vi) to SOLUTION
      return SOLUTION
    """
    # Stub: full backtracking search with ATMS caching is complex;
    # the structure above is the load-bearing idea.
    ...
    return state.solution

# ── Example: car configuration DCSP (§5.1) ────────────────────────────────────
#
# Variables: Package, Frame, Engine, Battery, Sunroof, AirConditioner, Glass, Opener
# Initial variables: {Package, Frame, Engine}
# Activity constraints 1–12 (mix of RV, ARV, RN, ARN).
# Compatibility constraints 13–18.
#
# Smallest solutions: 4 variables (Package, Frame, Engine, Battery).
# Largest solutions:  all 8 variables.
#
# Key insight: changing VI (the initial variable set) produces a different problem
# with potentially different, non-subset solutions. (§5.1)

CAR_DOMAINS: dict[str, Domain] = {
    "Package":        ["luxury", "deluxe", "standard"],
    "Frame":          ["convertible", "sedan", "hatchback"],
    "Engine":         ["small", "med", "large"],
    "Battery":        ["small", "med", "large"],
    "Sunroof":        ["sr1", "sr2"],
    "AirConditioner": ["ac1", "ac2"],
    "Glass":          ["tinted", "not-tinted"],
    "Opener":         ["auto", "manual"],
}

CAR_INITIAL_VARS = ["Package", "Frame", "Engine"]

# Selected activity constraints from §5.1 (abbreviated):
# C1:  Package=luxury   →  Sunroof          (RV)
# C2:  Package=luxury   →  AirConditioner   (RV)
# C6:  Sunroof   ⇒  Glass                   (ARV — any Sunroof value requires Glass)
# C7:  Engine    ⇒  Battery                 (ARV — any Engine value requires Battery)
# C11: Frame=convertible  ↠  Sunroof        (RN  — convertible incompatible with Sunroof)

# ── Example: model composition DCSP (§5.2) ────────────────────────────────────
#
# Assumption classes map naturally to DCSP variables: each class is a variable
# whose domain is the set of available modeling assumptions. (§5.2)
# Initial variables: {Precision, Can-Geometry} for the pipe-flow query.
#
# This shows DCSP's generality: the same four constraint types express
# "candidate completion" knowledge in a qualitative reasoning setting.

MODEL_DOMAINS: dict[str, Domain] = {
    "Precision":      ["qualitative", "quantitative"],
    "Can-Geometry":   ["quantity(level)", "~quantity(level)"],
    "Can-Capacity":   ["finite-cans", "infinite-cans"],
    "Ontology":       ["energy-flows", "contained-fluids", "particle-dynamics"],
    "Fluid-Density":  ["incompressible", "compressible"],
    "Fluid-Viscosity":["inviscid", "viscous", "non-newtonian"],
    "Flow-Structure": ["laminar", "turbulent"],
}

MODEL_INITIAL_VARS = ["Precision", "Can-Geometry"]

# ── Static CSP comparison (§6.3) ──────────────────────────────────────────────
#
# A logically equivalent static CSP can be obtained by:
#   1. Adding a "null" value to every variable's domain.
#   2. Transforming all constraints so they are trivially satisfied when any
#      scoped variable has the "null" value.
#
# Empirical result: DCSP outperformed the static encoding on all metrics
# (time, backtracks, constraint checks, variable assignments). (§6.3)
# Reason: DCSP starts with a sparse constraint graph; only active constraints
# are ever checked, and many variables never become active. (§7)

NULL_VALUE = "null"   # distinguished value in the static-CSP encoding

def to_static_domain(domain: Domain) -> Domain:
    """Augment a domain with the null value for static-CSP comparison (§6.3)."""
    return domain + [NULL_VALUE]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_three_solution_dcsp() -> None:
    # Illustrates the minimal DCSP from §3 with variables v1–v4.
    # VI = {v1, v2}; solutions are: {v1=a,v2=d}, {v1=b,v2=c,v3=f}, {v1=b,v2=c,v3=e,v4=h}.
    v1 = Variable("v1", ["a", "b"])
    v2 = Variable("v2", ["c", "d"])
    v3 = Variable("v3", ["e", "f"])
    v4 = Variable("v4", ["g", "h"])

    # v1=b → active:v3  (RV activity constraint)
    rv_v3 = ActivityConstraint(
        kind=ActivityKind.RV,
        antecedent_vars=["v1"],
        antecedent_vals={"v1": "b"},
        consequent="v3",
    )
    # v3=e → active:v4  (RV activity constraint)
    rv_v4 = ActivityConstraint(
        kind=ActivityKind.RV,
        antecedent_vars=["v3"],
        antecedent_vals={"v3": "e"},
        consequent="v4",
    )

    state = {"v1": v1, "v2": v2, "v3": v3, "v4": v4}

    # Activate v1 and v2 (initial variables).
    v1.active = True
    v2.active = True

    # If v1=b, RV fires → v3 becomes active.
    v1.value = "b"
    assert evaluate_rv(rv_v3, state)

    # If v3=e, second RV fires → v4 becomes active.
    v3.active = True
    v3.value = "e"
    assert evaluate_rv(rv_v4, state)

def test_example_arv_fires_on_activity_alone() -> None:
    # ARV: Engine ⇒ Battery — Battery becomes active whenever Engine is active,
    # regardless of Engine's value. (§4.2, constraint C7 in §5.1)
    engine  = Variable("Engine",  ["small", "med", "large"], active=True,  value="small")
    battery = Variable("Battery", ["small", "med", "large"], active=False)

    arv = ActivityConstraint(
        kind=ActivityKind.ARV,
        antecedent_vars=["Engine"],
        antecedent_vals={},          # empty: ARV ignores values
        consequent="Battery",
    )
    state = {"Engine": engine, "Battery": battery}
    assert evaluate_arv(arv, state)   # fires because Engine is active

def test_example_rn_incompatibility() -> None:
    # RN: Frame=convertible ↠ Sunroof — convertible frames are incompatible
    # with any sunroof variable being active. (§4.3, constraint C11 in §5.1)
    frame  = Variable("Frame",  ["convertible", "sedan"], active=True, value="convertible")
    sunroof = Variable("Sunroof", ["sr1", "sr2"], active=False)

    rn = ActivityConstraint(
        kind=ActivityKind.RN,
        antecedent_vars=["Frame"],
        antecedent_vals={"Frame": "convertible"},
        consequent="Sunroof",
    )
    state = {"Frame": frame, "Sunroof": sunroof}
    # RN fires → Sunroof must NOT become active.
    assert evaluate_rn(rn, state)

def test_example_compatibility_constraint_trivially_satisfied() -> None:
    # CC is trivially satisfied when any scoped variable is not active. (§3)
    # "Package=standard → AirConditioner ≠ ac2" (constraint C13 in §5.1)
    package = Variable("Package", ["luxury", "deluxe", "standard"], active=True, value="standard")
    ac      = Variable("AirConditioner", ["ac1", "ac2"], active=False)  # not active yet

    cc = CompatibilityConstraint(
        variables=["Package", "AirConditioner"],
        required={"AirConditioner": "ac2"},
        negated=True,   # must NOT be ac2
    )

    # Because AirConditioner is not active, the constraint is trivially satisfied.
    active_scope = [v for v in cc.variables if {"Package": package, "AirConditioner": ac}[v].active]
    assert "AirConditioner" not in active_scope   # constraint not yet active

def test_example_static_csp_encoding() -> None:
    # Demonstrates the null-value static-CSP transformation from §6.3.
    original_domain: Domain = ["small", "med", "large"]
    static_domain = to_static_domain(original_domain)
    assert NULL_VALUE in static_domain
    assert len(static_domain) == len(original_domain) + 1

def test_example_dcsp_problem_construction() -> None:
    # Construct a minimal DCSP for the pipe-flow model composition task (§5.2).
    variables = {
        name: Variable(name, domain)
        for name, domain in MODEL_DOMAINS.items()
    }
    # Mark initial variables active.
    for name in MODEL_INITIAL_VARS:
        variables[name].active = True

    # Can-Geometry ⇒ Can-Capacity (ARV: activity of Can-Geometry requires Can-Capacity)
    arv = ActivityConstraint(
        kind=ActivityKind.ARV,
        antecedent_vars=["Can-Geometry"],
        antecedent_vals={},
        consequent="Can-Capacity",
    )

    dcsp = DCSP(
        variables=variables,
        initial_variable_names=MODEL_INITIAL_VARS,
        compatibility=[],
        activity=[arv],
    )

    assert dcsp.variables["Precision"].active
    assert not dcsp.variables["Can-Capacity"].active
    # After ARV fires (Can-Geometry becomes active), Can-Capacity should activate.
    dcsp.activate("Can-Geometry")
    state = dcsp.variables
    assert evaluate_arv(arv, state)

def test_example_constraint_ordering() -> None:
    # Verifies the paper's prescribed constraint-check order (§6.1).
    # ARV and ARN are checked before RV and RN because they have larger scope
    # (they apply to variable activity regardless of current value assignments).
    assert CONSTRAINT_CHECK_ORDER.index(ActivityKind.ARV) < CONSTRAINT_CHECK_ORDER.index(ActivityKind.RV)
    assert CONSTRAINT_CHECK_ORDER.index(ActivityKind.ARN) < CONSTRAINT_CHECK_ORDER.index(ActivityKind.RN)
    assert CONSTRAINT_CHECK_ORDER.index(ActivityKind.ARV) < CONSTRAINT_CHECK_ORDER.index(ActivityKind.ARN) or \
           CONSTRAINT_CHECK_ORDER.index(ActivityKind.ARN) < CONSTRAINT_CHECK_ORDER.index(ActivityKind.ARV)
    # Both ARV and ARN precede both RV and RN.
    arv_idx = CONSTRAINT_CHECK_ORDER.index(ActivityKind.ARV)
    arn_idx = CONSTRAINT_CHECK_ORDER.index(ActivityKind.ARN)
    rv_idx  = CONSTRAINT_CHECK_ORDER.index(ActivityKind.RV)
    rn_idx  = CONSTRAINT_CHECK_ORDER.index(ActivityKind.RN)
    assert max(arv_idx, arn_idx) < min(rv_idx, rn_idx)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full backtracking search (dcsp_step body) — the loop structure is
#   sketched in pseudocode above; implementing correct ATMS-backed backtracking
#   with dependency tracking requires the full de Kleer ATMS which is complex
#   enough to obscure the DCSP ideas rather than illuminate them.
# uncovered: ATMS label computation and nogood propagation — the paper relies on
#   de Kleer (1986) as a black box; reimplementing ATMS internals would not add
#   insight about the DCSP contribution specifically.
# uncovered: disjunctive activity constraints — the paper explicitly defers these
#   as future work (§6.1, §7); no formal treatment is given.
# uncovered: soundness and minimality proof (§6.1) — the argument is informal
#   prose; code does not add insight over the paper's two-property argument.
# uncovered: heuristics (most-supported variable, fewest-activations value) —
#   mentioned as future work in §7; not formalized in the paper.
# uncovered: configuration knowledge base augmentation with user requirements —
#   described qualitatively in §5.1 but not given a formal representation.
