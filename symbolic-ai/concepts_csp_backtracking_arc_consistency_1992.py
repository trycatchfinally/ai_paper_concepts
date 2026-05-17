"""
Kumar (1992) — "Algorithms for Constraint-Satisfaction Problems: A Survey"
AI Magazine 13(1):32-44.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

# ── §1  CSP Definition ────────────────────────────────────────────────────────

# paper: "We are given a set of variables, a finite and discrete domain for
# each variable, and a set of constraints."  (§1, p.2)

Variable = str                                  # paper: V_i
Value    = str                                  # element of a domain D_i
Domain   = set[Value]                           # paper: D_i — finite, discrete

# A binary constraint is a set of permitted (x, y) pairs.
# paper: "each constraint … limits the combinations of values" (§1)
BinaryConstraint = set[tuple[Value, Value]]     # paper: binary predicate C_{ij}

@dataclass
class BinaryCSP:
    """A binary constraint satisfaction problem (§1).

    paper: "binary CSP" — each constraint is unary or binary; n-ary CSPs can
    be converted to an equivalent binary form (Rossi 1989, cited p.2).
    """
    variables:   list[Variable]
    domains:     dict[Variable, Domain]         # paper: D_i for each V_i
    constraints: dict[tuple[Variable, Variable], BinaryConstraint]
    # paper: constraint graph — nodes = variables, arcs = binary constraints (§1)

    def permitted(self, vi: Variable, x: Value,
                  vj: Variable, y: Value) -> bool:
        """Return True iff (x, y) satisfies the constraint between vi and vj."""
        key = (vi, vj)
        if key in self.constraints:
            return (x, y) in self.constraints[key]
        key2 = (vj, vi)
        if key2 in self.constraints:
            return (y, x) in self.constraints[key2]
        return True  # no constraint between these two variables

    def neighbors(self, vi: Variable) -> list[Variable]:
        """Variables connected to vi by a binary constraint."""
        result = []
        for (a, b) in self.constraints:
            if a == vi and b not in result:
                result.append(b)
            elif b == vi and a not in result:
                result.append(a)
        return result

# ── §2  Generate-and-Test ────────────────────────────────────────────────────

# paper: "generate-and-test (GT) paradigm … each possible combination of the
# variables is systematically generated and then tested" (§2, p.3)
# Complexity: |D_1| × |D_2| × … × |D_n|  — Cartesian product.

def generate_and_test(csp: BinaryCSP) -> Optional[dict[Variable, Value]]:
    """Enumerate every complete assignment, return first satisfying one.

    paper: GT — baseline against which all other algorithms are measured (§4).
    Number of combinations = size of Cartesian product of all domains (§2).
    """
    import itertools
    variables = csp.variables
    domains   = [list(csp.domains[v]) for v in variables]
    for combo in itertools.product(*domains):
        assignment = dict(zip(variables, combo))
        if _check_all_constraints(csp, assignment):
            return assignment
    return None

def _check_all_constraints(csp: BinaryCSP,
                           assignment: dict[Variable, Value]) -> bool:
    for (vi, vj), allowed in csp.constraints.items():
        if vi in assignment and vj in assignment:
            if (assignment[vi], assignment[vj]) not in allowed:
                return False
    return True

# ── §2  Backtracking (BT) ────────────────────────────────────────────────────

# paper: "backtracking (BT) paradigm … variables are instantiated sequentially.
# As soon as all the variables relevant to a constraint are instantiated, the
# validity of the constraint is checked." (§2, p.3)
# paper: BT = GT + AC 1/5  (Figure 6, p.12; after Nadel 1988)

def backtrack(csp: BinaryCSP,
              assignment: dict[Variable, Value],
              order: list[Variable]) -> Optional[dict[Variable, Value]]:
    """Depth-first search with constraint checking on partial assignments (§2).

    paper: "backtrack method essentially performs a depth-first search (Kumar
    1987) of the space of potential solutions" (§2, p.3).
    """
    if len(assignment) == len(order):
        return assignment
    vi = order[len(assignment)]
    for x in csp.domains[vi]:
        if _consistent_with_partial(csp, vi, x, assignment):
            assignment[vi] = x
            result = backtrack(csp, assignment, order)
            if result is not None:
                return result
            del assignment[vi]
    return None  # paper: triggers backtracking to most recently assigned variable

def _consistent_with_partial(csp: BinaryCSP, vi: Variable, x: Value,
                              assignment: dict[Variable, Value]) -> bool:
    """Check vi=x against all already-instantiated neighbors."""
    for vj, y in assignment.items():
        if not csp.permitted(vi, x, vj, y):
            return False
    return True

# ── §2  Thrashing and Node/Arc Inconsistency ─────────────────────────────────

# paper: "thrashing … search in different parts of the space keeps failing for
# the same reasons" (§2, p.3; Gaschnig 1979).
#
# paper: "node inconsistency" — a value in D_i that violates a unary constraint
# on V_i; removed by preprocessing (§2, p.3; Mackworth 1977a).
#
# paper: "lack of arc consistency" — V_i=a forces V_j to fail for any V_k
# assignment between them; every branch through V_i=a will thrash (§2, p.4).

def node_consistency(csp: BinaryCSP,
                     unary: dict[Variable, set[Value]]) -> None:
    """Remove values violating unary predicates P_i before search (§2, p.3).

    paper: "Thrashing due to node inconsistency can be eliminated by simply
    removing those values from the domains D_i … that do not satisfy unary
    predicate P_i." (§2, p.4)
    """
    for vi, allowed_vals in unary.items():
        csp.domains[vi] &= allowed_vals

# ── §3  Arc Consistency: REVISE, AC-1, AC-3 ──────────────────────────────────

# paper: "Arc (V_i, V_j) is arc consistent if for every value x in the current
# domain of V_i there is some value y in the domain of V_j such that … the
# binary constraint between V_i and V_j is permitted." (§3, p.4)
# paper: arc consistency is directional — (V_i,V_j) consistent ≠ (V_j,V_i) (§3)

def revise(csp: BinaryCSP, vi: Variable, vj: Variable) -> bool:
    """Make arc (vi, vj) consistent by pruning domain of vi (§3, p.5).

    paper: "REVISE(V_i, V_j)" — deletes from D_i every x for which no
    supporting y exists in D_j.  Returns True iff the domain shrank.
    Source: Mackworth (1977a).
    """
    deleted = False
    to_remove = set()
    for x in csp.domains[vi]:
        # paper: "if there is no such v_j in D_j such that (x, v_j) is consistent"
        if not any(csp.permitted(vi, x, vj, y) for y in csp.domains[vj]):
            to_remove.add(x)
            deleted = True
    csp.domains[vi] -= to_remove
    return deleted  # paper: DELETE flag

def ac1(csp: BinaryCSP) -> None:
    """Achieve arc consistency for whole graph by re-revising all arcs (§3, p.5).

    paper: "procedure AC-1 … Q ← {(V_i,V_j) ∈ arcs(G), i≠j}; repeat … until
    not(CHANGE)" (§3, p.5; Mackworth 1977a).
    Complexity: O(e·d³) where e = arcs, d = domain size (§3, p.6).
    Drawback: any revision forces ALL arcs to be re-examined next iteration.
    """
    arcs = [(vi, vj) for (vi, vj) in csp.constraints if vi != vj]
    # add reverse arcs too (arc consistency is directional)
    arcs += [(vj, vi) for (vi, vj) in csp.constraints if vi != vj]
    changed = True
    while changed:
        changed = False
        for (vi, vj) in arcs:
            if revise(csp, vi, vj):
                changed = True

def ac3(csp: BinaryCSP) -> None:
    """Achieve arc consistency using a work-queue of affected arcs only (§3, p.6).

    paper: "procedure AC-3 … performs re-revision only for those arcs that are
    possibly affected by a previous revision" (§3, p.6; Mackworth 1977a).
    Waltz (1975) line-labelling algorithm is a special case (equivalent to AC-2).
    Complexity: O(e·d²) — optimal worst case (Mohr & Henderson 1986, cited §3).
    """
    # Q = all directed arcs initially
    queue: set[tuple[Variable, Variable]] = set()
    for (vi, vj) in csp.constraints:
        if vi != vj:
            queue.add((vi, vj))
            queue.add((vj, vi))

    while queue:
        (vk, vm) = queue.pop()
        if revise(csp, vk, vm):
            # paper: "Q ← ∪ {(V_i, V_k) such that (V_i,V_k) ∈ arcs(G), i≠k, i≠m}"
            # — arcs whose tail points into vk may now be violated
            for vi in csp.neighbors(vk):
                if vi != vm:
                    queue.add((vi, vk))

# ── §3  K-Consistency and Strong K-Consistency ───────────────────────────────

# paper: "A constraint graph is K-consistent if … choose values of any K-1
# variables satisfying all constraints among them; then choose any Kth variable
# — there exists a value satisfying all constraints among these K." (§3, p.8)
#
# paper: "strongly K-consistent" iff J-consistent for all J ≤ K (§3, p.8).
# - Node consistency  ≡ strong 1-consistency  (§3, p.8)
# - Arc consistency   ≡ strong 2-consistency  (§3, p.8)
#
# paper: Theorem 1 — if graph is strongly K-consistent and K > width(graph),
# a backtrack-free ordering exists (Freuder 1982; cited §3, p.9–10).

# ── §3  Constraint Graph Width and Backtrack-Free Search ─────────────────────

# paper: "width at a vertex in an ordered constraint graph is the number of
# constraint arcs that lead from the vertex to previous vertices (in the linear
# order)." Width of an ordering = max vertex width. Width of graph = min over
# all orderings. (§3, p.9)
#
# paper: tree-structured constraint graphs have width 1 — can be solved without
# backtracking once made arc- and node-consistent (§3, p.10).

def graph_width(adjacency: dict[Variable, list[Variable]],
                ordering: list[Variable]) -> int:
    """Compute the width of this ordering of the constraint graph (§3, p.9).

    paper: width at v_i = |{v_j : j < i and (v_j, v_i) is a constraint arc}|.
    """
    pos = {v: i for i, v in enumerate(ordering)}
    max_width = 0
    for v in ordering:
        w = sum(1 for u in adjacency.get(v, []) if pos[u] < pos[v])
        if w > max_width:
            max_width = w
    return max_width

# ── §3  Cycle Cutset Decomposition ───────────────────────────────────────────

# paper: "Any given constraint graph can be made a tree after deleting certain
# vertices such that all cycles are removed. This set of vertices is called the
# cycle-cutset." (§3 / §6, p.16; Dechter 1986)
# If cutset size = m, solve in d^m + (n-m)·d² steps instead of d^n. (§6, p.16)

@dataclass
class CycleCutsetPlan:
    """Decompose a CSP into cutset + tree remainder (§6, p.16).

    paper: "first instantiate all variables in the cycle-cutset, and then solve
    the resulting tree-structured CSPs without backtracking" (Dechter 1986).
    """
    cutset_vars:  list[Variable]   # paper: cycle-cutset — set of vertices
    tree_vars:    list[Variable]   # paper: remaining tree-structured subgraph

# ── §4  Algorithm Hierarchy: GT, BT, FC, PL, FL, RFL ────────────────────────

# paper Figure 6: algorithms as combinations of tree search + arc consistency
# fraction applied at each search node (Nadel 1988, p.12):
#   GT  = pure generate-and-test        (AC 0)
#   BT  = GT + AC 1/5                   (tiny fraction of AC at each node)
#   FC  = GT + AC 1/4  (Forward Checking)
#   PL  = FC + AC 1/3  (Partial Lookahead)
#   FL  = FC + AC 1/2  (Full Lookahead)
#   RFL = FC + AC      (Really Full Lookahead — complete 2-consistency at nodes)

def forward_checking(csp: BinaryCSP,
                     assignment: dict[Variable, Value],
                     order: list[Variable]) -> Optional[dict[Variable, Value]]:
    """BT + domain filtering for future variables after each assignment (§4).

    paper: "Whenever a new variable instantiation is made, the domains of all
    as yet uninstantiated variables are filtered to contain only those values
    that are consistent with this instantiation." (§4, p.13)
    FC detects failure early — if any future domain becomes empty, backtrack
    immediately rather than waiting for the empty variable to be reached.
    Empirically best for n-queens and confused n-queens (Nadel 1988, §4, p.13).
    """
    if len(assignment) == len(order):
        return assignment
    vi = order[len(assignment)]
    saved: dict[Variable, Domain] = {}
    for x in list(csp.domains[vi]):
        if not _consistent_with_partial(csp, vi, x, assignment):
            continue
        assignment[vi] = x
        # paper: filter domains of all future variables
        domain_wipeout = False
        for vj in order[len(assignment):]:
            saved[vj] = set(csp.domains[vj])
            csp.domains[vj] = {
                y for y in csp.domains[vj]
                if csp.permitted(vj, y, vi, x)  # consistent with new assignment
            }
            if not csp.domains[vj]:
                domain_wipeout = True
                break
        if not domain_wipeout:
            result = forward_checking(csp, assignment, order)
            if result is not None:
                return result
        # restore domains
        for vj, dom in saved.items():
            csp.domains[vj] = dom
        saved.clear()
        del assignment[vi]
    return None

# ── §5  Intelligent Backtracking ─────────────────────────────────────────────

# paper: "two major drawbacks of the standard backtracking scheme: (i) thrashing
# … (ii) having to perform redundant work." (§5, p.13)
#
# paper: "dependency-directed backtracking (Stallman 1977) … used in truth
# maintenance systems (Doyle 1979; McDermott 1991)." (§5, p.14)
# Scheme: every assignment is given a justification; when a constraint is
# violated, a new node is created disallowing that pair of values for those two
# variables, and a new assignment is justified by that node. Never performs
# redundant backtracking or repeats computation. (§5, p.14)

@dataclass
class ConflictSet:
    """Track which past variables caused a failure — basis for backjumping (§5).

    paper: intelligent backtracking "backtracking is done directly to the
    variable that caused the failure" (§5, p.13).
    """
    variable: Variable
    culprits: set[Variable]  # paper: set of variables whose assignments conflict

def graph_based_backjump_target(ordering: list[Variable],
                                failed_var: Variable,
                                conflict_set: set[Variable]) -> Variable:
    """Return the deepest variable in ordering that is in conflict_set (§5).

    paper: "Freuder (1985) can be viewed as a simple intelligent backtracking
    scheme that takes advantage of the structure of the constraint graph to
    determine possible culprits of failure." (§5, p.14-15)
    Jump to the most recently assigned variable in the conflict set.
    """
    pos = {v: i for i, v in enumerate(ordering)}
    idx = pos[failed_var]
    candidates = [v for v in conflict_set if pos[v] < idx]
    return max(candidates, key=lambda v: pos[v])

# ── §6  Variable Ordering Heuristics ─────────────────────────────────────────

# paper §6: variable ordering substantially impacts backtrack search complexity.

def most_constrained_variable(csp: BinaryCSP,
                               unassigned: list[Variable]) -> Variable:
    """Select variable with the fewest remaining values — fail-first (§6, p.15).

    paper: "the variable with the fewest possible remaining alternatives is
    selected for instantiation … the search rearrangement method" (§6, p.15).
    Originally Bitner & Reingold (1975). For n-queens: enabled solving n≤96
    vs standard BT stuck at n=30 (Stone & Stone 1986; cited §6, p.15).
    """
    return min(unassigned, key=lambda v: len(csp.domains[v]))

def most_constrained_first(csp: BinaryCSP,
                            unassigned: list[Variable]) -> Variable:
    """Prefer variables participating in the most constraints (§6, p.16).

    paper: "Another possible heuristic is to instantiate those variables first
    that participate in the highest number of constraints." (§6, p.16)
    Prunes unsuccessful branches early; related to Freuder & Quinn's stable-set
    ordering (§6, p.16).
    """
    def constraint_count(v: Variable) -> int:
        return sum(1 for (a, b) in csp.constraints if a == v or b == v)
    return max(unassigned, key=constraint_count)

# ── §6  Value Ordering Heuristics ────────────────────────────────────────────

# paper: "prefer those values that maximize the number of options available for
# future assignments" (Haralick 1980; cited §6, p.16).
# paper: value ordering moves a solution to the left of the search tree so
# backtracking finds it quickly (§7, p.18).

def min_conflicts_value(csp: BinaryCSP, vi: Variable,
                        assignment: dict[Variable, Value]) -> list[Value]:
    """Order values by how many future domain options they preserve (§6, p.16).

    paper: Minton et al. (1990) used similar value+variable heuristics to solve
    n-queens for n=1,000,000 via heuristic repair (cited §6, p.17).
    """
    def options_preserved(x: Value) -> int:
        total = 0
        for vj in csp.neighbors(vi):
            if vj not in assignment:
                total += sum(1 for y in csp.domains[vj]
                             if csp.permitted(vi, x, vj, y))
        return total
    return sorted(csp.domains[vi], key=options_preserved, reverse=True)

# ── §4  Adaptive-Consistency / K-Consistency tradeoff ────────────────────────

# paper: "adaptive-consistency (Dechter 1988a, 1988b) … functionally similar to
# K-consistency … its main advantage is that the time and space complexity of
# applying it can be determined in advance." (§3, p.10)
#
# Tension the paper identifies (§4, p.12):
#   - More constraint propagation → smaller search tree, but more expensive nodes
#   - n-consistency eliminates search entirely but is usually costlier than BT
#   - Empirically, partial propagation (FC) often beats both extremes

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_map_coloring_csp() -> None:
    """Build the map-coloring CSP from Figure 1 (§1, p.2).

    Four regions V1-V4, domain = {red, blue, green}, constraint = not-same-color
    between adjacent regions.
    """
    colors: Domain = {"red", "blue", "green"}
    not_same: BinaryConstraint = {
        (a, b) for a in colors for b in colors if a != b
    }
    csp = BinaryCSP(
        variables=["V1", "V2", "V3", "V4"],
        domains={"V1": set(colors), "V2": set(colors),
                 "V3": set(colors), "V4": set(colors)},
        constraints={
            ("V1", "V2"): not_same,  # adjacent regions
            ("V1", "V3"): not_same,
            ("V1", "V4"): not_same,
            ("V2", "V3"): not_same,
            ("V3", "V4"): not_same,
        },
    )
    order = ["V1", "V2", "V3", "V4"]
    solution = backtrack(csp, {}, order)
    assert solution is not None

def test_example_revise_removes_inconsistent_value() -> None:
    """REVISE prunes values from D_i that have no support in D_j (§3, p.4-5).

    Figure 2 scenario: V3={green}, V2={red,green}, constraint not-same.
    Arc (V2,V3): green in D_V2 has no support in D_V3={green} under not-same.
    REVISE should remove green from D_V2.
    """
    not_same: BinaryConstraint = {("red", "green"), ("green", "red")}
    csp = BinaryCSP(
        variables=["V2", "V3"],
        domains={"V2": {"red", "green"}, "V3": {"green"}},
        constraints={("V2", "V3"): not_same},
    )
    changed = revise(csp, "V2", "V3")
    assert changed
    assert csp.domains["V2"] == {"red"}

def test_example_ac3_achieves_full_consistency() -> None:
    """AC-3 propagates reductions through the whole constraint graph (§3, p.6)."""
    not_same: BinaryConstraint = {
        (a, b) for a in {"red", "green"} for b in {"red", "green"} if a != b
    }
    csp = BinaryCSP(
        variables=["V1", "V2", "V3"],
        domains={"V1": {"red", "green"}, "V2": {"red", "green"}, "V3": {"green"}},
        constraints={
            ("V1", "V2"): not_same,
            ("V2", "V3"): not_same,
        },
    )
    ac3(csp)
    # V3={green} → AC forces V2 to lose green → V2={red} → V1 loses red → V1={green}
    assert csp.domains["V2"] == {"red"}

def test_example_graph_width_tree() -> None:
    """Tree-structured graphs have width 1 under the right ordering (§3, p.10).

    paper: "all tree structured constrained graphs have width 1" (§3, p.10).
    """
    adjacency = {
        "V1": ["V2", "V3"],
        "V2": ["V1", "V4", "V5"],
        "V3": ["V1"],
        "V4": ["V2"],
        "V5": ["V2"],
    }
    # BFS order from V1 gives width 1 (each child has exactly one parent-arc)
    ordering = ["V1", "V2", "V3", "V4", "V5"]
    w = graph_width(adjacency, ordering)
    assert w == 1

def test_example_most_constrained_variable() -> None:
    """Fail-first heuristic picks the variable with the smallest remaining domain (§6)."""
    not_same: BinaryConstraint = {("red", "green"), ("green", "red")}
    csp = BinaryCSP(
        variables=["V1", "V2"],
        domains={"V1": {"red", "green"}, "V2": {"red"}},
        constraints={("V1", "V2"): not_same},
    )
    chosen = most_constrained_variable(csp, ["V1", "V2"])
    assert chosen == "V2"  # domain size 1 < 2

def test_example_forward_checking_prunes_early() -> None:
    """FC detects domain wipeout before reaching the conflicting variable (§4).

    After assigning V1=red, FC prunes red from V2's domain via not-same.
    If V2 had only red, it would detect failure immediately — not after V2 is picked.
    """
    not_same: BinaryConstraint = {("red", "green"), ("green", "red")}
    csp = BinaryCSP(
        variables=["V1", "V2"],
        domains={"V1": {"red"}, "V2": {"red"}},
        constraints={("V1", "V2"): not_same},
    )
    result = forward_checking(csp, {}, ["V1", "V2"])
    assert result is None  # V2 domain wiped out after V1=red

def test_example_conflict_set_backjump_target() -> None:
    """Graph-based backjumping identifies the deepest culprit variable (§5)."""
    ordering = ["V1", "V2", "V3", "V4", "V5"]
    conflict_set = {"V1", "V3"}  # V1 and V3 caused the failure at V5
    target = graph_based_backjump_target(ordering, "V5", conflict_set)
    assert target == "V3"  # deepest variable in conflict set

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: path consistency (PC) — achieving consistency for all triples of
#   variables; code would mirror arc consistency but over triplets; left out
#   because AC and K-consistency concepts subsume it conceptually
# uncovered: adaptive consistency (Dechter 1988a/b) — variable elimination
#   ordering that achieves the minimum necessary K; complex to implement and
#   the key insight (determine complexity in advance) is prose-level
# uncovered: dependency-directed backtracking / truth maintenance (§5) —
#   the full Doyle/Stallman justification-node mechanism requires a separate
#   TMS data structure; the concept is explained via ConflictSet above
# uncovered: n-queens encoding — well-known; the paper uses it as a benchmark
#   domain rather than defining it as a contribution; not novel enough to model
# uncovered: stable-set ordering (Freuder & Quinn 1985) — selecting maximal
#   independent set of variables to instantiate last; reduces complexity from
#   d^n to d^(n-m)*md; left out as it builds on the width concept already shown
# uncovered: Minton et al. heuristic repair / min-conflicts — starts from a
#   greedy near-solution and repairs conflicts; the paper treats it as a value-
#   ordering variant; worth a separate concepts file if the Minton 1990 paper
#   is downloaded
