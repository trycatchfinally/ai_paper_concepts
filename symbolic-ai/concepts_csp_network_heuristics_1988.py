"""
Dechter & Pearl (1988) — "Network-Based Heuristics for Constraint-Satisfaction Problems"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

# ── §1.2  CSP fundamentals ─────────────────────────────────────────────────────

# A CSP has n variables X_1, …, X_n each with a domain D_i (§1.2 eq.1–2).
# A *binary constraint* R_ij ⊆ D_i × D_j specifies permitted value pairs.
# When stored as a boolean matrix, entry [a][b] = True means (a, b) is allowed.
Constraint = np.ndarray   # shape (|D_i|, |D_j|), dtype bool; paper: R_ij

@dataclass
class CSP:
    """A network of binary constraints (§1.2).

    Variables are 0-indexed integers; domains are integer ranges [0, k).
    constraints[(i, j)] is a boolean matrix of shape (k, k).
    paper: 'network of binary constraints'
    """
    n:           int                              # number of variables
    k:           int                              # domain size (uniform for simplicity)
    constraints: dict[tuple[int, int], Constraint] = field(default_factory=dict)

    def is_consistent(self, x: int, vx: int, y: int, vy: int) -> bool:
        """Check whether (vx, vy) is permitted by R_{x,y} (§1.2 eq.3)."""
        key = (x, y)
        if key not in self.constraints:
            return True                           # paper: universal constraint U_ij — allows all
        return bool(self.constraints[key][vx, vy])

    def tighter_than(self, i: int, j: int, other: CSP) -> bool:
        """R ⊆ R' iff every pair allowed by R is also allowed by R'. paper: 'tighter' (§1.2)."""
        key = (i, j)
        if key not in self.constraints:
            return False
        if key not in other.constraints:
            return True
        return bool(np.all(self.constraints[key] <= other.constraints[key]))


def compose(r12: Constraint, r23: Constraint) -> Constraint:
    """Matrix-multiply two constraints to induce R_13 (§1.2 eq.4).

    R_13 = R_12 · R_23  (boolean matrix product).
    A pair (x, z) is allowed by R_13 iff there exists y s.t.
    R_12(x,y) and R_23(y,z).  paper: 'composition'.
    """
    result: Constraint = r12.astype(int) @ r23.astype(int) > 0
    return result


# ── §1.2  Constraint operations ────────────────────────────────────────────────

def intersect(a: Constraint, b: Constraint) -> Constraint:
    """Element-wise AND: keep only pairs allowed by both constraints. paper: 'intersection'."""
    result: Constraint = a & b
    return result

def union(a: Constraint, b: Constraint) -> Constraint:
    """Element-wise OR: allow pairs permitted by either constraint. paper: 'union'."""
    result: Constraint = a | b
    return result


# ── §1.3  Backtrack search ─────────────────────────────────────────────────────

@dataclass
class BacktrackState:
    """Runtime state for the recursive Backtrack procedure (§1.3).

    assignment[i] = v means variable i was assigned value v.
    candidates[i] = list of remaining candidate values for variable i.
    paper: 'Forward' and 'Go-back' procedures; C_i is candidates[i].
    """
    assignment: list[int]        = field(default_factory=list)  # partial assignment
    candidates: list[list[int]]  = field(default_factory=list)  # paper: C_i lists

def compute_candidates(
    state: BacktrackState,
    csp:   CSP,
    next_var: int,
) -> list[int]:
    """Return values in D_{next_var} consistent with all prior assignments (§1.3).

    paper: 'Compute-candidates(x_1,…,x_i, X_{i+1})'
    Checks R_{j,next_var} for every j < next_var that has an explicit constraint.
    """
    candidates = list(range(csp.k))
    for j, vj in enumerate(state.assignment):
        consistent = [
            v for v in candidates
            if csp.is_consistent(j, vj, next_var, v)
        ]
        candidates = consistent
    return candidates


# ── §2.1  Graph width and backtrack-free search ────────────────────────────────

class OrderedGraph(NamedTuple):
    """A constraint graph with a fixed linear ordering of its variables (§2.1).

    ordering: variable indices in instantiation order, e.g. [X_1, X_2, …, X_n].
    edges: set of undirected edges {i, j} (stored as frozensets).
    paper: 'ordered constraint graph'; width_of_node, width_of_ordering, width_of_graph.
    """
    n:        int
    ordering: list[int]
    edges:    set[frozenset[int]]

def width_of_node(g: OrderedGraph, node: int) -> int:
    """Count arcs from node to *earlier* nodes in the ordering (§2.1, Def 2.1).

    paper: 'width of a node = number of arcs that lead from that node to previous nodes'
    """
    pos = g.ordering.index(node)
    earlier = set(g.ordering[:pos])
    return sum(
        1 for e in g.edges
        if node in e and bool(e - {node}) and (e - {node}).issubset(earlier)
    )

def width_of_ordering(g: OrderedGraph) -> int:
    """Maximum width over all nodes. paper: 'width of an ordering' (§2.1, Def 2.1)."""
    return max(width_of_node(g, v) for v in g.ordering)

def is_tree(g: OrderedGraph) -> bool:
    """A constraint graph is a tree iff its width is 1 (§2.1, after Def 2.1).

    Freuder showed: tree ↔ width-1 graph.  Width-1 ↔ each node has at most
    one predecessor in the ordering — i.e. the graph is acyclic.
    """
    return width_of_ordering(g) <= 1


# ── §2.2.1  Directional arc consistency (DAC) for trees ───────────────────────

def revise(csp: CSP, j: int, i: int) -> bool:
    """Delete from D_j values that have no support in D_i via R_{ji} (§2.2.1).

    paper: 'REVISE(X_j, X_i)' — makes the directed arc (X_j, X_i) arc-consistent.
    Returns True if any value was deleted (triggering re-examination in AC-3).
    """
    key = (j, i)
    if key not in csp.constraints:
        return False
    r = csp.constraints[key]               # shape (k, k); r[a, b] = 1 means a→b allowed
    # For each value a in D_j, check whether any b in D_i satisfies R_ji(a, b).
    has_support: Constraint = np.array(r.any(axis=1))  # shape (k,); True iff value a has a support
    changed = not bool(has_support.all())
    if changed:
        # Zero out rows with no support; effectively removes values from D_j
        csp.constraints[key] = r * has_support[:, np.newaxis]
    return changed

def dac(csp: CSP, ordering: list[int]) -> None:
    """Directional arc consistency algorithm for a tree-structured CSP (§2.2.1).

    Processes arcs in reverse order (n→1), making each directed arc (X_j, X_i)
    arc-consistent exactly once.  Complexity O(nk²) vs AC-3's O(nk³) on trees.
    paper: 'DAC; d-arc-consistency'

    Theorem 2.6: a width-1 order d on tree T that is d-arc-consistent yields
    backtrack-free Backtrack search along d.
    """
    n = len(ordering)
    for idx in range(n - 1, 0, -1):        # paper: for i = n to 1 by -1
        xi = ordering[idx]
        for jdx in range(idx):             # for each arc (X_j, X_i); j < i
            xj = ordering[jdx]
            if frozenset({xj, xi}) in {frozenset(k) for k in csp.constraints}:
                revise(csp, xj, xi)        # paper: REVISE(X_j, X_i)


# ── §2.2.2  Directional path consistency (DPC) for width-2 graphs ─────────────

def dpc(csp: CSP, ordering: list[int]) -> None:
    """Directional path consistency algorithm (§2.2.2, §2.2 Def 2.8).

    Processes nodes in reverse order, updating both arc- and path-constraints
    through a common successor node X_k.  May add new arcs to the graph.
    Complexity O(n³k³).  paper: 'DPC; d-path-consistency'.

    Theorem 2.9: width-2 ordering + d-arc- and path-consistent → backtrack-free.
    """
    n = len(ordering)
    for kdx in range(n - 1, 0, -1):        # paper: for k = n to 1 by -1
        xk = ordering[kdx]
        # Step 2(a): directional arc consistency — REVISE(i, k) for all i < k
        for idx in range(kdx):
            xi = ordering[idx]
            key_ik = (xi, xk)
            if key_ik in csp.constraints:
                revise(csp, xi, xk)
        # Step 2(b): path consistency — update R_ij via composition through X_k
        for idx in range(kdx):
            for jdx in range(idx + 1, kdx):
                xi, xj = ordering[idx], ordering[jdx]
                key_ik = (xi, xk)
                key_kj = (xk, xj)
                if key_ik not in csp.constraints or key_kj not in csp.constraints:
                    continue
                # R_ij ←  R_ij & R_ik · R_kj  (paper eq. step 2(b))
                induced = compose(csp.constraints[key_ik], csp.constraints[key_kj])
                key_ij = (xi, xj)
                existing = csp.constraints.get(key_ij, np.ones((csp.k, csp.k), dtype=bool))
                csp.constraints[key_ij] = intersect(existing, induced)


# ── §2.3  Adaptive consistency ─────────────────────────────────────────────────

def parents_of(node: int, ordering: list[int], edges: set[frozenset[int]]) -> list[int]:
    """Return all predecessors of node currently connected to it (§2.3).

    paper: 'PARENTS(X)' — predecessors in the directed ordering.
    """
    pos = ordering.index(node)
    earlier = ordering[:pos]
    return [v for v in earlier if frozenset({v, node}) in edges]

@dataclass
class AdaptiveConsistencyResult:
    """Output of Adaptive-consistency: a backtrack-free ordered CSP (§2.3).

    Theorem 2.12: an ordered constraint graph processed by Adaptive-consistency
    is backtrack-free.  Worst-case complexity exp(W*(d) + 1) where W*(d) is
    the width induced by the algorithm.  paper: 'Adaptive-consistency'.
    """
    induced_width: int    # paper: W*(d)
    new_edges_added: int  # edges added by imposing consistency through common parents


# ── §2.4  Nonseparable components and cycle-cutset ─────────────────────────────

class NonseparableDecomposition(NamedTuple):
    """Biconnected-component decomposition of the constraint graph (§2.4, Def 2.13).

    A *separation vertex* v lies on every path between some a and b.
    Nonseparable components are subgraphs with no separation vertex.
    Components form a tree (SR) whose width-1 ordering enables efficient Backtrack.
    paper: 'separable graph', 'nonseparable component', 'separation vertex'.
    Complexity of Backtrack on the decomposed problem: O(nk^r) where r = largest component.
    """
    components:          list[frozenset[int]]   # sets of variable indices per component
    separation_vertices: list[int]              # paper: V_1, …, V_t


class CycleCutset(NamedTuple):
    """A set of m variables whose removal makes the constraint graph a forest (§2.4).

    Once the cutset is instantiated (k^m possibilities) the remaining subgraph
    is a tree solvable by DAC in O(nk²) each time.
    Total complexity: O(k^m · n · k²) = O(nrk^{m+2}).
    paper: 'cycle-cutset'; m is the size of the largest cutset.
    """
    variables: frozenset[int]   # indices of cutset variables


# ── §3  Advised Backtrack (ABT) ────────────────────────────────────────────────

@dataclass
class AdviceProcedure:
    """Tree-based solution counter used to rank candidate values (§3.1).

    The key idea: for each candidate value x_{it} of variable X_i, count the
    number of solutions N(x_{it}) in a simplified (tree) subproblem covering
    the remaining variables.  Backtrack chooses the value with the highest count.
    paper: 'advising procedure', 'Advised Backtrack (ABT)'.

    The simplified subproblem is obtained by:
    1. Building a minimum spanning tree (MST) of the remaining constraint graph,
       with edge weights = number of compatible value pairs (§3.1).
    2. Running COUNT (which embeds DAC) on the tree to compute N(·) for each
       candidate value.
    """
    mst_edge_weights: dict[tuple[int, int], int]  # paper: 'number of compatible value pairs'
    span_tree:        list[tuple[int, int]]        # MST edges as (parent, child) pairs


def count_solutions_on_tree(
    parent:    int,
    children:  list[int],
    csp:       CSP,
    ordering:  list[int],
) -> dict[int, int]:
    """COUNT procedure: compute N(v_ps) for each value of the parent node (§3.1).

    Implements the recurrence (eq. 8):
        N(x_{jt}) = ∏_{c: X_c is child of X_j}  Σ_{x_{ct} ∈ D_c | R_{jc}(x_{jt}, x_{ct})}  N(x_{ct})

    Leaves are initialised to N = 1.  The count starts at leaves and
    propagates toward the root.  Complexity: O(nk²), same as DAC (§3.1).
    paper: 'COUNT(V_p, V_1, …, V_r)'; n_i(v_ps) = contribution from child i.
    """
    counts: dict[int, int] = {}
    for vp in range(csp.k):
        score = 1
        for child in children:
            key = (parent, child)
            if key not in csp.constraints:
                child_total = csp.k          # unconstrained: all k values contribute 1 each
            else:
                # sum N(v_ct) for each child value compatible with vp
                child_total = int(np.sum(csp.constraints[key][vp]))   # stub: N(leaf)=1
            score *= child_total
        counts[vp] = score
    return counts   # maps candidate value → solution count in the tree subproblem


@dataclass
class ABTResult:
    """Summary of a single ABT value-selection step (§3.1).

    For the ith variable, the advising procedure returns a ranked list of
    candidate values ordered by descending N(·) count.  Backtrack picks first.
    paper: 'Advised Backtrack (ABT)' vs 'Regular Backtrack (RBT)'.
    """
    variable:         int
    ranked_values:    list[int]   # sorted by N(·) descending
    solution_counts:  list[int]   # N(x_{it}) for each candidate, in same order


# ── §3.2  Worst-case analysis ──────────────────────────────────────────────────

def abt_beats_rbt_threshold(n: int, k: int, deg: float) -> float:
    """Return the B_R/B_A ratio at which ABT is preferable to RBT (§3.2, eq. 18).

    ABT is worthwhile only when it reduces backtracks by a factor > (n + nk/deg).
    Derived from comparing C_A ≤ (k|E| + nk²)B_A  vs  C_R ≤ k·deg·B_R  (eqs. 11–13).
    paper: 'B_R/B_A ≥ n + nk/deg'
    """
    return n + (n * k) / deg


# ── §2.1  Freuder's Theorem (width-1 → backtrack-free) ────────────────────────

class FreuderTheoremWidth1:
    """Theorem 2.6: tree CSP + d-arc-consistent → backtrack-free (§2.1, §2.2.1).

    Solves tree CSPs in O(nk²):
      - O(n) to find width-1 ordering (spanning tree check)
      - O(nk²) for DAC
      - O(nk) for backtrack-free instantiation along the ordering
    paper: 'Theorem 2.7: a tree-like CSP can be solved in O(nk²) steps and this is optimal.'
    """
    pass


class FreuderTheoremWidth2:
    """Theorem 2.9/2.11: regular width-2 CSP + DPC → backtrack-free in O(n³k³) (§2.2.2).

    Definition 2.10: a graph is *regular width-2* if it remains width-2 after DPC.
    Rings are the canonical example.  Detection: Arnborg's linear-time algorithm
    that eliminates degree-≤2 nodes and connects their neighbours.
    paper: 'regular width-2', 'DPC', 'Theorem 2.11'.
    """
    pass


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_binary_constraint_matrix() -> None:
    # Illustrates Fig. 1(b): a 3-value constraint stored as a boolean matrix.
    # Entries 0 = forbidden, 1 = permitted.  paper: 'matrix notation' (§1.2).
    k = 3
    r12: Constraint = np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ], dtype=bool)
    assert r12.shape == (k, k)
    # Composition R_13 = R_12 · R_23 via boolean matrix product
    r23: Constraint = np.eye(k, dtype=bool)   # identity: each value compatible only with itself
    r13 = compose(r12, r23)
    assert r13.shape == (k, k)
    # R_13 should equal R_12 when R_23 is the identity
    assert np.array_equal(r13, r12)


def test_example_csp_consistency_check() -> None:
    # A 4-variable, 3-value CSP.  Checks that is_consistent uses the stored matrix.
    csp = CSP(n=4, k=3)
    r12: Constraint = np.zeros((3, 3), dtype=bool)
    r12[0, 1] = True    # value 0 for X_0 is compatible only with value 1 for X_1
    r12[1, 0] = True
    r12[2, 2] = True
    csp.constraints[(0, 1)] = r12
    assert csp.is_consistent(0, 0, 1, 1)    # (0,1) is allowed
    assert not csp.is_consistent(0, 0, 1, 0)  # (0,0) is forbidden


def test_example_width_of_tree() -> None:
    # A chain graph X0-X1-X2-X3 is a tree; its minimum width ordering has width 1.
    edges: set[frozenset[int]] = {
        frozenset({0, 1}), frozenset({1, 2}), frozenset({2, 3})
    }
    g = OrderedGraph(n=4, ordering=[0, 1, 2, 3], edges=edges)
    assert width_of_node(g, 0) == 0   # no predecessors
    assert width_of_node(g, 1) == 1   # one predecessor: X0
    assert width_of_node(g, 2) == 1   # one predecessor: X1
    assert width_of_node(g, 3) == 1
    assert width_of_ordering(g) == 1
    assert is_tree(g)


def test_example_dac_tree_propagation() -> None:
    # Run DAC on a 3-variable chain.  Verify that REVISE trims unsupported values.
    # Variables: X0 → X1 → X2 (ordering [0,1,2]; arcs are X_j → X_i for j<i).
    k = 2
    csp = CSP(n=3, k=k)
    # R_{0,1}: only (0,0) allowed
    csp.constraints[(0, 1)] = np.array([[True, False], [False, False]], dtype=bool)
    # R_{1,2}: only (0,1) allowed
    csp.constraints[(1, 2)] = np.array([[False, True], [False, False]], dtype=bool)
    dac(csp, ordering=[0, 1, 2])
    # After DAC, value 1 for X0 should have no support in X1 (row 1 all-False in R_{0,1})
    r01 = csp.constraints[(0, 1)]
    assert not r01[1].any(), "value 1 of X0 has no support and should be filtered"


def test_example_count_solutions() -> None:
    # COUNT on a star tree: parent X0 with children X1, X2.  Uniform constraints.
    k = 3
    csp = CSP(n=3, k=k)
    # All value pairs permitted (identity-like: each value has k supports)
    csp.constraints[(0, 1)] = np.ones((k, k), dtype=bool)
    csp.constraints[(0, 2)] = np.ones((k, k), dtype=bool)
    counts = count_solutions_on_tree(
        parent=0, children=[1, 2], csp=csp, ordering=[0, 1, 2]
    )
    # Each value of X0 is compatible with all k values of X1 and all k of X2.
    # N(v) = k * k = 9 for each v.
    for v in range(k):
        assert counts[v] == k * k


def test_example_abt_breakeven() -> None:
    # Verify the ABT/RBT breakeven ratio formula (§3.2, eq. 18).
    # For n=10, k=5, deg=5: threshold = 10 + 10*5/5 = 20.
    # ABT is beneficial only if RBT backtracks ≥ 20× more than ABT.
    ratio = abt_beats_rbt_threshold(n=10, k=5, deg=5.0)
    assert abs(ratio - 20.0) < 1e-9


def test_example_nonseparable_decomposition() -> None:
    # Illustrate the biconnected-component concept from §2.4.
    # A graph with a separation vertex: X0—X1—X2 where X1 is the separator.
    decomp = NonseparableDecomposition(
        components=[frozenset({0, 1}), frozenset({1, 2})],
        separation_vertices=[1],
    )
    assert 1 in decomp.separation_vertices
    assert len(decomp.components) == 2


def test_example_cycle_cutset() -> None:
    # A ring graph X0—X1—X2—X3—X0 has a cycle-cutset of size 1 (e.g. {X0}).
    # Removing X0 leaves the path X1—X2—X3, which is a tree solvable by DAC.
    cutset = CycleCutset(variables=frozenset({0}))
    assert len(cutset.variables) == 1
    # With m=1 and n=4, k=2: cost = k^m * n * k^2 = 2 * 4 * 4 = 32 operations (rough)
    n, k, m = 4, 2, len(cutset.variables)
    estimated_ops = (k ** m) * n * (k ** 2)
    assert estimated_ops == 32


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: minimal network (Montanari) — tightest equivalent network; finding it is the
#            preprocess target, but the minimisation algorithm itself is not the paper's focus
# uncovered: AC-3 algorithm (Mackworth) — comparison baseline; not the paper's contribution
# uncovered: K-consistency (Freuder) — generalisation context; paper focuses on directional variants
# uncovered: Arnborg's linear-time regular-width-2 recognition — cited but not detailed here
# uncovered: MST generation for ABT advice — O(n²) weight computation described in §3.1 but
#            the Kruskal/Prim implementation adds no conceptual clarity beyond the stub
# uncovered: experimental evaluation (§3.3) — empirical results; code doesn't add insight over
#            the scatter plots and the B_R/B_A ratio formula already captured above
# uncovered: Appendix A (optimality proof for O(nk²) tree solver) — formal proof; not code-amenable
# uncovered: Appendix B (average-case analysis of RBT) — probabilistic derivation; not code-amenable
