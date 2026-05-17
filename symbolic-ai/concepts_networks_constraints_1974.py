"""
Montanari (1974) — "Networks of Constraints: Fundamental Properties
and Applications to Picture Processing"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from numpy.typing import NDArray
from typing import NamedTuple

# ── §2: Binary Relations as Boolean Matrices ──────────────────────────────────

# paper: a relation R_ij between sets X_i and X_j is a subset of X_i × X_j,
# represented as a boolean N_i × N_j matrix where R_ij[r,s] = 1 iff (x_i_r, x_j_s) ∈ R_ij

Relation = NDArray[np.bool_]   # shape (N_i, N_j); paper: "characteristic binary matrix"


def universal(n_i: int, n_j: int) -> Relation:
    """U_ij: all pairs allowed — greatest element of the relation lattice (§2)."""
    return np.ones((n_i, n_j), dtype=bool)


def empty(n_i: int, n_j: int) -> Relation:
    """Φ_ij: no pairs allowed — least element of the relation lattice (§2)."""
    return np.zeros((n_i, n_j), dtype=bool)


def identity(n: int) -> Relation:
    """I_ii: identity relation on a single set — paper's I_{ii,rs} = 1 iff r = s (§2)."""
    return np.eye(n, dtype=bool)


def rel_inverse(r: Relation) -> Relation:
    """R^{-1}_ij = R^T_ji; paper: 'transpose' (§2)."""
    return r.T.copy()


def rel_intersect(r1: Relation, r2: Relation) -> Relation:
    """R' ∩ R'': logical product / set intersection (§2). Paper uses + for intersection."""
    return r1 & r2


def rel_union(r1: Relation, r2: Relation) -> Relation:
    """R' ∪ R'': logical sum / set union (§2)."""
    return r1 | r2


def rel_compose(r12: Relation, r23: Relation) -> Relation:
    """R_13 = R_12 · R_23: relational composition = boolean matrix multiplication (§2).

    R_13[r,s] = ∨_t (R_12[r,t] ∧ R_23[t,s])
    Induced constraint on (x1,x3) given a bridging variable x2.
    """
    return r12 @ r23 > 0   # boolean matmul via integer promotion


def rel_included(r1: Relation, r2: Relation) -> bool:
    """R' ⊆ R'': set inclusion partial order on relations (§2)."""
    return bool(np.all(r1 <= r2))


def is_total(r: Relation) -> bool:
    """A relation is total if every element of each set is in relation with at least one other.

    paper: R_ij is total iff V_01 · R_ij ≠ Φ_02 and R_ij · V_20 ≠ Φ_01  (§2)
    In matrix terms: no all-zero row and no all-zero column.
    """
    return bool(r.any(axis=1).all() and r.any(axis=0).all())


# ── §3: Networks of Constraints ───────────────────────────────────────────────

# paper: a network R = ({X_1,...,X_n}, {R_ij}) where R_ij is the binary relation
# from X_i to X_j; R_ii = I_ii.  Represents an n-ary relation ρ:
#   ρ = { α ∈ X_1×…×X_n | ∀i,j: α_S ∈ R_ij }  (§3)

class Network(NamedTuple):
    """A network of n variables with pairwise binary constraint relations.

    paper: R[i][j] is the relation from variable i to variable j (§3).
    R[i][i] must equal identity(domain_size[i]) for all i.
    """
    n: int                        # number of variables (vertices V_1,...,V_n)
    domains: list[int]            # domain sizes N_1,...,N_n
    rels: list[list[Relation]]    # rels[i][j]: shape (domains[i], domains[j])


def make_universal_network(domain_sizes: list[int]) -> Network:
    """Construct a fully unconstrained network (all R_ij = U_ij, R_ii = I_ii)."""
    n = len(domain_sizes)
    rels: list[list[Relation]] = []
    for i in range(n):
        row: list[Relation] = []
        for j in range(n):
            if i == j:
                row.append(identity(domain_sizes[i]))
            else:
                row.append(universal(domain_sizes[i], domain_sizes[j]))
        rels.append(row)
    return Network(n=n, domains=domain_sizes, rels=rels)


def network_intersect(r1: Network, r2: Network) -> Network:
    """R' ∩ R'': component-wise intersection of two networks (§3, eq. 3.6).

    paper: ordered by R' ⊆ R'' iff R'_ij ⊆ R''_ij for all i,j.
    """
    assert r1.n == r2.n
    rels = [
        [rel_intersect(r1.rels[i][j], r2.rels[i][j]) for j in range(r1.n)]
        for i in range(r1.n)
    ]
    return Network(n=r1.n, domains=r1.domains, rels=rels)


def project_to_network(n_ary_relation: NDArray[np.bool_], domain_sizes: list[int]) -> Network:
    """R' = best excess approximation of ρ via pairwise projections (§3, eq. 3.2).

    paper: R'_ij = { α_S | α ∈ ρ, S = X_i × X_j }
    Theorem 3.1: ρ ⊆ ρ', and no smaller approximating network exists.
    The minimal network M representing ρ can be obtained this way (Theorem 3.2).
    """
    n = len(domain_sizes)
    # start with empty off-diagonal relations; fill in only witnessed pairs
    rels: list[list[Relation]] = []
    for i in range(n):
        row: list[Relation] = []
        for j in range(n):
            if i == j:
                row.append(identity(domain_sizes[i]))
            else:
                row.append(empty(domain_sizes[i], domain_sizes[j]))
        rels.append(row)

    # for each allowed n-tuple, mark the witnessed pairs in each R_ij
    for tup in np.ndindex(*domain_sizes):
        if not n_ary_relation[tup]:
            continue
        for i in range(n):
            for j in range(n):
                if i != j:
                    r, s = tup[i], tup[j]
                    rels[i][j][r, s] = True

    return Network(n=n, domains=domain_sizes, rels=rels)


# ── §4: Closure — Algorithm C (Approximate Solution) ─────────────────────────

# paper: a network Y is *closed* if every pair allowed by a direct relation R_ij
# is also allowed by all paths from V_i to V_j in the network.
# The closure Y of R is the unique largest closed network ≤ R equivalent to R.
#
# Theorem 4.2: Y is the unique solution of the fixed-point system:
#   Y_ij = Σ_k R_ik · Y_kj + d_ij    where d_ij = I_ij if i=j, else U_ij

def _d(i: int, j: int, domain_sizes: list[int]) -> Relation:
    """d_ij from the closure system (§4, eq. 4.1): I if i==j, U otherwise."""
    if i == j:
        return identity(domain_sizes[i])
    return universal(domain_sizes[i], domain_sizes[j])


def algorithm_c(net: Network, max_iters: int = 100) -> Network:
    """Algorithm C: compute the closure Y of network R (§4, Algorithm C, eq. 4.4).

    Step 1: Y^0 = R
    Step 2-3: for k = 1..n: Y^k_ij = Y^{k-1}_ij ∩ (Y^{k-1}_ik · Y^{k-1}_kk · Y^{k-1}_kj)
    Step 4: repeat until convergence.

    Theorem 4.4: Y converges to the closure; after one iteration, Y^1_ij[r,s]=1
    means (x_i_r, x_j_s) is consistent with every path in R.
    """
    n = net.n
    ds = net.domains
    # working copy
    y: list[list[Relation]] = [[net.rels[i][j].copy() for j in range(n)] for i in range(n)]

    for _ in range(max_iters):
        changed = False
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    # Y_ij ← Y_ij ∩ (Y_ik · Y_kk · Y_kj)   (eq. 4.4)
                    propagated = rel_compose(rel_compose(y[i][k], y[k][k]), y[k][j])
                    new_val = rel_intersect(y[i][j], propagated)
                    if not np.array_equal(new_val, y[i][j]):
                        changed = True
                    y[i][j] = new_val
        if not changed:
            break

    return Network(n=n, domains=ds, rels=y)


def is_closed(net: Network) -> bool:
    """Check closure condition: Y_ij ⊆ Σ_k Y_ik · Y_kk · Y_kj + d_ij  (§4, corollary)."""
    n = net.n
    for i in range(n):
        for j in range(n):
            rhs = _d(i, j, net.domains)
            for k in range(n):
                term = rel_compose(rel_compose(net.rels[i][k], net.rels[k][k]), net.rels[k][j])
                rhs = rel_union(rhs, term)
            if not rel_included(net.rels[i][j], rhs):
                return False
    return True


# ── §3–§4: Minimal vs Closed Networks ─────────────────────────────────────────

# paper: a network R is *minimal* (= M) if no equivalent smaller network exists.
# Theorem 3.4: R is minimal iff every pair b in R_ij is witnessed by some n-tuple.
# Theorem 4.2: minimal ⟹ closed; converse false in general (graph-coloring, §4).
# Theorem 5.1: tree networks and series-parallel networks are *regular* (closed = minimal).

def is_minimal_for_pair(net: Network, i: int, j: int, n_ary_rel: NDArray[np.bool_]) -> bool:
    """Check minimality for one pair: every pair in R_ij is witnessed by an n-tuple (Thm 3.4)."""
    ds = net.domains
    for r in range(ds[i]):
        for s in range(ds[j]):
            if not net.rels[i][j][r, s]:
                continue
            # look for a witness n-tuple
            found = False
            for tup in np.ndindex(*ds):
                if n_ary_rel[tup] and tup[i] == r and tup[j] == s:
                    found = True
                    break
            if not found:
                return False
    return True


# ── §5: Monotone Relations and the Shortest-Path Connection ───────────────────

# paper: if Xi has a lattice order, a relation R_ij is *monotone* (§5) if:
#   (i)  R_ij[r,s]=1 and t≥r ⟹ R_ij[t,s]=1; and R_ij[r,s]=1 and t<s ⟹ R_ij[r,t]=1
#   (ii) closed under inf on left-argument and sup on right-argument.
# Theorem 5.4: monotone relations are characterised by a defining function f_ij:
#   R_ij[r,s] = 1  iff  s ≤ f_ij(r)    with f_ij order-preserving (eq. 5.4–5.5).

class MonotoneRelation(NamedTuple):
    """Monotone relation stored via its defining function f_ij (Theorem 5.4, §5).

    f[r] = the supremum of the image of x_i_r in R_ij (index in X_j).
    R_ij[r,s] = 1 iff s <= f[r].
    """
    f: list[int]   # defining function: f[r] = f_ij(r), length = |X_i|
    n_j: int       # |X_j|


def monotone_to_matrix(m: MonotoneRelation) -> Relation:
    """Expand defining function to boolean matrix (§5, eq. 5.4)."""
    n_i = len(m.f)
    mat = np.zeros((n_i, m.n_j), dtype=bool)
    for r, cutoff in enumerate(m.f):
        for s in range(m.n_j):
            if s <= cutoff:
                mat[r, s] = True
    return mat


def monotone_intersect(a: MonotoneRelation, b: MonotoneRelation) -> MonotoneRelation:
    """f_{ij} for R_ij ∩ R'_ij = inf(f_ij, f'_ij) pointwise (Theorem 5.5a, §5, eq. 5.10)."""
    assert len(a.f) == len(b.f) and a.n_j == b.n_j
    return MonotoneRelation(f=[min(x, y) for x, y in zip(a.f, b.f)], n_j=a.n_j)


def monotone_compose(a: MonotoneRelation, b: MonotoneRelation) -> MonotoneRelation:
    """f_{ij} for R_ik · R_kj = f_kj ∘ f_ik (Theorem 5.5b, §5, eq. 5.11).

    paper: composition of monotone relations via function composition.
    """
    return MonotoneRelation(f=[b.f[a.f[r]] for r in range(len(a.f))], n_j=b.n_j)


# ── §5: Shortest-Path as Special Case ─────────────────────────────────────────

# paper: the shortest-path problem in a weighted graph is a special case (§5).
# Define R_ij[r,s] = 1 iff x_j ≤ x_i + t_ij (where t_ij is the edge weight).
# Algorithm C on this monotone network = Floyd's algorithm (Floyd 1962, ref [12]).
# The minimal network M has M_ij = shortest path distance d_ij.

class WeightedGraph(NamedTuple):
    n: int                              # number of vertices
    weights: NDArray[np.float64]        # weights[i,j] = edge weight (inf if no edge)


def floyd_warshall(g: WeightedGraph) -> NDArray[np.float64]:
    """All-pairs shortest paths = Algorithm C on the monotone shortest-path network (§5).

    paper: d_ij = length of shortest path from V_i to V_j; M_ij is defined by
           x_j ≤ x_i + d_ij  (the monotone relation with defining function f(r) = r + d_ij).
    This is the star-distributive case where one iteration of Algorithm C suffices (Thm 5.3).
    """
    n = g.n
    dist = g.weights.copy()
    np.fill_diagonal(dist, 0.0)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                # Y_ij ← Y_ij ∩ Y_ik · Y_kk · Y_kj  (composition = addition for path lengths)
                via_k = dist[i, k] + dist[k, j]
                if via_k < dist[i, j]:
                    dist[i, j] = via_k
    return dist


# ── §5: Regularity — Tree and Series-Parallel Networks ────────────────────────

# paper: a network R is *regular* (w.r.t. a pair) if its closure Y equals
# its minimal network M for that pair.  Theorem 5.1:
#   (a) tree networks are regular
#   (b) series-parallel networks (possibly with rooted trees) are regular w.r.t. terminal pair.
# Proof relies on being able to satisfy all Y-constraints on a tree by a greedy
# value-assignment following the tree structure (§5).

class TreeNetwork(NamedTuple):
    """A network whose constraint graph is a tree (Theorem 5.1a, §5).

    Represented as a parent array: parent[i] = j means V_j is parent of V_i.
    Root has parent[root] = -1.
    """
    n: int
    parent: list[int]          # parent[i] = j; root: parent[root] = -1
    edge_rels: dict[tuple[int, int], Relation]   # (i,j) with i<j → relation


# ── §5: Distributive Networks ─────────────────────────────────────────────────

# paper: a network is *distributive* if its relations satisfy the distributive
# property (2.1) for every k.  Theorem 5.2: a closed distributive network is
# decomposable and its symmetrisation is minimal.
# Theorem 5.6: monotone relations form a distributive set — key to connecting
# Algorithm C with Floyd's algorithm and other classical dynamic programming.

# ── §4: The Central Problem ────────────────────────────────────────────────────

# paper: the central problem is to compute the minimal network M from a given R.
# It is NP-hard in general (graph coloring is a special case, §4).
# Algorithm C gives the closure Y as an approximation (Y ≥ M always; Y = M for regular networks).

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_relation_algebra() -> None:
    """Illustrate §2 algebra: intersection, composition, and non-distributivity (§2).

    paper's counterexample: composition does not distribute over intersection.
    R_12·(R'_23 ∩ R''_23) ⊂ R_12·R'_23 ∩ R_12·R''_23  (strict in general).
    """
    # R_12: identity 2×2
    r12: Relation = np.array([[1, 0], [0, 1]], dtype=bool)
    # R'_23 and R''_23 each allow exactly one pair in a 2×2 domain
    r23_a: Relation = np.array([[1, 0], [0, 0]], dtype=bool)   # allows (0,0) only
    r23_b: Relation = np.array([[0, 0], [1, 0]], dtype=bool)   # allows (1,0) only

    # R'_23 ∩ R''_23 = Φ, so LHS = R_12 · Φ = Φ
    lhs = rel_compose(r12, rel_intersect(r23_a, r23_b))
    # R_12·R'_23 = R'_23, R_12·R''_23 = R''_23, their intersection = Φ too here —
    # use a case where they differ: make R_12 = universal so both rows get populated
    r12u: Relation = np.array([[1, 1], [1, 1]], dtype=bool)
    lhs2 = rel_compose(r12u, rel_intersect(r23_a, r23_b))       # Φ
    rhs2 = rel_intersect(rel_compose(r12u, r23_a), rel_compose(r12u, r23_b))  # [[1,0],[1,0]]
    # lhs2 is empty, rhs2 is not — distributivity fails
    assert not lhs2.any()
    assert rhs2.any()
    assert not np.array_equal(lhs2, rhs2)
    _ = lhs  # used above in simpler check; reference to suppress unused warning


def test_example_network_closure_simple() -> None:
    """Run Algorithm C on a small 3-variable network and verify it is closed."""
    # three variables each with domain size 2
    ds = [2, 2, 2]
    net = make_universal_network(ds)
    # add a non-trivial constraint: R_01 forbids (0,1)
    rels = [list(row) for row in net.rels]
    rels[0][1][0, 1] = False
    rels[1][0][1, 0] = False   # keep symmetric
    constrained = Network(n=3, domains=ds, rels=rels)
    closed = algorithm_c(constrained)
    assert is_closed(closed)


def test_example_floyd_as_algorithm_c() -> None:
    """Show Floyd-Warshall is Algorithm C on a monotone shortest-path network (§5)."""
    inf = float("inf")
    weights: NDArray[np.float64] = np.array([
        [0,   3,   inf],
        [3,   0,   2  ],
        [inf, 2,   0  ],
    ], dtype=np.float64)
    g = WeightedGraph(n=3, weights=weights)
    dist = floyd_warshall(g)
    # shortest path 0→2 = 0→1→2 = 5
    assert dist[0, 2] == 5.0
    assert dist[2, 0] == 5.0


def test_example_monotone_relation_compose() -> None:
    """Composition of monotone relations via function composition (Theorem 5.5b, §5)."""
    # f_12(r) = r + 1 (shift by 1), f_23(r) = r + 2 (shift by 2), domain size 4
    m12 = MonotoneRelation(f=[1, 2, 3, 3], n_j=4)    # capped at 3
    m23 = MonotoneRelation(f=[2, 3, 3, 3], n_j=4)
    composed = monotone_compose(m12, m23)
    # f_13(r) = f_23(f_12(r))
    assert composed.f == [m23.f[m12.f[r]] for r in range(4)]


def test_example_projection_to_network() -> None:
    """Construct minimal network from a small ternary relation via projection (§3, eq. 3.2)."""
    # ternary relation: allow tuples (0,0,0), (0,0,1), (1,1,0) over domains [2,2,2]
    ds = [2, 2, 2]
    rho: NDArray[np.bool_] = np.zeros((2, 2, 2), dtype=bool)
    rho[0, 0, 0] = True
    rho[0, 0, 1] = True
    rho[1, 1, 0] = True
    m = project_to_network(rho, ds)
    # R_01 should include (0,0) and (1,1) from the tuples
    assert m.rels[0][1][0, 0]
    assert m.rels[0][1][1, 1]
    # R_01 should not include (0,1) — not witnessed by any tuple
    assert not m.rels[0][1][0, 1]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal proof of Theorem 3.1 (optimal approximation) — proof is a set-theoretic
#   argument; code doesn't add insight beyond the projection formula itself
# uncovered: formal proof of Theorem 4.1 (uniqueness of closure) — algebraic lattice argument
# uncovered: series-parallel network construction (recursive SPNs, §5) — graph topology,
#   no algorithmic content beyond tree case
# uncovered: Gaussian elimination view of Algorithm C (§5 walkthrough) — algebraic identity
#   connecting to Warshall/Floyd; covered conceptually via floyd_warshall example
# uncovered: distributive set condition (eq. 2.1) as a formal type — requires symbolic
#   quantification over all fundamental vectors; not expressible with numpy arrays alone
# uncovered: star-distributive network and limit network D* (§5) — requires symbolic
#   expression algebra; Theorem 5.3 is covered via the Floyd/Algorithm C equivalence
# uncovered: picture-processing application scenarios A–D (§1) — motivation only, no algorithms
# uncovered: decomposable vs indecomposable networks (§3, Fig. 2 counterexample) —
#   existential result; illustrated in projection example but not a separate algorithm
