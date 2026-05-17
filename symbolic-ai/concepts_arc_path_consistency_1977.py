"""
Mackworth (1977) — "Consistency in Networks of Relations"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ── Core data structures ───────────────────────────────────────────────────────

# §2: a CSP is a set of variables, each with a finite discrete domain,
# plus unary (node) and binary (arc) predicates they must satisfy.

Domain = list[object]                   # paper: D_i — finite set of discrete values

@dataclass
class Node:
    """A variable node in a constraint network (§2, §4)."""
    id:     int
    domain: list[object]                # paper: D_i — values currently permitted
    unary:  Callable[[object], bool]    # paper: P_i — node predicate (unary constraint)

@dataclass
class Arc:
    """A directed binary constraint between two nodes (§2, §4)."""
    src:    int                          # paper: i
    dst:    int                          # paper: j
    pred:   Callable[[object, object], bool]  # paper: P_ij — binary predicate

@dataclass
class Network:
    """A labeled directed graph representing a CSP (§2, Fig. 1)."""
    nodes: dict[int, Node]
    arcs:  list[Arc]

    def arcs_from(self, i: int) -> list[Arc]:
        return [a for a in self.arcs if a.src == i]

    def arcs_to(self, k: int) -> list[Arc]:
        return [a for a in self.arcs if a.dst == k]


# ── §4: Three consistency levels ──────────────────────────────────────────────

def is_node_consistent(node: Node) -> bool:
    """§4-A: node i is node-consistent iff for all x in D_i, P_i(x) holds."""
    return all(node.unary(x) for x in node.domain)

def is_arc_consistent(arc: Arc, nodes: dict[int, Node]) -> bool:
    """§4-B: arc (i,j) is arc-consistent iff for every x in D_i with P_i(x),
    there exists y in D_j with P_j(y) and P_ij(x, y)."""
    src, dst = nodes[arc.src], nodes[arc.dst]
    for x in src.domain:
        if not src.unary(x):
            continue
        if not any(dst.unary(y) and arc.pred(x, y) for y in dst.domain):
            return False
    return True

def is_path_consistent_length2(
    i: int, k: int, j: int,
    nodes: dict[int, Node],
    arc_pred: Callable[[int, int, object, object], bool],
) -> bool:
    """§4-C: path (i, k, j) of length 2 is path-consistent iff for all x in D_i,
    y in D_j with P_i(x), P_j(y), P_ij(x,y), there exists z in D_k with
    P_k(z), P_ik(x,z), P_kj(z,y). Paper generalises to length-m paths via
    induction (§7.5 theorem)."""
    ni, nk, nj = nodes[i], nodes[k], nodes[j]
    for x in ni.domain:
        if not ni.unary(x):
            continue
        for y in nj.domain:
            if not nj.unary(y):
                continue
            if not arc_pred(i, j, x, y):
                continue
            # need a witness z in D_k
            if not any(
                nk.unary(z) and arc_pred(i, k, x, z) and arc_pred(k, j, z, y)
                for z in nk.domain
            ):
                return False
    return True


# ── §5: NC-1 — node consistency algorithm ─────────────────────────────────────

def nc1(net: Network) -> None:
    """§5 NC-1: one-pass node consistency. Deletes values violating unary predicates.
    O(n * d) where d = max domain size. Mutates domains in place."""
    for node in net.nodes.values():
        node.domain = [x for x in node.domain if node.unary(x)]


# ── §6: Arc consistency — REVISE primitive ────────────────────────────────────

def revise(arc: Arc, nodes: dict[int, Node]) -> bool:
    """§6 REVISE(i,j): delete from D_i any x with no support y in D_j.
    Returns True iff D_i was modified (paper: returns DELETE flag)."""
    src_node = nodes[arc.src]
    dst_node = nodes[arc.dst]
    before   = len(src_node.domain)
    src_node.domain = [
        x for x in src_node.domain
        if any(arc.pred(x, y) for y in dst_node.domain)
    ]
    return len(src_node.domain) < before


# ── §6 AC-1: naive arc consistency (full re-scan until stable) ────────────────

def ac1(net: Network) -> None:
    """§6 AC-1: iterate full arc set until no change. Correct but inefficient —
    any single revision triggers a complete re-sweep of all arcs.
    Worst-case O(n^2 * d^3) per paper."""
    nc1(net)
    q = list(net.arcs)
    changed = True
    while changed:
        changed = False
        for arc in q:
            if revise(arc, net.nodes):
                changed = True


# ── §6 AC-3: queue-based arc consistency (Waltz-inspired) ─────────────────────

def ac3(net: Network) -> None:
    """§6 AC-3: maintain a queue; after REVISE(k,m) succeeds, re-enqueue only
    arcs (p,k) that could now be violated — not all arcs. Paper notes AC-2 is
    a special case of AC-3 with a particular queue ordering.
    O(n^2 * d^3) worst-case but faster in practice."""
    nc1(net)
    # build a neighbour index: arcs_into[k] = list of arcs (p, k)
    arcs_into: dict[int, list[Arc]] = {nid: [] for nid in net.nodes}
    for arc in net.arcs:
        arcs_into[arc.dst].append(arc)

    queue: list[Arc] = list(net.arcs)
    in_queue: set[tuple[int, int]] = {(a.src, a.dst) for a in queue}

    while queue:
        arc = queue.pop(0)
        in_queue.discard((arc.src, arc.dst))
        if revise(arc, net.nodes):
            k = arc.src           # paper: k — node whose domain shrank
            m = arc.dst           # paper: m — the arc partner (excluded from re-enqueue)
            for predecessor_arc in arcs_into[k]:
                if predecessor_arc.src == m:
                    continue      # paper: (m,k) excluded — §6 explanation
                key = (predecessor_arc.src, predecessor_arc.dst)
                if key not in in_queue:
                    queue.append(predecessor_arc)
                    in_queue.add(key)


# ── §7: Path consistency via relation matrices ─────────────────────────────────

# §7.1: for path consistency, binary predicates must be explicit data structures
# (not just procedures) so pairs can be deleted. Paper uses Boolean relation matrices.

RelMatrix = np.ndarray   # shape (m_i, m_j), dtype bool — paper: R_ij

def make_rel_matrix(
    vals_i: list[object],
    vals_j: list[object],
    pred:   Callable[[object, object], bool],
) -> RelMatrix:
    """§7.1: build Boolean relation matrix R_ij where R[r,s] = P_ij(vals_i[r], vals_j[s])."""
    m, n = len(vals_i), len(vals_j)
    R = np.zeros((m, n), dtype=bool)
    for r, a in enumerate(vals_i):
        for s, b in enumerate(vals_j):
            R[r, s] = pred(a, b)
    return R


# ── §7.2.1: intersection of relations ─────────────────────────────────────────

def intersect_relations(R1: RelMatrix, R2: RelMatrix) -> RelMatrix:
    """§7.2.1: R_ij = R'_ij & R''_ij — element-wise AND.
    Used to tighten a direct relation with an induced one."""
    return np.array(R1 & R2, dtype=bool)


# ── §7.2.2: composition of relations ──────────────────────────────────────────

def compose_relations(R12: RelMatrix, R23: RelMatrix) -> RelMatrix:
    """§7.2.2: R_13 = R_12 · R_23 — binary matrix multiplication (logical).
    R13[r,s] = OR_t (R12[r,t] AND R23[t,s]). Paper: this is the 'induced relation'
    transmitted through an intermediate variable."""
    # equivalent to (R12 @ R23) in boolean arithmetic
    return (R12.astype(np.uint8) @ R23.astype(np.uint8)).astype(bool)


# ── §7.3: tightening a direct relation with its induced counterpart ───────────

def tighten(R_direct: RelMatrix, R_induced: RelMatrix) -> RelMatrix:
    """§7.3: R'_ij = R^0_ij & R_ik · R_kk · R_kj — intersect direct with induced."""
    return intersect_relations(R_direct, R_induced)


# ── §7.4: minimal network (NP-complete; not computed — see Uncovered) ─────────

# §7.4: A network is *minimal* iff every pair (x_i, x_j) allowed by R_ij
# participates in at least one complete solution. Computing the minimal network
# is NP-complete (Garey, Johnson & Stockmeyer 1974, via Montanari).


# ── §7.5: PC-1 — Montanari's path consistency algorithm ──────────────────────

def pc1(
    n:       int,
    Y:       dict[tuple[int, int], RelMatrix],
    Yd:      dict[int, RelMatrix],           # paper: Y_ii — diagonal (node) matrices
) -> dict[tuple[int, int], RelMatrix]:
    """§7.5 PC-1: Floyd-Warshall-style iteration over all length-2 paths.
    Iterates until stable. Y[(i,j)] is R_ij; Yd[i] is R_ii.
    Paper: analogous to AC-1 — correct but re-scans everything each pass."""
    stable = False
    while not stable:
        Y_old = {k: v.copy() for k, v in Y.items()}
        for k in range(1, n + 1):
            for i in range(1, n + 1):
                for j in range(1, n + 1):
                    if i == j:
                        continue
                    Rik  = Y.get((i, k), np.ones((1, 1), dtype=bool))
                    Rkk  = Yd.get(k,     np.ones((1, 1), dtype=bool))
                    Rkj  = Y.get((k, j), np.ones((1, 1), dtype=bool))
                    # paper §7.5 line 9: Y_ij <- Y_ij & Y_ik · Y_kk · Y_kj
                    induced = compose_relations(compose_relations(Rik, Rkk), Rkj)
                    Y[(i, j)] = intersect_relations(Y.get((i, j), induced), induced)
        stable = all(np.array_equal(Y[k], Y_old[k]) for k in Y)
    return Y


# ── §7.5 PC-2: queue-based path consistency (analog of AC-3) ──────────────────

@dataclass
class Path2:
    """A length-2 path (i, k, j) — the unit REVISE operates on in PC-2."""
    i: int   # start node
    k: int   # intermediate node (paper: the 'through' node)
    j: int   # end node

def revise_path(
    path: Path2,
    Y:    dict[tuple[int, int], RelMatrix],
    Yd:   dict[int, RelMatrix],
) -> bool:
    """§7.5 PC-2 REVISE(i,k,j): tighten Y_ij using the induced relation via k.
    Returns True iff Y_ij was modified."""
    i, k, j = path.i, path.k, path.j
    Rik = Y.get((i, k), np.ones((1, 1), dtype=bool))
    Rkk = Yd.get(k,     np.ones((1, 1), dtype=bool))
    Rkj = Y.get((k, j), np.ones((1, 1), dtype=bool))
    induced = compose_relations(compose_relations(Rik, Rkk), Rkj)
    old_ij  = Y.get((i, j), induced)
    new_ij  = intersect_relations(old_ij, induced)
    if np.array_equal(new_ij, old_ij):
        return False
    Y[(i, j)] = new_ij
    return True

def related_paths(path: Path2, n: int) -> list[Path2]:
    """§7.5 RELATED_PATHS: which length-2 paths must be re-checked when Y_ij changes?
    Paper gives two cases:
      (a) i < j: paths sharing arc (i,j) or (j,i), excluding trivially-stable ones.
      (b) i = j: paths using node i as intermediate, excluding (i,i,i) and (k,i,k)."""
    i, k, j = path.i, path.k, path.j
    result: list[Path2] = []
    if i < j:                         # case (a): §7.5 set S_a
        for m in range(1, n + 1):
            if m != j:
                result.append(Path2(i, j, m))
            if 1 <= m <= j and m != i:
                result.append(Path2(m, i, j))
            if j < m <= n:
                result.append(Path2(j, i, m))
            if 1 <= m < i:
                result.append(Path2(m, j, i))
    else:                             # case (b) i = j: §7.5 set S_b
        for p in range(1, n + 1):
            for m in range(p, n + 1):
                if (p == i == m) or (p == m == k):
                    continue
                result.append(Path2(p, i, m))
    return result

def pc2(
    n:   int,
    Y:   dict[tuple[int, int], RelMatrix],
    Yd:  dict[int, RelMatrix],
) -> dict[tuple[int, int], RelMatrix]:
    """§7.5 PC-2: queue-based path consistency.
    Start with all (i,k,j) pairs (i≠j, not i=k=j); process like AC-3."""
    queue: list[Path2] = [
        Path2(i, k, j)
        for i in range(1, n + 1)
        for k in range(1, n + 1)
        for j in range(1, n + 1)
        if i != j and not (i == k == j)
    ]
    while queue:
        path = queue.pop(0)
        if revise_path(path, Y, Yd):
            queue.extend(related_paths(path, n))
    return Y


# ── §8: Alternating constraint manipulation and case analysis ──────────────────

# Paper §8: the full strategy is not just pre-processing; it is to alternate
# applying a consistency algorithm (like PC-2) with *case analysis* — splitting
# the current network into p sub-networks by adding OR-ing case constraints, then
# exploring the resulting OR problem graph. A solved sub-problem has each Y_ii
# with exactly one 1 on the diagonal; an unsolvable one has some Y_ij all-zero.

@dataclass
class CaseAnalysis:
    """§8: one case in the alternation of constraint manipulation and case splits.
    Paper: the OR graph may be searched in any of the usual ways (Nilsson 1971)."""
    network_snapshot: dict[tuple[int, int], RelMatrix]
    case_constraint:  tuple[int, int, object, object] | None  # (var_i, var_j, val_i, val_j)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_node_consistency() -> None:
    """§5 NC-1: domains are pruned to only values satisfying unary predicates."""
    only_positive: Callable[[object], bool] = lambda x: isinstance(x, int) and x > 0
    node = Node(id=1, domain=[1, -2, 3, 0, 5], unary=only_positive)
    net  = Network(nodes={1: node}, arcs=[])
    nc1(net)
    assert node.domain == [1, 3, 5]

def test_example_revise_arc() -> None:
    """§6 REVISE: values in D_i with no support in D_j are deleted."""
    # D1 = {1, 2, 3}, D2 = {2, 3}; P12 requires strict less-than
    n1 = Node(1, [1, 2, 3], lambda x: True)
    n2 = Node(2, [2, 3],    lambda x: True)
    arc12 = Arc(src=1, dst=2, pred=lambda x, y: x < y)  # type: ignore[operator]
    nodes: dict[int, Node] = {1: n1, 2: n2}
    changed = revise(arc12, nodes)
    # value 3 from D1 has no y in D2 = {2,3} with 3 < y → deleted
    assert changed
    assert 3 not in n1.domain

def test_example_ac3_small_network() -> None:
    """§6 AC-3: full network reaches arc consistency; all arcs stable after."""
    # Three nodes, domains {a,b,c}; constraint: strict lex order P(x,y)
    vals: list[object] = ["a", "b", "c"]
    tri: Callable[[object, object], bool] = lambda x, y: x < y  # type: ignore[operator]
    always_true: Callable[[object], bool] = lambda _: True
    nodes: dict[int, Node] = {
        1: Node(1, list(vals), always_true),
        2: Node(2, list(vals), always_true),
        3: Node(3, list(vals), always_true),
    }
    arcs = [
        Arc(1, 2, tri),
        Arc(2, 1, lambda x, y: tri(y, x)),
        Arc(2, 3, tri),
        Arc(3, 2, lambda x, y: tri(y, x)),
    ]
    net = Network(nodes=nodes, arcs=arcs)
    ac3(net)
    # node 1 needs a value less than something in D2, and D2 needs less than D3
    # only "a" < "b" < "c" is viable; at minimum "a" must survive for node 1
    assert "a" in nodes[1].domain

def test_example_relation_matrix_ops() -> None:
    """§7.2: relation matrices, composition (induced relation), and intersection."""
    # R12: v1 < v2 on {0,1,2}
    vals: list[object] = [0, 1, 2]
    lt: Callable[[object, object], bool] = lambda x, y: x < y  # type: ignore[operator]
    R12 = make_rel_matrix(vals, vals, lt)
    R23 = make_rel_matrix(vals, vals, lt)
    induced_R13 = compose_relations(R12, R23)   # paper: R12 · R23
    # induced: v1 < v_mid < v3 — so (0,2) should be allowed (0<1<2), (1,2) OK
    assert induced_R13[0, 2] == True   # 0 < 1 < 2 is a witness
    assert induced_R13[2, 0] == False  # no mid value m with 2 < m < 0

def test_example_path_consistency_length2() -> None:
    """§4-C, §7.5: a length-2 path check on explicit domains."""
    # Nodes: 1={a,b}, 2={a,b}, 3={a,b}; P_ij is strict lex order
    lt: Callable[[object, object], bool] = lambda x, y: x < y  # type: ignore[operator]
    always_true: Callable[[object], bool] = lambda _: True
    nodes: dict[int, Node] = {
        1: Node(1, ["a", "b"], always_true),
        2: Node(2, ["a", "b"], always_true),
        3: Node(3, ["a", "b"], always_true),
    }

    def arc_pred(i: int, j: int, x: object, y: object) -> bool:
        return lt(x, y)

    # path 1→2→3 with lt: x_1 < x_2 < x_3; with only {a,b}, "a"<"b" is the
    # only pair for (1,3), but need witness in D2 — works: a < a? No, a < b < ? fails.
    # The pair (a, b) for (1,3): need z in {a,b} with a<z and z<b → no z exists
    result = is_path_consistent_length2(1, 2, 3, nodes, arc_pred)
    assert result is False  # no valid z for the pair ("a","b") via node 2

def test_example_waltz_filtering_vision() -> None:
    """§9.3: Waltz filtering as arc consistency — junctions = nodes, labels = values,
    branches = arcs. AC-2/AC-3 generalise Waltz's junction-labelling algorithm."""
    # Simplified: 2 junctions, each with labels {'+', '-', '>'};
    # constraint: both ends of a branch must agree on edge type
    labels: list[object] = ["+", "-", ">"]
    same_label: Callable[[object, object], bool] = lambda x, y: x == y
    always_true: Callable[[object], bool] = lambda _: True
    nodes: dict[int, Node] = {
        1: Node(1, list(labels), always_true),
        2: Node(2, ["+"],        always_true),  # junction 2 already constrained to "+"
    }
    arcs = [Arc(1, 2, same_label), Arc(2, 1, same_label)]
    net  = Network(nodes=nodes, arcs=arcs)
    ac3(net)
    # after propagation, junction 1 must also be labeled "+"
    assert nodes[1].domain == ["+"]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: AC-2 (second arc consistency algorithm) — AC-3 subsumes it; AC-2 is
#   noted as a special case of AC-3 with a specific queue ordering (§6); modeling
#   both adds no conceptual value here.
# uncovered: PC-1 correctness proof — the inductive argument (§7.5) is a math
#   proof; code would not add insight over the English description.
# uncovered: minimal network computation — paper proves it is NP-complete (§7.4);
#   no polynomial algorithm exists; modeling the naive generate-and-test approach
#   would illustrate backtracking, not the paper's contribution.
# uncovered: NP-completeness reduction from 3-colourability — §7.4 argument;
#   a graph-colouring encoding is a math construction, not an algorithm.
# uncovered: REF-ARF / PLANNER / Conniver comparisons — §9.4 discusses AI
#   programming languages of the era; these are historical commentary, not
#   algorithmic contributions.
# uncovered: continuous variable domains (§9.2) — composition/intersection
#   generalise beyond Boolean matrices to subsets of R^n; left uncovered because
#   the paper only sketches the idea without a concrete algorithm.
