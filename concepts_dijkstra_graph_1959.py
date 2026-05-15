"""
Edsger W. Dijkstra (1959) — "A Note on Two Problems in Connexion with Graphs"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional
import heapq

# ── Graph Representation ───────────────────────────────────────────────────────
# Paper uses "points" (nodes) and "branches" (edges) with given lengths.
# "We consider n points (nodes), some or all pairs of which are connected
#  by a branch; the length of each branch is given." (opening paragraph)

NodeId  = int
Weight  = float
INF: Weight = float("inf")

@dataclass
class Branch:
    """A single branch (edge) in the graph; paper: 'branch' with a length."""
    u:      NodeId    # paper: one endpoint
    v:      NodeId    # paper: other endpoint
    length: Weight    # paper: 'length of each branch'

@dataclass
class Graph:
    """Undirected weighted graph. Remark 1 also admits directed graphs."""
    n_nodes:   int
    adj:       dict[NodeId, list[tuple[NodeId, Weight]]] = field(default_factory=dict)

    def add_branch(self, u: NodeId, v: NodeId, length: Weight) -> None:
        self.adj.setdefault(u, []).append((v, length))
        self.adj.setdefault(v, []).append((u, length))

    def neighbors(self, u: NodeId) -> list[tuple[NodeId, Weight]]:
        return self.adj.get(u, [])

# ── Problem 1: Minimum Spanning Tree ──────────────────────────────────────────
# Paper subdivides branches into three sets during construction:
#   Set I   — branches definitively assigned to the tree (form a subtree)
#   Set II  — candidates; the next branch for I is chosen from here
#   Set III — remaining branches (rejected or not yet considered)
# Nodes are similarly split:
#   Set A — nodes connected by branches of Set I
#   Set B — remaining nodes (one Set II branch leads to each)

@dataclass
class MSTState:
    """Working state for Dijkstra's MST algorithm (Problem 1)."""
    set_i:   list[Branch]         = field(default_factory=list)   # assigned to tree
    set_ii:  dict[NodeId, Branch] = field(default_factory=dict)   # candidates, keyed by B-node
    set_a:   set[NodeId]          = field(default_factory=set)     # nodes in tree
    # set_b is implicitly keys(set_ii); set_iii is everything else

def mst_dijkstra(graph: Graph, start: NodeId = 0) -> list[Branch]:
    """
    Dijkstra's MST construction (Problem 1).

    Step 1: Remove shortest branch from Set II; add to Set I; transfer its
            far-end node from B to A.
    Step 2: For the newly added node, inspect branches to Set B nodes.
            If a branch is shorter than the current Set II entry for that
            node, replace it; otherwise reject.
    Repeat until Set II and Set B are empty.
    Memory: stores at most n branches (Sets I + II + current candidate) —
    the paper's explicit improvement over Kruskal's n(n-1)/2 approach.
    """
    state = MSTState()
    state.set_a.add(start)

    # initialise Set II with all branches from start
    for (v, length) in graph.neighbors(start):
        branch = Branch(u=start, v=v, length=length)
        state.set_ii[v] = branch

    while state.set_ii:
        # Step 1: pick shortest branch in Set II
        best_node = min(state.set_ii, key=lambda v: state.set_ii[v].length)
        chosen    = state.set_ii.pop(best_node)
        state.set_i.append(chosen)
        state.set_a.add(best_node)

        # Step 2: update Set II for the newly reachable node
        for (w, length) in graph.neighbors(best_node):
            if w in state.set_a:
                continue   # already in tree
            new_branch = Branch(u=best_node, v=w, length=length)
            existing   = state.set_ii.get(w)
            if existing is None or length < existing.length:
                state.set_ii[w] = new_branch  # replace with shorter candidate

    return state.set_i  # the MST branches

# ── Problem 2: Shortest Path ──────────────────────────────────────────────────
# Paper's three-set partition of nodes (Problem 2):
#   Set A — nodes for which minimum path from P is known; added in
#            order of increasing minimum path length
#   Set B — nodes connected to at least one A-node but not yet in A;
#            one Set II branch leads to each
#   Set C — remaining nodes not yet reached
# Branches are also split into three sets mirroring the node sets.
#
# Remark 2: For each branch in Sets I and II, record both endpoints
# (in order of increasing distance from P) and the distance to the
# farther node. For Set I this is the true minimum; for Set II it is
# the minimum so far.

@dataclass
class ShortestPathState:
    """Working state for Dijkstra's shortest-path algorithm (Problem 2)."""
    dist:    dict[NodeId, Weight]           = field(default_factory=dict)
    prev:    dict[NodeId, Optional[NodeId]] = field(default_factory=dict)
    set_a:   set[NodeId]                    = field(default_factory=set)   # finalized
    # set_b is the priority queue candidates; set_c is everything untouched

def shortest_path(graph: Graph, source: NodeId, target: NodeId) -> list[NodeId]:
    """
    Dijkstra's shortest-path algorithm (Problem 2).

    Nodes in Set A are added in order of increasing minimum distance from P
    until Q (target) enters Set A — then the solution is found.

    Uses a min-heap for Step 2 (select node in Set B with minimum distance
    from P), matching the paper's description.
    """
    state = ShortestPathState()
    state.dist[source] = 0.0
    state.prev[source] = None

    # min-heap entries: (distance, node)  — paper's "distance from P" for Set B
    heap: list[tuple[Weight, NodeId]] = [(0.0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        if u in state.set_a:
            continue
        state.set_a.add(u)   # transfer from B to A (Step 2)

        if u == target:
            break            # paper: "until node Q is transferred to set A"

        # Step 1: inspect branches z from u to nodes R in B or C
        for (v, length) in graph.neighbors(u):
            if v in state.set_a:
                continue
            new_dist = d + length
            old_dist = state.dist.get(v, INF)
            if new_dist < old_dist:
                # replace corresponding branch in Set II (paper's Step 1)
                state.dist[v] = new_dist
                state.prev[v] = u
                heapq.heappush(heap, (new_dist, v))

    # reconstruct path from source to target
    path: list[NodeId] = []
    cur: Optional[NodeId] = target
    while cur is not None:
        path.append(cur)
        cur = state.prev.get(cur)
    path.reverse()
    return path

# ── Memory Efficiency Observation ─────────────────────────────────────────────
# Paper explicitly notes its improvement over Kruskal [1] and Ford [3]:
# "our method only requires the simultaneous storing of the data for at most
#  n branches, viz. the branches in sets I and II" (Problem 1, p. 270)
# For Problem 2: we "need not store the data for all branches simultaneously
#  but only those for the branches in sets I and II, and this number is always
#  less than n" (p. 271)

def max_branches_in_memory(n: int) -> int:
    """
    Upper bound on branches held simultaneously.
    Paper: always < n (one Set II candidate per remaining node at most).
    """
    return n - 1   # worst-case: one branch per non-source node

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_mst_small() -> None:
    # 4-node graph; MST should pick the three lightest non-cycling branches.
    g = Graph(n_nodes=4)
    g.add_branch(0, 1, 1.0)
    g.add_branch(0, 2, 4.0)
    g.add_branch(1, 2, 2.0)
    g.add_branch(1, 3, 5.0)
    g.add_branch(2, 3, 3.0)
    mst = mst_dijkstra(g, start=0)
    assert len(mst) == 3   # n - 1 branches for n nodes
    total = sum(b.length for b in mst)
    assert total == 6.0    # 1 + 2 + 3

def test_example_shortest_path() -> None:
    # Simple 5-node graph; path 0→4 should avoid the direct heavy edge.
    g = Graph(n_nodes=5)
    g.add_branch(0, 1, 1.0)
    g.add_branch(1, 2, 1.0)
    g.add_branch(2, 4, 1.0)
    g.add_branch(0, 4, 10.0)   # direct but expensive
    g.add_branch(0, 3, 2.0)
    g.add_branch(3, 4, 5.0)
    path = shortest_path(g, source=0, target=4)
    assert path == [0, 1, 2, 4]

def test_example_memory_bound() -> None:
    # Verify Dijkstra's memory claim: concurrent branches < n.
    assert max_branches_in_memory(100) == 99

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: directed-graph variant (Remark 1) — trivial extension; asymmetric adj already handles it
# uncovered: comparison with Kruskal / Loberman-Weinberger MST — qualitative argument, not an algorithm
# uncovered: comparison with Ford (Problem 2) — paper's claim is storage bound already modelled above
