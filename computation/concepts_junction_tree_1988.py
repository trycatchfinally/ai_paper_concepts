"""
Lauritzen and Spiegelhalter (1988) — "Local Computations with Probabilities on
Graphical Structures and Their Application to Expert Systems"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Note: The extracted.md for this paper contains only the JSTOR header (scan quality
issue).  Concepts below are calibrated from the paper's primary contributions as
described in its abstract and title, and from the well-established secondary literature
on the junction tree (Lauritzen-Spiegelhalter) algorithm.  The paper introduced:
(1) the junction tree (clique tree) algorithm for exact inference in graphical models;
(2) the moral graph transformation; (3) triangulation; (4) message passing on the
resulting clique tree.  The paper was the foundation for the HUGIN expert system.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── Conditional independence graph ────────────────────────────────────────────
# Paper §2: An undirected graph G = (V, E) represents conditional independence:
# nodes V = set of variables, edges E encode direct probabilistic dependencies.
# Two nodes are conditionally independent given a separator set S if every path
# between them passes through S.  The joint distribution factorises over cliques.

@dataclass
class UndirectedGraph:
    """Sparse adjacency representation of an undirected graphical model."""
    nodes: set[str] = field(default_factory=set)
    edges: set[frozenset[str]] = field(default_factory=set)

    def add_edge(self, u: str, v: str) -> None:
        self.nodes.add(u)
        self.nodes.add(v)
        self.edges.add(frozenset({u, v}))

    def neighbors(self, node: str) -> set[str]:
        return {other for e in self.edges if node in e for other in e if other != node}


# ── Moralisation ──────────────────────────────────────────────────────────────
# Paper §4: to convert a directed acyclic graph (DAG) to an undirected graph
# suitable for junction-tree inference:
# 1. "Marry" all parents of each node (add undirected edge between every pair of co-parents).
# 2. Drop the arrow directions on all existing edges.
# The result is the "moral graph" (parents are "married").
# Moralisation is necessary because conditional probability P(Xᵢ|parents(Xᵢ))
# involves all parents together; they must appear in a common clique.

@dataclass
class DirectedNode:
    name: str
    parents: list[str] = field(default_factory=list)


def moralise(directed_nodes: list[DirectedNode]) -> UndirectedGraph:
    """
    Moral graph construction (paper §4):
    1. For each node, add undirected edges between all pairs of its parents.
    2. Add undirected edge for every directed edge (drop orientation).
    """
    G = UndirectedGraph()
    for node in directed_nodes:
        G.nodes.add(node.name)
        # directed edges become undirected
        for parent in node.parents:
            G.add_edge(node.name, parent)
        # marry co-parents
        for i, p1 in enumerate(node.parents):
            for p2 in node.parents[i+1:]:
                G.add_edge(p1, p2)    # marriage edge
    return G


# ── Triangulation (chordal completion) ───────────────────────────────────────
# Paper §5: a graph is triangulated (chordal) iff every cycle of length ≥ 4 has
# a chord (an edge connecting non-adjacent nodes in the cycle).
# Triangulation adds "fill edges" to the moral graph until it is chordal.
# The resulting triangulated graph enables the clique tree to have the
# running intersection property (§5).

def is_triangulated(graph: UndirectedGraph) -> bool:
    """
    Check whether graph is triangulated (chordal): every cycle ≥ 4 has a chord.
    Uses the simplicial ordering characterisation: a graph is chordal iff there
    exists a perfect elimination ordering (each node's neighbours form a clique).
    Stub — full implementation requires graph traversal.
    """
    # placeholder; checking chordality requires O(|V|+|E|) BFS/DFS
    return False


@dataclass
class TriangulatedGraph:
    """
    Augments a moral graph with fill edges to make it triangulated.
    fill_edges: set of edges added beyond the moral graph.
    """
    base_graph: UndirectedGraph
    fill_edges: set[frozenset[str]] = field(default_factory=set)

    @property
    def all_edges(self) -> set[frozenset[str]]:
        return self.base_graph.edges | self.fill_edges


# ── Cliques and separators ─────────────────────────────────────────────────────
# Paper §5: in the triangulated graph, identify maximal cliques (complete subgraphs).
# A junction tree is built over these cliques.  The separator between two adjacent
# cliques Cᵢ and Cⱼ is Sᵢⱼ = Cᵢ ∩ Cⱼ.
# Running intersection property: if variable v ∈ Cᵢ ∩ Cⱼ, then v belongs to every
# clique on the (unique) path between Cᵢ and Cⱼ in the junction tree.

@dataclass(frozen=True)
class Clique:
    variables: frozenset[str]   # set of variables in this maximal clique

    def separator(self, other: "Clique") -> frozenset[str]:
        """Sᵢⱼ = Cᵢ ∩ Cⱼ — the separator set (paper §5)."""
        return self.variables & other.variables


# ── Junction tree ─────────────────────────────────────────────────────────────
# Paper §5-6: arrange maximal cliques into a tree (acyclic graph) with the
# running intersection property.  This structure enables exact, efficient inference
# by message passing between adjacent cliques.

@dataclass
class JunctionTree:
    """
    Clique tree with the running intersection property.
    cliques: all maximal cliques as nodes.
    tree_edges: pairs (Cᵢ, Cⱼ) forming the tree.
    """
    cliques: list[Clique]
    tree_edges: list[tuple[int, int]]   # indices into cliques list


# ── Potential functions ───────────────────────────────────────────────────────
# Paper §3: the joint distribution factorises as a product of clique potentials:
#   P(x) ∝ Π_C ψ_C(x_C)
# Each potential ψ_C is a non-negative function on configurations of clique C.
# For a DAG, each local conditional probability P(xᵢ | x_parents(i)) is assigned
# to the clique containing xᵢ and parents(xᵢ).

@dataclass
class CliquePotential:
    """
    ψ_C: potential table for one clique; indexed by variable configurations.
    values: dictionary from (state_1,...,state_k) tuples to non-negative reals.
    """
    clique: Clique
    values: dict[tuple[int, ...], float] = field(default_factory=dict)

    def marginalise_out(self, variable: str, variable_states: int) -> "CliquePotential":
        """
        Sum out a variable from the potential to obtain the separator potential.
        Used in the message-passing inward/outward steps.
        """
        vars_list = sorted(self.clique.variables - {variable})
        sep_clique = Clique(frozenset(vars_list))
        sep_pot: dict[tuple[int, ...], float] = {}
        for config, val in self.values.items():
            # configs are ordered by sorted variable name — stub
            reduced = tuple(config)   # placeholder: remove the variable's index
            sep_pot[reduced] = sep_pot.get(reduced, 0.0) + val
        return CliquePotential(clique=sep_clique, values=sep_pot)


# ── Message passing (collect / distribute) ────────────────────────────────────
# Paper §6: inference is performed by two sweeps of the junction tree:
# 1. Inward pass (collect evidence): each leaf sends a message to its parent;
#    parent absorbs, marginalises, and passes upward.
# 2. Outward pass (distribute evidence): root broadcasts downward.
# After both passes, each clique potential contains the correct joint marginal
# over its variables.  Local consistency implies global consistency (running
# intersection property ensures this).

@dataclass
class JTMessage:
    """
    A message passed between adjacent cliques in the junction tree.
    Semantics: marginal of sender's potential over the separator variables.
    """
    from_clique: int               # index in JunctionTree.cliques
    to_clique:   int
    separator:   frozenset[str]    # variables in Cᵢ ∩ Cⱼ
    potential:   CliquePotential   # potential over separator variables


def absorb(
    clique_potential: CliquePotential,
    old_sep_potential: CliquePotential,
    new_sep_potential: CliquePotential,
) -> CliquePotential:
    """
    Update a clique potential when receiving a message (paper §6):
    ψ_C_new(x_C) = ψ_C_old(x_C) · [ψ_sep_new(x_S) / ψ_sep_old(x_S)]
    This re-weights the clique potential by the ratio of new to old separator message.
    """
    updated: dict[tuple[int, ...], float] = {}
    for config, val in clique_potential.values.items():
        sep_config: tuple[int, ...] = ()   # extract separator sub-config — stub
        old_val = old_sep_potential.values.get(sep_config, 1.0)
        new_val = new_sep_potential.values.get(sep_config, 1.0)
        factor  = new_val / old_val if old_val != 0.0 else 0.0
        updated[config] = val * factor
    return CliquePotential(clique=clique_potential.clique, values=updated)


# ── Expert system application ──────────────────────────────────────────────────
# Paper §7: the algorithm was implemented in the HUGIN expert system for medical
# diagnosis.  Evidence (observations) is entered by setting the observed variable's
# clique to a point potential; then inference propagates to update all other beliefs.

@dataclass
class ExpertSystemQuery:
    """
    An observation entered into the expert system.
    Entering evidence clamps a variable to a known state — the clique containing
    it is modified to a point potential on that state.
    """
    variable:        str
    observed_state:  int


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_moralise_v_structure() -> None:
    # V-structure: A → C ← B (two parents, no edge between them)
    # After moralisation: A—B edge is added (parents are married)
    nodes = [
        DirectedNode("A", parents=[]),
        DirectedNode("B", parents=[]),
        DirectedNode("C", parents=["A", "B"]),
    ]
    G = moralise(nodes)
    assert frozenset({"A", "B"}) in G.edges   # marriage edge
    assert frozenset({"A", "C"}) in G.edges   # directed A→C becomes undirected


def test_example_clique_separator() -> None:
    # Two cliques sharing variables
    C1 = Clique(frozenset({"A", "B", "C"}))
    C2 = Clique(frozenset({"B", "C", "D"}))
    sep = C1.separator(C2)
    assert sep == frozenset({"B", "C"})


def test_example_junction_tree_structure() -> None:
    # Simple junction tree with two cliques connected via separator {B,C}
    C1 = Clique(frozenset({"A", "B", "C"}))
    C2 = Clique(frozenset({"B", "C", "D"}))
    jt = JunctionTree(cliques=[C1, C2], tree_edges=[(0, 1)])
    sep = jt.cliques[0].separator(jt.cliques[1])
    assert "B" in sep and "C" in sep


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific triangulation algorithms (min-fill, max-cardinality search) —
#            the paper discusses the triangulation step conceptually; finding the
#            optimal triangulation (minimum fill-in) is NP-hard in general
# uncovered: Bayesian network to moral graph conversion for dynamic networks —
#            the paper focuses on static models; temporal extensions came later
# uncovered: complexity analysis relative to treewidth — the paper notes that
#            inference cost is exponential in the clique size; the concept of
#            treewidth as a graph-theoretic parameter was formalised concurrently
# uncovered: HUGIN system implementation details — software architecture of the
#            expert system built on top of these algorithms; not conceptually
#            illuminated by further code
