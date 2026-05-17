"""
Fodor & Pylyshyn (1988) — "Connectionism and cognitive architecture: A critical analysis"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any


# ── Classical vs Connectionist Architecture — The Core Distinction ────────────
# Paper §"Part 2: The nature of the dispute":
# Classical: (1) combinatorial syntax & semantics, (2) structure-sensitive processes
# Connectionist: only causal connections among nodes; no constituency among content-bearers

# ── Classical Symbol Structures ───────────────────────────────────────────────
# §"Complex mental representations": Classical expressions have REAL constituency —
# 'Mary' is literally a syntactic part of 'John loves Mary'; the part/whole
# relation holds among the physical structures, not just the labels.

@dataclass
class AtomicSymbol:
    """
    A primitive symbol — has semantic content but no syntactic constituents (§Part 2).
    Example: 'A', 'John', 'Mary'.
    """
    name:    str
    content: str  # semantic content (what it represents)

@dataclass
class ComplexExpression:
    """
    A symbol structure built by combining atoms and other expressions (§Part 2).
    Key property: the semantics of the whole is a FUNCTION of the semantics of its parts
    (compositionality), and parts are physical sub-structures, not just labels.
    """
    functor:     str                             # head symbol (e.g., 'loves')
    arguments:   list[AtomicSymbol | ComplexExpression]  # paper: syntactic constituents

    def semantic_content(self) -> str:
        """Compositionality: meaning is a function of constituent meanings (§Part 2)."""
        parts = [
            a.content if isinstance(a, AtomicSymbol) else a.semantic_content()
            for a in self.arguments
        ]
        return f"{self.functor}({', '.join(parts)})"

    def constituents(self) -> list[AtomicSymbol | ComplexExpression]:
        """
        Real constituency: returns actual syntactic parts (§Part 2).
        In a Classical machine these correspond to physical sub-structures.
        NOT the same as Connectionist node labels — the label plays no causal role.
        """
        return list(self.arguments)


# ── Classical Process: Structure-Sensitive Transformation ─────────────────────
# §Part 2, condition (2): "principles by which mental states are transformed are
# defined over STRUCTURAL properties of mental representations."
# Paradigm example: from P&Q produce P (conjunction elimination).

def conjunction_elimination(expr: ComplexExpression) -> ComplexExpression | AtomicSymbol | None:
    """
    Classical inference rule applied by structure (§Part 2, Figure 2 discussion).
    Matches any expression of the form AND(P, Q) and returns P.
    Crucially, the rule matches on FORM — it operates on any P,Q regardless of content.
    """
    if expr.functor == "AND" and len(expr.arguments) == 2:
        return expr.arguments[0]   # paper: P&Q → P; the rule ignores what P,Q mean
    return None


# ── Connectionist Network: Nodes with Labels but No Constituency ───────────────
# §Part 2 and §"(i) The role of labels": In a Connectionist network,
# nodes are labeled (for human readability) but the labels play NO causal role.
# The machine transitions are determined only by activation and weight, not by
# the syntactic/semantic structure of the labels.

@dataclass
class ConnectNode:
    """
    A unit in a Connectionist network (§Part 2).
    label: the content we ASCRIBE to this node — NOT part of the causal machinery.
    activation: the causal quantity that actually drives network behavior.
    """
    label:      str    # semantic tag assigned by the designer; causally inert
    activation: float = 0.0

@dataclass
class ConnectEdge:
    source_id: int
    target_id: int
    weight:    float   # paper: "weights … serve as its only form of memory"

@dataclass
class ConnectNetwork:
    """
    A Connectionist PDP network (§Part 2).
    State transitions depend only on activations and weights; node LABELS are inert.
    Swapping all labels does not change the network's behavior (§"Role of labels").
    """
    nodes:   list[ConnectNode]
    edges:   list[ConnectEdge]

    def step(self) -> None:
        """Propagate activations for one cycle — label values are never consulted."""
        next_act = [0.0] * len(self.nodes)
        for e in self.edges:
            next_act[e.target_id] += self.nodes[e.source_id].activation * e.weight
        for i, node in enumerate(self.nodes):
            node.activation = max(0.0, next_act[i])  # threshold (simplified)


# ── Systematicity Argument ────────────────────────────────────────────────────
# §Part 3, "Systematicity": cognitive capacities come in symmetric clusters.
# If a mind can think "John loves Mary" it can ALSO think "Mary loves John".
# This symmetry is explained naturally by constituent structure (the same atoms
# recombine), but requires coincidence or stipulation in a Connectionist network.

@dataclass
class CognitiveCapacity:
    """
    A thought a system can entertain (paper: systematicity argument §Part 3).
    In a Classical system, having John, Mary, loves as atoms guarantees both
    directions of the thought as outputs of the same composition mechanism.
    """
    expression:    ComplexExpression
    entailed_by:   list[str]  # sibling thoughts the system must also have

def systematicity_check(
    capacities: list[CognitiveCapacity],
    target:     str,
) -> bool:
    """
    Verify the systematicity prediction: if the system can think A, it can think B
    where B uses the same constituents in permuted order (§Part 3).
    Classical architecture guarantees this; Connectionist requires separate training.
    """
    has_constituents: set[str] = set()
    for cap in capacities:
        for c in cap.expression.constituents():
            if isinstance(c, AtomicSymbol):
                has_constituents.add(c.name)
    # paper: ability follows from having the constituent atoms, not from explicit storage
    return target in has_constituents


# ── Productivity Argument ─────────────────────────────────────────────────────
# §Part 3, "Productivity": a finite set of atoms + recursive composition rules
# yields indefinitely many distinct thoughts. Connectionist networks have no
# mechanism for genuine recursion at the COGNITIVE level.

def generate_expressions(
    atoms:   list[AtomicSymbol],
    depth:   int,
    functor: str = "LOVES",
) -> list[ComplexExpression]:
    """
    Illustrates productivity: same atoms, many distinct structures (§Part 3).
    Depth-bounded to avoid infinite recursion; real productivity is unbounded.
    """
    if depth == 0 or not atoms:
        return []
    result: list[ComplexExpression] = []
    for i, a in enumerate(atoms):
        for j, b in enumerate(atoms):
            if i != j:
                result.append(ComplexExpression(functor, [a, b]))
    return result


# ── Distributed Representation vs Real Constituency ───────────────────────────
# §Part 2 "(ii) Distributed representations":
# Neural distributedness = a node is realized by a PATTERN over many units.
# This is a between-level relation (node ↔ units), NOT constituency (within-level).
# A distributed node can still be semantically ATOMIC — no constituent structure.

@dataclass
class DistributedNode:
    """
    A Connectionist 'node' realized by a pattern of lower-level unit activations
    (§ "(ii) Distributed representations"). The node-level is still atomic
    — having a distributed implementation does not grant constituent structure.
    """
    label:    str               # semantic content at node level
    pattern:  list[float]       # microunit activations (implementation level)
    # paper: distributedness is a BETWEEN-level (node ↔ units) not WITHIN-level relation


# ── Microfeature / Role-Filler Problem ────────────────────────────────────────
# §Part 2 "(iii) Representations as distributed over microfeatures":
# Representing "John loves Mary AND Bill hates Sally" as a flat feature set
# {+John-agent, +loves, +Mary-patient, +Bill-agent, +hates, +Sally-patient}
# fails to distinguish it from "John loves Sally AND Bill hates Mary".
# The only fix is to add combinatorial structure — which is the Classical solution.

@dataclass
class FeatureSet:
    """
    Flat microfeature vector — Connectionist representation of a proposition (§ "(iii)").
    Demonstrates the role-filler explosion problem.
    """
    features: frozenset[str]  # no internal structure — roles and fillers are co-present

def featureset_ambiguous(fs: FeatureSet) -> bool:
    """
    Returns True if the feature set fails to distinguish binding alternatives
    (§ "(iii)" role-specific descriptor explosion).
    True for any set with multiple agents or multiple patients.
    """
    agents  = [f for f in fs.features if f.endswith("-agent")]
    patients = [f for f in fs.features if f.endswith("-patient")]
    return len(agents) > 1 or len(patients) > 1  # ambiguous without constituency


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_classical_conjunction_elimination() -> None:
    # §Part 2 Figure 2: Classical machine extracts P from P&Q via structural rule
    john  = AtomicSymbol("John",  "the individual John")
    mary  = AtomicSymbol("Mary",  "the individual Mary")
    loves = ComplexExpression("LOVES", [john, mary])
    p_and_q = ComplexExpression("AND", [loves, AtomicSymbol("Q", "some proposition")])
    result = conjunction_elimination(p_and_q)
    assert result is not None
    assert isinstance(result, ComplexExpression)
    assert result.functor == "LOVES"


def test_example_systematicity_from_atoms() -> None:
    # §Part 3: having 'John' and 'Mary' as atoms entails capacity for both directions
    john  = AtomicSymbol("John",  "John")
    mary  = AtomicSymbol("Mary",  "Mary")
    cap1  = CognitiveCapacity(ComplexExpression("LOVES", [john, mary]), ["Mary loves John"])
    ok = systematicity_check([cap1], "Mary")
    assert ok  # 'Mary' is a constituent, so 'Mary loves John' is predictable


def test_example_featureset_ambiguity() -> None:
    # §"(iii)": flat feature set conflates two distinct relational beliefs
    fs = FeatureSet(frozenset({
        "John-agent", "loves", "Mary-patient",
        "Bill-agent", "hates", "Sally-patient",
    }))
    assert featureset_ambiguous(fs)  # two agents — cannot distinguish binding


def test_example_connectionist_label_inert() -> None:
    # §"(i) Role of labels": swapping node labels does not change network behavior
    net = ConnectNetwork(
        nodes=[ConnectNode("A&B", 1.0), ConnectNode("A", 0.0)],
        edges=[ConnectEdge(0, 1, 0.5)],
    )
    net.step()
    act_before = net.nodes[1].activation
    # Swap label — causal behavior unchanged
    net.nodes[0].label = "TOTALLY_DIFFERENT_LABEL"
    net.nodes[0].activation = 1.0
    net.step()
    act_after = net.nodes[1].activation
    assert abs(act_before - act_after) < 1e-9  # labels are causally inert


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: isomorphism argument (§Part 4) — Connectionist networks can
#            IMPLEMENT Classical architectures; the paper's point is that
#            cognitive-level Connectionism (not implementation Connectionism)
#            lacks constituency; the implementation question is separate
# uncovered: back-propagation and learning (§Part 4) — the paper discusses
#            whether learned weights constitute rules; this is prose argumentation
#            about intentionality, not a structural concept
# uncovered: graph-structure misconception (§"(iv)") — Connectionist networks
#            have graph topology but that does NOT give nodes constituency;
#            this is a philosophical disambiguation, not a code concept
# uncovered: compositionality in natural language (§Part 3 footnote 12) —
#            whether English is fully compositional is left as open; not a
#            code concept
