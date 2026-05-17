"""
Fodor & Pylyshyn (1988) — "Connectionism and cognitive architecture: A critical analysis"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Note: This paper appears under two topic folders in this corpus. The concepts here
are identical to those in the cognitive_architectures folder because it is the same
paper. Both copies exist so each topic can scan its own folder autonomously.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any


# ── Two Rival Architectures ───────────────────────────────────────────────────
# Paper §"Part 2: The nature of the dispute":
# CLASSICAL:     (1) combinatorial syntax & semantics, (2) structure-sensitive processes.
# CONNECTIONIST: causal transitions among nodes; no constituency among content-bearers.
# The paper argues Connectionism is either (a) an implementation of Classical
# architecture (acceptable but not a cognitive-level theory) or (b) a rival
# cognitive theory that cannot account for systematicity/productivity.


# ── Classical: Real Constituency ─────────────────────────────────────────────
# §"Complex mental representations": Classical expressions have REAL constituency —
# 'Mary' is literally a physical sub-part of the expression 'John loves Mary'.
# The part/whole relation holds among the PHYSICAL structures, not just labels.

@dataclass
class AtomicSymbol:
    """
    Primitive symbol — semantic content but no syntactic sub-parts (§Part 2).
    Examples: 'John', 'Mary', 'A', 'B'. Atoms are the leaves of the expression tree.
    """
    name:    str
    content: str   # what this symbol represents

@dataclass
class ComplexExpression:
    """
    Composite symbol built from atoms and sub-expressions (§Part 2).
    Key property: the whole has both (1) combinatorial SYNTAX (real sub-parts)
    and (2) compositional SEMANTICS (meaning = function of constituent meanings).
    The sub-parts are physical sub-structures, not just annotations.
    """
    functor:   str                                           # head (e.g., 'LOVES')
    arguments: list[AtomicSymbol | ComplexExpression]        # paper: syntactic constituents

    def semantic_content(self) -> str:
        """Compositionality: meaning is a systematic function of constituent meanings (§Part 2)."""
        parts = [
            a.content if isinstance(a, AtomicSymbol) else a.semantic_content()
            for a in self.arguments
        ]
        return f"{self.functor}({', '.join(parts)})"

    def constituents(self) -> list[AtomicSymbol | ComplexExpression]:
        """
        Real constituency: returns the actual syntactic sub-parts (§Part 2).
        In a Classical machine these correspond to physical sub-structures
        (memory addresses, list cells, etc.) — not just human-assigned labels.
        """
        return list(self.arguments)


# ── Classical: Structure-Sensitive Processes ──────────────────────────────────
# §Part 2, condition (2): "principles by which mental states are transformed are
# defined over STRUCTURAL properties of mental representations."
# The transformation operates on FORM regardless of semantic content.

def conjunction_elimination(
    expr: ComplexExpression,
) -> ComplexExpression | AtomicSymbol | None:
    """
    Classical inference rule: from P AND Q, derive P (§Part 2, Figure 2).
    Matches on STRUCTURE (functor == 'AND', two arguments) regardless of
    what P and Q represent — this is structure-sensitivity.
    """
    if expr.functor == "AND" and len(expr.arguments) == 2:
        return expr.arguments[0]   # returns the left conjunct, whatever it is
    return None


# ── Connectionist: Labels Are Causally Inert ──────────────────────────────────
# §Part 2 "(i) The role of labels": nodes are LABELED for human readability,
# but labels play NO causal role in network dynamics.
# The machine transitions depend only on activations and weights.
# Implication: swapping all labels leaves network behavior identical.

@dataclass
class ConnectNode:
    """
    Unit in a Connectionist PDP network (§Part 2).
    label:      semantic tag assigned by the designer — causally inert.
    activation: the quantity that ACTUALLY drives the network.
    """
    label:      str    # for readability only — does not affect behavior
    activation: float = 0.0

@dataclass
class ConnectEdge:
    source_id: int
    target_id: int
    weight:    float   # paper: "weights … serve as its only form of memory"

@dataclass
class ConnectNetwork:
    """
    Connectionist network (§Part 2).
    Behavior determined entirely by activations and weights.
    The label could be changed to 'ZEBRA' without affecting any computation.
    """
    nodes: list[ConnectNode]
    edges: list[ConnectEdge]

    def step(self) -> None:
        """One propagation step — label values are never consulted (§Part 2)."""
        next_act = [0.0] * len(self.nodes)
        for e in self.edges:
            next_act[e.target_id] += self.nodes[e.source_id].activation * e.weight
        for i, node in enumerate(self.nodes):
            node.activation = max(0.0, next_act[i])


# ── Systematicity Argument ────────────────────────────────────────────────────
# §Part 3 "Systematicity": cognitive capacities are not independent — they come
# in clusters. If a mind can think 'John loves Mary' it CAN ALSO think
# 'Mary loves John'. This is because both require the SAME atomic constituents
# (John, Mary, loves) in the same syntactic composition mechanism.
# Connectionist nets must learn each direction independently — no free guarantee.

@dataclass
class CognitiveCapacity:
    """
    A thought (thought type) the system can entertain (§Part 3).
    In a Classical system, having the constituent atoms available guarantees
    all systematically related thoughts — no extra learning required.
    """
    expression:  ComplexExpression
    entailed_by: list[str]   # names of sibling thoughts this one entails

def systematicity_check(
    capacities: list[CognitiveCapacity],
    target_atom: str,
) -> bool:
    """
    Verify systematicity: if the system has a thought using constituent X,
    it must also be capable of thoughts in which X plays a different role (§Part 3).
    Classical architecture guarantees this structurally; Connectionism does not.
    """
    all_atoms: set[str] = set()
    for cap in capacities:
        for c in cap.expression.constituents():
            if isinstance(c, AtomicSymbol):
                all_atoms.add(c.name)
    return target_atom in all_atoms


# ── Productivity Argument ─────────────────────────────────────────────────────
# §Part 3 "Productivity": a finite set of atoms + recursive composition rules
# yields indefinitely many distinct thoughts. Connectionist networks have no
# mechanism for genuine unbounded recursion at the cognitive level.
# Paper: this is not an empirical claim about human limits — it is a claim
# about what a CORRECT theory of cognition must explain.

def generate_expressions(
    atoms:   list[AtomicSymbol],
    functor: str = "LOVES",
    depth:   int = 1,
) -> list[ComplexExpression]:
    """
    Illustrates productivity: same atoms, many distinct structures (§Part 3).
    In a Classical system, every permutation is produced by the same
    composition mechanism — not by memorizing each pair separately.
    """
    result: list[ComplexExpression] = []
    for i, a in enumerate(atoms):
        for j, b in enumerate(atoms):
            if i != j:
                result.append(ComplexExpression(functor, [a, b]))
    return result


# ── Distributed Representation ≠ Constituency ────────────────────────────────
# §Part 2 "(ii) Distributed representations":
# A node implemented by a PATTERN of lower-level unit activations is
# still semantically ATOMIC at the node level — it has no syntactic sub-parts.
# Distributedness is a between-level (node ↔ microunits) relation,
# NOT a within-level (node ↔ node) constituency relation.

@dataclass
class DistributedNode:
    """
    A Connectionist node realized by a pattern over microunits (§"(ii)").
    The distributed implementation does NOT grant the node constituent structure.
    'John' realized as a 512-unit activation vector is still a semantic atom.
    """
    label:   str            # semantic content at the node level
    pattern: list[float]    # microunit activations (one level lower)
    # paper: "distributedness is a between-level, not a within-level relation"


# ── Role-Filler / Microfeature Binding Problem ────────────────────────────────
# §Part 2 "(iii) Representations as distributed over microfeatures":
# Representing 'John loves Mary AND Bill hates Sally' as a flat feature set
# {+John-agent, +loves, +Mary-patient, +Bill-agent, +hates, +Sally-patient}
# is AMBIGUOUS: the same set represents 'John loves Sally AND Bill hates Mary'.
# The only fix is to add combinatorial (binding) structure — which IS Classical.

@dataclass
class FeatureSet:
    """
    Flat microfeature vector — a Connectionist representation of a proposition (§"(iii)").
    Demonstrates the role-filler explosion problem: roles and fillers co-present
    without binding means conjunctions of relational facts are ambiguous.
    """
    features: frozenset[str]   # no internal structure; role-filler bindings lost

def featureset_ambiguous(fs: FeatureSet) -> bool:
    """
    Returns True if the feature set fails to bind roles to fillers uniquely (§"(iii)").
    More than one agent or patient means the conjunction of facts cannot be recovered.
    """
    agents   = [f for f in fs.features if f.endswith("-agent")]
    patients = [f for f in fs.features if f.endswith("-patient")]
    return len(agents) > 1 or len(patients) > 1


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_classical_structure_sensitive_rule() -> None:
    # §Part 2: Classical rule operates on form, not content
    john  = AtomicSymbol("John", "the individual John")
    mary  = AtomicSymbol("Mary", "the individual Mary")
    loves = ComplexExpression("LOVES", [john, mary])
    conj  = ComplexExpression("AND", [loves, AtomicSymbol("Q", "some prop")])
    result = conjunction_elimination(conj)
    assert result is not None
    assert isinstance(result, ComplexExpression) and result.functor == "LOVES"


def test_example_systematicity_from_atoms() -> None:
    # §Part 3: having 'John' and 'Mary' as atoms guarantees both directions
    john = AtomicSymbol("John", "John")
    mary = AtomicSymbol("Mary", "Mary")
    cap  = CognitiveCapacity(ComplexExpression("LOVES", [john, mary]), [])
    assert systematicity_check([cap], "Mary")   # 'Mary loves John' is predictable


def test_example_label_causally_inert() -> None:
    # §"(i)": swapping labels does not change activations
    net = ConnectNetwork(
        nodes=[ConnectNode("A&B", 1.0), ConnectNode("A", 0.0)],
        edges=[ConnectEdge(0, 1, 0.5)],
    )
    net.step()
    act_before = net.nodes[1].activation
    net.nodes[0].label = "TOTALLY_DIFFERENT"   # swap label
    net.nodes[0].activation = 1.0
    net.step()
    assert abs(net.nodes[1].activation - act_before) < 1e-9   # identical behavior


def test_example_featureset_binding_ambiguity() -> None:
    # §"(iii)": two agents → cannot recover who loves whom
    fs = FeatureSet(frozenset({
        "John-agent", "loves", "Mary-patient",
        "Bill-agent", "hates", "Sally-patient",
    }))
    assert featureset_ambiguous(fs)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: isomorphism argument (§Part 4) — Connectionist nets CAN implement
#            Classical architectures; the paper's target is cognitive-level
#            Connectionism, not implementation Connectionism; key distinction,
#            but it is a prose argument, not a structural concept
# uncovered: back-propagation as rule learning (§Part 4) — whether learned
#            weights constitute representations of rules; philosophical debate
#            about intentionality, not a code-able structural distinction
# uncovered: graph topology ≠ constituency (§"(iv)") — network graph edges
#            do not grant constituency to nodes; purely philosophical disambiguation
