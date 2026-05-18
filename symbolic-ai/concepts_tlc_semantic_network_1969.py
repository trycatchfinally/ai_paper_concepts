"""
Quillian (1969) — "The Teachable Language Comprehender: A Simulation Program and Theory of Language"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Memory representation: nodes and typed arcs
# ---------------------------------------------------------------------------

@dataclass
class Node:
    """
    One node in TLC's semantic network memory.

    Paper §I.B: memory is "a highly interconnected network of nodes and relations
    among nodes."  Each node represents a word concept; arcs encode relations.
    """
    name: str
    # Arc dictionary: relation_name -> list[Node | str]
    arcs: dict[str, list["Node | str"]] = field(default_factory=dict)

    def add_arc(self, relation: str, target: "Node | str") -> None:
        self.arcs.setdefault(relation, []).append(target)


# Relation names used in TLC's memory notation
ISA        = "isa"       # superset link (taxonomic)
EMPLOY     = "employ"    # semantic role: employment relation
BY         = "by"        # semantic role: agent/instrument
REPRESENT  = "represent" # semantic role
ADVISE     = "advise"    # semantic role


def build_lawyer_client_memory() -> dict[str, Node]:
    """
    Build the small semantic network for 'lawyer's client' from Fig. 1A.

    Paper §I.A: TLC encodes the phrase as:
        (CLIENT (EMPLOY (LAWYER) (BY (*THIS* . CLIENT)))
    The *THIS* pointer refers back to the current node being described.
    """
    client = Node("client")
    lawyer = Node("lawyer")

    # A client employs a lawyer, where the employment is by the client itself
    client.add_arc(EMPLOY, lawyer)
    client.add_arc(BY, "*THIS*")  # *THIS* = self-reference back to client node

    # Richer comprehension (Fig. 1B): lawyer also represents and advises the client
    lawyer.add_arc(REPRESENT, "*THIS*")  # *THIS* = client in context
    lawyer.add_arc(ADVISE, "*THIS*")

    return {"client": client, "lawyer": lawyer}


# ---------------------------------------------------------------------------
# Comprehension process: spreading activation / intersection search
# ---------------------------------------------------------------------------

@dataclass
class ActivationFront:
    """
    State of a spreading-activation wave from one starting node.

    Paper §II.A: TLC searches memory by sending activation outward from two
    nodes simultaneously; comprehension occurs when the waves intersect.
    """
    origin: Node
    visited: dict[str, int] = field(default_factory=dict)  # node_name -> distance

    def expand(self, memory: dict[str, Node], depth: int) -> set[str]:
        """Return names of newly reached nodes at this depth."""
        frontier: set[str] = set()
        for name, dist in list(self.visited.items()):
            if dist == depth - 1 and name in memory:
                node = memory[name]
                for targets in node.arcs.values():
                    for t in targets:
                        target_name = t if isinstance(t, str) else t.name
                        if target_name not in self.visited and target_name != "*THIS*":
                            self.visited[target_name] = depth
                            frontier.add(target_name)
        return frontier


def spreading_activation_intersect(
    node_a: Node,
    node_b: Node,
    memory: dict[str, Node],
    max_depth: int = 5,
) -> list[str]:
    """
    Find intersection nodes reachable from both node_a and node_b.

    Paper §II.A (Quillian 1966, 1967): the marker-passing algorithm sends
    activation from two concept nodes; intersection = semantic relatedness path.
    Returns names of nodes where the two activation fronts meet.
    """
    front_a = ActivationFront(node_a, {node_a.name: 0})
    front_b = ActivationFront(node_b, {node_b.name: 0})
    intersections: list[str] = []

    for depth in range(1, max_depth + 1):
        front_a.expand(memory, depth)
        front_b.expand(memory, depth)
        for name in front_a.visited:
            if name in front_b.visited:
                intersections.append(name)
    return intersections


# ---------------------------------------------------------------------------
# Memory format: encoding comprehended meaning back into the network
# ---------------------------------------------------------------------------

def encode_comprehension(
    input_phrase: str,
    resolved_nodes: list[Node],
    memory: dict[str, Node],
) -> Node:
    """
    Stub for TLC's comprehension-encoding step.

    Paper §I.A: after locating related memory pieces, TLC creates copies of
    those pieces, adapts and recombines them, then adds the result back into
    memory in the same format.  The encoded node represents "what the text means."

    Returns a new node representing the comprehended meaning.
    """
    meaning_node = Node(f"comprehension_of({input_phrase})")
    for source in resolved_nodes:
        for rel, targets in source.arcs.items():
            for t in targets:
                meaning_node.add_arc(rel, t)
    memory[meaning_node.name] = meaning_node
    return meaning_node


# ---------------------------------------------------------------------------
# Teachability: adding new facts and capabilities
# ---------------------------------------------------------------------------

def teach_fact(memory: dict[str, Node], concept: str, relation: str, target: str) -> None:
    """
    Add a new factual assertion to TLC's memory.

    Paper §Abstract: both factual assertions and comprehension capabilities are
    'taught' to the program as needed; each addition generalizes automatically
    to help comprehend many future sentences.
    """
    if concept not in memory:
        memory[concept] = Node(concept)
    if target not in memory:
        memory[target] = Node(target)
    memory[concept].add_arc(relation, memory[target])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_lawyer_client_structure() -> None:
    nodes = build_lawyer_client_memory()
    client = nodes["client"]
    # Client node should have EMPLOY arc pointing to lawyer
    assert EMPLOY in client.arcs
    assert any(
        (t.name if isinstance(t, Node) else t) == "lawyer"
        for t in client.arcs[EMPLOY]
    )


def test_example_spreading_activation() -> None:
    """
    Activation from two nodes should find shared reachable concepts.
    """
    memory: dict[str, Node] = {}
    teach_fact(memory, "canary", ISA, "bird")
    teach_fact(memory, "robin",  ISA, "bird")
    teach_fact(memory, "bird",   ISA, "animal")

    canary = memory["canary"]
    robin  = memory["robin"]

    intersections = spreading_activation_intersect(canary, robin, memory, max_depth=4)
    # Both canary and robin reach "bird" via ISA
    assert "bird" in intersections


def test_example_teach_and_retrieve() -> None:
    memory: dict[str, Node] = {}
    teach_fact(memory, "dog", ISA, "mammal")
    teach_fact(memory, "mammal", ISA, "animal")

    dog = memory["dog"]
    # ISA arc exists from dog to mammal
    assert ISA in dog.arcs
    mammal_names = [t.name if isinstance(t, Node) else t for t in dog.arcs[ISA]]
    assert "mammal" in mammal_names


def test_example_encode_comprehension() -> None:
    nodes = build_lawyer_client_memory()
    memory: dict[str, Any] = dict(nodes)
    meaning = encode_comprehension("lawyer's client", [nodes["client"]], memory)
    # Encoded node should be stored back in memory
    assert meaning.name in memory
    # It should carry the arcs from the source node
    assert EMPLOY in meaning.arcs


# uncovered: full TLC parser and sentence-generation routines — too large; the paper
#            treats them as implementation detail rather than theoretical contribution
# uncovered: *THIS* pointer dereferencing and copy-and-adapt algorithm — requires
#            a graph-copy traversal with substitution; central to TLC but too verbose
#            for a concepts file
# uncovered: capability nodes (how-to knowledge) alongside fact nodes — paper §II.B
#            describes them; stub omitted because the distinction is qualitative
# uncovered: overinterpretation problem (§3F) — TLC produces richer but sometimes
#            wrong comprehensions; fixing requires disambiguation heuristics not modelled here
