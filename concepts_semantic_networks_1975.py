"""
Woods (1975) — "What's in a Link: Foundations of Semantic Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

# ── The core critique: link ambiguity ─────────────────────────────────────────
# Paper §I, §III: semantic networks in the literature used links to represent
# implementational pointers, logical relations, semantic/case relations, and arbitrary
# conceptual relations — all mixed together in a single notation.
# Woods demands that every link have an explicit, unambiguous interpretation.

class LinkLevel(Enum):
    """
    Paper §III.10 (citing Brachman 1979): four levels of network primitive.
    Mixing levels produces confusing notations and makes the network interpreter inexplicable.
    """
    IMPLEMENTATIONAL = "implementational"   # pointer or index; no semantic content
    LOGICAL          = "logical"            # corresponds to logical connective or quantifier
    CONCEPTUAL       = "conceptual"         # semantic / knowledge-level relation
    LINGUISTIC       = "linguistic"         # surface-language relation

@dataclass
class Node:
    """
    A node in a semantic network.
    Paper §III.3-4: nodes can denote either extensions (sets of actual objects)
    or intensions (concepts / descriptions). The distinction matters crucially —
    conflating them leads to incorrect inheritance and entailment.
    """
    label:      str
    intensional: bool = True    # paper §III.4: intensional nodes represent concepts, not extensions
    # paper §III.3: "canonical form myth" — there is no single correct representation for a fact
    # intensional=False means the node denotes a particular set of actual entities

@dataclass
class Link:
    """
    A directed, typed arc between two nodes.
    Paper §I, §III.7: every link must have a precisely specified meaning —
    "what does this arc actually mean in the intended interpretation?"
    """
    source:  str                 # source node label
    target:  str                 # target node label
    kind:    str                 # paper: the link label must have explicit semantics
    level:   LinkLevel           # paper §III.10: which representational level this link operates at
    # paper §III.6: attributes vs. "values" — an attribute is a function from objects to objects,
    # not a binary relation; links that look like ISA or HAS-PART need careful disambiguation
    is_attribute: bool = False   # True if the link represents a functional attribute (not a relation)

# ── Assertional vs. structural links ──────────────────────────────────────────
# Paper §III.10: one of the key distinctions Woods draws.
# Structural (definitional) links encode the meaning of a concept.
# Assertional links make claims about the world.

class AssertionalLink(Link):
    """
    A link that makes a factual claim (paper §III.10).
    Example: JOHN --age--> 35 (asserting something about John, not defining what age means).
    """
    pass

class StructuralLink(Link):
    """
    A link that participates in defining what a concept is (paper §III.10).
    Example: BACHELOR --ISA--> ADULT_MALE (part of the definition of bachelor).
    Inheritance flows along structural links.
    """
    pass

# ── Intension/extension distinction ───────────────────────────────────────────
# Paper §III.4-5: intensional nodes refer to concepts; extensional nodes refer to
# the actual objects satisfying a concept. Confusing them produces wrong inferences.

@dataclass
class IntensionalNode(Node):
    """Represents a concept / description (paper §III.4)."""
    definition: Optional[str] = None   # informal characterization of the intension

@dataclass
class ExtensionalNode(Node):
    """Represents the set of actual objects satisfying a concept (paper §III.4)."""
    members: list[str] = field(default_factory=list)   # the extension at a given time/context

# ── Predication and multi-argument relations ──────────────────────────────────
# Paper §III.7-8: a binary link can only directly represent a 2-place predicate.
# For n-ary relations (n > 2), additional reification structure is needed.

@dataclass
class ReifiedRelation:
    """
    An event/relation node reifying an n-ary predicate (paper §III.8).
    Example: GIVE(John, Mary, book) can't be a single binary link; it needs
    an event node with case roles as separate links.
    """
    relation_type: str
    arguments:     dict[str, str]   # case role -> node label; paper §III.9 (case representations)

# ── Quantified expressions ─────────────────────────────────────────────────────
# Paper §IV.6: representing quantified statements is one of the hardest problems.
# "Every dog has a bone" ≠ "There is a bone such that every dog has it".
# Scope distinctions require explicit structure.

@dataclass
class QuantifiedStatement:
    """
    Paper §IV.6: quantified expressions need careful structural encoding.
    Scope mistakes are a primary source of ambiguity in semantic networks.
    """
    quantifier:  str           # "forall", "exists", "most", etc.
    variable:    str           # the bound variable label
    restriction: str           # node label for the restricting concept (e.g., "Dog")
    scope:       str           # node label for the body of the quantification

# ── Definite and indefinite entities ──────────────────────────────────────────
# Paper §IV.3: definite descriptions ("the man") vs. indefinite ("a man") need
# distinct node types; failure to distinguish produces reference errors.

@dataclass
class EntityNode(Node):
    """Paper §IV.3: a node representing an individual entity."""
    definite:   bool = False   # True: "the X"; False: "a X"
    introduced: bool = False   # True: referent has been established in discourse context

# ── Semantic network ───────────────────────────────────────────────────────────

@dataclass
class SemanticNetwork:
    """
    A collection of nodes and typed, leveled links.
    Paper's central thesis: the utility of a semantic network depends entirely on the
    precision with which the meanings of its links are specified.
    """
    nodes: dict[str, Node]           = field(default_factory=dict)
    links: list[Link]                = field(default_factory=list)
    relations: list[ReifiedRelation] = field(default_factory=list)

    def add_node(self, node: Node) -> None:
        self.nodes[node.label] = node

    def add_link(self, link: Link) -> None:
        """Paper: every link addition should come with a specified intended interpretation."""
        self.links.append(link)

    def links_from(self, source: str) -> list[Link]:
        return [l for l in self.links if l.source == source]

    def structural_supers(self, concept: str) -> list[str]:
        """Follow structural ISA links upward (paper §III.10: inheritance along structural links)."""
        return [
            l.target for l in self.links
            if l.source == concept
            and isinstance(l, StructuralLink)
            and l.kind == "ISA"
        ]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_link_level_distinction() -> None:
    # illustrates §III.10: an ISA link at the conceptual level vs. a pointer at the implementational level
    conceptual_isa = StructuralLink(
        source="Dog", target="Animal", kind="ISA",
        level=LinkLevel.CONCEPTUAL
    )
    impl_ptr = Link(
        source="Dog", target="Animal_record", kind="POINTER",
        level=LinkLevel.IMPLEMENTATIONAL
    )
    assert conceptual_isa.level != impl_ptr.level

def test_example_intensional_vs_extensional() -> None:
    # illustrates §III.4: DOG-CONCEPT (intension) vs. the set of all dogs (extension)
    dog_concept = IntensionalNode(label="Dog", intensional=True,
                                  definition="a domesticated canine")
    all_dogs    = ExtensionalNode(label="AllDogs", intensional=False,
                                  members=["Fido", "Rex"])
    assert dog_concept.intensional is True
    assert all_dogs.intensional is False

def test_example_reified_ternary_relation() -> None:
    # illustrates §III.8: GIVE(John, Mary, book) requires an event node
    give_event = ReifiedRelation(
        relation_type="Give",
        arguments={"agent": "John", "recipient": "Mary", "theme": "book"},
    )
    assert len(give_event.arguments) == 3

def test_example_assertional_vs_structural() -> None:
    # illustrates §III.10: bachelor ISA adult-male (structural/definitional) vs.
    # John age 35 (assertional / factual)
    isa_link = StructuralLink(
        source="Bachelor", target="AdultMale", kind="ISA",
        level=LinkLevel.CONCEPTUAL
    )
    assert_link = AssertionalLink(
        source="John", target="35", kind="age",
        level=LinkLevel.CONCEPTUAL
    )
    assert isinstance(isa_link, StructuralLink)
    assert isinstance(assert_link, AssertionalLink)

def test_example_quantifier_scope() -> None:
    # illustrates §IV.6: "every dog has a bone" (∀x.Dog(x) → ∃y.Bone(y) ∧ Has(x,y))
    # distinct from "there is a bone that every dog has" (∃y.Bone(y) ∧ ∀x.Dog(x) → Has(x,y))
    universal_first = QuantifiedStatement(
        quantifier="forall", variable="x",
        restriction="Dog", scope="exists_bone_scope"
    )
    existential_first = QuantifiedStatement(
        quantifier="exists", variable="y",
        restriction="Bone", scope="forall_dog_scope"
    )
    assert universal_first.quantifier != existential_first.quantifier

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: procedural semantics — §II.2 Woods' own ATN/procedural approach; would require a separate execution model
# uncovered: relative clauses — §IV.1 detailed structural encoding; complex but not the paper's main contribution
# uncovered: functions vs. predicates — §IV.5 formal treatment; mathematical proof-level; code adds no insight
# uncovered: canonical form myth proof — §III.2 argument that no single representation is canonical; philosophical/logical
# uncovered: case grammar integration — §III.9 detailed mapping of Fillmore's cases; domain-specific linguistic theory
