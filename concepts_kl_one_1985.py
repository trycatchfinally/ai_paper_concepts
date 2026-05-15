"""
Brachman and Schmolze (1985) — "An Overview of the KL-ONE Knowledge Representation System"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Epistemological primitives ─────────────────────────────────────────────────
# Paper §2.1: KL-ONE's "epistemologically primitive" structure types are Concept and Role.
# These primitives operate at the conceptual level — independent of any domain.
# Paper distinguishes: (a) primitive Concepts (incomplete definitions — no sufficient conditions),
#                      (b) defined Concepts (full necessary AND sufficient conditions).

@dataclass
class Role:
    """
    Describes a potential relationship between instances of a Concept and other Concepts
    (paper §4: "its properties, parts, etc.").
    A Role is local to its Concept and is inherited by specializations.
    """
    name:         str
    value_restriction: Optional[str]  = None   # paper: filler must be instance of this concept
    number_restriction: Optional[tuple[int, Optional[int]]] = None  # paper: (min, max) cardinality

@dataclass
class StructuralDescription:
    """
    Expresses interrelations among a Concept's Roles (paper §4).
    Provides richer internal structure beyond simple superconcept + roles.
    """
    description: str   # informal; formal encoding is KL-ONE-specific notation

@dataclass
class Concept:
    """
    The principal element of a KL-ONE knowledge base (paper §4: "Generic Concept").
    Formed from: superconcepts, roles, and structural descriptions.

    Primitive concept: no sufficient conditions (paper §2.2 — like POLYGON, natural kinds).
    Defined concept: full necessary AND sufficient conditions (paper §2.2 — like TRIANGLE).

    A Concept name is purely for user convenience and holds no significance for
    KL-ONE functions (paper §2.2 footnote 10 — labels can mislead).
    """
    name:            str
    primitive:       bool                         # True: incomplete definition; False: defined (N&S conditions)
    superconcepts:   list[str]                    = field(default_factory=list)   # paper: proximate genera
    roles:           list[Role]                   = field(default_factory=list)   # paper: local internal structure
    structural_desc: list[StructuralDescription]  = field(default_factory=list)   # paper: role interrelations

    def is_well_formed(self) -> bool:
        """
        Paper §4: a Concept is well-formed if it has >1 superconcept (if no local restrictions),
        OR differs from its superconcept in at least one restriction, OR is primitive.
        """
        if self.primitive:
            return True
        if len(self.superconcepts) > 1 and not self.roles:
            return True   # conjunction of superconcepts
        return bool(self.roles) or bool(self.structural_desc)

# ── Individual Concepts ────────────────────────────────────────────────────────
# Paper §4: besides Generic Concepts, KL-ONE has Individual Concepts — nodes representing
# specific named individuals in the world.

@dataclass
class IndividualConcept:
    """
    Represents a specific individual (paper §4 — distinct from Generic Concepts
    that may describe many individuals).
    """
    name:        str
    descriptions: list[str] = field(default_factory=list)  # Generic Concept names this individual satisfies

# ── Knowledge base and subsumption ────────────────────────────────────────────

@dataclass
class KLOneKnowledgeBase:
    """
    A KL-ONE knowledge base — a structured inheritance network (paper §3, §2.1).
    The network is a byproduct of the relations implicit in the description language;
    subsumption is computed from description structure, not just network position.
    """
    generic_concepts:    dict[str, Concept]         = field(default_factory=dict)
    individual_concepts: dict[str, IndividualConcept] = field(default_factory=dict)

    def add_concept(self, c: Concept) -> None:
        self.generic_concepts[c.name] = c

    def add_individual(self, i: IndividualConcept) -> None:
        self.individual_concepts[i.name] = i

    def superconcepts_of(self, name: str) -> list[str]:
        """Return immediate superconcepts (paper §4: specialization hierarchy)."""
        c = self.generic_concepts.get(name)
        if c is None:
            return []
        return list(c.superconcepts)

    def subsumes(self, general: str, specific: str) -> bool:
        """
        Paper §3, §4: Concept A subsumes Concept B if every instance of B is also an instance of A.
        Subsumption in KL-ONE is computed from description structure, not only network lookup.
        Here: simplified — check if `general` appears in the transitive superconcept closure of `specific`.
        """
        visited: set[str] = set()
        queue:   list[str] = list(self.superconcepts_of(specific))
        while queue:
            current = queue.pop(0)
            if current == general:
                return True
            if current not in visited:
                visited.add(current)
                queue.extend(self.superconcepts_of(current))
        return False

# ── The Classifier ─────────────────────────────────────────────────────────────
# Paper §3 (and §3 "AND THE NOTION OF A CLASSIFIER"): the classifier takes a new
# KL-ONE description and inserts it at the correct place in the hierarchy.
# Correct placement: below all descriptions that subsume it; above all it subsumes.
# This gives KL-ONE an inference capability beyond simple network lookup.

@dataclass
class ClassificationResult:
    """
    Outcome of classifying a new Concept (paper §3).
    """
    concept_name:    str
    inserted_below:  list[str]   # all concepts that subsume the new one
    inserted_above:  list[str]   # all concepts the new one subsumes

class Classifier:
    """
    Paper §3: "a mechanism for taking a new KL-ONE description and putting it
    where it belongs in the hierarchy."
    """

    def __init__(self, kb: KLOneKnowledgeBase) -> None:
        self.kb = kb

    def classify(self, new_concept: Concept) -> ClassificationResult:
        """
        Insert new_concept and return its position in the hierarchy.
        Simplified: checks which existing concepts subsume the new concept (by walking
        the new concept's declared superconcepts transitively) and which it subsumes.
        """
        inserted_below: list[str] = []
        inserted_above: list[str] = []

        # First add the concept so subsumes() can traverse its superconcepts
        self.kb.add_concept(new_concept)

        for name in self.kb.generic_concepts:
            if name == new_concept.name:
                continue
            if self.kb.subsumes(name, new_concept.name):
                inserted_below.append(name)  # `name` is more general; new concept is below it
            elif self.kb.subsumes(new_concept.name, name):
                inserted_above.append(name)  # new concept is more general; `name` is below it

        return ClassificationResult(
            concept_name   = new_concept.name,
            inserted_below = inserted_below,
            inserted_above = inserted_above,
        )

# ── Primitive vs. defined concepts ────────────────────────────────────────────
# Paper §2.2: geometry example — POINT, LINE_SEGMENT, POLYGON are primitive;
# TRIANGLE is defined as "a polygon with exactly 3 sides."

def build_geometry_kb() -> KLOneKnowledgeBase:
    """Reconstruct the planar geometry example from paper §2.2."""
    kb = KLOneKnowledgeBase()

    kb.add_concept(Concept(
        name       = "POINT",
        primitive  = True,   # atomic; no decomposition given
    ))
    kb.add_concept(Concept(
        name       = "LINE_SEGMENT",
        primitive  = True,
    ))
    kb.add_concept(Concept(
        name       = "POLYGON",
        primitive  = True,   # necessary conditions only — being "closed" can't be captured by sides alone
        roles      = [Role(name="sides",
                           value_restriction="LINE_SEGMENT",
                           number_restriction=(3, None))],  # at least 3 sides
    ))
    kb.add_concept(Concept(
        name          = "TRIANGLE",
        primitive     = False,   # defined: exactly a polygon with 3 sides (N&S conditions)
        superconcepts = ["POLYGON"],
        roles         = [Role(name="sides",
                              value_restriction="LINE_SEGMENT",
                              number_restriction=(3, 3))],  # exactly 3
    ))
    return kb

# ── Description vs. assertion bipartite view ──────────────────────────────────
# Paper §2: KL-ONE's emerging bipartite structure — description language for forming terms,
# assertional language for making statements about the world using those terms.

@dataclass
class Predication:
    """
    Paper §2: an assertional statement pairing a description with an individual.
    "The person giving the talk is a man from Betelgeuse" —
    a legitimate object of belief, unlike a bare description.
    """
    context:      str              # paper: assertions made relative to a context
    individual:   str              # individual concept name
    description:  str              # generic concept name being predicated

@dataclass
class Coreference:
    """
    Paper §2: assertional capability — establishing two descriptions as coreferential
    in a given context.
    """
    context:      str
    description_a: str
    description_b: str

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_geometry_kb_subsumption() -> None:
    # illustrates §2.2 geometry example and §3 subsumption
    kb = build_geometry_kb()
    # POLYGON subsumes TRIANGLE: every triangle is a polygon
    assert kb.subsumes("POLYGON", "TRIANGLE")
    # TRIANGLE does not subsume POLYGON: not every polygon is a triangle
    assert not kb.subsumes("TRIANGLE", "POLYGON")

def test_example_primitive_vs_defined() -> None:
    # illustrates §2.2: primitive has no sufficient conditions; defined does
    kb = build_geometry_kb()
    polygon  = kb.generic_concepts["POLYGON"]
    triangle = kb.generic_concepts["TRIANGLE"]
    assert polygon.primitive  is True    # cannot be fully defined (closure condition missing)
    assert triangle.primitive is False   # exactly polygon with 3 sides — full N&S definition

def test_example_well_formed_concept() -> None:
    # illustrates §4: well-formedness — concept must differ from superconcept or be primitive
    kb = build_geometry_kb()
    for c in kb.generic_concepts.values():
        assert c.is_well_formed(), f"{c.name} is not well-formed"

def test_example_classifier_inserts_new_concept() -> None:
    # illustrates §3 classifier — new concept inserted below its subsumers
    kb = build_geometry_kb()

    # add EQUILATERAL_TRIANGLE as a more specific triangle
    kb.add_concept(Concept(
        name          = "EQUILATERAL_TRIANGLE",
        primitive     = False,
        superconcepts = ["TRIANGLE"],
        roles         = [Role(name="sides",
                              value_restriction="EQUAL_LINE_SEGMENT",
                              number_restriction=(3, 3))],
    ))

    classifier = Classifier(kb)
    result = classifier.classify(Concept(
        name          = "ISOCELES_TRIANGLE",
        primitive     = False,
        superconcepts = ["TRIANGLE"],
        roles         = [Role(name="sides",
                              value_restriction="LINE_SEGMENT",
                              number_restriction=(3, 3))],
    ))
    # POLYGON and TRIANGLE both subsume ISOCELES_TRIANGLE
    assert "POLYGON"  in result.inserted_below
    assert "TRIANGLE" in result.inserted_below

def test_example_predication_assertion() -> None:
    # illustrates §2 bipartite view — description vs. assertion
    pred = Predication(
        context     = "C1",
        individual  = "person_giving_talk",
        description = "MAN_FROM_BETELGEUSE",
    )
    coref = Coreference(
        context       = "C1",
        description_a = "person_giving_talk",
        description_b = "MAN_FROM_BETELGEUSE",
    )
    assert pred.context == coref.context

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Roles in full structural detail — §5 covers role differentiation and restriction chains; requires the full KL-ONE notation
# uncovered: Structural Descriptions (SDs) — §6 formal encoding of role interrelations; highly KL-ONE-specific
# uncovered: Appendix recognition task — detailed worked example of classifier use in NLU; long but well-explained in paper
# uncovered: default / typicality information — §7 notes KL-ONE does not yet handle this; left for successors (Krypton, KL-TWO)
# uncovered: Krypton and KL-TWO — mentioned as successors separating TBox/ABox more cleanly; outside this paper's scope
