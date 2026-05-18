"""
Sowa (1992) — "Semantic Networks" (Encyclopedia of Artificial Intelligence, 2nd ed.)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar


# ---------------------------------------------------------------------------
# §1–6: Six kinds of semantic networks
# ---------------------------------------------------------------------------

class NetworkKind(Enum):
    """
    Sowa's taxonomy of semantic network types (§1 introduction).
    """
    DEFINITIONAL   = "definitional"    # §1: IS-A hierarchy, inheritance
    ASSERTIONAL    = "assertional"     # §2: propositions, contingent facts
    IMPLICATIONAL  = "implicational"   # §3: belief/causal/Bayesian networks
    EXECUTABLE     = "executable"      # §4: marker passing, Petri nets
    LEARNING       = "learning"        # §5: weight-adjusting, restructuring
    HYBRID         = "hybrid"          # §6: combinations of the above


# ---------------------------------------------------------------------------
# §1: Definitional networks — IS-A hierarchy and inheritance
# ---------------------------------------------------------------------------

@dataclass
class ConceptNode:
    """
    A concept type in a definitional network (§1).

    The Tree of Porphyry (3rd century AD) is the earliest example:
    genus + differentiae define each subtype.
    """
    name: str
    supertypes: list["ConceptNode"] = field(default_factory=list)
    # differentiae: properties that distinguish this type from its supertypes
    differentiae: dict[str, str] = field(default_factory=dict)
    # KL-ONE style roles: role_name -> value_restriction (§1, Fig. 2)
    roles: dict[str, "ConceptNode | str"] = field(default_factory=dict)

    def all_supertypes(self) -> list["ConceptNode"]:
        """Return the full upward chain for single-inheritance paths."""
        chain: list[ConceptNode] = []
        for s in self.supertypes:
            chain.append(s)
            chain.extend(s.all_supertypes())
        return chain

    def inherited_roles(self) -> dict[str, "ConceptNode | str"]:
        """Collect roles defined on self and all supertypes (§1: inheritance rule)."""
        result: dict[str, ConceptNode | str] = {}
        for st in reversed(self.all_supertypes()):
            result.update(st.roles)
        result.update(self.roles)   # own roles override inherited ones
        return result


def build_vehicle_taxonomy() -> dict[str, ConceptNode]:
    """
    Build the Truck / TrailerTruck taxonomy from Fig. 2 (KL-ONE example).

    Paper §1: KL-ONE encodes types as concept nodes with roles and value
    restrictions.  Subtype links (double-line arrows in the figure) represent
    ∀x TrailerTruck(x) ⊃ Truck(x).
    """
    vehicle      = ConceptNode("Vehicle")
    trailer      = ConceptNode("Trailer")
    wt_measure   = ConceptNode("WtMeasure")
    vol_measure  = ConceptNode("VolMeasure")
    integer      = ConceptNode("Integer")

    truck = ConceptNode(
        "Truck",
        supertypes=[vehicle],
        roles={
            "UnloadedWt":     wt_measure,
            "MaxGrossWt":     wt_measure,
            "CargoCapacity":  vol_measure,
            "NumberOfWheels": integer,
        },
    )

    trailer_truck = ConceptNode(
        "TrailerTruck",
        supertypes=[truck],
        roles={
            "HasPart":        trailer,
            "NumberOfWheels": "18",   # value restriction overrides truck's integer restriction
        },
    )

    return {
        "Vehicle": vehicle, "Trailer": trailer, "Truck": truck,
        "TrailerTruck": trailer_truck, "WtMeasure": wt_measure,
        "VolMeasure": vol_measure, "Integer": integer,
    }


# ---------------------------------------------------------------------------
# §2: Assertional networks — propositions (SNePS style)
# ---------------------------------------------------------------------------

@dataclass
class Proposition:
    """
    A propositional node in an assertional network (§2, Fig. 9: SNePS).

    Unlike definitional networks (necessarily true), assertional networks
    represent contingently true propositions.  Propositions can be nested:
    M1 states that Sue thinks M2, which states that Bob believes M3.
    """
    # Numeric ID matching SNePS notation
    id: str
    # Semantic roles and their fillers (node or nested proposition)
    roles: dict[str, "str | Proposition"] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"Proposition({self.id}: {self.roles})"


def build_sue_believes_network() -> dict[str, Proposition]:
    """
    Encode 'Sue thinks that Bob believes that a dog is eating a bone' (§2, Fig. 9).

    Paper §2: propositions may be used at the metalevel — M1 refers to M2,
    M2 refers to M3.  Each can be translated to a sentence by itself.
    """
    m3 = Proposition("M3", {"Agnt": "Dog-instance", "ACT": "eat", "Ptnt": "Bone-instance"})
    m4 = Proposition("M4", {"ISA": "Dog"})     # 'There exists a dog'
    m5 = Proposition("M5", {"ISA": "Bone"})    # 'There exists a bone'

    m2 = Proposition("M2", {"Expr": "Bob",   "ACT": "believe", "Thme": m3})
    m1 = Proposition("M1", {"Expr": "Sue",   "ACT": "think",   "Thme": m2})

    return {"M1": m1, "M2": m2, "M3": m3, "M4": m4, "M5": m5}


# ---------------------------------------------------------------------------
# §3: Implicational networks — causal / belief / Bayesian networks
# ---------------------------------------------------------------------------

@dataclass
class ImplicationNode:
    """
    One node in an implicational network (§3, Fig. 12).

    Nodes represent propositions; directed edges are implications (causes).
    Truth values propagate by logic or probability.
    """
    name: str
    truth_value: bool | None = None   # None = unknown; propagated by TMS or Bayesian update
    causes: list["ImplicationNode"] = field(default_factory=list)  # outgoing implications


def build_wet_grass_network() -> dict[str, ImplicationNode]:
    """
    Build the wet-grass causal network from Fig. 12.

    Paper §3: each arrow is an implication; truth values propagate forward
    (rainy season → rained → wet grass → slippery) or backward (abduction).
    """
    rainy_season = ImplicationNode("RainySeason")
    rained       = ImplicationNode("RecentlyRained")
    sprinkler    = ImplicationNode("SprinklerInUse")
    wet_grass    = ImplicationNode("GrassWet")
    slippery     = ImplicationNode("GrassSlippery")

    rainy_season.causes.append(rained)    # if rainy season → recently rained
    rained.causes.append(wet_grass)       # rained → grass wet
    sprinkler.causes.append(wet_grass)    # sprinkler → grass wet
    wet_grass.causes.append(slippery)     # wet → slippery

    return {
        "rainy_season": rainy_season, "rained": rained,
        "sprinkler": sprinkler, "wet_grass": wet_grass, "slippery": slippery,
    }


def forward_propagate(root: ImplicationNode) -> list[str]:
    """
    Simple forward TMS propagation: if a node is true, mark all consequences true.

    Paper §3: TMS (Truth Maintenance System) starts at known nodes and
    propagates truth values throughout the network.
    """
    root.truth_value = True
    reached: list[str] = [root.name]
    queue = list(root.causes)
    while queue:
        node = queue.pop(0)
        if node.truth_value is not True:
            node.truth_value = True
            reached.append(node.name)
            queue.extend(node.causes)
    return reached


# ---------------------------------------------------------------------------
# §4: Executable networks — Petri nets
# ---------------------------------------------------------------------------

@dataclass
class Place:
    """A Petri net place (passive node holding tokens) — §4, Fig. 15."""
    name: str
    tokens: int = 0


@dataclass
class Transition:
    """
    A Petri net transition (active node) — §4.

    Fires when all input places have ≥1 token.  Firing removes one token
    from each input and adds one to each output.

    Paper §4: this is formally equivalent to implication in linear logic
    (§7: BusStops: BusArriving ⇒ BusWaiting).
    """
    name: str
    inputs: list[Place] = field(default_factory=list)
    outputs: list[Place] = field(default_factory=list)

    def enabled(self) -> bool:
        return all(p.tokens >= 1 for p in self.inputs)

    def fire(self) -> bool:
        if not self.enabled():
            return False
        for p in self.inputs:
            p.tokens -= 1
        for p in self.outputs:
            p.tokens += 1
        return True


def build_bus_stop_petri_net() -> tuple[dict[str, Place], list[Transition]]:
    """
    Build the bus-stop Petri net from Fig. 15.

    Paper §4: places = preconditions/postconditions; tokens = truth of condition;
    firing = event occurring (bus stops, person boards, bus leaves).
    """
    person_waiting = Place("PersonWaiting", tokens=3)   # 3 people wait
    bus_arriving   = Place("BusArriving",   tokens=1)   # 1 bus arrives
    bus_waiting    = Place("BusWaiting",    tokens=0)
    person_on_bus  = Place("PersonOnBus",   tokens=0)
    bus_leaving    = Place("BusLeaving",    tokens=0)

    bus_stops      = Transition("BusStops",         inputs=[bus_arriving],              outputs=[bus_waiting])
    person_boards  = Transition("OnePersonGetsOn",  inputs=[person_waiting, bus_waiting], outputs=[person_on_bus, bus_waiting])
    bus_starts     = Transition("BusStarts",        inputs=[bus_waiting],               outputs=[bus_leaving])

    places = {
        "PersonWaiting": person_waiting, "BusArriving": bus_arriving,
        "BusWaiting": bus_waiting, "PersonOnBus": person_on_bus, "BusLeaving": bus_leaving,
    }
    transitions = [bus_stops, person_boards, bus_starts]
    return places, transitions


# ---------------------------------------------------------------------------
# §7: Graphic vs linear notations — RDF / existential quantifiers
# ---------------------------------------------------------------------------

@dataclass
class RDFTriple:
    """
    An RDF triple: (subject, predicate, object) — §2 and §7.

    Paper §2: Peirce's relational graphs of 1882 express only conjunction (∧)
    and the existential quantifier (∃); RDF blank nodes correspond to ∃.
    RDF is structurally equivalent to Peirce's relational graphs.
    """
    subject: str    # IRI or blank node
    predicate: str  # IRI
    object: str     # IRI, blank node, or literal


def relational_graph_to_rdf(
    relations: list[tuple[str, str, str]],
) -> list[RDFTriple]:
    """
    Convert (subject, predicate, object) tuples to RDF triples.

    Paper §7: graph notations show connections directly; linear notations
    repeat variable names.  Both encode the same information.
    """
    return [RDFTriple(s, p, o) for s, p, o in relations]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_vehicle_taxonomy() -> None:
    nodes = build_vehicle_taxonomy()
    trailer_truck = nodes["TrailerTruck"]
    truck = nodes["Truck"]

    # TrailerTruck IS-A Truck IS-A Vehicle
    supertypes = [n.name for n in trailer_truck.all_supertypes()]
    assert "Truck" in supertypes
    assert "Vehicle" in supertypes

    # TrailerTruck inherits Truck's roles and overrides NumberOfWheels
    roles = trailer_truck.inherited_roles()
    assert "UnloadedWt" in roles           # inherited from Truck
    assert roles["NumberOfWheels"] == "18" # overridden with specific value


def test_example_propositions_nested() -> None:
    props = build_sue_believes_network()
    m1 = props["M1"]
    # M1 has Sue as Expr and M2 as Thme (nested proposition)
    assert m1.roles["Expr"] == "Sue"
    m2 = m1.roles["Thme"]
    assert isinstance(m2, Proposition)
    assert m2.roles["Expr"] == "Bob"


def test_example_forward_propagation() -> None:
    nodes = build_wet_grass_network()
    rainy = nodes["rainy_season"]
    reached = forward_propagate(rainy)
    # Propagation should reach rained, wet_grass, slippery
    assert "RecentlyRained"  in reached
    assert "GrassWet"        in reached
    assert "GrassSlippery"   in reached


def test_example_petri_net_bus_stop() -> None:
    places, transitions = build_bus_stop_petri_net()
    bus_stops, person_boards, bus_starts = transitions

    # Step 1: bus stops → bus_waiting gets a token
    assert bus_stops.enabled()
    bus_stops.fire()
    assert places["BusWaiting"].tokens == 1
    assert places["BusArriving"].tokens == 0

    # Step 2: one person boards
    assert person_boards.enabled()
    person_boards.fire()
    assert places["PersonOnBus"].tokens == 1
    assert places["PersonWaiting"].tokens == 2


def test_example_rdf_triples() -> None:
    triples = relational_graph_to_rdf([
        ("aristotle", "teaches", "alexander"),
        ("alexander", "conquers", "world"),
    ])
    assert len(triples) == 2
    assert triples[0].subject == "aristotle"
    assert triples[1].predicate == "conquers"


def test_example_conflicting_defaults() -> None:
    """
    Illustrate the Nixon diamond (§1, Fig. 3): conflicting inheritance paths.

    Nixon IS-A Quaker (default: pacifist) AND Nixon IS-A Republican (default: non-pacifist).
    Monotonic inheritance cannot resolve this; nonmonotonic logic is needed.
    """
    quaker     = ConceptNode("Quaker",    differentiae={"pacifist": "true"})
    republican = ConceptNode("Republican", differentiae={"pacifist": "false"})
    nixon      = ConceptNode("Nixon", supertypes=[quaker, republican])

    pacifism_values = {
        st.name: st.differentiae.get("pacifist")
        for st in nixon.all_supertypes()
        if "pacifist" in st.differentiae
    }
    # Both "true" and "false" are inherited — conflict cannot be resolved monotonically
    assert "true"  in pacifism_values.values()
    assert "false" in pacifism_values.values()


# uncovered: Peirce's existential graphs (§2) — nested ovals for scope and negation;
#            encoding all of FOL requires a full EG interpreter
# uncovered: conceptual graphs (§2, Fig. 10–11) — type-restricted quantifiers and
#            nested concept boxes; CG is a full KR formalism, too large for this file
# uncovered: Kamp's Discourse Representation Structures (§2, Fig. 5–6) — formally
#            equivalent to EG; the equivalence proof is mathematical
# uncovered: colored Petri nets (§4) — tokens carry arbitrary data; extension of the
#            basic Petri net modelled above
# uncovered: neural net learning (§5, Fig. 16) — weight adjustment by back-propagation;
#            covered more thoroughly in dedicated connectionism concept files
# uncovered: case-based reasoning (§5) — similarity-based retrieval and restructuring;
#            separate topic with its own papers
# uncovered: linear logic / Petri net isomorphism (§7) — formal proof that Petri net
#            firing corresponds to linear-logic implication; mathematical argument only
