"""
Sowa (1992) — "Semantic Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar


# ---------------------------------------------------------------------------
# §1. Definitional Networks — is-a hierarchy with inheritance
# ---------------------------------------------------------------------------

@dataclass
class ConceptType:
    """
    A node in a definitional (subsumption) hierarchy — the Tree of Porphyry
    generalised (§1).

    name:       type label (e.g. "Animal", "Dog").
    supertypes: direct parents in the is-a lattice; multiple parents allow
                inheritance from more than one supertype (Masterman's lattice).
    attributes: differentiae that distinguish this type from its supertypes.
    """
    name:       str
    supertypes: list[ConceptType] = field(default_factory=list)
    attributes: dict[str, object] = field(default_factory=dict)

    def inherited_attributes(self) -> dict[str, object]:
        """
        Monotonic inheritance: collect all attributes from the supertype chain
        (§1, Aristotelian syllogisms).  Local attributes shadow supertypes.
        """
        merged: dict[str, object] = {}
        for sup in self.supertypes:
            merged.update(sup.inherited_attributes())
        merged.update(self.attributes)          # local overrides inherited
        return merged


def test_example_inheritance() -> None:
    """Aristotelian inheritance along a simple is-a chain."""
    substance = ConceptType("Substance",  attributes={"material": "varies"})
    body      = ConceptType("Body",       supertypes=[substance],
                            attributes={"material": True})
    living    = ConceptType("LivingThing", supertypes=[body],
                            attributes={"animate": True})
    human     = ConceptType("Human",      supertypes=[living],
                            attributes={"rational": True})

    attrs = human.inherited_attributes()
    assert attrs["animate"] is True
    assert attrs["rational"] is True
    assert attrs["material"] is True


# Default rules and cancellation (Nixon diamond, §1)

@dataclass
class DefaultConceptType(ConceptType):
    """Extends ConceptType with default (defeasible) attributes and cancellations."""
    default_attributes: dict[str, object] = field(default_factory=dict)
    canceled_attributes: set[str]         = field(default_factory=set)

    def effective_attributes(self) -> dict[str, object]:
        """
        Non-monotonic inheritance: collect defaults from supertypes, apply own
        defaults, then cancel specified keys.
        Illustrates the Nixon diamond problem (§1, Fig. 3).
        """
        base = self.inherited_attributes()
        # Collect default attributes from supertypes first (depth-first order)
        for sup in self.supertypes:
            if isinstance(sup, DefaultConceptType):
                for k, v in sup.default_attributes.items():
                    if k not in base:
                        base[k] = v
        # Apply own defaults
        for k, v in self.default_attributes.items():
            if k not in base:
                base[k] = v
        for k in self.canceled_attributes:
            base.pop(k, None)
        return base


def test_example_nixon_diamond() -> None:
    """
    Nixon diamond (§1, Fig. 3): conflicting defaults from Quaker and Republican
    supertypes.  Resolution is deliberately ambiguous — the paper presents it as
    a motivation for nonmonotonic logic, not a solved problem.
    """
    person    = ConceptType("Person")
    quaker    = DefaultConceptType("Quaker",     supertypes=[person],
                                  default_attributes={"pacifist": True})
    republican = DefaultConceptType("Republican", supertypes=[person],
                                   default_attributes={"pacifist": False})

    nixon = DefaultConceptType("Nixon",
                               supertypes=[quaker, republican])
    # Both paths set "pacifist"; whichever parent is listed first wins — the
    # paper notes that global consistency requires systematic nonmonotonic logic.
    attrs = nixon.effective_attributes()
    assert "pacifist" in attrs   # some value is inherited; the *which* is the problem


# ---------------------------------------------------------------------------
# §2. Assertional Networks — propositional / relational graphs
# ---------------------------------------------------------------------------

@dataclass
class RelationalGraph:
    """
    Peirce's relational graph (1882): nodes are existentially quantified entities,
    arcs are relation names (§2).  Only conjunction (∧) and ∃ are expressible.
    Matches RDF's expressive power (§2).
    """
    entities:  set[str]                       # existentially quantified variables
    relations: list[tuple[str, list[str]]]    # (relation_name, [arg1, arg2, ...])

    def to_clauses(self) -> list[str]:
        """Human-readable listing of the asserted facts."""
        return [f"{r}({', '.join(args)})" for r, args in self.relations]


@dataclass
class ExistentialGraph:
    """
    Peirce's existential graph (1897): adds nested ovals to represent negation,
    enabling all first-order operators — implication, disjunction, universal
    quantification (§2, Fig. 5).

    The key insight: two nested ovals express implication (~(p ∧ ~q) ≡ p ⊃ q).
    """
    antecedent: RelationalGraph   # outer oval — the "if" part
    consequent: RelationalGraph   # inner oval — the "then" part

    def as_implication(self) -> str:
        ant = " ∧ ".join(self.antecedent.to_clauses())
        con = " ∧ ".join(self.consequent.to_clauses())
        return f"({ant}) ⊃ ({con})"


@dataclass
class PropositionNode:
    """
    A propositional node in SNePS or a conceptual graph (§2, Fig. 9).
    Propositions can nest — expressing metalevel beliefs about beliefs.
    """
    label:     str
    relations: dict[str, object]   # role_name -> entity or nested PropositionNode
    __test__: ClassVar[bool] = False


def test_example_propositional_network() -> None:
    """
    Model 'Sue thinks that Bob believes that a dog is eating a bone'
    using nested PropositionNodes (§2, Fig. 9 — SNePS M1..M5).
    """
    m3 = PropositionNode("M3", {"Agnt": "Dog", "Act": "eat", "Ptnt": "Bone"})
    m2 = PropositionNode("M2", {"Expr": "Bob", "Act": "believe", "Thme": m3})
    m1 = PropositionNode("M1", {"Expr": "Sue", "Act": "think",   "Thme": m2})

    assert isinstance(m1.relations["Thme"], PropositionNode)
    assert m1.relations["Thme"].relations["Expr"] == "Bob"


def test_example_existential_graph_implication() -> None:
    """
    'If a farmer owns a donkey, then he beats it' (§2, Fig. 5).
    Two nested EG ovals express implication.
    """
    antecedent = RelationalGraph(
        entities={"x", "y"},
        relations=[("farmer", ["x"]), ("donkey", ["y"]), ("owns", ["x", "y"])],
    )
    consequent = RelationalGraph(
        entities=set(),
        relations=[("beats", ["x", "y"])],
    )
    eg = ExistentialGraph(antecedent, consequent)
    text = eg.as_implication()
    assert "farmer" in text and "beats" in text


# ---------------------------------------------------------------------------
# §3. Implicational Networks — Bayesian / truth-maintenance networks
# ---------------------------------------------------------------------------

class Truthiness(Enum):
    TRUE    = 1.0
    FALSE   = 0.0
    UNKNOWN = None


@dataclass
class ImplicationalNode:
    """One proposition in a truth-maintenance or belief network (§3, Fig. 12)."""
    name:      str
    truth:     Truthiness = Truthiness.UNKNOWN
    __test__: ClassVar[bool] = False


@dataclass
class ImplicationalEdge:
    """
    An implication p1 ∧ p2 ∧ … ⊃ q1 ∨ q2 ∨ … in Gentzen clause form (§3).
    Horn clause: exactly one consequent.
    """
    antecedents: list[ImplicationalNode]
    consequents: list[ImplicationalNode]


def forward_chain(edges: list[ImplicationalEdge]) -> bool:
    """
    Minimal truth-maintenance forward chainer (§3):
    if all antecedents of an edge are TRUE, mark consequents TRUE.
    Returns True if any new facts were derived.
    """
    changed = False
    for edge in edges:
        if all(n.truth == Truthiness.TRUE for n in edge.antecedents):
            for c in edge.consequents:
                if c.truth != Truthiness.TRUE:
                    c.truth = Truthiness.TRUE
                    changed = True
    return changed


def test_example_truth_maintenance() -> None:
    """Wet-grass implicational network from Fig. 12 (simplified two-valued version)."""
    rainy_season = ImplicationalNode("RainySeason",   Truthiness.TRUE)
    rained       = ImplicationalNode("RecentlyRained", Truthiness.UNKNOWN)
    wet_grass    = ImplicationalNode("WetGrass",       Truthiness.UNKNOWN)

    rain_causes_wet = ImplicationalEdge([rained], [wet_grass])
    season_causes_rain = ImplicationalEdge([rainy_season], [rained])

    edges = [season_causes_rain, rain_causes_wet]
    while forward_chain(edges):
        pass

    assert rained.truth == Truthiness.TRUE
    assert wet_grass.truth == Truthiness.TRUE


# ---------------------------------------------------------------------------
# §4. Executable Networks — Petri nets and marker passing
# ---------------------------------------------------------------------------

@dataclass
class PetriPlace:
    """A place (precondition / postcondition) in a Petri net (§4, Fig. 15)."""
    name:   str
    tokens: int = 0


@dataclass
class PetriTransition:
    """
    A transition (event) in a Petri net.
    Firing rule: remove one token from each input place; add one to each output.
    Models linear logic implication p & q ⇒ r & s (§7).
    """
    name:    str
    inputs:  list[PetriPlace]
    outputs: list[PetriPlace]

    def is_enabled(self) -> bool:
        return all(p.tokens >= 1 for p in self.inputs)

    def fire(self) -> bool:
        if not self.is_enabled():
            return False
        for p in self.inputs:
            p.tokens -= 1
        for p in self.outputs:
            p.tokens += 1
        return True


def test_example_petri_bus_stop() -> None:
    """
    Bus stop Petri net (§4, Fig. 15):
    three people waiting, one bus arriving.
    After 'Bus stops' fires, people board one at a time.
    """
    bus_arriving = PetriPlace("BusArriving", tokens=1)
    bus_waiting  = PetriPlace("BusWaiting",  tokens=0)
    bus_leaving  = PetriPlace("BusLeaving",  tokens=0)
    person_wait  = PetriPlace("PersonWaiting", tokens=3)
    person_on    = PetriPlace("PersonOnBus",   tokens=0)

    bus_stops    = PetriTransition("BusStops",         [bus_arriving], [bus_waiting])
    person_boards = PetriTransition("PersonGetsOn",    [person_wait, bus_waiting],
                                                       [person_on, bus_waiting])
    bus_starts   = PetriTransition("BusStarts",        [bus_waiting], [bus_leaving])

    # Bus arrives
    assert bus_stops.fire()
    assert bus_waiting.tokens == 1

    # All three people board
    for _ in range(3):
        assert person_boards.fire()

    assert person_on.tokens == 3
    assert person_wait.tokens == 0

    # Bus departs
    assert bus_starts.fire()
    assert bus_leaving.tokens == 1
    assert not bus_starts.is_enabled()   # no more buses waiting


# ---------------------------------------------------------------------------
# §5. Learning Networks — three modes
# ---------------------------------------------------------------------------

class LearningMode(Enum):
    """The three ways a network can respond to new information (§5)."""
    ROTE        = "rote"         # add nodes/arcs without restructuring
    WEIGHT_CHANGE = "weights"    # adjust numeric weights (e.g. backprop in neural nets)
    RESTRUCTURE = "restructure"  # alter the graph topology itself


@dataclass
class WeightedEdge:
    """Arc in a neural net or Bayesian network with an associated weight (§5)."""
    source:      str
    target:      str
    weight:      float = 1.0


def backprop_step(
    edge: WeightedEdge,
    error_signal: float,
    learning_rate: float,
) -> None:
    """
    Stub for weight adjustment via back propagation (§5, Fig. 16).
    Illustrates the interface; actual gradient computation omitted.
    """
    edge.weight -= learning_rate * error_signal


def test_example_learning_modes() -> None:
    """Smoke-test the three learning mode abstractions."""
    # Rote: add a new assertion to the network
    rote_store: list[tuple[str, str]] = []
    rote_store.append(("Dog", "is-a Animal"))
    assert len(rote_store) == 1

    # Weight change
    e = WeightedEdge("input_feature", "dog_concept", weight=0.5)
    backprop_step(e, error_signal=0.1, learning_rate=0.01)
    assert abs(e.weight - 0.499) < 1e-9

    # Restructure (symbolic): generalise two examples into a supertype
    examples = {"Newspaper", "Magazine"}
    supertype = "Periodical"   # NanoKlaus-style learning by being told (§5)
    hierarchy: dict[str, str] = {ex: supertype for ex in examples}
    assert hierarchy["Newspaper"] == "Periodical"


# ---------------------------------------------------------------------------
# §7. Graphic vs. linear notation — Petri net ↔ linear logic correspondence
# ---------------------------------------------------------------------------

def petri_to_linear_logic(transitions: list[PetriTransition]) -> list[str]:
    """
    Translate a Petri net to linear logic implications (§7).
    BusStops: BusArriving ⇒ BusWaiting (etc.)
    """
    rules = []
    for t in transitions:
        lhs = " & ".join(p.name for p in t.inputs)
        rhs = " & ".join(p.name for p in t.outputs)
        rules.append(f"{t.name}: {lhs} ⇒ {rhs}")
    return rules


def test_example_petri_linear_logic() -> None:
    """Verify the bus-stop net translates to readable linear logic rules (§7)."""
    bus_arriving_p = PetriPlace("BusArriving")
    bus_waiting_p  = PetriPlace("BusWaiting")
    t = PetriTransition("BusStops", [bus_arriving_p], [bus_waiting_p])
    rules = petri_to_linear_logic([t])
    assert rules[0] == "BusStops: BusArriving ⇒ BusWaiting"


# uncovered: KL-ONE role filler / value restriction formalisation — description logic subsumption checking; mathematical rather than illustrative
# uncovered: discourse representation structures (DRS / Kamp boxes) — equivalent to EG; already covered via ExistentialGraph
# uncovered: SNePS intensional concepts and Maida-Shapiro identity theory — specialist logic; beyond core six-category taxonomy
# uncovered: case-based reasoning similarity measures — application layer, not a network structure
# uncovered: Peirce's rules of inference for existential graphs — proof theory; no code insight added
# uncovered: coloured Petri nets — extension of the base Petri net already modelled
# uncovered: OWL / Semantic Web encoding — implementation of description logics, not a new conceptual category
