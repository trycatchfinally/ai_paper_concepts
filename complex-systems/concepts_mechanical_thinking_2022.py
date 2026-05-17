"""
Berryman (2022) — "Mechanical Thinking"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Berryman's letter (responding to Edmunds's "A Mirror of Nature") argues that the
Antikythera mechanism was *not* the sole, or even primary, catalyst for mechanistic
natural philosophy. The paper distinguishes two distinct machine analogies at work in
ancient and early-modern thought, and models how each contributed differently to the
mechanical hypothesis — the claim that nature operates through efficient causal chains
without ongoing intelligent direction.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ── Machine Analogy Taxonomy ──────────────────────────────────────────────────

class MachineAnalogy(Enum):
    """Two distinct analogies Berryman distinguishes; often conflated in scholarship."""
    COORDINATED_ORBITS  = auto()  # sphaera / clockwork: synchronized, externally driven
    SELF_OPERATING      = auto()  # theatrical automaton: wind-up, trigger-release, runs alone


@dataclass
class Device:
    """A mechanical artifact that may have prompted philosophical reflection."""
    name:         str
    era:          str                        # rough date label, e.g. "3rd c. BCE"
    analogy_type: MachineAnalogy
    driven_by_agent: bool                    # True → requires ongoing human operation
    quantitative:    bool                    # True → involves numerical / gear-ratio calculation
    notes:           str = ""


# Representative devices discussed or implied in the letter
ANTIKYTHERA_MECHANISM = Device(
    name          = "Antikythera mechanism",
    era           = "c. 100 BCE",
    analogy_type  = MachineAnalogy.COORDINATED_ORBITS,
    driven_by_agent = True,                  # crown gear / knob requires a hand to turn it
    quantitative  = True,
    notes         = "Calendrical calculator; illustrates coordinated-orbits analogy",
)

THEATRICAL_AUTOMATON = Device(
    name          = "theatrical automaton (wind-up, trigger-release)",
    era           = "pre-Hellenistic",
    analogy_type  = MachineAnalogy.SELF_OPERATING,
    driven_by_agent = False,                 # operates independently after winding
    quantitative  = False,
    notes         = "Key device for the mechanical hypothesis; disparaged as 'toy' by historians",
)

HODOMETER = Device(
    name          = "hodometer (waywiser)",
    era           = "attributed to Archimedes, 3rd c. BCE",
    analogy_type  = MachineAnalogy.COORDINATED_ORBITS,
    driven_by_agent = True,
    quantitative  = True,
    notes         = "Automates distance tracking via geared wheel; peer device to Antikythera",
)

BAROULKOS = Device(
    name          = "baroulkos (gear-chain lifter)",
    era           = "attributed to Archimedes, 3rd c. BCE",
    analogy_type  = MachineAnalogy.COORDINATED_ORBITS,
    driven_by_agent = True,
    quantitative  = True,
    notes         = "Classic ancient mechanics problem: lift weight W with power P via gear chain",
)

WAR_CATAPULT = Device(
    name          = "torsion catapult / artillery",
    era           = "4th–3rd c. BCE",
    analogy_type  = MachineAnalogy.SELF_OPERATING,
    driven_by_agent = False,                 # releases autonomously once triggered
    quantitative  = True,
    notes         = "Cube-root scaling used for war machinery; darker history of precision engineering",
)


# ── Causal Sequencing Problem ─────────────────────────────────────────────────

@dataclass
class CausalChain:
    """
    Berryman's central philosophical concept: an extended series of efficient causes
    that reaches a *determinate* result without ongoing intelligent direction.

    Ancient Greek physics lacked conservation laws, so it was unclear that a series of
    material interactions could reliably propagate to a specific outcome. Constructed
    devices — especially self-operating ones — made this plausible by demonstration.
    """
    steps:              list[str]            # sequence of efficient-cause interactions
    requires_direction: bool                 # True → needs intelligence at each step
    determinate_result: Optional[str]        # None if outcome is indeterminate

    def is_mechanically_sufficient(self) -> bool:
        """
        A chain is mechanically sufficient (in Berryman's sense) when it reaches a
        determinate result without ongoing direction — the key insight theatrical
        automata provided.
        """
        return (not self.requires_direction) and (self.determinate_result is not None)


# Example: a theatrical automaton's trigger chain
AUTOMATON_TRIGGER_CHAIN = CausalChain(
    steps = [
        "weight released by trigger",
        "cord unwinds from axle",
        "gear turns figure's arm",
        "figure pours libation",
    ],
    requires_direction = False,
    determinate_result = "libation poured",
)

# Example: a naive picture of a purely material natural process (pre-automaton intuition)
NAIVE_MATERIAL_CHAIN = CausalChain(
    steps = [
        "fire heats air",
        "air expands",
        "expansion moves moisture",
        "moisture reaches organism",
    ],
    requires_direction = True,              # ancient intuition: needs a directing principle
    determinate_result = None,              # outcome felt indeterminate without intelligence
)


# ── Design Debate vs. Machine Analogy ─────────────────────────────────────────

@dataclass
class DesignDebatePosition:
    """
    The ancient debate over whether the cosmos required a designing intelligence.
    Berryman's point: this debate *predated* machine analogies and was conceptualized
    independently of them. Machines sharpened the debate but did not originate it.
    """
    thinker:         str
    requires_design: bool
    key_argument:    str


DESIGN_POSITIONS: list[DesignDebatePosition] = [
    DesignDebatePosition(
        thinker         = "Empedocles",
        requires_design = False,
        key_argument    = "chance interactions of moving bodies produce apparent order; "
                          "but leaves explanatory gap for functional organization in organisms",
    ),
    DesignDebatePosition(
        thinker         = "Aristotle",
        requires_design = True,
        key_argument    = "teleological explanation is ineliminable; natural kinds are immutable",
    ),
    DesignDebatePosition(
        thinker         = "Cicero (on cosmic sphaerae)",
        requires_design = True,
        key_argument    = "a coordinating intelligence is needed to explain organized motion; "
                          "sphaera analogy makes this vivid but does not introduce the question",
    ),
    DesignDebatePosition(
        thinker         = "Boyle (17th c.)",
        requires_design = False,           # design question separated from material functioning
        key_argument    = "machine analogy separates independent material functioning from "
                          "questions about origin or need for intelligence (mechanical hypothesis)",
    ),
]


# ── Mechanical Hypothesis ─────────────────────────────────────────────────────

@dataclass
class MechanicalHypothesis:
    """
    Berryman's term (from her 2009 book) for the claim that nature operates through
    efficient causal processes alone, without ongoing intelligent direction.
    Distinct from, and broader than, the 17th-century 'clockwork universe'.
    """
    domain:          str               # e.g. "astronomy", "biology", "physics"
    primary_device_analogy: MachineAnalogy
    independent_operation: bool        # can the domain be explained without a directing mind?
    challenges:      list[str]         # what resisted or complicated the hypothesis


ASTRONOMICAL_MH = MechanicalHypothesis(
    domain                 = "astronomy",
    primary_device_analogy = MachineAnalogy.COORDINATED_ORBITS,
    independent_operation  = True,
    challenges             = [
        "some doubted existence of axles or toothed wheels in the heavens",
        "coordinated-orbits analogy requires ongoing driver (agent at the handle)",
    ],
)

BIOLOGICAL_MH = MechanicalHypothesis(
    domain                 = "biology / physiology",
    primary_device_analogy = MachineAnalogy.SELF_OPERATING,
    independent_operation  = True,
    challenges             = [
        "mechanical picture struggles with chemical and biological transformations",
        "regular reproduction of form resists purely mechanical explanation",
        "existence of human reason questioned whether the world is merely a machine",
    ],
)


# ── Clockwork Universe vs. Mechanical Hypothesis ─────────────────────────────

@dataclass
class PhilosophicalModel:
    """
    The letter distinguishes the narrow 'clockwork universe' metaphor from the
    broader and older 'mechanical hypothesis'. Both draw on machines, but differently.
    """
    label:                str
    era:                  str
    primary_analogy:      MachineAnalogy
    scope:                str                # what domain of nature it covers
    key_device_type:      str
    necessary_for_model:  bool               # was clockwork necessary, or just one trigger?
    sufficient_for_model: bool


CLOCKWORK_UNIVERSE = PhilosophicalModel(
    label                = "clockwork universe (Boyle, Descartes)",
    era                  = "17th c. CE",
    primary_analogy      = MachineAnalogy.COORDINATED_ORBITS,
    scope                = "general: mathematical laws govern all of nature",
    key_device_type      = "clockwork with escapement",
    necessary_for_model  = False,            # Berryman: wind-up devices predate clockwork
    sufficient_for_model = False,            # Berryman: biology needed automata + pneumatics too
)

ANCIENT_MECHANICAL_HYPOTHESIS = PhilosophicalModel(
    label                = "mechanical hypothesis (late Greco-Roman antiquity)",
    era                  = "c. 300 BCE – 300 CE",
    primary_analogy      = MachineAnalogy.SELF_OPERATING,
    scope                = "biology, cosmology, physiology via pneumatics + automata",
    key_device_type      = "theatrical automaton, pneumatic device",
    necessary_for_model  = False,
    sufficient_for_model = False,            # debate predated devices; devices sharpened it
)


# ── Plurality of Mechanistic Thinking ─────────────────────────────────────────

@dataclass
class MechanisticDimension:
    """
    Berryman's closing argument: 'mechanical worldview' is not a single ahistorical
    model. Different machine analogies contributed different conceptual tools.
    Modelled here as a set of distinct intellectual contributions.
    """
    contribution:         str
    enabled_by:           str               # what device or practice made it imaginable
    philosophical_shift:  str


DIMENSIONS: list[MechanisticDimension] = [
    MechanisticDimension(
        contribution        = "causal sequencing without ongoing direction",
        enabled_by          = "theatrical automata (self-operating, wind-up)",
        philosophical_shift = "efficient causal chains can reach determinate results alone",
    ),
    MechanisticDimension(
        contribution        = "input-output transformation across kinds",
        enabled_by          = "machines transferring motion across different process types",
        philosophical_shift = "undermines causation-as-quality-transmission model",
    ),
    MechanisticDimension(
        contribution        = "quantitative unification of power and capacity",
        enabled_by          = "gear-ratio devices (baroulkos, catapult scaling)",
        philosophical_shift = "approximate quantification of elusive notions of force",
    ),
    MechanisticDimension(
        contribution        = "bottom-up part-whole analysis",
        enabled_by          = "construction and disassembly of working artifacts",
        philosophical_shift = "challenges Aristotelian immutable natural kinds and teleology",
    ),
    MechanisticDimension(
        contribution        = "separating material functioning from design / origin",
        enabled_by          = "self-operating devices demonstrating independent operation",
        philosophical_shift = "Boyle: machine analogy isolates functioning from creation",
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_causal_chain_mechanical_sufficiency() -> None:
    # Illustrates Berryman's distinction: automaton chain is mechanically sufficient;
    # naive pre-automaton chain is not.
    assert AUTOMATON_TRIGGER_CHAIN.is_mechanically_sufficient()
    assert not NAIVE_MATERIAL_CHAIN.is_mechanically_sufficient()


def test_example_two_analogy_types() -> None:
    # The paper's core taxonomic distinction: sphaerae-type vs. automaton-type.
    assert ANTIKYTHERA_MECHANISM.analogy_type == MachineAnalogy.COORDINATED_ORBITS
    assert ANTIKYTHERA_MECHANISM.driven_by_agent is True   # needs a hand at the knob

    assert THEATRICAL_AUTOMATON.analogy_type == MachineAnalogy.SELF_OPERATING
    assert THEATRICAL_AUTOMATON.driven_by_agent is False   # wind-up; runs alone


def test_example_clockwork_neither_necessary_nor_sufficient() -> None:
    # Berryman's argument against clockwork as the sole trigger for mechanical philosophy.
    assert not CLOCKWORK_UNIVERSE.necessary_for_model
    assert not CLOCKWORK_UNIVERSE.sufficient_for_model
    # Wind-up feature predated clockwork; biology required automata + pneumatics too.
    # Era strings are human-readable labels, not sortable — check labels explicitly.
    assert "17th c." in CLOCKWORK_UNIVERSE.era
    assert "300 BCE" in ANCIENT_MECHANICAL_HYPOTHESIS.era   # ancient precedes early-modern


def test_example_design_debate_predated_machines() -> None:
    # Empedocles and Aristotle argued about design before machine analogies crystallised.
    empedocles = next(p for p in DESIGN_POSITIONS if p.thinker == "Empedocles")
    assert not empedocles.requires_design
    # The debate existed; machines sharpened it but did not originate it.


def test_example_peer_devices_to_antikythera() -> None:
    # Berryman lists devices that provided geared/quantitative-calculation precedents
    # alongside or prior to the Antikythera mechanism.
    peer_devices = [HODOMETER, BAROULKOS, WAR_CATAPULT]
    quantitative_peers = [d for d in peer_devices if d.quantitative]
    assert len(quantitative_peers) == 3


def test_example_plurality_of_mechanistic_dimensions() -> None:
    # The mechanical worldview is not one thing — at least five distinct contributions.
    assert len(DIMENSIONS) >= 5
    contributions = {d.contribution for d in DIMENSIONS}
    assert "causal sequencing without ongoing direction" in contributions
    assert "separating material functioning from design / origin" in contributions


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Islamic engineering transmission (al-Jazari, pneumatics route to early-modern Europe)
#            — mentioned briefly; full treatment is in Hill/Saliba/Truitt, not this letter
# uncovered: Empedocles' materialist account of organisms — described but not the letter's focus
# uncovered: ancient rejection of mechanical analogies (axle-sceptics, reason-objectors)
#            — noted as philosophically important but not developed in detail
# uncovered: hodometer / baroulkos dating controversy (Archimedes vs. 1st c. CE)
#            — treated as established fact in the letter; details in Lewis and Wilson
# uncovered: mathematical proofs / conservation-law arguments — code adds no insight here
