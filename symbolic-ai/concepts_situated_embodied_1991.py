"""
Brooks (1991) — "New Approaches to Robotics"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum


# ── Situatedness and Embodiment (the two central ideas) ──────────────────────
# §"The New Approach": two distinct concepts often conflated.
#
# Situatedness: interacting with the "here and now" of the environment;
#   not dealing with abstract descriptions.
# Embodiment: having a body; experiencing the world directly; actions produce
#   immediate feedback on the robot's own sensations.
#
# Counterexamples:
#   Airline reservation system: situated (reacts to database) but NOT embodied.
#   Industrial spray-painting robot: embodied (has a body, fights gravity) but NOT
#   situated (no perception of the object being painted; pre-programmed motions).

class Agent(str, Enum):
    AIRLINE_RESERVATION  = "airline_reservation"   # situated, not embodied
    SPRAY_PAINTING_ROBOT = "spray_painting_robot"  # embodied, not situated
    BEHAVIOR_BASED_ROBOT = "behavior_based_robot"  # both situated and embodied
    TRADITIONAL_AI_SYS   = "traditional_ai_sys"    # neither (symbolic world model)


def is_situated(agent: Agent) -> bool:
    """Agent reacts to 'here and now' of its environment, not abstract descriptions."""
    return agent in {Agent.AIRLINE_RESERVATION, Agent.BEHAVIOR_BASED_ROBOT}


def is_embodied(agent: Agent) -> bool:
    """Agent has a body; actions produce immediate sensory feedback."""
    return agent in {Agent.SPRAY_PAINTING_ROBOT, Agent.BEHAVIOR_BASED_ROBOT}


# ── Traditional vs. New Architecture (decomposition comparison) ───────────────
# §"Traditional Approaches" and fig. 2: two decomposition strategies.
#
# Traditional: horizontal layers — sense → model → plan → act (SMPA cycle).
#   Modules are information-processing stages; no single module is testable alone.
#   SMPA cycle took 1–5 minutes per iteration on late-1980s systems.
#
# New approach: vertical slices — each module connects sensing to action directly.
#   Modules are behavior-producing; each is independently testable in the real world.
#   Layers added incrementally; earlier layers keep running when new layers are added.

class ArchitectureStyle(str, Enum):
    SMPA_HORIZONTAL = "sense_model_plan_act"   # traditional: information-processing chain
    BEHAVIOR_VERTICAL = "behavior_vertical"    # new: task-achieving slices


@dataclass(frozen=True)
class Module:
    name:  str
    style: ArchitectureStyle
    testable_standalone: bool   # can it be tested without completing the full chain?

TRADITIONAL_MODULES = [
    Module("perception",        ArchitectureStyle.SMPA_HORIZONTAL, False),
    Module("world_modeling",    ArchitectureStyle.SMPA_HORIZONTAL, False),
    Module("planning",          ArchitectureStyle.SMPA_HORIZONTAL, False),
    Module("execution_control", ArchitectureStyle.SMPA_HORIZONTAL, False),
]

NEW_APPROACH_LAYERS = [
    Module("avoid_obstacles",   ArchitectureStyle.BEHAVIOR_VERTICAL, True),
    Module("wander",            ArchitectureStyle.BEHAVIOR_VERTICAL, True),
    Module("explore",           ArchitectureStyle.BEHAVIOR_VERTICAL, True),
]


# ── Three Pioneer Groups (~1984 onwards) ─────────────────────────────────────
# §"The New Approach": three independent groups reached similar conclusions.
# All built networks of simple computational elements hardwired to connect
# sensors to actuators, with a small amount of state.

@dataclass(frozen=True)
class PioneerGroup:
    researchers:  tuple[str, ...]
    affiliation:  str
    key_insight:  str
    implementation: str
    robot:        str

AGRE_CHAPMAN = PioneerGroup(
    researchers  = ("Philip Agre", "David Chapman"),
    affiliation  = "MIT",
    key_insight  = (
        "Day-to-day activity is not planning but routine; representations "
        "need not name objects with symbols — deictic/indexical entities suffice"
    ),
    implementation = "Logic gate network + VRP; deictic representations",
    robot          = "Pengi (video game agent)",
)

ROSENSCHEIN_KAELBLING = PioneerGroup(
    researchers  = ("Stanley Rosenschein", "Leslie Kaelbling"),
    affiliation  = "SRI International / Teleos Research",
    key_insight  = (
        "Observer can legitimately talk about agent beliefs/goals even if agent "
        "has no symbolic data structures at runtime; logic compiled away"
    ),
    implementation = "High-level goal specifications compiled to provably correct real-time circuits",
    robot          = "Flakey (office-environment mobile robot)",
)

BROOKS_MIT = PioneerGroup(
    researchers  = ("Rodney Brooks",),
    affiliation  = "MIT",
    key_insight  = (
        "Coherent intelligence can emerge from independent subcomponents interacting "
        "in the world; internal world models are not necessary"
    ),
    implementation = "Augmented FSMs (AFSMs) in subsumption architecture; layered behavior",
    robot          = "Allen, Tom, Jerry, Herbert, Genghis",
)


# ── AFSM (Augmented Finite State Machine) ────────────────────────────────────
# §"The New Approach" / Brooks section: AFSMs extend basic FSMs with registers
# that hold the most recent incoming message on each wire.
# Messages are small integers (typically 8-bit) whose meaning depends on
# both transmitter and receiver design.
# Network is totally asynchronous; individual AFSMs can have monostables
# for dealing with time flow.

@dataclass
class AugmentedFSM:
    """
    The basic computational element in Brooks's new approach.
    "AFSM" = augmented finite state machine (adds registers and monostables
    to basic FSM; extends it with a local combinatorial circuit).
    """
    name:           str
    states:         list[str]
    registers:      dict[str, int]    # hold most recent incoming message per wire
    monostables:    dict[str, float]  # fixed-duration timers for real-time behavior
    wires_in:       list[str]         # predefined input wire names
    wires_out:      list[str]         # predefined output wire names


# ── Deictic Representations (Pengi / Agre-Chapman contribution) ───────────────
# §"The New Approach" (Agre/Chapman paragraph): deictic representations are a
# key departure from traditional AI.
# Traditional: named individuals like opponent-27
# Deictic: the-opponent-which-is-closest-to-the-protagonist (objective identity may change)
#
# Advantage: no instantiation overhead; generalization is automatic.

@dataclass(frozen=True)
class DeicticRepresentation:
    """
    A representation whose referent is defined by relation to the agent's
    current situation, not by a persistent identifier.
    """
    expression:      str   # the deictic description
    vs_named_individual: str   # the traditional named alternative


DEICTIC_EXAMPLES = [
    DeicticRepresentation(
        expression           = "the-opponent-which-is-closest-to-the-protagonist",
        vs_named_individual  = "opponent-27",
    ),
    DeicticRepresentation(
        expression           = "the-block-in-my-way-as-I'm-running",
        vs_named_individual  = "block-47",
    ),
]


# ── Mataric's Active Representations (integration example) ───────────────────
# §"Areas of Work" (Mataric / Toto robot): representation introduced into
# subsumption architecture without abandoning the behavior-based style.
# Identical subnetworks of AFSMs serve as representational units.
# Landmarks broadcast to representational substrate; unused subnetwork claims it.
# Representations and their use are inseparable — happen in same computational units.

@dataclass
class LandmarkRepresentation:
    """
    One node in Toto's representational substrate (Mataric, §"Areas of Work").
    Each is an identical subnetwork of AFSMs.
    When a new landmark is broadcast, a free subnetwork becomes its representation.
    """
    landmark_id:     int             # assigned when first encountered
    position_estimate: tuple[float, float]  # maintained by the subnetwork
    neighbor_ids:    list[int]       # topological neighborhood relationships
    active:          bool            # True if this slot is used


# ── Action Selection Alternatives (beyond fixed priority) ────────────────────
# §"Areas of Work": fixed priority (Brooks's default) vs. alternatives.
# Voting scheme (Hughes/Payton): exploit outputs of many behaviors simultaneously.
# Spreading activation (Maes): selectively activate/deactivate whole behaviors
#   based on activation energy propagating through the network itself.
# Q-learning (IBM / Teleos): modify behavior based on reward signal.

class SelectionMechanism(str, Enum):
    FIXED_PRIORITY        = "fixed_priority"        # Brooks original; simple but inflexible
    VOTING                = "voting"                # Hughes; weighted combination of suggestions
    SPREADING_ACTIVATION  = "spreading_activation"  # Maes; activation flows through network
    Q_LEARNING            = "q_learning"            # IBM/Teleos; learned value function


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_situated_vs_embodied() -> None:
    # Check the paper's counterexamples for the two properties
    assert is_situated(Agent.AIRLINE_RESERVATION)   and not is_embodied(Agent.AIRLINE_RESERVATION)
    assert is_embodied(Agent.SPRAY_PAINTING_ROBOT)  and not is_situated(Agent.SPRAY_PAINTING_ROBOT)
    assert is_situated(Agent.BEHAVIOR_BASED_ROBOT)  and is_embodied(Agent.BEHAVIOR_BASED_ROBOT)
    assert not is_situated(Agent.TRADITIONAL_AI_SYS) and not is_embodied(Agent.TRADITIONAL_AI_SYS)


def test_example_standalone_testability() -> None:
    # Traditional modules need the full chain; new-approach layers are standalone
    assert all(not m.testable_standalone for m in TRADITIONAL_MODULES)
    assert all(m.testable_standalone      for m in NEW_APPROACH_LAYERS)


def test_example_three_pioneer_groups() -> None:
    # All three groups arrived at networks of simple elements; different ontologies
    groups = [AGRE_CHAPMAN, ROSENSCHEIN_KAELBLING, BROOKS_MIT]
    assert len(groups) == 3
    # Different implementations but convergent architecture intuition
    ontologies = {g.key_insight[:20] for g in groups}
    assert len(ontologies) == 3   # all distinct


def test_example_deictic_vs_named() -> None:
    # Deictic saves instantiation work by not naming individuals
    ex = DEICTIC_EXAMPLES[0]
    assert "opponent-27" in ex.vs_named_individual  # named individual version
    assert "closest-to" in ex.expression            # defined by relation, not id


def test_example_active_representation() -> None:
    # Mataric's Toto: landmarks represented by subnetworks, not a central map
    landmark = LandmarkRepresentation(
        landmark_id      = 3,
        position_estimate= (12.5, 7.2),
        neighbor_ids     = [1, 2, 5],
        active           = True,
    )
    # Representation and usage co-located in the same AFSM subnetwork
    assert landmark.active
    assert len(landmark.neighbor_ids) > 0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Raibert's hopping robots — decomposing into hop height / forward velocity /
#            attitude as independent loops; predates behavior-based label but fits the spirit
# uncovered: Genghis 57-AFSM walking network — detailed wiring; covered in Brooks (1989)
#            Neural Computation separately; this paper gives overview only
# uncovered: evaluation methodology debate (principled vs. unprincipled; scalability) —
#            §Evaluation is a position statement; no algorithm to model
# uncovered: two-level architectures (reactive bottom + symbolic AI top) — multiple
#            groups adopting hybrid; described as a trend, not a single system to model
