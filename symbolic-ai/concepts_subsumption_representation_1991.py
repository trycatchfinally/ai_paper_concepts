"""
Brooks (1991) — "Intelligence Without Representation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Core Thesis ───────────────────────────────────────────────────────────────
# §Abstract: two claims.
# (C) When building simple intelligence: explicit representations get in the way.
#     Better to use the world as its own model.
# (H) Representation is the wrong unit of abstraction for building
#     the bulkiest parts of intelligent systems.
#
# Corollary (§5): there is no central representation, and no central system.

class CoreClaim(str, Enum):
    WORLD_AS_OWN_MODEL   = "C"   # the world is its own best model — don't copy it internally
    WRONG_ABSTRACTION    = "H"   # representation is the wrong abstraction unit for intelligence


# ── Decomposition Strategies ──────────────────────────────────────────────────
# §4.1 vs §4.2: two ways to break up an intelligent system.
# Functional decomposition (traditional AI): perception → central system → action
#   — problem: long module chain must all be built before anything can be tested
# Activity decomposition (Brooks's approach): layers, each connecting sensing to action
#   — advantage: each layer is a complete agent; test in real world incrementally

class DecompositionStyle(str, Enum):
    FUNCTIONAL = "functional"   # break by type of processing (perception, reasoning, action)
    ACTIVITY   = "activity"     # break by behavior/task (obstacle avoidance, wandering, exploring)


# ── Finite State Machine (the computational element) ─────────────────────────
# §6.2: Each layer is a fixed-topology network of simple finite state machines (FSMs).
# FSM has: handful of states, one or two registers, one or two timers,
#          access to simple computation (e.g., vector sums).
# Messages are small fixed-length integers over predefined "wires".
# No global data, no dynamic communication links, no global control.

@dataclass
class FSMMessage:
    """A fixed-length message passed between FSMs over a predefined wire."""
    value:  int    # small integer (1-bit on small robots, 24-bit on Herbert)
    source: str    # sending FSM name

@dataclass
class FiniteStateMachine:
    """
    One node in the subsumption network. Data-driven by incoming messages.
    Paper: FSMs run asynchronously; arrival of messages or timer expiry cause state changes.
    """
    name:     str
    states:   list[str]               # handful of states; paper says "a handful"
    registers: dict[str, int]         # hold most-recent incoming message per wire
    timers:    dict[str, int]         # monostables for real-time interaction with world
    outputs:   list[str]              # wire names this FSM transmits on

    def step(self, incoming: dict[str, FSMMessage]) -> dict[str, FSMMessage]:
        """
        One asynchronous step: read inputs, update registers, emit output messages.
        Actual logic is FSM-specific — this stub shows the interface only.
        """
        # update registers from incoming messages
        for wire, msg in incoming.items():
            if wire in self.registers:
                self.registers[wire] = msg.value
        # output generation — specific to each FSM's designed behavior
        return {}   # paper: outputs are passed to specific receiving FSMs over wires


# ── Suppression and Inhibition (layering mechanisms) ─────────────────────────
# §6.2: Two side-tap mechanisms for combining layers. Both are time-gated.
#
# Suppression: side-tap on INPUT side of an FSM.
#   New wire message → replaces existing wire input for a fixed time period.
#   Lets higher layer "take over" control of a lower FSM's input.
#
# Inhibition: side-tap on OUTPUT side of an FSM.
#   New wire message → suppresses FSM output for a fixed time period.
#   Lets higher layer prevent a lower FSM from emitting, without replacing it.

@dataclass
class SideTap:
    """A connection added when a new layer is wired in (§6.2)."""
    tap_type:     str    # "suppression" (input side) or "inhibition" (output side)
    on_wire:      str    # the existing wire being tapped
    new_wire:     str    # the new wire from the higher layer
    time_constant: float  # duration in seconds of the suppression/inhibition effect


# ── Layer (activity-producing subsystem) ─────────────────────────────────────
# §4.2, §6.2: A layer is an independent behavior-producing piece of network.
# Lower layers run independently of higher layers (they don't "know" about them).
# Higher layers may suppress or inhibit lower layer outputs to redirect behavior.
# Layering is incremental: debug lower layers before adding higher ones.

@dataclass
class Layer:
    """
    One complete behavior-producing subsystem. Each layer connects sensing to action
    directly. Layers do not call each other as subroutines (§4.2 fig. caption).
    """
    name:        str
    fsm_network: list[FiniteStateMachine]  # fixed-topology network of FSMs
    side_taps:   list[SideTap]             # how this layer taps into lower layers
    implicit_goal: str                     # the behavior this layer produces (§5)


# ── Three Concrete Layers (robot Allen, §6.2) ─────────────────────────────────
# Layer 1 (lowest): avoid objects
#   FSMs: sonar → collide + feelforce → runaway → turn + forward
#   Key: sonar ring runs every second; avoid object via repulsive force vector sum
#
# Layer 2: wander when not avoiding
#   FSM: wander generates random heading every ~10 seconds
#   Suppresses lower-layer turn/forward via avoid FSM
#
# Layer 3: explore — find distant places and move to them
#   FSM: whenlook detects idle; stereo (free-space finder) finds paths
#   Suppresses layer 2 wander; pathplan injects direction into avoid FSM
#   integrate FSM monitors actual path and corrects divergence

LAYER_1 = Layer(
    name="avoid-objects",
    fsm_network=[
        FiniteStateMachine("sonar",     ["run"],       {"sonar_map": 0}, {}, ["polar_map"]),
        FiniteStateMachine("collide",   ["wait","halt"], {"dead_ahead": 0}, {}, ["halt_signal"]),
        FiniteStateMachine("feelforce", ["compute"],   {"sonar_input": 0}, {}, ["force_vector"]),
        FiniteStateMachine("runaway",   ["idle","run"], {"force": 0}, {}, ["turn_cmd"]),
        FiniteStateMachine("turn",      ["turning","done"], {"heading": 0}, {}, ["motion_cmd"]),
        FiniteStateMachine("forward",   ["go","halt"], {"halt": 0}, {}, ["drive_cmd"]),
    ],
    side_taps=[],   # lowest layer — no taps into lower layers
    implicit_goal="Robot avoids objects; sits still in empty room; moves away from people",
)

LAYER_2 = Layer(
    name="wander",
    fsm_network=[
        FiniteStateMachine("wander", ["idle","heading"], {}, {"wander_timer": 10}, ["random_heading"]),
        FiniteStateMachine("avoid",  ["combining"],      {"rand_head": 0, "repulsive": 0}, {}, ["suppress_turn"]),
    ],
    side_taps=[
        SideTap("suppression", on_wire="turn.heading_in", new_wire="avoid.combined_heading", time_constant=0.5),
    ],
    implicit_goal="Robot wanders randomly when not busy avoiding; avoids obstacles while wandering",
)

LAYER_3 = Layer(
    name="explore",
    fsm_network=[
        FiniteStateMachine("whenlook",  ["watching","looking"], {}, {}, ["start_stereo", "inhibit_wander"]),
        FiniteStateMachine("stereo",    ["searching","found"],  {}, {}, ["path_direction"]),
        FiniteStateMachine("pathplan",  ["planning","tracking"],{"dir": 0}, {}, ["inject_direction"]),
        FiniteStateMachine("integrate", ["monitoring"],         {"actual_path": 0, "desired_path": 0}, {}, ["correction"]),
    ],
    side_taps=[
        SideTap("inhibition",   on_wire="wander.random_heading", new_wire="whenlook.inhibit", time_constant=2.0),
        SideTap("suppression",  on_wire="avoid.combined_heading", new_wire="pathplan.commanded_dir", time_constant=1.0),
    ],
    implicit_goal="Robot explores by identifying and moving to distant visible places",
)


# ── No Central Representation — in Practice ───────────────────────────────────
# §5: "there is no central representation" emerges from observation, not design.
# What passes between FSMs is small integers. Interpretation requires looking at
# both transmitter and receiver state — there are no tokens with attached semantics.
# "The best that can be said is that one number is passed from a process to another."
#
# Contrast with traditional AI: no variables needing instantiation, no pattern-matching
# rules, no explicit choice mechanism. World state determines behavior directly.

@dataclass(frozen=True)
class RepresentationContrast:
    traditional_ai: str
    brooks_system:  str

NO_REPR = RepresentationContrast(
    traditional_ai = (
        "Tokens with attached semantics; variables instantiated via pattern matching; "
        "explicit rule selection from rule base; central data store"
    ),
    brooks_system  = (
        "Small integers passed over wires; no variables; no pattern matching; "
        "no rule base; interpretation only from context of transmitter+receiver pair"
    ),
)


# ── Evolution Analogy ─────────────────────────────────────────────────────────
# §6.2: layering is "a simplistic and crude analogy to evolutionary development."
# At every stage, the system is tested in the real world — as in evolution.
# The robots are "Creatures" because they exist in and interact with the world
# from power-up, without mission programs.

@dataclass(frozen=True)
class EvolutionaryParallel:
    biology:  str
    robotics: str

EVOLUTION_PARALLEL = EvolutionaryParallel(
    biology  = "Single-cell → photosynthesis → vertebrates → insects → humans (~3.5B years)",
    robotics = "Avoid → wander → explore → manipulate (incremental layers, each tested in real world)",
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_three_layer_robot() -> None:
    # Three-layer Allen robot: layers run in parallel, no inter-layer subroutine calls
    layers = [LAYER_1, LAYER_2, LAYER_3]
    assert len(layers) == 3
    # Lower layers never call higher layers
    assert LAYER_1.side_taps == []   # layer 1 has no taps — it is the foundation
    assert len(LAYER_3.side_taps) == 2  # layer 3 taps into layers below it


def test_example_suppression_vs_inhibition() -> None:
    # Suppression replaces input; inhibition prevents output
    suppress = SideTap("suppression", "turn.heading_in",    "avoid.combined", 0.5)
    inhibit  = SideTap("inhibition",  "wander.rand_heading", "whenlook.inh",  2.0)
    assert suppress.tap_type == "suppression"
    assert inhibit.tap_type  == "inhibition"
    # Suppression: new message arrives at FSM input as if from original wire
    # Inhibition: existing wire output is blocked; new message does NOT replace it


def test_example_no_central_locus() -> None:
    # All FSMs are equal; none is the "controller"; topology is fixed
    all_fsms = LAYER_1.fsm_network + LAYER_2.fsm_network + LAYER_3.fsm_network
    # No FSM is labeled "central controller" — behavior emerges from interactions
    names = [fsm.name for fsm in all_fsms]
    assert "central_controller" not in names
    assert "planner" not in names


def test_example_world_as_model() -> None:
    # The key design principle: sense often, avoid building a world model
    sonar_period_seconds = 1   # layer 1 sonar runs every second
    world_model_size     = 0   # no stored symbolic world model
    # Up-to-date sensing replaces internal model maintenance
    assert sonar_period_seconds == 1
    assert world_model_size == 0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Herbert robot (14-layer soda-can retrieval) — same architecture,
#            much more complex behavior; same FSM+layer principles apply
# uncovered: learning in fixed-topology networks (§8.3) — briefly described as
#            analogous to "learning by instinct" in insects; no algorithm given
# uncovered: Genghis six-legged walking robot (referenced, not in this paper) —
#            57 AFSMs for walking over rough terrain; separate publication
# uncovered: comparison with connectionism, neural nets, production rules,
#            blackboard (§7) — textual comparisons, no algorithmic content
