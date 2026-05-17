"""
Agre and Chapman (1987) — "Pengi: An Implementation of a Theory of Activity"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ── Planning vs. Activity (core distinction) ──────────────────────────────────
# §Abstract: AI traditionally used capital-P Planning (plan → execute).
# Agre/Chapman argue: beneath any planning is continual improvisation —
# deciding what to do NOW based on how the world is NOW.

class PlanningMode(str, Enum):
    CAPITAL_P = "Planning"   # AI tradition: smart Planner constructs a Plan, dumb Executive runs it
    LOWERCASE_P = "planning" # recipes, directions — still requires rearrangement & improvisation
    IMPROVISATION = "activity"  # moment-to-moment decisions from current situation; no explicit plan


# ── Indexical-Functional Entities ─────────────────────────────────────────────
# §II: the key move away from named individuals.
# Instead of BEE-69, Pengi uses the-bee-that-is-chasing-me.
# Indexical: extension depends on circumstances (not a fixed set).
# Functional: defined relative to the agent's purposes at this moment.
#
# These are intermediate between logical individuals (BEE-69) and
# logical categories (bee) — they are purpose-relative, circumstance-dependent.

@dataclass(frozen=True)
class IndexicalEntity:
    """
    A deictic reference that picks out an object relative to the agent's
    current situation and goals. The same object can be two different
    indexical entities at different times (projectile vs. obstacle).
    """
    description: str   # e.g., "the-bee-that-is-chasing-me"
    purpose:     str   # why this entity is tracked (e.g., "to flee from it")

PENGI_ENTITIES: list[IndexicalEntity] = [
    IndexicalEntity("the-block-I'm-pushing",                            "maneuver it as a weapon"),
    IndexicalEntity("the-bee-on-the-other-side-of-this-block-next-to-me", "kick block to kill it / avoid being kicked"),
    IndexicalEntity("the-corridor-I'm-running-along",                   "guide flight path"),
    IndexicalEntity("the-block-that-the-block-I-just-kicked-will-collide-with", "predict chain effect"),
    IndexicalEntity("the-bee-that-is-heading-along-the-wall-I'm-on-the-other-side-of", "avoid ambush"),
]


# ── Aspects (indexical-functional aspects of the situation) ──────────────────
# §II: an aspect is a hyphenated-sentence description of a condition
# relevant to the agent. Registering and acting on aspects replaces
# representing and reasoning about complex domains.
# Avoids combinatorial instantiation: no BEE-N × BLOCK-M variable binding.

@dataclass(frozen=True)
class Aspect:
    """
    A boolean condition about the current situation, expressed indexically.
    True/False is computed by the visual routine processor (VRP) without
    naming individuals explicitly.
    """
    description: str    # the situation aspect, e.g. "the-bee-I-intend-to-clobber-is-closer-to-projectile-than-I-am"
    action_implication: str   # what to do if this aspect is true


PENGI_ASPECTS: list[Aspect] = [
    Aspect(
        "the-block-I'm-going-to-kick-at-the-bee-is-behind-me",
        "backtrack to reach it"
    ),
    Aspect(
        "there-is-no-block-suited-for-kicking-at-the-bee",
        "hang out until situation improves"
    ),
    Aspect(
        "I've-run-into-the-edge-of-the-screen",
        "turn and run along the edge"
    ),
    Aspect(
        "the-bee-I-intend-to-clobber-is-closer-to-projectile-than-I-am",
        "abort kick attempt; flee instead"
    ),
    Aspect(
        "I'm-adjacent-to-my-chosen-projectile",
        "kick it at the bee"
    ),
]


# ── Routine ───────────────────────────────────────────────────────────────────
# §II: a routine is a pattern of interaction between agent and world.
# NOT a plan or procedure; typically not represented by the agent.
# Loops emerge from agent-world interaction, not from explicit iteration.
#
# Example: run→hit wall→kick→run emerges from two rules (R1, R2):
#   R1: when chased, run away
#   R2: if you hit a wall, kick through it
# The loop is not in any data structure — it is in the interaction pattern.

@dataclass
class Rule:
    """A single reactive rule: condition → action. No variables, no instantiation."""
    condition: str    # an aspect or indexical condition
    action:    str    # what the agent does when condition is true

@dataclass
class Routine:
    """
    An emergent pattern of interaction; not stored as a procedure.
    Defined by the rules that produce it and the world regularities that sustain it.
    """
    name:          str
    rules:         list[Rule]
    loop_source:   str   # why it repeats — not code, but world structure


FLEE_ROUTINE = Routine(
    name="flee-from-bee",
    rules=[
        Rule("being-chased-by-bee",  "run away"),
        Rule("running-into-a-wall",  "kick through it"),
    ],
    loop_source="World structure: open space leads back to more walls"
)


# ── Combinational Network Architecture ───────────────────────────────────────
# §III: the central system is a combinational logic network (no internal state).
# Inputs from perceptual systems; outputs to motor control.
# This is NOT a program loop — it propagates changes reactively.
# Three functional parts: aspect detectors → action suggestors → arbiters.

@dataclass
class AspectDetectorNode:
    """Computes whether a particular aspect holds in the current situation."""
    aspect:        Aspect
    input_signals: list[str]  # VRP outputs this node combines

@dataclass
class ActionSuggestorNode:
    """Suggests an action based on registered aspects (Boolean combinations)."""
    triggered_by:  list[str]   # aspect descriptions that activate this
    suggested:     str         # the action suggested

@dataclass
class ArbiterNode:
    """Resolves conflicts between suggested actions; produces a single output."""
    competing:     list[str]   # suggested actions in conflict
    deciding_aspect: str       # the additional aspect used to choose
    winner_if_true:  str
    winner_if_false: str


# ── Visual Routine Processor (VRP) ────────────────────────────────────────────
# §V: based on Ullman (1983). The VRP maintains modified copies of the 2D scene
# and performs operations: coloring regions, tracing curves, dropping visual
# markers (pointers into the image), tracking moving objects.
# The central network guides VRP operations; VRP results become network inputs.
# This is how aspects are *registered* — not by database lookup but by
# directed perceptual computation.

@dataclass
class VisualMarker:
    """
    A pointer into the visual buffer that tracks a particular entity.
    Paper: "6 visual markers" total in the VRP. They can be placed on the
    nearest opponent and follow it even when another becomes nearest.
    """
    label:       str   # which indexical entity this marker tracks
    position:    tuple[int, int]  # (x, y) in image coordinates

@dataclass
class VRPOperation:
    """One step of a visual routine — guided by the central network."""
    operation_type: str   # e.g., "ray_trace", "drop_marker", "check_solid"
    on_marker:      str   # which marker is being operated on
    result:         str   # what the operation produces for the network


# ── Action Arbitration ────────────────────────────────────────────────────────
# §VI: multiple aspects can suggest conflicting actions simultaneously.
# Resolution uses a priority hierarchy, but priorities can themselves be
# overridden by further aspects — "levels of arbitration" (§VI).
# The paper demonstrates this with the bee-vs-block decision:
#   primary: flee (bee is close)
#   override: kick block (if penguin is closer to block than bee)
#   override-override: flee anyway (if trapped in narrow passage)

@dataclass
class ArbitrationLevel:
    """One layer in the action-arbitration cascade."""
    suggested_action:     str
    overriding_condition: str | None  # if None, this action wins
    override_action:      str | None  # what wins if condition is True

BEE_BLOCK_ARBITRATION: list[ArbitrationLevel] = [
    ArbitrationLevel(
        suggested_action    = "run away from bee",
        overriding_condition= "penguin is closer to block than bee",
        override_action     = "run toward block to kick it",
    ),
    ArbitrationLevel(
        suggested_action    = "run toward block to kick it",
        overriding_condition= "trapped in narrow passage",
        override_action     = "run toward block anyway (bee-distraction strategy)",
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_indexical_vs_named() -> None:
    # Contrast: traditional AI names individuals explicitly, Pengi uses indexicals
    # Traditional: (AT BLOCK-213 427 991), (ISA BLOCK-213 BLOCK)
    # Pengi: the-block-I'm-pushing (no constant for the block's identity)
    named_repr    = {"id": "BLOCK-213", "x": 427, "y": 991, "type": "BLOCK"}
    indexical_repr = IndexicalEntity("the-block-I'm-pushing", "kick at bee")
    # Indexical needs no binding step — it is computed directly from the scene
    assert named_repr["id"] == "BLOCK-213"
    assert "block" in indexical_repr.description.lower()


def test_example_routine_emergence() -> None:
    # The flee routine's loop is not stored — it emerges from rule × world interaction
    routine = FLEE_ROUTINE
    assert len(routine.rules) == 2   # only two rules, no explicit loop representation
    # The loop in behavior emerges from: run→wall→kick→run cycle driven by world structure
    assert "world" in routine.loop_source.lower()


def test_example_aspect_registration() -> None:
    # Aspects are registered by VRP operations, not database lookup
    # "find the-block-that-the-block-I-just-kicked-will-collide-with":
    ops = [
        VRPOperation("ray_trace",    "kicked-block", "ray_endpoint"),
        VRPOperation("drop_marker",  "ray_endpoint", "collision-block-marker"),
        VRPOperation("check_solid",  "collision-block-marker", "is_block_aspect"),
    ]
    assert len(ops) == 3  # three VRP steps replace a database query + instantiation


def test_example_arbitration_cascade() -> None:
    # Action arbitration at multiple levels; last level that applies wins
    level_0, level_1 = BEE_BLOCK_ARBITRATION[0], BEE_BLOCK_ARBITRATION[1]
    assert level_0.suggested_action == "run away from bee"
    assert level_1.overriding_condition is not None  # further aspects can override


def test_example_no_state_in_central_system() -> None:
    # The central network has no internal state — world changes propagate through it
    # In implementation terms: a combinational circuit, not a state machine
    # The only "state" is in the VRP visual markers (§III, §VII)
    markers: list[VisualMarker] = [
        VisualMarker("kicked-block",    (10, 20)),
        VisualMarker("collision-block", (10, 35)),
    ]
    # Central system is stateless; markers are the state (in the perception subsystem)
    assert len(markers) == 2


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Pengo game logic and scoring — domain specifics; the paper uses
#            Pengo as a vehicle, not as the main contribution
# uncovered: comparison with Rosenschein's situated automata — the paper notes
#            similarity but says Rosenschein uses first-order logic ontology and
#            latches; this architectural comparison is textual, not algorithmic
# uncovered: learning extension (wiring central system by hand vs. evolution) —
#            the paper flags this as future work; no implementation described
# uncovered: theory of planning as internalized social communication — §VII
#            prospective claim; not implemented in Pengi
