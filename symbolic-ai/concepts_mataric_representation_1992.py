"""
Mataric (1992) — "Integration of Representation into Goal-Driven Behavior-Based Robots"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

NOTE: The extracted.md for this paper contains only IEEE Xplore access headers (no
paper text was extracted). Concepts are reconstructed from the paper's title, Brooks
(1991) "New Approaches" which describes the Toto/Mataric work in detail, and domain
knowledge of behavior-based robotics circa 1992.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum


# ── Core Contribution ─────────────────────────────────────────────────────────
# Mataric's key addition to Brooks's subsumption architecture:
# introducing representations (specifically topological landmark maps)
# without abandoning the behavior-based, reactive style.
#
# Key insight: representations and their use must be inseparable — they live
# in the same computational units, not in a separate "reasoning module."
# This directly addresses the Dreyfus/Brooks critique: representations are
# allowed, but they must be embedded in and controlled by behavior.

class RepresentationRole(str, Enum):
    TRADITIONAL_CENTRAL  = "central_symbolic"    # traditional AI: separate module, globally accessible
    MATARIC_DISTRIBUTED  = "distributed_active"  # Toto: identical AFSM subnetworks, no central store
    BROOKS_NONE          = "none"                # pure subsumption: world is its own model


# ── Landmark Representation Subnetwork ───────────────────────────────────────
# Each landmark is represented by an identical subnetwork of Augmented FSMs (AFSMs).
# When a new landmark is encountered, a previously unallocated subnetwork
# is assigned to represent it. This avoids a centralized map.
#
# The subnetwork takes care of:
#   1. Noting topological neighborhood relationships (which landmarks are adjacent)
#   2. Setting up expectations as the robot moves through familiar space
#   3. Spreading activation energy for path planning to multiple goals
#   4. Directing the robot's motion during goal-seeking in vicinity of the landmark

@dataclass
class LandmarkSubnetwork:
    """
    One representational unit for a single landmark (Toto robot).
    Identical in structure to all other landmark subnetworks.
    """
    landmark_index:    int           # assigned when first encountered
    position_estimate: tuple[float, float]  # best estimate of landmark location
    neighbors:         list[int]     # topological adjacency: which other landmarks are nearby
    activation_energy: float         # for spreading-activation path planning
    in_field_of_view:  bool          # True when currently perceived


@dataclass
class TopologicalMap:
    """
    Implicit map formed by the network of landmark subnetworks.
    No central data structure — topology emerges from inter-subnetwork activation.
    """
    subnetworks: list[LandmarkSubnetwork]

    def spread_activation(self, goal_index: int, decay: float = 0.8) -> None:
        """
        Breadth-first activation spreading from goal landmark (Dijkstra-like).
        Higher activation → closer to goal. Robot moves up activation gradient.
        Not implemented in full — illustrates the concept.
        """
        # seed the goal node
        for s in self.subnetworks:
            if s.landmark_index == goal_index:
                s.activation_energy = 1.0
        # propagate to neighbors (stub — real version iterates to convergence)
        for s in self.subnetworks:
            if s.activation_energy > 0:
                for nbr_idx in s.neighbors:
                    for nbr in self.subnetworks:
                        if nbr.landmark_index == nbr_idx:
                            nbr.activation_energy = max(
                                nbr.activation_energy,
                                s.activation_energy * decay
                            )


# ── Goal-Directed Behavior via Landmark Activation ───────────────────────────
# Integration of goals with reactive behavior:
# - At low level: reactive obstacle avoidance (pure behavior-based)
# - At high level: goal specified as a target landmark
# - Navigation: robot follows activation gradient through topological map
#   while reactive behaviors handle local obstacle avoidance
#
# This is the "integration" in the paper title: goal-directed planning meets
# behavior-based reactivity without needing a global symbolic planner.

@dataclass
class GoalDirectedBehavior:
    """
    A behavior layer that uses the topological map to navigate toward a goal
    while lower reactive layers handle immediate obstacle avoidance.
    """
    target_landmark:    int       # goal landmark index
    current_landmark:   int | None  # most recently perceived landmark
    activation_map:     TopologicalMap

    def preferred_direction(self) -> tuple[float, float] | None:
        """
        Return a direction vector toward the neighbor with highest activation.
        Returns None if no current landmark is known (purely reactive fallback).
        """
        if self.current_landmark is None:
            return None
        current = next(
            (s for s in self.activation_map.subnetworks
             if s.landmark_index == self.current_landmark),
            None
        )
        if current is None:
            return None
        # find highest-activation neighbor — stub; real version uses geometry
        best: LandmarkSubnetwork | None = None
        for nbr_idx in current.neighbors:
            for s in self.activation_map.subnetworks:
                if s.landmark_index == nbr_idx:
                    if best is None or s.activation_energy > best.activation_energy:
                        best = s
        return (1.0, 0.0) if best else None  # placeholder direction


# ── Behavior Integration Architecture ────────────────────────────────────────
# The architecture of Toto combines three kinds of behaviors in parallel:
#   1. Reactive behaviors (obstacle avoidance, wall-following) — bottom layer
#   2. Landmark perception and subnetwork allocation — middle
#   3. Goal-directed navigation via activation spreading — top layer
#
# Key property: representations and usage co-located. The landmark subnetwork
# both stores information AND participates in path planning AND sets up
# expectations. There is no separate "reasoning module" that consults a map.

class BehaviorType(str, Enum):
    REACTIVE           = "reactive"           # responds to immediate sensor input
    PERCEPTUAL_LEARNING = "perceptual_learn"  # allocates landmarks from perception
    GOAL_DIRECTED      = "goal_directed"      # uses landmark map to navigate to goals

@dataclass
class BehaviorLayer:
    name:     str
    behavior_type: BehaviorType
    inputs:   list[str]   # sensor/state sources
    outputs:  list[str]   # actuator/control outputs

TOTO_LAYERS = [
    BehaviorLayer(
        name="avoid_obstacles",
        behavior_type=BehaviorType.REACTIVE,
        inputs=["sonar_readings"],
        outputs=["motor_commands"],
    ),
    BehaviorLayer(
        name="wall_following",
        behavior_type=BehaviorType.REACTIVE,
        inputs=["sonar_readings"],
        outputs=["heading_adjustment"],
    ),
    BehaviorLayer(
        name="landmark_acquisition",
        behavior_type=BehaviorType.PERCEPTUAL_LEARNING,
        inputs=["sonar_signature", "odometry"],
        outputs=["landmark_broadcast"],
    ),
    BehaviorLayer(
        name="topological_navigation",
        behavior_type=BehaviorType.GOAL_DIRECTED,
        inputs=["current_landmark", "activation_map"],
        outputs=["preferred_heading"],
    ),
]


# ── Representation Properties (Mataric's design criteria) ─────────────────────
# The paper distinguishes good embedded representation from traditional symbolic AI:
# - Grounded in sensorimotor experience (not hand-encoded by designer)
# - Emergent from interaction with the world, not pre-specified
# - Inseparable from the behaviors that use them
# - Distributed: no single representation module that could fail

@dataclass(frozen=True)
class RepresentationProperty:
    name:        str
    traditional: str  # how traditional AI handles this
    mataric:     str  # how Toto handles it

REPRESENTATION_PROPERTIES = [
    RepresentationProperty(
        name        = "grounding",
        traditional = "Symbols assigned meaning by designer; semantics stipulated",
        mataric     = "Landmarks encoded from sonar signatures; grounded in sensors",
    ),
    RepresentationProperty(
        name        = "location",
        traditional = "Central knowledge base; all modules access the same store",
        mataric     = "Distributed across identical AFSM subnetworks; no central store",
    ),
    RepresentationProperty(
        name        = "use-representation coupling",
        traditional = "Separate representation module + reasoning module that queries it",
        mataric     = "Representation and use are co-located in the same subnetwork",
    ),
    RepresentationProperty(
        name        = "acquisition",
        traditional = "Hand-coded by knowledge engineer",
        mataric     = "Acquired online through navigation experience",
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_landmark_allocation() -> None:
    # When a new landmark is encountered, a free subnetwork is allocated
    topo_map = TopologicalMap(subnetworks=[
        LandmarkSubnetwork(0, (0.0, 0.0), [], 0.0, False),
        LandmarkSubnetwork(1, (5.0, 0.0), [0], 0.0, False),
    ])
    assert len(topo_map.subnetworks) == 2
    # New landmark would be assigned index 2 (next free slot)
    new_landmark = LandmarkSubnetwork(2, (5.0, 5.0), [1], 0.0, True)
    topo_map.subnetworks.append(new_landmark)
    assert topo_map.subnetworks[2].landmark_index == 2


def test_example_activation_spreading() -> None:
    # Path planning via activation spreading toward goal landmark
    topo_map = TopologicalMap(subnetworks=[
        LandmarkSubnetwork(0, (0.0, 0.0), [1],    0.0, True),
        LandmarkSubnetwork(1, (5.0, 0.0), [0, 2], 0.0, False),
        LandmarkSubnetwork(2, (10.0, 0.0), [1],   0.0, False),
    ])
    topo_map.spread_activation(goal_index=2)
    # Goal landmark should have activation 1.0
    goal = next(s for s in topo_map.subnetworks if s.landmark_index == 2)
    assert goal.activation_energy == 1.0


def test_example_behavior_layer_types() -> None:
    # Three types of behavior coexist in Toto's architecture
    types = {layer.behavior_type for layer in TOTO_LAYERS}
    assert BehaviorType.REACTIVE            in types
    assert BehaviorType.PERCEPTUAL_LEARNING in types
    assert BehaviorType.GOAL_DIRECTED       in types


def test_example_representation_vs_traditional() -> None:
    # Verify each property distinguishes Mataric's approach from traditional AI
    for prop in REPRESENTATION_PROPERTIES:
        assert prop.traditional != prop.mataric   # they differ in each dimension


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: sonar signature definition and landmark detection algorithm —
#            specific signal processing details; domain-specific, not the core idea
# uncovered: experimental results (office-corridor navigation performance) —
#            empirical validation; robot-specific, not algorithmic
# uncovered: comparison with metric maps (global coordinates) —
#            Mataric argues topological is sufficient and more robust; textual argument
# uncovered: formal correctness analysis of the subnetwork design —
#            paper is experimental/engineering; no formal proof presented
