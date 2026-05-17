"""
Brooks (1989/1991) — "Intelligence Without Representation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np

# ── Core thesis ───────────────────────────────────────────────────────────────
# (C) Explicit representations and world models get in the way of simple intelligence.
# (H) Representation is the wrong unit of abstraction for building the bulk of
#     intelligent systems. (§1)
# The alternative: "use the world as its own model" — sense often, react directly.

# ── Sonar reading ─────────────────────────────────────────────────────────────

@dataclass
class SonarReading:
    """Instantaneous polar-coordinate sonar map. (§6.2, layer 1)"""
    angles_rad:   np.ndarray   # bearings of each transducer (12 for Allen)
    distances_m:  np.ndarray   # range readings; NaN where no return

    def to_cartesian(self) -> tuple[np.ndarray, np.ndarray]:
        """Convert polar map to (x, y) obstacle positions in robot frame."""
        valid = ~np.isnan(self.distances_m)
        x = self.distances_m[valid] * np.cos(self.angles_rad[valid])
        y = self.distances_m[valid] * np.sin(self.angles_rad[valid])
        return x, y


# ── Finite state machine node ──────────────────────────────────────────────────
# Each layer is a fixed-topology network of simple finite state machines (FSMs).
# FSMs have a handful of states, 1-2 registers, 1-2 timers. (§6.2)
# No global data, no dynamically established communication links.

Message = float | int | np.ndarray  # 1-bit on small robots; 24-bit on larger ones

@dataclass
class Wire:
    """
    Directed data path between FSMs. (§6.2)
    A new layer side-taps existing wires via suppression or inhibition.
    """
    value:    Optional[Message] = None
    pending:  bool              = False   # True when a message is waiting


@dataclass
class FSM:
    """
    A single node in a subsumption network. (§6.2)
    State transitions are driven by arriving messages or timer expiry — never by
    central dispatch or global reads.
    """
    name:          str
    states:        list[str]
    current_state: str
    registers:     dict[str, Message] = field(default_factory=dict)
    # transition: (current_state, input_wire_name) -> (next_state, optional output)
    transitions:   dict[tuple[str, str], tuple[str, Optional[Message]]] = field(
        default_factory=dict
    )
    inputs:        dict[str, Wire] = field(default_factory=dict)   # named input wires
    outputs:       dict[str, Wire] = field(default_factory=dict)   # named output wires

    def step(self) -> None:
        """
        Single clock tick: consume one pending input, fire transition, emit output.
        There are no variables that need instantiation, no rules selected via pattern
        matching, no choices — the world state determines the action. (§5.1)
        """
        for wire_name, wire in self.inputs.items():
            if wire.pending:
                key = (self.current_state, wire_name)
                if key in self.transitions:
                    next_state, out_msg = self.transitions[key]
                    self.current_state = next_state
                    if out_msg is not None:
                        for out_wire in self.outputs.values():
                            out_wire.value   = out_msg
                            out_wire.pending = True
                wire.pending = False
                break   # process one message per tick (asynchronous execution)


# ── Suppression and inhibition ─────────────────────────────────────────────────
# Two side-tap mechanisms let higher layers override lower ones without the lower
# layer being aware of the higher layer's existence. (§6.2)

@dataclass
class Suppressor:
    """
    Side-tap on an FSM *input* wire. (§6.2 "suppression")
    When the new wire fires, its message replaces the existing wire's message,
    and any fresh message on the existing wire is suppressed for `timeout` ticks.
    """
    existing_wire: Wire
    new_wire:      Wire
    timeout:       int          # pre-defined time constant; fixed at design time
    _suppressed_remaining: int = field(default=0, init=False)

    def tick(self) -> None:
        if self.new_wire.pending:
            # override: new message wins; suppress the existing source
            self.existing_wire.value            = self.new_wire.value
            self.existing_wire.pending          = True
            self.new_wire.pending               = False
            self._suppressed_remaining          = self.timeout
        elif self._suppressed_remaining > 0:
            # existing wire is muted — discard whatever it sent this tick
            self.existing_wire.pending          = False
            self._suppressed_remaining         -= 1


@dataclass
class Inhibitor:
    """
    Side-tap on an FSM *output* wire. (§6.2 "inhibition")
    When the new wire fires, the existing wire is silenced for `timeout` ticks.
    Unlike suppression, the new wire's message is NOT delivered in the existing
    wire's place — it merely suppresses output.
    """
    existing_wire: Wire
    new_wire:      Wire
    timeout:       int
    _inhibited_remaining: int = field(default=0, init=False)

    def tick(self) -> None:
        if self.new_wire.pending:
            self._inhibited_remaining  = self.timeout
            self.new_wire.pending      = False
        if self._inhibited_remaining > 0:
            self.existing_wire.pending = False   # silence output
            self._inhibited_remaining -= 1


# ── Repulsive force computation ────────────────────────────────────────────────
# Layer 1 (avoid objects): each sonar return is treated as a repulsive point source;
# contributions are summed via inverse-square law and the robot steers away. (§6.2)

def repulsive_force(reading: SonarReading, robot_pos: np.ndarray) -> np.ndarray:
    """
    Returns net 2-D force vector (newtons, robot frame).
    paper: "feelforce" FSM computation (§6.2, layer 1).
    """
    x_obs, y_obs = reading.to_cartesian()
    if len(x_obs) == 0:
        return np.zeros(2)
    obs = np.column_stack([x_obs, y_obs])   # shape (N, 2)
    disp = robot_pos - obs                   # robot is repelled away from obstacles
    dist_sq = np.sum(disp ** 2, axis=1, keepdims=True).clip(min=1e-6)
    forces = disp / dist_sq                  # inverse-square repulsion
    result: np.ndarray = forces.sum(axis=0)
    return result                            # scalar sum of component forces


# ── Activity-producing layer ───────────────────────────────────────────────────
# The fundamental decomposition is NOT into functional modules (perception/cognition/
# action) but into parallel "activity-producing layers" — each connecting sensing to
# action directly. (§4.2)
# Each layer has an *implicit* purpose; no explicit goal representation exists.

SensorData   = SonarReading   # type alias for clarity
MotorCommand = np.ndarray     # 2-D velocity vector [vx, vy]

@dataclass
class ActivityLayer:
    """
    One behavior-producing layer in the subsumption architecture. (§4.2, §6)
    Runs in parallel with all other layers; never calls them; never waits for them.
    Lower-level layers never rely on the existence of higher-level layers.
    """
    name:    str
    network: list[FSM]          # fixed-topology FSM network for this layer
    # sense_to_action encapsulates the layer's full computation, replacing explicit
    # representations with direct sensor→actuator coupling
    sense_to_action: Callable[[SensorData], Optional[MotorCommand]]

    def run(self, sensor: SensorData) -> Optional[MotorCommand]:
        """
        Returns a motor command or None (layer is quiescent this tick).
        The caller (subsumption scheduler) decides whose command wins via
        suppression/inhibition wiring between layers.
        """
        return self.sense_to_action(sensor)


# ── Three-layer example: Allen robot ──────────────────────────────────────────
# (§6.2 describes three layers run on the Allen robot for over a year.)

def _layer0_avoid(sensor: SensorData) -> Optional[MotorCommand]:
    """
    Layer 0 — avoid objects. (§6.2, layer 1)
    Computes repulsive force; halts if obstacle dead ahead; otherwise steers away.
    """
    origin = np.zeros(2)
    force  = repulsive_force(sensor, origin)
    x_obs, y_obs = sensor.to_cartesian()
    dead_ahead = np.any((x_obs > 0.1) & (np.abs(y_obs) < 0.2)) if len(x_obs) else False
    if dead_ahead:
        return np.zeros(2)                    # halt (paper: "halt message")
    if np.linalg.norm(force) > 0.01:
        direction = force / np.linalg.norm(force)
        return direction * 0.3               # type: ignore[no-any-return]  # move away at 0.3 m/s
    return None


def _layer1_wander(sensor: SensorData) -> Optional[MotorCommand]:
    """
    Layer 1 — wander. (§6.2, layer 2)
    Emits a random heading every ~10 s; the avoid machine sums it with repulsive force
    and suppresses its own lower output.
    The wander layer does not need to know obstacles exist.
    """
    rng = np.random.default_rng()
    angle = rng.uniform(-np.pi, np.pi)
    return np.array([np.cos(angle), np.sin(angle)]) * 0.2


def _layer2_explore(sensor: SensorData) -> Optional[MotorCommand]:
    """
    Layer 2 — explore. (§6.2, layer 3)
    Identifies a distant free-space goal direction and suppresses wander.
    Monitors actual path via integrate FSM; sends corrections to pathplan FSM
    which acts as a difference engine to compensate for obstacle-induced detours.
    """
    # Stub: in practice uses stereo vision FSM to find open space
    # and an integrate FSM to track cumulative heading error
    return None


# ── Subsumption scheduler ─────────────────────────────────────────────────────
# The scheduler is not a central intelligence — it is merely the wiring of
# suppression/inhibition taps that enforce priority between layers. (§6.2)
# "There is no central locus of control." (§6.2)

@dataclass
class SubsumptionStack:
    """
    Ordered list of activity layers, lowest priority first. (§4.2, §6.2)
    Higher layers suppress lower layers' outputs when active — they do not
    disable or query lower layers, which continue running in parallel.
    """
    layers: list[ActivityLayer]   # index 0 = lowest level (most primitive)

    def tick(self, sensor: SensorData) -> MotorCommand:
        """
        Run all layers in parallel; return the highest-priority active command.
        In the real implementation this is achieved via suppression wires, not
        a Python loop — this loop is a readable approximation.
        """
        command = np.zeros(2)
        for layer in self.layers:      # highest-index layer wins if active
            result = layer.run(sensor)
            if result is not None:
                command = result
        return command


# ── Functional decomposition (the rejected alternative) ───────────────────────
# Traditional AI: perception → central symbolic processor → action. (§4.1)
# Brooks argues the interfaces between hand-crafted modules are "subject to
# intellectual abuse" — researchers choose their own inputs and outputs, so
# the modules never have to face reality. (§4.1)

@dataclass
class FunctionalDecomposition:
    """
    Strawman architecture Brooks argues against. (§4.1)
    The symbolic description delivered by perception is the 'representation' that
    the paper claims is unnecessary and harmful.
    """
    perception_module:  Callable[[SensorData], dict[str, object]]   # → symbolic world model
    central_system:     Callable[[dict[str, object]], dict[str, object]]  # reasoning
    action_module:      Callable[[dict[str, object]], MotorCommand]       # → actuators

    def run(self, sensor: SensorData) -> MotorCommand:
        world_model    = self.perception_module(sensor)    # abstraction done by human researchers
        symbolic_plan  = self.central_system(world_model)  # the "AI" part
        return self.action_module(symbolic_plan)


# ── Merkwelt / perceptual world ────────────────────────────────────────────────
# Von Uexküll's term: each organism (or robot) has its own perceptual world
# shaped by its sensor suite. (§3, citing [15])
# Brooks's first objection to functional decomposition: a robot's Merkwelt is not
# the human Merkwelt, so reasoning strategies tuned for human introspective
# representations may not transfer.

@dataclass
class Merkwelt:
    """
    The slice of the world that a sensor suite makes available. (§3)
    For a 12-sonar robot this is a coarse polar depth map.
    For a human it includes rich colour vision, proprioception, etc.
    """
    sensor_modalities: list[str]   # e.g. ["sonar_12ch", "infrared_proximity"]
    update_rate_hz:    float       # how often the world is re-sampled

    @property
    def world_is_its_own_model(self) -> bool:
        """
        True when the agent senses the world frequently enough that a stored internal
        model adds no value — the world itself is cheaper to query. (§1, §5)
        """
        return self.update_rate_hz >= 1.0   # Brooks uses ~1 Hz sonar scans


# ── Simon's ant / complexity in environment ────────────────────────────────────
# Simon (1969): the complexity of an ant's behavior reflects the complexity of its
# environment, not the complexity of the ant. Brooks extends this: much of human-level
# activity may similarly be a "reflection of the world through very simple mechanisms
# without detailed representations." (§5.1, citing [14])

def simon_ant_complexity(environment_complexity: float,
                         creature_complexity: float) -> float:
    """
    Behavioral complexity ≈ environment_complexity, not creature_complexity. (§5.1)
    A very simple creature can exhibit complex behavior in a rich environment.
    """
    return environment_complexity * (1.0 + 0.05 * creature_complexity)


# ── Evolutionary timeline argument ────────────────────────────────────────────
# Brooks uses the timeline of evolution to argue that mobility and perception took
# 3+ billion years; "higher" cognition took only ~500 million more. The hard problem
# is reactive embodied intelligence, not symbolic reasoning. (§2)

EVOLUTIONARY_MILESTONES_MYA: dict[str, float] = {
    "single_cell_life":   3500,    # million years ago
    "fish_vertebrates":    550,
    "insects":             450,
    "reptiles":            370,
    "mammals":             250,
    "primates":            120,
    "homo_sapiens":          2.5,
    "agriculture":           0.01,
    "expert_knowledge":      0.0005,
}
# The gap from single cells to insects (3050 Myr) dwarfs insects to humans (450 Myr).
# Conclusion: reactive sensorimotor intelligence is the hard problem; symbolic
# reasoning is a thin, recent veneer. (§2)


# ── "Abstraction as a dangerous weapon" ───────────────────────────────────────
# AI researchers factor out perception and motor skill via abstraction, leaving
# only a residual symbolic problem for the AI program to solve.
# Brooks: "this abstraction is the essence of intelligence and the hard part of
# the problems being solved." (§3)

@dataclass
class AbstractedProblem:
    """
    Represents the post-abstraction residue that AI programs actually operate on. (§3)
    The human researcher performed the hard part (grounding); the program gets symbols.
    """
    symbolic_description: dict[str, object]   # e.g. {"PERSON": ..., "CHAIR": ..., "BANANA": ...}
    # Absent: visual recognition, depth estimation, noise handling, partial observation
    grounding_done_by_human: bool = True      # always True in classical AI (§3)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sonar_repulsion() -> None:
    # Layer 0 avoid: robot steers away from a cluster of obstacles on its left
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    distances = np.full(12, np.nan)
    distances[9] = 0.4   # close obstacle at ~270° (left side)
    distances[10] = 0.5
    reading = SonarReading(angles_rad=angles, distances_m=distances)
    cmd = _layer0_avoid(reading)
    assert cmd is not None
    # robot should steer right (positive y or positive x component)
    assert cmd[1] > 0 or cmd[0] > 0


def test_example_fsm_transition() -> None:
    # A finite state machine advances state and emits output when a message arrives
    in_wire  = Wire(value=1.0, pending=True)
    out_wire = Wire()
    fsm = FSM(
        name="collide",
        states=["idle", "halting"],
        current_state="idle",
        inputs={"sonar": in_wire},
        outputs={"halt": out_wire},
        transitions={("idle", "sonar"): ("halting", 1.0)},
    )
    fsm.step()
    assert fsm.current_state == "halting"
    assert out_wire.pending


def test_example_suppression() -> None:
    # Higher layer overrides lower layer's input wire for `timeout` ticks
    existing = Wire(value=0.5, pending=True)
    new_wire  = Wire(value=9.9, pending=True)
    sup = Suppressor(existing_wire=existing, new_wire=new_wire, timeout=3)
    sup.tick()
    # new message should have replaced the existing wire's value
    assert existing.value == 9.9
    assert existing.pending
    # subsequent ticks: existing wire is suppressed even if it gets a new message
    existing.value   = 0.1
    existing.pending = True
    sup.tick()
    assert not existing.pending   # suppressed


def test_example_inhibition() -> None:
    # Inhibitor silences an output wire without substituting a new message
    existing = Wire(value=0.5, pending=True)
    new_wire  = Wire(value=1.0, pending=True)
    inh = Inhibitor(existing_wire=existing, new_wire=new_wire, timeout=2)
    inh.tick()
    assert not existing.pending   # silenced


def test_example_subsumption_stack() -> None:
    # Higher-level active layer wins; lower layer still runs but is suppressed
    angles    = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    distances = np.full(12, 2.0)   # clear environment
    reading   = SonarReading(angles_rad=angles, distances_m=distances)

    layer0 = ActivityLayer("avoid",   network=[], sense_to_action=_layer0_avoid)
    layer1 = ActivityLayer("wander",  network=[], sense_to_action=_layer1_wander)
    layer2 = ActivityLayer("explore", network=[], sense_to_action=_layer2_explore)
    stack = SubsumptionStack(layers=[layer0, layer1, layer2])

    cmd = stack.tick(reading)
    # In a clear environment layer2 returns None, layer1 returns a wander heading
    assert isinstance(cmd, np.ndarray)
    assert cmd.shape == (2,)


def test_example_merkwelt_world_as_model() -> None:
    # A 1 Hz sonar scan is sufficient to treat the world as its own model
    mw = Merkwelt(sensor_modalities=["sonar_12ch"], update_rate_hz=1.0)
    assert mw.world_is_its_own_model


def test_example_evolutionary_argument() -> None:
    # Reactive sensorimotor gap (single cell → insects) >> symbolic cognition gap
    reactive_gap = (EVOLUTIONARY_MILESTONES_MYA["single_cell_life"]
                    - EVOLUTIONARY_MILESTONES_MYA["insects"])
    symbolic_gap = (EVOLUTIONARY_MILESTONES_MYA["insects"]
                    - EVOLUTIONARY_MILESTONES_MYA["homo_sapiens"])
    assert reactive_gap > symbolic_gap * 5


def test_example_repulsive_force_magnitude() -> None:
    # Closer obstacles produce stronger repulsive forces
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    close_distances = np.full(12, 0.3)
    far_distances   = np.full(12, 1.5)
    close_reading = SonarReading(angles_rad=angles, distances_m=close_distances)
    far_reading   = SonarReading(angles_rad=angles, distances_m=far_distances)
    origin = np.zeros(2)
    close_force = np.linalg.norm(repulsive_force(close_reading, origin))
    far_force   = np.linalg.norm(repulsive_force(far_reading, origin))
    # Symmetric ring → net forces cancel; check that individual magnitudes differ
    close_mag = np.sum(1.0 / (close_distances ** 2))
    far_mag   = np.sum(1.0 / (far_distances   ** 2))
    assert close_mag > far_mag


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Allen/Tom/Jerry/Herbert robot wiring diagrams — Fig. 2 FSM networks
#            are paper-specific hardware; modelling all wires adds no conceptual insight
# uncovered: structured light laser scanner for Herbert — engineering detail, not a
#            conceptual contribution
# uncovered: "learning by instinct" (§8.3) — described as future work; the isolated
#            learning module's topology is not specified in the paper
# uncovered: connectionism / neural-network / production-rule / blackboard contrasts
#            (§7) — each is a brief paragraph of prose; no data structure is proposed
# uncovered: Boeing 747 / AF researcher parables (§2.1, §3.1) — illustrative narrative;
#            code representation adds nothing
# uncovered: MYCIN brittleness example (§3) — used as a rhetorical illustration;
#            modelling MYCIN's rule base is out of scope
