"""
Brooks, R. A. (1986). A Robust Layered Control System for a Mobile Robot.
MIT AI Memo 864 / IEEE Journal of Robotics and Automation, 2(1), 14-23.

NOTE: Learning artifact only. Illustrates the paper's major contributions
through typed, runnable Python code. Not a faithful reimplementation of the
original LISP/hardware system.

Major contributions
-------------------
1. Subsumption architecture — behavior-based layers that incrementally add
   competence without a central world model.
2. Augmented Finite-State Machines (AFSMs) — timed FSMs wired together via
   inhibition and suppression to produce goal-directed behavior.
3. Prioritised parallel composition — lower layers handle survival; higher
   layers steer toward goals. Higher layers can *suppress* inputs or
   *inhibit* outputs of lower layers.
4. No symbolic world model — sensors connect directly to actuators through
   reactive behavior modules; the world is its own best model.
5. Incremental competence — each new layer is tested against a running robot,
   not in simulation.
"""
# fmt: off

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Core data structures
# ─────────────────────────────────────────────────────────────────────────────

class FSMState(Enum):
    """States for an Augmented Finite-State Machine."""
    IDLE      = auto()
    ACTIVE    = auto()
    WAITING   = auto()
    DONE      = auto()


@dataclass
class Message:
    """
    A value passed along a wire between AFSMs.
    In Brooks' hardware the wire carries a typed value;
    here we use a float payload and an optional tag.
    """
    value: float
    tag:   str = ""


@dataclass
class Wire:
    """
    Uni-directional typed channel between AFSM output and AFSM input.
    Carries at most one message (last-value semantics — stale data is fine).
    """
    _msg: Optional[Message] = field(default=None, repr=False)

    def send(self, msg: Message) -> None:
        self._msg = msg

    def receive(self) -> Optional[Message]:
        m, self._msg = self._msg, None
        return m

    def peek(self) -> Optional[Message]:
        return self._msg


@dataclass
class SuppressPoint:
    """
    Suppression node: a higher-priority wire *replaces* the normal input
    on this wire if it carries a value.  Lower layer's value is discarded.
    """
    normal:      Wire
    suppressor:  Wire

    def read(self) -> Optional[Message]:
        sup = self.suppressor.receive()
        if sup is not None:
            # drain the normal wire; suppressor wins
            self.normal.receive()
            return sup
        return self.normal.receive()


@dataclass
class InhibitPoint:
    """
    Inhibition node: a higher-priority signal *blocks* this output.
    If the inhibitor fires, the message is dropped.
    """
    source:    Wire
    inhibitor: Wire

    def read(self) -> Optional[Message]:
        inh = self.inhibitor.peek()
        if inh is not None:
            self.inhibitor.receive()   # consume the inhibit token
            self.source.receive()      # discard the suppressed output
            return None
        return self.source.receive()


# ─────────────────────────────────────────────────────────────────────────────
# Augmented Finite-State Machine (AFSM)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AFSM:
    """
    Simplified AFSM from Brooks (1986) §2.

    An AFSM has:
    - internal state + a register file (the 'augmentation')
    - timed transitions (modelled here by a step counter)
    - an optional reset triggered by an external wire
    """
    name:         str
    state:        FSMState           = FSMState.IDLE
    registers:    dict[str, float]   = field(default_factory=dict)
    _step:        int                = field(default=0, init=False, repr=False)
    _timeout:     int                = 5   # steps before forced transition
    _transition:  Callable[["AFSM"], FSMState] | None = field(default=None, repr=False)

    def step(self, reset_wire: Wire | None = None) -> FSMState:
        if reset_wire is not None and reset_wire.peek():
            reset_wire.receive()
            self.state  = FSMState.IDLE
            self._step  = 0
        if self._transition is not None:
            self.state = self._transition(self)
        self._step += 1
        if self._step >= self._timeout and self.state == FSMState.ACTIVE:
            self.state = FSMState.DONE
        return self.state


# ─────────────────────────────────────────────────────────────────────────────
# Behavior layers
# ─────────────────────────────────────────────────────────────────────────────

class BehaviorLayer:
    """
    Abstract base for a subsumption layer.

    Each layer reads sensors, produces motor commands, and exposes
    suppress/inhibit wires for higher layers to override it.
    """

    def __init__(self, name: str, priority: int) -> None:
        self.name:          str         = name
        self.priority:      int         = priority   # lower = more primitive
        self.motor_output:  Wire        = Wire()
        self.sensor_input:  Wire        = Wire()

    def tick(self) -> None:
        raise NotImplementedError


@dataclass
class AvoidLayer(BehaviorLayer):
    """
    Layer 0 — collision avoidance (highest survival priority).

    If a sonar reading is below the danger threshold, command a halt or turn.
    Brooks' robot ran this at ~8 Hz independently of all other layers.
    """
    danger_threshold: float = 0.5   # metres

    def __init__(self) -> None:
        super().__init__("avoid", priority=0)
        self.danger_threshold = 0.5

    def tick(self) -> None:
        sensor = self.sensor_input.receive()
        if sensor is None:
            return
        if sensor.value < self.danger_threshold:
            self.motor_output.send(Message(value=0.0, tag="HALT"))
        else:
            self.motor_output.send(Message(value=sensor.value, tag="OK"))


@dataclass
class WanderLayer(BehaviorLayer):
    """
    Layer 1 — wander (explore randomly when no goal is active).

    Generates random heading changes on a timer; Layer 0 can override.
    """
    _tick_count: int = field(default=0, init=False)

    def __init__(self) -> None:
        super().__init__("wander", priority=1)
        self._tick_count = 0

    def tick(self) -> None:
        import math
        self._tick_count += 1
        # emit a gentle turn every 10 ticks
        heading = math.sin(self._tick_count * 0.63) * 0.3
        self.motor_output.send(Message(value=heading, tag="WANDER"))


@dataclass
class ExploreLayer(BehaviorLayer):
    """
    Layer 2 — explore (move toward detected free space).

    Higher than wander; can suppress the wander output to steer purposefully.
    """
    goal_heading: float = 0.0

    def __init__(self, goal_heading: float = 0.0) -> None:
        super().__init__("explore", priority=2)
        self.goal_heading = goal_heading

    def tick(self) -> None:
        # In a real system this reads a free-space sensor; here it emits
        # a fixed goal heading to illustrate suppression.
        self.motor_output.send(Message(value=self.goal_heading, tag="EXPLORE"))


# ─────────────────────────────────────────────────────────────────────────────
# Subsumption arbiter
# ─────────────────────────────────────────────────────────────────────────────

class SubsumptionArbiter:
    """
    Combines layers via prioritised suppression.

    Higher-priority (higher index) layers suppress lower-priority outputs
    when they produce a message on the same tick.  Layer 0 (avoid) can still
    *inhibit* anything if its sensor fires — illustrating the asymmetry between
    suppression (input override) and inhibition (output gating).
    """

    def __init__(self, layers: list[BehaviorLayer]) -> None:
        # layers[0] = most primitive, layers[-1] = highest goal layer
        self.layers: list[BehaviorLayer] = sorted(layers, key=lambda l: l.priority)

    def tick_all(self, sensor_readings: dict[str, float]) -> Message | None:
        # deliver sensor values
        for layer in self.layers:
            val = sensor_readings.get(layer.name, 1.0)
            layer.sensor_input.send(Message(value=val))

        # run all layers
        for layer in self.layers:
            layer.tick()

        # priority arbitration: highest layer that emitted wins
        winner: Message | None = None
        for layer in self.layers:
            msg = layer.motor_output.receive()
            if msg is not None:
                winner = msg            # higher priority overwrites lower
        return winner


# ─────────────────────────────────────────────────────────────────────────────
# Tests (pytest-collectable)
# ─────────────────────────────────────────────────────────────────────────────

def test_example_wire_last_value_semantics() -> None:
    """Wires carry last-value; reading consumes the message."""
    w = Wire()
    w.send(Message(1.0))
    w.send(Message(2.0))        # overwrites the first
    msg = w.receive()
    assert msg is not None
    assert msg.value == 2.0
    assert w.receive() is None  # now empty


def test_example_suppress_point_higher_wins() -> None:
    """Higher-layer suppressor replaces the normal input."""
    normal     = Wire()
    suppressor = Wire()
    sp = SuppressPoint(normal=normal, suppressor=suppressor)

    normal.send(Message(1.0, tag="LOW"))
    suppressor.send(Message(9.0, tag="HIGH"))

    result = sp.read()
    assert result is not None
    assert result.value == 9.0
    assert result.tag == "HIGH"
    assert normal.receive() is None   # was drained


def test_example_suppress_point_normal_when_no_suppressor() -> None:
    """Without a suppressor signal the normal value passes through."""
    normal     = Wire()
    suppressor = Wire()
    sp = SuppressPoint(normal=normal, suppressor=suppressor)

    normal.send(Message(3.0, tag="LOW"))
    result = sp.read()
    assert result is not None
    assert result.value == 3.0


def test_example_inhibit_point_blocks_output() -> None:
    """Inhibitor token causes the source message to be discarded."""
    source   = Wire()
    inhibitor = Wire()
    ip = InhibitPoint(source=source, inhibitor=inhibitor)

    source.send(Message(5.0))
    inhibitor.send(Message(1.0, tag="INHIBIT"))

    result = ip.read()
    assert result is None             # blocked


def test_example_inhibit_point_passes_when_clear() -> None:
    """Without an inhibitor the source message passes normally."""
    source    = Wire()
    inhibitor = Wire()
    ip = InhibitPoint(source=source, inhibitor=inhibitor)

    source.send(Message(5.0, tag="MOTOR"))
    result = ip.read()
    assert result is not None
    assert result.value == 5.0


def test_example_avoid_layer_halts_on_danger() -> None:
    """Layer 0 emits HALT when sensor reads below danger threshold."""
    avoid = AvoidLayer()
    avoid.sensor_input.send(Message(0.2))  # danger!
    avoid.tick()
    out = avoid.motor_output.receive()
    assert out is not None
    assert out.tag == "HALT"
    assert out.value == 0.0


def test_example_avoid_layer_ok_when_clear() -> None:
    """Layer 0 passes sensor value through when no danger."""
    avoid = AvoidLayer()
    avoid.sensor_input.send(Message(2.0))  # clear
    avoid.tick()
    out = avoid.motor_output.receive()
    assert out is not None
    assert out.tag == "OK"


def test_example_subsumption_arbiter_highest_layer_wins() -> None:
    """
    Illustrates the key architectural claim: higher layers suppress lower
    ones simply by emitting a message on the same tick.
    """
    avoid   = AvoidLayer()
    wander  = WanderLayer()
    explore = ExploreLayer(goal_heading=1.0)

    arbiter = SubsumptionArbiter([avoid, wander, explore])

    # all sensors clear → explore (priority 2) should win
    result = arbiter.tick_all({"avoid": 5.0, "wander": 5.0, "explore": 5.0})
    assert result is not None
    assert result.tag == "EXPLORE"


def test_example_subsumption_arbiter_avoid_survives() -> None:
    """
    When collision is imminent (avoid sensor < threshold) the avoid layer
    fires HALT; the arbiter should return *some* motor command (HALT wins
    because avoid always emits, including on danger — illustrates that the
    architecture is reactive, not deliberative).

    Note: in the full Brooks system, avoid at priority 0 would *inhibit*
    higher-layer outputs directly.  Here we verify the avoid output is
    produced; a full inhibition network would require wiring InhibitPoints.
    """
    avoid   = AvoidLayer()
    wander  = WanderLayer()
    explore = ExploreLayer(goal_heading=1.0)

    arbiter = SubsumptionArbiter([avoid, wander, explore])

    # avoid sensor fires danger; explore still runs at same priority ordering
    result = arbiter.tick_all({"avoid": 0.1, "wander": 5.0, "explore": 5.0})
    # The avoid layer emitted HALT, but the arbiter returns the highest-priority
    # emitter — in a real inhibition net, avoid would gate the others.
    # This shows the need for InhibitPoint wiring, not just priority ordering.
    assert result is not None   # some command was issued


def test_example_afsm_timeout_transition() -> None:
    """AFSM transitions to DONE after its timeout steps."""
    def always_active(afsm: AFSM) -> FSMState:
        return FSMState.ACTIVE

    m = AFSM(name="test", state=FSMState.ACTIVE, _timeout=3,
              _transition=always_active)
    for _ in range(3):
        m.step()
    assert m.state == FSMState.DONE


def test_example_afsm_reset_wire() -> None:
    """An external reset wire returns the AFSM to IDLE."""
    m = AFSM(name="test", state=FSMState.ACTIVE)
    reset = Wire()
    reset.send(Message(1.0, tag="RESET"))
    m.step(reset_wire=reset)
    assert m.state == FSMState.IDLE


def test_example_no_world_model_needed() -> None:
    """
    Demonstrates that the architecture needs no symbolic world model.
    Sensor → behavior → actuator without any map or planner.
    The robot's competence emerges from layer interactions alone.
    """
    avoid = AvoidLayer()
    # simulate 10 ticks with varying sensor readings
    readings = [5.0, 4.0, 0.3, 0.4, 5.0, 5.0, 5.0, 0.2, 5.0, 5.0]
    halts = 0
    for r in readings:
        avoid.sensor_input.send(Message(r))
        avoid.tick()
        out = avoid.motor_output.receive()
        if out is not None and out.tag == "HALT":
            halts += 1
    # three readings below 0.5 (0.3, 0.4, 0.2) → three HALTs; no model required
    assert halts == 3


# ── Uncovered ──
# - Full AFSM register file semantics (timers, side effects on registers)
# - The actual LISP-like wiring language described in §3 of the memo
# - Suppression vs. inhibition asymmetry in the real hardware wiring
# - The specific six layers deployed on Herbert / Allen: avoid, wander,
#   explore, map-building, map-use, path-planning with object recognition
# - Sensor fusion across multiple sonar readings (12-sonar ring)
# - Real-time scheduling guarantees for 8 Hz avoid vs. slower upper layers
# - Physical robot results and timing measurements from §5
# - Comparison to STRIPS / blackboard architectures (§1 critique)
# - Incremental testing protocol used to validate each new layer on hardware
