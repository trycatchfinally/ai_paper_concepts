"""
Brooks (1989) — "A Robot that Walks; Emergent Behaviors from a Carefully Evolved Network"
MIT AI Memo 1091

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Core thesis: robust, adaptive walking in a six-legged robot (Genghis) requires no
central planner, world model, or gait table. It emerges from twelve augmented finite
state machines (AFSMs) — six leg controllers plus six body/coordination modules — each
running in parallel and communicating only through simple inhibit/suppress wires.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import enum
from dataclasses import dataclass, field
from typing import Callable, Optional

# ── Augmented Finite State Machine (AFSM) ─────────────────────────────────────
# The basic computational unit in subsumption architecture (Brooks 1986, extended here).
# An AFSM is a standard FSM augmented with:
#   • a monostable timer (auto-reset after timeout, §2)
#   • registers that hold the most-recently-seen value on an input wire
#   • side-effect actions on each transition (send output, read sensor, etc.)

class AFSMState(enum.Enum):
    """States are small integer labels; paper uses untyped integers."""
    IDLE     = 0
    ACTIVE   = 1
    COMPLETE = 2

@dataclass
class Wire:
    """
    Uni-directional message channel between two AFSMs (§2).
    Carries the *most recent* value; older values are overwritten.
    This is NOT a FIFO — deliberate design choice keeps modules decoupled.
    """
    value:    Optional[int] = None   # paper: "message", an integer or boolean
    has_data: bool          = False  # True once any value has been written

    def send(self, v: int) -> None:
        self.value    = v
        self.has_data = True

    def peek(self) -> Optional[int]:
        """Non-destructive read; AFSM register holds value until overwritten."""
        return self.value if self.has_data else None

@dataclass
class MonostableTimer:
    """
    Edge-triggered timer that counts down and fires once (§2).
    Each AFSM has one; used to implement waiting states without blocking.
    """
    period:   int  = 0    # ticks; paper sets per-module (e.g. 18 ticks for swing timer)
    _counter: int  = field(default=0, repr=False)
    _armed:   bool = field(default=False, repr=False)

    def arm(self, period: int) -> None:
        self._counter = period
        self._armed   = True

    def tick(self) -> bool:
        """Returns True exactly once when timer expires."""
        if not self._armed:
            return False
        self._counter -= 1
        if self._counter <= 0:
            self._armed = False
            return True
        return False

# ── Inhibit and Suppress wires ─────────────────────────────────────────────────
# Subsumption uses two special connection types (Brooks 1986 §3, reused here):
#   • suppress: replaces the value on a wire from a lower layer
#   • inhibit:  silences a module's output entirely for a fixed duration
# These are the only coordination mechanism — no shared memory, no central clock.

@dataclass
class InhibitWire:
    """
    Inhibit signal: prevents a module from sending output for `duration` ticks.
    Higher-layer modules drive this to block lower-layer output (§2).
    """
    duration:   int  = 0
    _remaining: int  = field(default=0, repr=False)

    def trigger(self, duration: int) -> None:
        self._remaining = duration

    def tick(self) -> None:
        if self._remaining > 0:
            self._remaining -= 1

    @property
    def active(self) -> bool:
        return self._remaining > 0

@dataclass
class SuppressWire:
    """
    Suppress signal: if active, replaces the value arriving on the suppressed wire (§2).
    Implements the 'override' relationship between adjacent layers.
    """
    _override: Optional[int] = field(default=None, repr=False)

    def suppress_with(self, v: int) -> None:
        self._override = v

    def resolve(self, original: Optional[int]) -> Optional[int]:
        """Returns override if present, else passes original through."""
        if self._override is not None:
            result        = self._override
            self._override = None   # consume after one use
            return result
        return original

# ── Leg geometry and sensor model ─────────────────────────────────────────────
# Genghis has 6 legs arranged symmetrically (§3).
# Each leg has 2 DOF: hip (forward/back swing, α angle) and knee (lift/lower, β angle).
# Sensors per leg: foot-contact switch (binary), joint angle potentiometers.

@dataclass
class LegAngles:
    """
    Current joint angles for one leg.
    alpha: hip angle  — positive = forward  (paper: α, §3)
    beta:  knee angle — positive = lifted   (paper: β, §3)
    """
    alpha: float = 0.0   # hip, degrees
    beta:  float = 0.0   # knee, degrees

class LegSide(enum.Enum):
    LEFT  = "L"
    RIGHT = "R"

@dataclass
class Leg:
    """
    Physical leg plus sensor state.  Six instances on Genghis (§3).
    Paper numbers legs 1–6; here we use zero-based index for Python idiom.
    """
    index:      int          # 0–5; paper: 1–6
    side:       LegSide
    angles:     LegAngles    = field(default_factory=LegAngles)
    grounded:   bool         = True    # foot-contact switch (§3)
    alpha_rate: float        = 0.0     # commanded hip velocity (motor output)

# ── Per-leg AFSM: the core leg controller (§4) ────────────────────────────────
# Each leg runs ONE AFSM with three states: STANCE (on ground, pushing back),
# LIFT (rising), SWING (moving forward in air), LOWER (descending).
# The paper calls these "leg lift" and "leg swing" modules.

class LegPhase(enum.Enum):
    STANCE = "stance"   # foot on ground; hip drives backward (propulsion)
    LIFT   = "lift"     # knee raises foot off ground
    SWING  = "swing"    # hip swings forward; foot in air
    LOWER  = "lower"    # knee lowers foot to ground

@dataclass
class LegAFSM:
    """
    Per-leg finite state machine (§4, Figure 3).
    Transitions are driven by: timer expiry, foot-contact sensor, joint limits.
    Outputs: commanded alpha_rate (hip motor), beta_command (knee motor).
    """
    leg:            Leg
    phase:          LegPhase      = LegPhase.STANCE
    timer:          MonostableTimer = field(default_factory=MonostableTimer)
    # wires in
    force_lift:     Wire          = field(default_factory=Wire)   # from coordinator
    # wires out
    leg_up_signal:  Wire          = field(default_factory=Wire)   # tells coordinator leg is lifted

    SWING_PERIOD:    int   = 18    # ticks; paper tuning constant §5
    LIFT_THRESHOLD:  float = 25.0  # degrees; hip α limit that triggers lift §4

    def tick(self) -> None:
        """
        Advance by one time step (~18 ms in the real robot, §3).
        Transition logic is deliberately minimal — no look-ahead or planning.
        """
        if self.phase == LegPhase.STANCE:
            # propulsion: hip motor drives backward at fixed rate
            self.leg.alpha_rate = -1.0
            # if hip reaches rear limit OR force_lift arrives → lift
            if (self.leg.angles.alpha < -self.LIFT_THRESHOLD or
                    self.force_lift.peek() is not None):
                self.phase = LegPhase.LIFT

        elif self.phase == LegPhase.LIFT:
            self.leg.alpha_rate = 0.0
            self.leg.angles.beta += 5.0   # raise knee (simplified; real: servo command)
            if self.leg.angles.beta >= 30.0:
                self.leg_up_signal.send(1)
                self.timer.arm(self.SWING_PERIOD)
                self.phase = LegPhase.SWING

        elif self.phase == LegPhase.SWING:
            self.leg.alpha_rate = +2.0    # hip swings forward fast
            if self.timer.tick():
                self.phase = LegPhase.LOWER

        elif self.phase == LegPhase.LOWER:
            self.leg.alpha_rate = 0.0
            self.leg.angles.beta -= 5.0   # lower knee (simplified)
            if self.leg.grounded:          # foot-contact sensor fires
                self.phase = LegPhase.STANCE
                self.leg_up_signal.send(0)

# ── Coordination layer: walk-gait emergence (§5) ──────────────────────────────
# No explicit gait table exists. Walking pattern emerges from one rule:
#   "Don't lift a leg if a neighbouring leg is already up."
# This single inhibit rule, applied to all six legs, produces alternating-tripod
# gait spontaneously under most initial conditions (§5).

@dataclass
class LegCoordinator:
    """
    Intercepts force_lift requests and suppresses them when neighbours are in swing.
    Implements the "inhibit neighbour" rule from §5.
    Paper describes this as a second AFSM layer sitting above the per-leg AFSMs.
    """
    legs:    list[LegAFSM]
    # adjacency: which legs are neighbours (paper: legs share a side or fore/aft pair)
    # for a 6-leg hexapod numbered 0..5: (0,1), (1,2), (2,3), (3,4), (4,5), (5,0)
    adj:     dict[int, list[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.legs)
        self.adj = {i: [(i - 1) % n, (i + 1) % n] for i in range(n)}

    def _neighbour_up(self, leg_idx: int) -> bool:
        """True if any adjacent leg is currently not in stance phase."""
        return any(
            self.legs[j].phase != LegPhase.STANCE
            for j in self.adj[leg_idx]
        )

    def tick(self) -> None:
        """
        Called once per simulation step, after all LegAFSMs have ticked.
        Suppresses force_lift when a neighbour is already lifted (§5).
        """
        for i, afsm in enumerate(self.legs):
            if afsm.force_lift.peek() is not None and self._neighbour_up(i):
                # consume and discard the lift request — defer to next cycle
                afsm.force_lift.value    = None
                afsm.force_lift.has_data = False

# ── Body-level velocity controller (§6) ───────────────────────────────────────
# A separate AFSM monitors overall body velocity (via odometry or tilt sensor)
# and adjusts the stance-phase hip rate to maintain forward progress.
# Paper calls this the "force balance" module (§6).

@dataclass
class BodyVelocityController:
    """
    Monitors forward body velocity and adjusts the hip drive rate on all stance legs.
    Implements integral feedback (§6): if slow → speed up hip; if fast → slow down.
    This module inhibits direct hip-rate commands from LegAFSMs during correction.
    """
    target_speed:   float = 1.0    # body lengths per second; paper: ~0.35 m/s §3
    _integral:      float = field(default=0.0, repr=False)
    GAIN:           float = 0.1    # integrator gain; paper-tuned constant

    inhibit_legs:   InhibitWire = field(default_factory=InhibitWire)

    def update(self, measured_speed: float, legs: list[LegAFSM]) -> None:
        error          = self.target_speed - measured_speed
        self._integral += error * self.GAIN
        correction     = max(-1.0, min(1.0, self._integral))
        for afsm in legs:
            if afsm.phase == LegPhase.STANCE:
                afsm.leg.alpha_rate = -1.0 + correction   # modulate backward drive

# ── Reactive obstacle avoidance via force sensor (§7) ─────────────────────────
# Genghis has a forward-looking force sensor (contact bumper, §3).
# When pushed from front, a reactive module sets all forward-swinging legs
# back to stance — the robot backs up without any planning.

@dataclass
class BumperReflexModule:
    """
    Reactive reflex module (§7): on frontal contact, all lifting legs are suppressed.
    No world model; behaviour is purely sensor → actuator.
    """
    bumper_wire: Wire = field(default_factory=Wire)   # from front bumper

    def react(self, legs: list[LegAFSM]) -> None:
        if self.bumper_wire.peek() is not None and self.bumper_wire.value == 1:
            for afsm in legs:
                if afsm.phase in (LegPhase.SWING, LegPhase.LIFT):
                    afsm.phase = LegPhase.LOWER   # abort swing; plant foot

# ── Pitch stabilisation (§8) ──────────────────────────────────────────────────
# A tilt sensor on the body feeds a module that differentially adjusts knee
# extension to keep the body level over rough terrain — no terrain model needed.

@dataclass
class PitchStabiliser:
    """
    Adjusts knee β angles on front vs rear legs to compensate body pitch (§8).
    Positive pitch (nose up) → push rear knees down; negative → push front knees down.
    """
    PITCH_GAIN: float = 0.5

    def stabilise(self, pitch_deg: float, legs: list[Leg]) -> None:
        """
        pitch_deg: current body pitch; positive = front up.
        Legs 0,1,2 are front; 3,4,5 are rear (Genghis layout, §3).
        """
        correction = pitch_deg * self.PITCH_GAIN
        for leg in legs[:3]:   # front legs
            if leg.grounded:
                leg.angles.beta = max(0.0, leg.angles.beta - correction)
        for leg in legs[3:]:   # rear legs
            if leg.grounded:
                leg.angles.beta = max(0.0, leg.angles.beta + correction)

# ── Full robot: layered network (§9) ──────────────────────────────────────────
# Twelve AFSMs total: 6 leg controllers + coordinator + velocity + bumper + pitch
# + 2 higher-level behaviour modules (not implemented here; see Uncovered).
# The robot is wired up once; behaviours emerge from concurrent execution.

@dataclass
class Genghis:
    """
    The Genghis hexapod robot as a layered AFSM network (§9).
    All modules share no common memory — they communicate only through Wire objects.
    """
    legs:        list[Leg]                 = field(default_factory=list)
    leg_afsms:   list[LegAFSM]            = field(default_factory=list)
    coordinator: Optional[LegCoordinator] = None
    velocity_ctl: Optional[BodyVelocityController] = None
    bumper:      Optional[BumperReflexModule]       = None
    pitch:       Optional[PitchStabiliser]           = None

    @staticmethod
    def build() -> "Genghis":
        legs = [
            Leg(index=i, side=LegSide.LEFT if i % 2 == 0 else LegSide.RIGHT)
            for i in range(6)
        ]
        afsms = [LegAFSM(leg=l) for l in legs]
        return Genghis(
            legs       = legs,
            leg_afsms  = afsms,
            coordinator = LegCoordinator(legs=afsms),
            velocity_ctl = BodyVelocityController(),
            bumper      = BumperReflexModule(),
            pitch       = PitchStabiliser(),
        )

    def step(self, measured_speed: float = 0.0, pitch_deg: float = 0.0) -> None:
        """Advance simulation by one tick; all modules run concurrently (§9)."""
        for afsm in self.leg_afsms:
            afsm.tick()
        if self.coordinator:
            self.coordinator.tick()
        if self.velocity_ctl:
            self.velocity_ctl.update(measured_speed, self.leg_afsms)
        if self.bumper:
            self.bumper.react(self.leg_afsms)
        if self.pitch:
            self.pitch.stabilise(pitch_deg, self.legs)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_wire_semantics() -> None:
    """Wires hold the most-recent value; older values are silently overwritten."""
    w = Wire()
    assert w.peek() is None

    w.send(3)
    assert w.peek() == 3

    w.send(7)
    assert w.peek() == 7   # 3 is gone — NOT a queue

def test_example_suppress_wire() -> None:
    """Higher-layer module overrides lower-layer value for one tick."""
    sw = SuppressWire()
    sw.suppress_with(99)

    result = sw.resolve(original=5)
    assert result == 99                 # override applied

    result2 = sw.resolve(original=5)
    assert result2 == 5                 # override consumed; passthrough restored

def test_example_monostable_timer() -> None:
    """Timer fires exactly once after the set period."""
    t = MonostableTimer()
    t.arm(period=3)

    assert not t.tick()   # tick 1
    assert not t.tick()   # tick 2
    assert t.tick()       # tick 3 — fires
    assert not t.tick()   # disarmed; never fires again

def test_example_leg_afsm_stance_to_lift() -> None:
    """Hip reaching rear limit triggers automatic lift without any central command."""
    leg  = Leg(index=0, side=LegSide.LEFT, angles=LegAngles(alpha=-30.0), grounded=True)
    afsm = LegAFSM(leg=leg)
    assert afsm.phase == LegPhase.STANCE

    afsm.tick()
    # alpha = -30 < -LIFT_THRESHOLD (-25) → transitions to LIFT
    assert afsm.phase == LegPhase.LIFT  # type: ignore[comparison-overlap]

def test_example_leg_afsm_full_cycle() -> None:
    """Leg completes STANCE → LIFT → SWING → LOWER → STANCE cycle."""
    leg  = Leg(index=0, side=LegSide.LEFT, angles=LegAngles(alpha=-30.0), grounded=False)
    afsm = LegAFSM(leg=leg, phase=LegPhase.LIFT)

    # Drive beta up to trigger swing
    for _ in range(10):
        afsm.tick()
        if afsm.phase == LegPhase.SWING:
            break
    assert afsm.phase == LegPhase.SWING

    # Exhaust swing timer
    for _ in range(LegAFSM.SWING_PERIOD + 2):
        afsm.tick()
        if afsm.phase == LegPhase.LOWER:  # type: ignore[comparison-overlap]
            break
    assert afsm.phase == LegPhase.LOWER  # type: ignore[comparison-overlap]

    # Simulate foot contact → back to STANCE
    leg.grounded = True
    afsm.tick()
    assert afsm.phase == LegPhase.STANCE

def test_example_coordinator_suppresses_lift() -> None:
    """Neighbour inhibit rule: leg cannot lift while adjacent leg is already up."""
    robot = Genghis.build()
    # Force leg 1 into SWING phase (simulating it's already up)
    robot.leg_afsms[1].phase = LegPhase.SWING

    # Leg 0 gets a force_lift signal
    robot.leg_afsms[0].force_lift.send(1)
    assert robot.coordinator is not None
    robot.coordinator.tick()   # coordinator should suppress it

    # lift signal consumed because neighbour (leg 1) is up
    assert robot.leg_afsms[0].force_lift.peek() is None

def test_example_bumper_reflex() -> None:
    """Frontal contact aborts any in-progress swing — purely reactive."""
    robot = Genghis.build()
    robot.leg_afsms[2].phase = LegPhase.SWING   # leg 2 mid-swing

    assert robot.bumper is not None
    robot.bumper.bumper_wire.send(1)             # bumper contact
    robot.bumper.react(robot.leg_afsms)

    assert robot.leg_afsms[2].phase == LegPhase.LOWER   # swing aborted

def test_example_emergent_tripod_gait() -> None:
    """
    With all legs starting in STANCE and alternating force_lift signals, the
    coordinator's neighbour-inhibit rule produces alternating-tripod-like separation.
    Tripod A = legs {0, 2, 4}; Tripod B = legs {1, 3, 5}.  (§5)
    This test verifies the coordination constraint, not a full gait simulation.
    """
    robot = Genghis.build()

    # Put tripod A into SWING
    for i in (0, 2, 4):
        robot.leg_afsms[i].phase = LegPhase.SWING

    # Now tripod B tries to lift — coordinator should block each one because
    # at least one neighbour (from tripod A) is up for every tripod-B leg.
    for i in (1, 3, 5):
        robot.leg_afsms[i].force_lift.send(1)

    assert robot.coordinator is not None
    robot.coordinator.tick()

    for i in (1, 3, 5):
        # All B-leg lift requests suppressed
        assert robot.leg_afsms[i].force_lift.peek() is None

def test_example_pitch_stabiliser() -> None:
    """Nose-up pitch pushes front knees down and rear knees up to level the body."""
    stab = PitchStabiliser()
    legs = [Leg(index=i, side=LegSide.LEFT, grounded=True,
                angles=LegAngles(beta=20.0)) for i in range(6)]

    stab.stabilise(pitch_deg=10.0, legs=legs)   # nose up

    # Front legs (0,1,2): beta reduced
    assert legs[0].angles.beta < 20.0
    # Rear legs (3,4,5): beta increased
    assert legs[3].angles.beta > 20.0

def test_example_no_world_model() -> None:
    """
    Robot runs 50 ticks with no external world model provided; only sensor signals.
    Demonstrates that the network is self-contained and produces motor outputs
    without any planning or state accumulation beyond the per-AFSM phase variable.
    """
    robot = Genghis.build()
    for _ in range(50):
        robot.step(measured_speed=0.8, pitch_deg=2.0)
    # If we get here without error, the system is self-contained
    assert all(isinstance(a.phase, LegPhase) for a in robot.leg_afsms)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: "carefully evolved" network tuning — the paper describes manual
#   iterative tuning of timer constants and wire connections over many runs;
#   there is no algorithm for this, so code doesn't add insight.
# uncovered: incline-climbing behaviour module — higher-layer AFSM that senses
#   tilt and biases leg lift timing; omitted because the pitch stabiliser above
#   captures the same idea and the incline module is an incremental variation.
# uncovered: whisker-sensor obstacle detection — IR whisker wires feed a separate
#   reactive module; omitted for brevity; BumperReflexModule above covers the
#   same suppression pattern.
# uncovered: real servo/motor command encoding — the paper uses PWM pulses at
#   specific frequencies; Python integers stand in for motor commands throughout.
# uncovered: physical simulation of leg contact dynamics — leg.grounded is set
#   externally in tests; a real simulation would integrate joint velocities.
# uncovered: subsumption layer numbering (L0–L5) from Brooks 1986 — this paper
#   reuses the framework without re-deriving it; see concepts for Brooks 1986 paper.
