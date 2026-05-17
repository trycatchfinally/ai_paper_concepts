"""
Sparavigna (2011) — "Water, air and fire at work in Hero's machines"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# ── Fluid / pressure fundamentals ────────────────────────────────────────────

class Fluid(Enum):
    WATER      = "water"
    STEAM      = "steam"
    AIR        = "air"
    QUICKSILVER = "quicksilver"   # paper: Hero suggests mercury for "a better result" (temple door device)


@dataclass
class Vessel:
    """A sealed container that can hold fluid under pressure."""
    fluid: Fluid
    fill_fraction: float          # 0.0–1.0; paper: globe "filled to one half" with water
    pressure_pa: float = 101_325  # ambient by default; increases when heated

    def is_pressurized(self) -> bool:
        return self.pressure_pa > 101_325


# ── Aeolipile (reaction steam turbine) ───────────────────────────────────────
# Paper section: "Place a cauldron over a fire: a ball shall revolving on a pivot"

@dataclass
class BentPipe:
    """A curved exhaust nozzle attached at the equator of the aeolipile sphere."""
    direction: str    # "clockwise" or "counterclockwise"; paper: pipes "bent in opposite directions"
    open: bool = True


@dataclass
class Aeolipile:
    """
    Hero's reaction turbine: a hollow sphere that rotates about a pivot axis.
    Steam enters via a tube from a heated cauldron; reaction force from two
    opposing bent exhaust nozzles causes rotation.  Paper: "Hero Engine".
    """
    sphere_hollow: bool = True      # paper: sphere is hollow to hold steam
    nozzles: list[BentPipe] = field(default_factory=lambda: [
        BentPipe("clockwise"),
        BentPipe("counterclockwise"),  # paper: nozzles at opposite ends of a diameter, bent oppositely
    ])
    pivot_axis: str = "antipodal"   # paper: axis passes through "antipodal points"
    cauldron: Vessel = field(default_factory=lambda: Vessel(Fluid.WATER, 0.5))

    def angular_velocity(self) -> float:
        """Reaction force ~ exhaust mass flow; simplified stub."""
        if not self.cauldron.is_pressurized():
            return 0.0
        return 1.0   # placeholder; real value depends on steam pressure & nozzle geometry


# ── Bernoulli levitation device ───────────────────────────────────────────────
# Paper section: "A jet of steam supporting a sphere"

@dataclass
class BernoulliLevitator:
    """
    A hollow hemisphere above a steam tube; a lightweight ball placed inside
    is lifted by the upward steam flow — drag balances gravity.
    The paper also mentions the Magnus Effect for off-axis perturbations,
    but does not quantify it.
    """
    hemisphere_open_top: bool = True    # paper: "hollow hemisphere" open to receive ball
    ball_mass_g: float = 1.0            # paper: "light ball"
    steam_flow: Vessel = field(default_factory=lambda: Vessel(Fluid.STEAM, 0.0, 200_000))

    def ball_floats(self) -> bool:
        """Ball floats when aerodynamic drag >= gravitational force."""
        drag_force   = self.steam_flow.pressure_pa * 0.0001   # stub; proportional to flow
        gravity_force = self.ball_mass_g * 9.81 / 1000
        return drag_force >= gravity_force


# ── Temple door automaton — feedback control via siphon and counterweight ─────
# Paper section: "Temple doors opened by fire on an altar"

@dataclass
class HingeChainSystem:
    """
    Door hinge with two chain circuits:
      • chain_open  — connects hinge to a suspended vessel; filling vessel opens doors
      • chain_close — connects hinge (wound opposite) to a leaden counterweight; weight closes doors
    Paper: chains wound "in opposite direction to the former".
    """
    door_open: bool = False
    vessel_full: bool = False  # True when water has been driven from globe into suspended vessel

    def update(self, vessel_full: bool) -> None:
        self.vessel_full = vessel_full
        self.door_open   = vessel_full   # vessel weight tightens chain_open → doors open


@dataclass
class TempleDoorMechanism:
    """
    Full feedback automaton described in Pneumatica.

    Causal chain:
      fire lit → altar pressure rises → globe pressure rises
      → water driven through siphon into suspended vessel
      → vessel descends → doors open

    Causal chain (reverse):
      fire extinguished → pressure drops → water flows back through siphon
      → vessel lightens → counterweight preponderates → doors close

    Paper: Hero suggests quicksilver instead of water for improved response.
    """
    globe: Vessel = field(default_factory=lambda: Vessel(Fluid.WATER, 0.5))
    # paper: siphon "outer leg ends into the suspended vessel"
    siphon_outer_leg_to_vessel: bool = True
    suspended_vessel: Vessel = field(default_factory=lambda: Vessel(Fluid.WATER, 0.0))
    counterweight_lead: float = 1.0        # paper: "leaden weight" that closes doors when vessel empties
    hinge_system: HingeChainSystem = field(default_factory=HingeChainSystem)
    working_fluid: Fluid = Fluid.WATER     # paper: Hero tested WATER and QUICKSILVER

    def light_fire(self) -> None:
        """Simulate altar fire being lit; raises globe pressure, drives fluid to vessel."""
        self.globe.pressure_pa = 150_000           # heat increases air pressure in altar/globe
        self.suspended_vessel.fill_fraction = 0.5  # water driven from globe through siphon
        self.hinge_system.update(vessel_full=True)

    def extinguish_fire(self) -> None:
        """Simulate altar fire going out; pressure drops, water returns, doors close."""
        self.globe.pressure_pa = 101_325           # pressure normalises
        self.suspended_vessel.fill_fraction = 0.0  # water flows back via siphon
        self.hinge_system.update(vessel_full=False)

    def doors_open(self) -> bool:
        return self.hinge_system.door_open


# ── Feedback-control abstraction ──────────────────────────────────────────────

@dataclass
class FeedbackLoop:
    """
    Generalised structure common to several Hero devices.
    Paper: "many of the devices he is describing are incorporating some sorts of
    feedback control systems."

    sensor    — detects a physical state (fire/no-fire, pressure, fluid level)
    actuator  — produces a mechanical output (rotation, door open/close)
    restoring — the mechanism that reverses the actuator when the signal vanishes
    """
    sensor_signal: bool = False
    actuator_state: str = "off"
    restoring_mechanism: str = ""  # e.g. "counterweight", "siphon backflow", "gravity"

    def step(self, signal: bool) -> str:
        self.sensor_signal = signal
        self.actuator_state = "active" if signal else "restored"
        return self.actuator_state


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_aeolipile_rotates_when_heated() -> None:
    # illustrates: heated cauldron → steam pressure → reaction-turbine rotation
    engine = Aeolipile()
    engine.cauldron.pressure_pa = 200_000   # simulate heating
    assert engine.angular_velocity() > 0.0


def test_example_bernoulli_levitation() -> None:
    # illustrates: upward steam flow balances gravity on a light ball
    device = BernoulliLevitator(ball_mass_g=0.5)
    assert device.ball_floats()


def test_example_temple_doors_open_on_fire() -> None:
    # illustrates: fire → pressure → siphon → vessel descent → doors open
    temple = TempleDoorMechanism()
    assert not temple.doors_open()
    temple.light_fire()
    assert temple.doors_open()


def test_example_temple_doors_close_on_extinguish() -> None:
    # illustrates: counterweight restores doors when pressure drops
    temple = TempleDoorMechanism()
    temple.light_fire()
    temple.extinguish_fire()
    assert not temple.doors_open()


def test_example_feedback_loop_abstraction() -> None:
    # illustrates: generalised sensor→actuator→restore structure shared by Hero's devices
    loop = FeedbackLoop(restoring_mechanism="counterweight")
    assert loop.step(True)  == "active"
    assert loop.step(False) == "restored"


def test_example_quicksilver_variant() -> None:
    # illustrates: Hero's suggestion to substitute quicksilver for water
    # "for a better result" — higher density fluid improves response (paper, temple-door section)
    temple = TempleDoorMechanism(working_fluid=Fluid.QUICKSILVER)
    temple.light_fire()
    assert temple.doors_open()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Magnus Effect — paper mentions it but does not model it; mathematical
#            treatment would require fluid dynamics beyond the paper's scope
# uncovered: Heron's Shortest Path principle (optics) — not part of the pneumatic devices;
#            historical context only
# uncovered: Hero's square-root iteration — biographical background; separate topic
# uncovered: full catalogue of Pneumatica devices — paper summarises three; others are
#            noted but not described in enough detail to model here
# uncovered: Hellenistic knowledge-transmission argument (Russo) — historiographical
#            claim, not a device; code would not add insight
