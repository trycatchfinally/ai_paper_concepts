"""
Walter (1950) — "An Imitation of Life"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

# ── Machina speculatrix: the two-element artificial animal ────────────────────
#
# Paper: "We have given them the mock-biological name Machina speculatrix, because
# they illustrate particularly the exploratory, speculative behaviour that is so
# characteristic of most animals."
# Elmer and Elsie (Electro-Mechanical Robots, Light-Sensitive, with Internal and
# External stability) are the first instances of the genus Testudo (tortoise).

class DriveMode(Enum):
    EXPLORE   = auto()  # no adequate light stimulus → cycloidal scan
    TROPISM   = auto()  # moderate light → positive tropism, steer toward source
    AVOIDANCE = auto()  # bright light → reverse polarity, steer away
    OBSTACLE  = auto()  # shell contact → multivibrator gait (butt/withdraw/sidestep)
    CHARGING  = auto()  # battery low + kennel light threshold drops → navigate home


@dataclass
class SensorReading:
    """
    Paper: two sensory organs — a photocell ("eye") and a touch contact on the shell.
    The photocell's amplification changes with battery level, making the creature
    more sensitive when its batteries run low.
    """
    light_intensity:  float   # arbitrary units; threshold for avoidance ~6 inches of flashlight
    touch_contact:    bool    # True = shell has hit an obstacle


@dataclass
class BatteryState:
    """
    Paper: the kennel (home base) contains a charger and a 20-watt lamp.
    When the battery runs down:
      1. First effect: amplifier sensitivity increases → attraction felt from farther.
      2. Then sensitivity falls below avoidance threshold → tortoise can finally enter kennel.
    """
    charge:          float = 1.0   # 0.0 = empty, 1.0 = full
    charging:        bool  = False

    @property
    def avoidance_threshold(self) -> float:
        """
        Effective avoidance threshold decreases as battery drains.
        Fully charged → threshold high (bright light repels).
        Very low charge → threshold falls → kennel light no longer repels.
        """
        return self.charge   # schematic: threshold scales with charge

    @property
    def sensitivity_boost(self) -> float:
        """
        Paper: first stage of depletion enhances amplifier sensitivity.
        After that, sensitivity falls.  Model as an inverted-U over charge.
        """
        # peaks at ~50% charge, falls off toward zero and toward full
        return 4.0 * self.charge * (1.0 - self.charge)


@dataclass
class TortoiseState:
    """
    Complete state of one Machina speculatrix unit.
    Paper: "Instead of the 10,000 million cells of our brains, Elmer and Elsie
    contain but two functional elements: two miniature radio tubes, two sense organs,
    one for light and one for touch, and two effectors."
    """
    x:           float = 0.0     # position (arbitrary)
    y:           float = 0.0
    heading:     float = 0.0     # radians; steering direction
    scan_phase:  float = 0.0     # cycloidal scan phase; advances each step
    drive:       DriveMode = DriveMode.EXPLORE
    battery:     BatteryState = field(default_factory=BatteryState)
    # indicator light: on when steering motor is OFF (used in mirror/self-recognition test)
    indicator_on: bool = True


# ── Two-tube amplifier logic ──────────────────────────────────────────────────
#
# Tube 1: inverts signal effect at high intensity (avoidance relay).
# Tube 2: amplifies the light signal with absolute level preserved for moderate stimuli.
# Together they implement a threshold-with-reversal: tropism → avoidance.

def classify_light_response(
    intensity: float,
    battery:   BatteryState,
) -> DriveMode:
    """
    Paper: "If the light is very weak, only a change of illumination is transmitted …
    A slightly stronger signal is amplified without loss of its absolute level …
    when the brilliance exceeds a certain value … the signal becomes strong enough
    to operate a relay in the first tube, which has the reverse effect."
    avoidance threshold falls as battery drains (creature can enter kennel when hungry).
    """
    boosted_intensity = intensity * (1.0 + battery.sensitivity_boost)
    if boosted_intensity < 0.1:
        return DriveMode.EXPLORE
    if boosted_intensity < battery.avoidance_threshold:
        return DriveMode.TROPISM
    return DriveMode.AVOIDANCE


def update_drive(state: TortoiseState, reading: SensorReading) -> DriveMode:
    """
    Combines light and touch sensing into a drive mode.
    Touch contact overrides light response (multivibrator gait for ~1 second
    after obstacle; paper: "short memory of frustration").
    """
    if reading.touch_contact:
        return DriveMode.OBSTACLE
    return classify_light_response(reading.light_intensity, state.battery)


# ── Combinatorial richness: six dynamic modes from two elements ───────────────

def count_two_element_modes(n_elements: int = 2) -> int:
    """
    Paper: "two elements … can exist in six modes; if one is called A and the other B,
    we can distinguish A, B, A+B, A→B, B→A, A⇌B as possible dynamic forms."
    For n elements the number of ordered modes grows factorially; the paper notes
    that six elements would provide a new pattern every tenth of a second for 280 years.
    """
    # 2 elements → 6 modes; formula: 2*(2^n - 1) directed subsets + pairs
    # simplified: n=2 → A, B, A+B, A→B, B→A, A⇌B = 6
    if n_elements == 2:
        return 6
    # for larger n, count directed pair relations + individual + all
    # (schematic approximation; paper doesn't give a closed form)
    directed_pairs = n_elements * (n_elements - 1)
    individual     = n_elements
    all_together   = 1
    return directed_pairs + individual + all_together


# ── Mirror / self-recognition oscillation ────────────────────────────────────

@dataclass
class MirrorInteraction:
    """
    Paper: when the photocell sees the indicator light reflected in a mirror,
    the creature flickers: seeing the light switches the indicator OFF; darkness
    switches it ON → oscillation.
    "Were it an animal a biologist would be justified in attributing to it a
    capacity for self-recognition."
    """
    tortoise:        TortoiseState
    sees_own_light:  bool = False

    def step(self) -> None:
        """
        Seeing the indicator → steer toward it → indicator switches off.
        Indicator off → no light → indicator switches back on.
        This produces a flicker oscillation at the machine's latency timescale.
        """
        if self.sees_own_light and self.tortoise.indicator_on:
            # light visible → switch off
            self.tortoise.indicator_on = False
        elif not self.tortoise.indicator_on:
            # darkness → switch back on
            self.tortoise.indicator_on = True


# ── Two-tortoise interaction ──────────────────────────────────────────────────

@dataclass
class TortoiseEncounter:
    """
    Paper: "Two creatures of this type meeting face to face are affected in a
    similar but again distinctive manner.  Each, attracted by the light the other
    carries, extinguishes its own source of attraction, so the two systems become
    involved in a mutual oscillation, leading finally to a stately retreat."
    """
    a: TortoiseState
    b: TortoiseState
    face_to_face: bool = True

    def interact(self) -> None:
        """
        If face-to-face: each sees the other's indicator and turns its own off;
        mutual extinguishing → both retreat.
        If side/rear approach: treat each other as obstacles.
        """
        if self.face_to_face:
            # each attracted by other's light → switch own off → mutual oscillation
            self.a.indicator_on = not self.b.indicator_on
            self.b.indicator_on = not self.a.indicator_on
            # net result: both eventually retreat
            self.a.drive = DriveMode.AVOIDANCE
            self.b.drive = DriveMode.AVOIDANCE
        else:
            # side/rear: treat as obstacle
            self.a.drive = DriveMode.OBSTACLE
            self.b.drive = DriveMode.OBSTACLE


# ── Battery-seeking homeostasis (Cannon connection) ──────────────────────────

def needs_charging(battery: BatteryState, threshold: float = 0.2) -> bool:
    """
    Paper explicitly invokes Cannon's homeostasis: "The term 'homeostasis' was coined
    by … Walter B. Cannon to describe the many delicate biological mechanisms which
    detect slight changes … and compensate for them."
    The tortoise's kennel-seeking when batteries deplete is a physical instantiation
    of homeostasis — internal state drives behaviour to restore a setpoint.
    """
    return battery.charge < threshold


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_explore_in_dark() -> None:
    # no light → explore mode
    battery = BatteryState(charge=1.0)
    mode = classify_light_response(0.0, battery)
    assert mode == DriveMode.EXPLORE


def test_example_tropism_moderate_light() -> None:
    # moderate light → positive tropism
    battery = BatteryState(charge=1.0)
    mode = classify_light_response(0.5, battery)
    assert mode == DriveMode.TROPISM


def test_example_avoidance_bright_light() -> None:
    # bright light exceeds threshold → avoidance
    battery = BatteryState(charge=1.0)
    mode = classify_light_response(1.5, battery)
    assert mode == DriveMode.AVOIDANCE


def test_example_touch_overrides_light() -> None:
    # obstacle touch overrides light response
    state   = TortoiseState()
    reading = SensorReading(light_intensity=0.5, touch_contact=True)
    mode    = update_drive(state, reading)
    assert mode == DriveMode.OBSTACLE


def test_example_battery_low_lowers_threshold() -> None:
    # paper: as charge depletes, avoidance_threshold drops toward 0, so a light that
    # was repellent at full charge can become merely attractive (or even undetected)
    # when the battery is nearly empty.
    # At full charge: avoidance_threshold=1.0, sensitivity_boost≈0 → moderate light stays in TROPISM
    full_bat  = BatteryState(charge=1.0)
    # intensity=0.5, boost=0 → boosted=0.5 < threshold=1.0 → TROPISM
    assert classify_light_response(0.5, full_bat) == DriveMode.TROPISM
    # At mid-charge: sensitivity_boost peaks → very faint light gets boosted into TROPISM
    mid_bat = BatteryState(charge=0.5)
    # intensity=0.05, boost=4*0.5*0.5=1.0 → boosted=0.1, threshold=0.5 → TROPISM
    assert classify_light_response(0.05, mid_bat) == DriveMode.TROPISM
    # Contrast: same faint light with full battery → below explore floor → EXPLORE
    # intensity=0.05, boost=0 → boosted=0.05 < 0.1 → EXPLORE
    assert classify_light_response(0.05, full_bat) == DriveMode.EXPLORE


def test_example_two_element_modes() -> None:
    # paper claims 2 elements → 6 dynamic modes
    assert count_two_element_modes(2) == 6


def test_example_mirror_flicker() -> None:
    # mirror oscillation: indicator toggles each step
    tortoise = TortoiseState(indicator_on=True)
    interaction = MirrorInteraction(tortoise=tortoise, sees_own_light=True)
    interaction.step()
    assert not tortoise.indicator_on   # light switched off after seeing it
    interaction.step()
    assert tortoise.indicator_on       # darkness switches it back on


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: cycloidal path geometry — requires 2D simulation of concurrent crawl + scan rotation
# uncovered: memory circuit / conditioned-reflex extension — only briefly mentioned as future work in the paper
# uncovered: conflict neurosis in higher models — qualitative observation, not formalised
# uncovered: alpha-rhythm analogy (scanning synchronisation) — speculative biological parallel, no algorithm
# uncovered: Ashby's homeostat comparison — described discursively; separate paper would be needed
