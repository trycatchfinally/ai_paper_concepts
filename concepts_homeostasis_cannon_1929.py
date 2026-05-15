"""
Cannon (1929) — "Organization for Physiological Homeostasis"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable

# ── Core concept: the open system with an internal environment ────────────────

@dataclass
class InternalEnvironment:
    """
    Paper: "milieu intérieur" (Claude Bernard, 1878) — the fluid matrix of blood
    and lymph in which living cells exist.  Cannon builds on Bernard's claim:
    "It is the fixity of the milieu intérieur which is the condition of free and
    independent life."
    """
    glucose_mgm_pct:    float = 100.0   # normal ~100 mg%; hypoglycaemia below ~70
    water_fraction:     float = 0.60    # body-water as fraction of body mass
    sodium_chloride_pct: float = 0.45   # plasma NaCl%; toxic symptoms if far from this
    calcium_mgm_pct:    float = 10.0    # normal ~10 mg%; convulsions if halved
    temperature_c:      float = 37.0    # normal range 36.3–37.3 °C
    ph:                 float = 7.4     # arterial blood; coma near 6.95, tetany above 7.7
    oxygen_fraction:    float = 0.21    # dissolved O₂ fraction (schematic)


@dataclass
class HomeostaticBand:
    """
    Each regulated variable has a narrow band of tolerated variation.
    Cannon's paper tabulates the upper and lower limits for each factor
    in the "Classification of Homeostatic Conditions" section.
    """
    variable:    str
    lower_limit: float      # below this → pathological response
    upper_limit: float      # above this → pathological response or overflow
    unit:        str = ""

    def is_within_limits(self, value: float) -> bool:
        return self.lower_limit <= value <= self.upper_limit


# ── Homeostatic bands from Cannon's survey ────────────────────────────────────

HOMEOSTATIC_BANDS: list[HomeostaticBand] = [
    HomeostaticBand("glucose",       45.0,  180.0, "mg%"),    # below → convulsions; above → renal loss
    HomeostaticBand("calcium",        5.0,   20.0, "mg%"),    # half-normal → tetany; double → death
    HomeostaticBand("temperature",   24.0,   42.0, "°C"),     # above 42–43 → protein coagulation in nerves
    HomeostaticBand("ph",             6.95,   7.7, "pH"),     # below → acidotic coma; above → tetany
]


# ── Homeostasis: the concept ──────────────────────────────────────────────────

def is_homeostatic(value: float, band: HomeostaticBand) -> bool:
    """
    The simplest test Cannon implies: is the variable within its narrow limits?
    Paper: "Such disturbances are normally kept within narrow limits, because
    automatic adjustments within the system are brought into action."
    "Homeo" (homoio = 'like' / 'similar') admits variation; not rigid 'homo' sameness.
    """
    return band.is_within_limits(value)


# ── Two broad regulatory strategies ──────────────────────────────────────────

# Paper distinguishes "homeostasis of supplies" vs. "homeostasis of processes"

@dataclass
class SupplyBuffer:
    """
    Homeostasis of SUPPLIES — regulating stored material.
    Two sub-modes from the paper:
      - storage by inundation (loose connective tissue acting as a bog)
      - storage by segregation (material locked in cells / fixed structures)
    """
    name:     str
    reserves: float    # current stored amount (arbitrary units)
    capacity: float    # maximum reservoir capacity

    # paper analogy: "a bog or swamp into which water soaks when supply is bountiful
    # and from which water seeps back when supply is meager" (inundation mode)
    def absorb(self, surplus: float) -> float:
        """Accept surplus up to capacity; return any overflow (handled by kidney/liver)."""
        space    = self.capacity - self.reserves
        absorbed = min(surplus, space)
        self.reserves += absorbed
        return surplus - absorbed   # overflow

    def release(self, deficit: float) -> float:
        """Release stored material to cover a deficit."""
        released       = min(deficit, self.reserves)
        self.reserves -= released
        return released


CorrectiveFn = Callable[[float, float], float]   # (current_value, setpoint) → correction

@dataclass
class ProcessRegulator:
    """
    Homeostasis of PROCESSES — regulating ongoing physiological reactions
    (e.g., heart rate, respiratory rate, renal excretion).
    The regulator receives an error signal and applies a corrective action.
    Cannon notes: "agencies are automatically called into service which act to
    bring back toward the mean position the disturbed state."
    """
    name:      str
    setpoint:  float
    corrective: CorrectiveFn    # domain-specific correction function

    def error(self, current: float) -> float:
        return current - self.setpoint   # positive → above setpoint; negative → below

    def correct(self, current: float) -> float:
        return self.corrective(current, self.setpoint)


# ── The open-system definition of homeostasis ─────────────────────────────────

@dataclass
class OpenSystem:
    """
    Paper's formal definition: "The highly developed living being is an open
    system having many relations to its surroundings — in the respiratory and
    alimentary tracts and through surface receptors, neuromuscular organs and
    bony levers."
    Contrast with Henderson's closed-system blood chemistry analysis, which
    Cannon explicitly distinguishes from the physiological (coordinated organ-level)
    regulation that homeostasis names.
    """
    internal_env:   InternalEnvironment = field(default_factory=InternalEnvironment)
    supply_buffers: list[SupplyBuffer]  = field(default_factory=list)
    regulators:     list[ProcessRegulator] = field(default_factory=list)
    # "open" = exchanges with surroundings (inputs: food, O₂, stimuli; outputs: heat, waste)
    open_to_environment: bool = True


# ── Richet / Pfluger / Fredericq pre-history ─────────────────────────────────

def disturbing_influence_triggers_compensation(
    disturbance: float,
    compensatory_gain: float,
) -> float:
    """
    Fredericq (1885) quoted by Cannon: "each disturbing influence induces by itself
    the calling forth of compensatory activity to neutralize or repair the disturbance."
    Pfluger (1877): "The cause of every need of a living being is also the cause of the
    satisfaction of the need."
    Here: compensation is proportional to the disturbance (schematic).
    """
    return -compensatory_gain * disturbance   # negative = opposing sign


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_glucose_band() -> None:
    # illustrates the glucose homeostatic band from Cannon's table
    band = HomeostaticBand("glucose", 45.0, 180.0, "mg%")
    assert is_homeostatic(100.0, band)   # normal
    assert not is_homeostatic(40.0, band)  # hypoglycaemic convulsions
    assert not is_homeostatic(190.0, band) # renal overflow


def test_example_supply_buffer() -> None:
    # illustrates inundation storage — glycogen in liver as a glucose bog
    liver = SupplyBuffer("liver_glycogen", reserves=50.0, capacity=100.0)
    overflow = liver.absorb(70.0)   # 70 in, only 50 space → 20 overflow
    assert overflow == 20.0
    released = liver.release(30.0)
    assert released == 30.0


def test_example_compensatory_correction() -> None:
    # illustrates Pfluger/Fredericq: disturbance triggers equal-and-opposite response
    correction = disturbing_influence_triggers_compensation(
        disturbance=10.0, compensatory_gain=1.0
    )
    assert correction == -10.0   # correction exactly cancels disturbance


def test_example_open_system() -> None:
    # an open system can contain multiple supply buffers and process regulators
    import math
    sys = OpenSystem()
    sys.supply_buffers.append(SupplyBuffer("glucose_store", 50.0, 100.0))
    sys.regulators.append(
        ProcessRegulator(
            "heart_rate", setpoint=70.0,
            corrective=lambda cur, sp: math.copysign(1.0, sp - cur) * abs(sp - cur) * 0.1,
        )
    )
    assert sys.open_to_environment is True
    err = sys.regulators[0].error(80.0)
    assert err == 10.0  # heart beating too fast


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: detailed organ-by-organ survey (adrenal, spleen, kidney roles) — prose catalogue, no algorithmic structure
# uncovered: Henderson's blood chemistry equilibrium model — closed-system physics, not the paper's main contribution
# uncovered: evolutionary argument (higher organisms → more perfect regulatory agencies) — qualitative, not codeable
# uncovered: osmotic pressure interdependencies among water/salts/proteins — requires systems-of-equations treatment beyond paper scope
