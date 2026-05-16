"""
Mead (1990) — "Neuromorphic Electronic Systems"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Callable


# ── Core philosophy: two technologies ─────────────────────────────────────────

@dataclass
class EnergyComparison:
    """Energy cost per operation for different computing substrates (§Two Technologies).

    paper: digital chips cost ~10^-7 J/op; nervous system costs ~10^-6 J/op;
    ultimate silicon ~10^-9 J/op; current silicon still ~10^4× less efficient
    than biology (after accounting for ~100× from local algorithms and ~100×
    from analog physics).
    """
    substrate:          str
    joules_per_op:      float    # energy per elementary operation

    @classmethod
    def digital_chip_1990(cls) -> EnergyComparison:
        return cls("digital chip (1990)", 1e-7)

    @classmethod
    def biological_synapse(cls) -> EnergyComparison:
        return cls("biological synapse", 1e-6)   # paper: 10^-6 J/op, whole brain ~10 W

    @classmethod
    def neuromorphic_retina_chip(cls) -> EnergyComparison:
        """Adaptive analog chip described in §Neural Silicon."""
        return cls("neuromorphic retina (1990)", 1e-11)

    def advantage_over(self, other: EnergyComparison) -> float:
        """How many times more energy-efficient is self vs other (higher = better)."""
        return other.joules_per_op / self.joules_per_op


# ── Computation primitives ─────────────────────────────────────────────────────

class AnalogPrimitive(Enum):
    """Elementary operations available from device physics (§Computation Primitives).

    paper: "we start by letting device physics define our elementary operations"
    — exponential I-V, Kirchhoff current summation, capacitive integration, and
    transconductance amplification are the natural primitives.
    """
    EXPONENTIAL_IV       = "exponential_IV"       # transistor subthreshold; synaptic current
    KIRCHHOFF_SUMMATION  = "kirchhoff_summation"  # distributed current addition (KCL)
    CAPACITIVE_INTEGRATE = "capacitive_integrate" # ∫ i(t) dt / C = V; temporal integration
    TRANSCONDUCTANCE_AMP = "transconductance_amp" # tanh-shaped V-to-I transduction


def exponential_iv(v: float, v_t: float = 0.025) -> float:
    """Sub-threshold MOS transistor current (§Computation Primitives, Fig 1d).

    paper: I ∝ exp(V/V_T) — matches the exponential characteristic of nerve
    membrane channels (curves A/B/C in Fig 1). This shared primitive is the
    physical basis for neuromorphic circuits.
    """
    return math.exp(v / v_t)


def kirchhoff_summation(currents: list[float]) -> float:
    """KCL: total charge on a node = sum of injected currents (§Computation Primitives).

    paper: "Kirchhoff's law implements a distributed addition" — zero-cost analog
    addition, in contrast to digital adder circuits.
    """
    return sum(currents)


def transconductance(v_diff: float, g_max: float = 1.0) -> float:
    """Tanh transconductance amplifier output current (§Retinal Computation).

    paper: "transconductance amplifier has a hyperbolic-tangent relationship
    between output current and input differential voltage." Saturates for large
    |v_diff|, providing a natural nonlinearity.
    """
    return g_max * math.tanh(v_diff)


# ── Retinal computation ────────────────────────────────────────────────────────

@dataclass
class ResistiveNetworkPixel:
    """One pixel in the Mahowald silicon retina (§Retinal Computation, Fig 2).

    paper: each pixel is connected to its 6 neighbors by resistive elements.
    The network computes a spatially weighted average of photoreceptor inputs.
    The weighting function decreases exponentially with distance — the space
    constant is set by lateral_resistance × coupling_conductance.
    """
    receptor_voltage:   float         # input from local photoreceptor
    network_voltage:    float = 0.0   # spatially-averaged voltage from resistive net
    coupling_conductance: float = 1.0 # paper: "varying conductance changes space constant"

    def center_surround_output(self) -> float:
        """Output = difference between local intensity and weighted surround average.

        paper: "output thus represents the difference between a center intensity
        and a weighted average of the intensities of surrounding points" — implements
        the Mach brightness equation v = u - m(∂²u/∂x² + ∂²u/∂y²).
        """
        return transconductance(self.receptor_voltage - self.network_voltage)


@dataclass
class MachBrightnessModel:
    """Mach's 1868 formula for retinal brightness enhancement (§Retinal Computation).

    paper quotes Mach: "brightness sensation v = u - m(d²u/dx² + d²u/dy²)"
    where u = f(x,y) is local illumination and m is a constant.
    The silicon retina implements this computation physically.
    """
    m: float = 0.1    # Mach constant; controls edge-enhancement strength

    def perceived_brightness(
        self,
        local_intensity: float,
        laplacian: float,          # d²u/dx² + d²u/dy² at this point
    ) -> float:
        """v = u - m * ∇²u."""
        return local_intensity - self.m * laplacian


# ── Adaptive floating-gate retina ─────────────────────────────────────────────

@dataclass
class FloatingGateAdaptation:
    """Adaptive analog memory using floating-gate charge storage (§Adaptive Retina, §Adaptation and Learning).

    paper: charge on a polysilicon floating gate surrounded by SiO₂ is retained
    indefinitely. UV illumination introduces a small leakage conductance that
    drives the stored charge toward equilibrium with the local output node —
    negative feedback that corrects for transistor offset voltages.

    This is the simplest form of learning: "self-organizing in the most profound sense."
    """
    stored_charge: float  = 0.0    # analog weight on the floating gate

    def adapt(self, output_node_voltage: float, uv_conductance: float, dt: float) -> None:
        """UV-driven adaptation: dQ/dt ∝ -g_uv * (Q - V_out).

        paper: "if the output node is high, the floating gate will be charged high,
        thereby decreasing the current into the output node" — negative feedback.
        """
        self.stored_charge += uv_conductance * (output_node_voltage - self.stored_charge) * dt


@dataclass
class PredictorComparatorLevel:
    """One level of the predictive neural hierarchy (§Adaptation and Learning, Fig 4).

    paper: "model" (predictor) + comparator. When prediction matches input, no
    information propagates upward. When prediction fails, the difference is sent
    up and used to update the model. This is Mead's abstract description of
    predictive coding in layered neural systems.
    """
    model_params:  list[float] = field(default_factory=list)  # current model state

    def predict(self, input_context: list[float]) -> float:
        """Generate prediction from lower-level inputs."""
        return sum(input_context) / max(len(input_context), 1)  # stub: mean of inputs

    def compare_and_propagate(
        self,
        actual: float,
        predicted: float,
    ) -> float | None:
        """Return the residual only when it exceeds a threshold.

        paper: "if the two values are the same, no new information is produced …
        when something unexpected has occurred, there is a difference, and that
        difference is transferred on up."
        """
        residual = actual - predicted
        return residual if abs(residual) > 0.0 else None


# ── Scaling laws for neural wiring ────────────────────────────────────────────

@dataclass
class WiringScalingLaw:
    """Constraint on wire-length distribution in space-filling neural structures (§Scaling Laws).

    paper: for a 2-D structure with wire-length probability p(L), the area
    required per neuron stays finite as L_max → ∞ only if p(L) ∝ L^{-2} or faster.
    The human cortex (~1 m², 1 mm thick) uses this "mostly local wiring strategy."

    The same constraint applies to 3-D structures: the exponent −2 is universal.
    """
    exponent: float = -2.0   # p(L) ∝ L^{exponent}; must be ≤ -2 for finiteness

    def wire_fraction_at_length(self, length: float, unit_length: float = 1.0) -> float:
        """Relative probability that a given wire has this length."""
        return float((length / unit_length) ** self.exponent)

    def is_scalable(self) -> bool:
        """paper: only if p(L) decreases at least as fast as 1/L^2."""
        return self.exponent <= -2.0


# ── Neuromorphic chip taxonomy (§Neural Silicon) ──────────────────────────────

class NeuromorphicSystem(Enum):
    """Silicon systems designed using neuromorphic principles (§Neural Silicon).

    paper: "hundreds of test chips and several dozen complete system-level designs"
    by 1990 using standard CMOS via DARPA's MOSIS service.
    """
    SILICON_RETINA        = "silicon_retina"           # spatial gain control, edge enhance
    ADAPTIVE_RETINA       = "adaptive_retina"          # floating-gate UV adaptation
    MOTION_SENSOR         = "motion_sensor"
    STEREO_VISION         = "stereo_vision"
    COCHLEA               = "cochlea"                  # auditory decomposition
    BINAURAL_LOCALIZER    = "binaural_localizer"       # sound source localization
    SEEHEAR               = "seehear"                  # visual-to-auditory conversion


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_energy_advantage() -> None:
    # Neuromorphic retina chip is ~10^4× more efficient than digital (1990)
    neuro = EnergyComparison.neuromorphic_retina_chip()
    digital = EnergyComparison.digital_chip_1990()
    advantage = neuro.advantage_over(digital)
    assert advantage > 1000.0    # paper: 4 orders of magnitude


def test_example_exponential_iv() -> None:
    # Exponential I-V: doubling voltage should more than double current
    i1 = exponential_iv(0.025)
    i2 = exponential_iv(0.050)
    assert i2 > 2 * i1


def test_example_kirchhoff() -> None:
    # Current summation is just addition
    total = kirchhoff_summation([1.0, 2.0, -0.5])
    assert abs(total - 2.5) < 1e-9


def test_example_center_surround() -> None:
    # A pixel brighter than its surround should produce positive output
    pixel = ResistiveNetworkPixel(receptor_voltage=1.0, network_voltage=0.5)
    out = pixel.center_surround_output()
    assert out > 0.0


def test_example_floating_gate_adapts() -> None:
    # After adaptation step, stored charge moves toward output voltage
    gate = FloatingGateAdaptation(stored_charge=0.0)
    gate.adapt(output_node_voltage=1.0, uv_conductance=0.1, dt=1.0)
    assert gate.stored_charge > 0.0


def test_example_wiring_scaling() -> None:
    law = WiringScalingLaw(exponent=-2.0)
    assert law.is_scalable()
    too_slow = WiringScalingLaw(exponent=-1.0)
    assert not too_slow.is_scalable()


def test_example_mach_brightness() -> None:
    model = MachBrightnessModel(m=0.1)
    # Positive Laplacian (convex region) → darker percept
    v = model.perceived_brightness(local_intensity=0.5, laplacian=1.0)
    assert v < 0.5


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: MOS transistor I-V quadratic region — described in §Computation
#   Primitives; the exponential sub-threshold regime is the relevant primitive
# uncovered: wafer-scale integration analysis — §Neural Silicon projection for
#   10^10 devices/wafer by 2000s; an economic/engineering forecast, not an algorithm
# uncovered: cochlea model circuit details — mentioned in §Neural Silicon but
#   not described; a separate paper (Lyon & Mead) covers it
# uncovered: EPROM / EEPROM charge-injection mechanisms — §Adaptive Retina
#   historical note; not the paper's contribution
# uncovered: 3-D vs 2-D cortex comparison — §Scaling Laws; the conclusion
#   (same exponent) is captured in WiringScalingLaw; the full derivation is prose
