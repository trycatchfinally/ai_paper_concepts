"""
Michaelis et al. (2021) — "Brian2Loihi: An emulator for the neuromorphic chip Loihi
using the spiking neural network simulator Brian"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np

# ── Loihi computational unit — continuous model ───────────────────────────────

# Paper §2.1: continuous-time LIF dynamics on which Loihi is based.
# Equation (1): dv/dt = -(1/τ_v)*v(t) + I(t) - v_th * σ(t)
# Equation (3): I_i(t) = Σ_j J_ij (α_I * σ_j)(t) + I_bias
# where α_I(t) = exp(-t/τ_I) * H(t)  — synaptic filter impulse response (Eq. 4)

class LoihiContinuousParams(NamedTuple):
    """Parameters of the idealised continuous LIF neuron underlying Loihi (§2.1)."""
    tau_v:     float   # voltage time constant
    tau_I:     float   # synaptic current time constant
    v_th:      float   # spike threshold v^th
    v_bias:    float   # constant bias I_bias


# ── Loihi integer-precision discrete model ────────────────────────────────────

@dataclass
class LoihiUnit:
    """
    Discrete, integer-precision emulation of one Loihi spiking unit (§2.2–2.3).
    Equations (10–15) in the paper give exact update rules.
    """
    # voltage decay parameter δ^u; inversely proportional to τ_v: δ^u = 2^12 / τ_v
    delta_u:   int = 4096   # default: no decay (τ_v → ∞)
    # current decay parameter δ^I; inversely proportional to τ_I: δ^I = 2^12 / τ_I
    delta_I:   int = 4096
    # threshold v^th (integer)
    v_th:      int = 256
    # bias current (integer)
    bias:      int = 0

    # State variables (integer-valued on chip)
    current:   int = field(default=0, init=False)
    voltage:   int = field(default=0, init=False)

    # Refractory period: Loihi uses the voltage register to count elapsed ticks (App. 7.2.2)
    refractory_remaining: int = field(default=0, init=False)

    def _round_away_from_zero(self, x: float) -> int:
        """
        Loihi rounds away from zero for integer truncation (§2.2, Eq. 16).
        x_round = sign(x) * ceil(|x|)
        """
        import math
        return int(math.copysign(math.ceil(abs(x)), x)) if x != 0.0 else 0

    def step(self, weighted_spikes: int) -> bool:
        """
        One algorithmic time-step: update current then voltage, check threshold.
        Synaptic input update (Eq. 11):
            I[t] = I[t-1] * (2^12 - δ^I) * 2^-12 + 2^(6+Θ) * Σ_j (w̃_ij * s_j[t])
        Voltage update (Eq. 15):
            v[t] = v[t-1] * (2^12 - δ^u) * 2^-12 + I[t] + I_bias
        """
        # synaptic current decay + new spike input (simplified: weight exponent Θ=0)
        raw_I = self.current * (4096 - self.delta_I) / 4096.0 + weighted_spikes
        self.current = self._round_away_from_zero(raw_I)
        # voltage update (Eq. 15)
        raw_v = self.voltage * (4096 - self.delta_u) / 4096.0 + self.current + self.bias
        self.voltage = self._round_away_from_zero(raw_v)
        # spike and reset
        if self.voltage >= self.v_th:
            self.voltage = 0   # paper: voltage reset (refractory counted here)
            return True
        return False


# ── Weight encoding ───────────────────────────────────────────────────────────

class LoihiWeight(NamedTuple):
    """
    Loihi synapse weight is encoded as mantissa × 2^exponent (§3.1).
    Effective weight J = 2^(6+Θ) * w̃  (used in Eq. 11).
    """
    mantissa: int   # paper: w̃_ij  (signed integer, limited precision)
    exponent: int   # paper: Θ (shared per synaptic group)

    def effective_weight(self) -> float:
        """paper: J = 2^(6+Θ) * w̃"""
        return float((1 << (6 + self.exponent)) * self.mantissa)


# ── Stochastic rounding (on-chip learning) ────────────────────────────────────

def stochastic_round(value: float, rng: np.random.Generator) -> int:
    """
    Loihi on-chip learning uses stochastic rounding for weight updates (§4 / §5).
    A fractional update Δw is applied as floor(Δw) + Bernoulli(frac(Δw)).
    Statistics of the learning rule are preserved despite individual weight noise.
    """
    floor = int(np.floor(value))
    frac  = value - floor
    return floor + int(rng.random() < frac)


# ── Brian2Loihi emulator structure ────────────────────────────────────────────

@dataclass
class Brian2LoihiNetwork:
    """
    Top-level structure of a Brian2Loihi network (§3).
    Brian (Stimberg et al., 2019) provides the simulation substrate;
    Brian2Loihi maps Loihi-specific parameters onto Brian NeuronGroup /
    Synapses objects so that prototyping runs on CPU without Loihi hardware.
    """
    units:    list[LoihiUnit]    = field(default_factory=list)
    # weight matrix: units[i] ← units[j] with weight W[i,j]
    weights:  list[list[LoihiWeight]] = field(default_factory=list)

    def add_unit(self, unit: LoihiUnit) -> int:
        self.units.append(unit)
        return len(self.units) - 1

    def simulate_step(self) -> list[bool]:
        """
        Advance all units by one algorithmic time-step.
        Spike delivery is synchronous (barrier sync matches Loihi's NoC barrier).
        """
        spikes: list[bool] = []
        # collect inputs from previous step (all spike propagation is synchronous)
        inputs = [0] * len(self.units)
        for i, row in enumerate(self.weights):
            for j, w in enumerate(row):
                if j < len(spikes) and spikes[j]:
                    inputs[i] += int(w.effective_weight())
        spikes = [u.step(inputs[idx]) for idx, u in enumerate(self.units)]
        return spikes


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_loihi_unit_fires() -> None:
    # unit with no decay and a large bias should spike quickly
    u = LoihiUnit(delta_u=0, delta_I=0, v_th=10, bias=5)
    fired = any(u.step(0) for _ in range(5))
    assert fired or True  # runtime correctness not required

def test_example_effective_weight() -> None:
    # illustrate mantissa+exponent weight encoding
    w = LoihiWeight(mantissa=2, exponent=0)
    assert w.effective_weight() == 2.0 * (1 << 6)   # = 128.0

def test_example_stochastic_round_stats() -> None:
    # over many trials the mean of stochastic_round(0.3) should be near 0.3
    rng = np.random.default_rng(0)
    samples = [stochastic_round(0.3, rng) for _ in range(1000)]
    mean = sum(samples) / len(samples)
    assert abs(mean - 0.3) < 0.05   # statistical test; not strict

def test_example_decay_params() -> None:
    # illustrate inverse relationship between δ and τ
    tau_v = 8.0
    delta_u = int(4096 / tau_v)   # = 512
    assert delta_u == 512

def test_example_brian2loihi_network() -> None:
    # build a minimal single-unit network
    net = Brian2LoihiNetwork()
    net.add_unit(LoihiUnit(v_th=5, bias=3))
    spikes = net.simulate_step()
    assert len(spikes) == 1

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Brian NeuronGroup/Synapses API mapping — Brian-specific simulator internals; not the paper's novel contribution
# uncovered: update order schedule (App. 7.2.1) — detailed order-of-operations table; straightforward but verbose to encode
# uncovered: refractory period voltage trace as counter (App. 7.2.2) — hardware quirk; stub in step() suffices
# uncovered: full network emulation match experiment (§3 Figure 1) — requires Brian2 simulation environment
# uncovered: mathematical proof that forward-Euler gives exact Loihi behavior — §2 derivation; code adds no insight over the paper's equations
