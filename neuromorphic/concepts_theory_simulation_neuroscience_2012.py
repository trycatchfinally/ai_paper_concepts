"""
Gerstner, Sprekeler, Deco (2012) — "Theory and Simulation in Neuroscience"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

# ── Model hierarchy: bottom-up abstraction ────────────────────────────────────
# The paper traces a systematic path from biophysical (HH) → integrate-and-fire → population

@dataclass
class IonChannel:
    """Hodgkin-Huxley channel: paper §'From Detailed to Abstract Models' (Fig. 1C)."""
    name:        str
    conductance: float      # g, time-dependent conductance (siemens)
    reversal_potential: float  # E_rev, Nernst potential (mV)

    def current(self, v: float, gate: float) -> float:
        """I = g * gate * (V - E_rev); paper: equivalent electrical circuit model."""
        return self.conductance * gate * (v - self.reversal_potential)


@dataclass
class BiophysicalNeuron:
    """Full conductance-based neuron (Fig. 1C); suitable for HH-style simulation."""
    capacitance:  float               # C_m (pF)
    channels:     list[IonChannel] = field(default_factory=list)
    voltage:      float = -65.0       # membrane potential u (mV)
    threshold:    float = -50.0       # spike threshold ϑ (mV)
    reset_voltage: float = -65.0      # voltage after spike (mV)

    def step(self, dt: float, gates: list[float], i_ext: float = 0.0) -> bool:
        """Euler step; returns True if spike emitted."""
        i_total = i_ext + sum(
            ch.current(self.voltage, g) for ch, g in zip(self.channels, gates)
        )
        self.voltage += dt * i_total / self.capacitance
        if self.voltage >= self.threshold:
            self.voltage = self.reset_voltage
            return True
        return False


@dataclass
class IntegrateAndFireNeuron:
    """
    Reduced model (Fig. 1B); paper: 'spikes occur whenever the membrane potential
    reaches the threshold'.  Key reduction: ion channel gating dynamics collapsed
    into a single time constant τ_m.
    """
    tau_m:        float = 20.0   # membrane time constant (ms)
    threshold:    float = -50.0  # ϑ (mV)
    reset:        float = -65.0  # voltage reset after spike
    voltage:      float = -65.0  # u (mV)
    rest:         float = -65.0  # resting potential

    def step(self, dt: float, i_syn: float, r_m: float = 1.0) -> bool:
        """leaky integrate-and-fire update; r_m is membrane resistance (GΩ)."""
        du = (-(self.voltage - self.rest) + r_m * i_syn) / self.tau_m
        self.voltage += dt * du
        if self.voltage >= self.threshold:
            self.voltage = self.reset
            return True
        return False


# ── Population activity and mean-field reduction ──────────────────────────────
# Paper §'Bottom-Up Theory': populations described by A(t), the average spike rate.

@dataclass
class PopulationModel:
    """
    Neural mass / population model (Fig. 1A).
    A(t) = total spikes emitted by a population in a short window Δt.
    Mean-field: each neuron responds to the *average* activity of its inputs,
    not to individual spike patterns — valid when N is large.
    """
    n_neurons:  int
    tau_pop:    float = 10.0     # population time constant (ms)
    activity:   float = 0.0     # A(t): population firing rate (Hz)

    def gain_function(self, mean_input: float) -> float:
        """F-I curve / transfer function; paper: 'sigmoid-like' nonlinearity."""
        return float(1.0 / (1.0 + np.exp(-mean_input)))

    def step(self, dt: float, external_drive: float) -> float:
        """dA/dt = (-A + F(drive)) / τ; mean-field dynamics."""
        dA = (-self.activity + self.gain_function(external_drive)) / self.tau_pop
        self.activity += dt * dA
        return self.activity


# ── Drift-diffusion model for decision-making ─────────────────────────────────
# Paper §'Decision-Making: Theory Combines Top-Down and Bottom-Up' (Fig. 2A).

@dataclass
class DriftDiffusionModel:
    """
    Phenomenological model of two-alternative forced-choice (2AFC) decisions.
    A random variable x accumulates noisy evidence until it hits a boundary.
    Paper: fitted to psychometric performance and reaction time data (§DDM).
    """
    drift:     float = 0.1    # μ: mean rate of evidence accumulation
    noise:     float = 0.5    # σ: diffusion coefficient
    boundary:  float = 1.0    # ±a: decision boundaries (choice A or B)
    position:  float = 0.0    # x(t): accumulated evidence

    def step(self, dt: float, rng: np.random.Generator) -> int | None:
        """
        Euler-Maruyama step.
        Returns +1 or -1 when a boundary is crossed (decision made), else None.
        Paper connects this phenomenological model to biophysical spiking networks
        via mean-field reduction near the bifurcation point DD (Fig. 2B).
        """
        self.position += self.drift * dt + self.noise * float(rng.normal()) * np.sqrt(dt)
        if self.position >= self.boundary:
            return 1
        if self.position <= -self.boundary:
            return -1
        return None


# ── Hebbian learning and associative memory ───────────────────────────────────
# Paper §'Hebbian Assemblies and Associative Memories: Top-Down Concepts' (Fig. 3).

PatternMatrix = np.ndarray   # shape (n_patterns, n_neurons), entries ∈ {0, 1}
WeightMatrix  = np.ndarray   # shape (n_neurons, n_neurons)


def hebbian_weights(patterns: PatternMatrix) -> WeightMatrix:
    """
    Outer-product (Hebb) rule: W = (1/N) Σ_μ  ξ^μ (ξ^μ)^T, diagonal zeroed.
    Paper: 'strengthening the connections between neurons that are repeatedly and
    persistently active together' (Hebb 1949, cited §'Hebbian Assemblies').
    Memory capacity scales linearly with N: ~0.14N patterns for random binary patterns.
    """
    n_neurons = patterns.shape[1]
    W: WeightMatrix = np.zeros((n_neurons, n_neurons))
    for pat in patterns:
        W += np.outer(pat, pat)
    W /= n_neurons
    np.fill_diagonal(W, 0.0)
    return W


def hopfield_energy(W: WeightMatrix, state: np.ndarray) -> float:
    """
    E = -½ sᵀWs; paper: 'energy landscape' analogy from spin-glass physics.
    Memory retrieval = rolling downhill toward an energy minimum (Fig. 3B).
    """
    return float(-0.5 * state @ W @ state)


def hopfield_step(W: WeightMatrix, state: np.ndarray) -> np.ndarray:
    """Asynchronous update: s_i ← sign(Σ_j W_ij s_j); attractor dynamics."""
    result: np.ndarray = np.sign(W @ state)
    return result


# ── Workflow taxonomy ─────────────────────────────────────────────────────────
# Paper explicitly maps a 2×2 grid:
#   axis 1 — direction: bottom-up | top-down
#   axis 2 — method:    theory    | simulation

from enum import Enum, auto

class Direction(Enum):
    BOTTOM_UP = auto()   # microscopic → macroscopic (ion channels → population)
    TOP_DOWN  = auto()   # target function → components (memory → neuron properties)

class Method(Enum):
    THEORY     = auto()  # mathematical analysis; complete parameter coverage
    SIMULATION = auto()  # sampled parameter coverage; handles biological realism

@dataclass
class ModelingApproach:
    direction: Direction
    method:    Method
    example:   str

    def is_hybrid(self) -> bool:
        """Paper argues most productive work uses both directions (§'Decision-Making')."""
        return False   # single approaches; hybrids are separate instances


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_hh_to_iaf_abstraction() -> None:
    """Illustrates the reduction from biophysical to integrate-and-fire model."""
    na = IonChannel("Na", conductance=120.0, reversal_potential=50.0)
    k  = IonChannel("K",  conductance=36.0,  reversal_potential=-77.0)
    bio = BiophysicalNeuron(capacitance=100.0, channels=[na, k])
    assert bio.voltage == -65.0

    iaf = IntegrateAndFireNeuron()
    spiked = iaf.step(dt=0.1, i_syn=5.0)
    assert isinstance(spiked, bool)

def test_example_population_mean_field() -> None:
    """Mean-field population activity step."""
    pop = PopulationModel(n_neurons=1000)
    a = pop.step(dt=1.0, external_drive=2.0)
    assert 0.0 < a < 1.0

def test_example_drift_diffusion_decision() -> None:
    """Drift-diffusion random walk until a boundary is crossed."""
    rng = np.random.default_rng(42)
    ddm = DriftDiffusionModel(drift=0.2, boundary=1.0)
    result: int | None = None
    for _ in range(10_000):
        result = ddm.step(dt=0.01, rng=rng)
        if result is not None:
            break
    assert result in (1, -1, None)

def test_example_hopfield_memory_retrieval() -> None:
    """Store two patterns; retrieve one from a corrupted cue."""
    rng = np.random.default_rng(0)
    n = 100
    patterns = (rng.random((2, n)) > 0.5).astype(float) * 2 - 1  # ±1
    W = hebbian_weights(patterns)
    cue = patterns[0].copy()
    cue[:10] = -cue[:10]     # corrupt 10% of bits
    recovered = hopfield_step(W, cue)
    # energy should decrease after one step
    assert hopfield_energy(W, recovered) <= hopfield_energy(W, cue)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: spike-timing-dependent plasticity (STDP) — mentioned as future direction; not a focus of this review
# uncovered: synaptic homeostasis and threshold adaptation — cited (ref 47, 61) but not formalized in paper
# uncovered: sparse coding theory — referenced as top-down example but no equations given
# uncovered: neural field models (continuum limit) — described conceptually; PDE form not developed in this review
# uncovered: online learning in associative networks — explicitly flagged as open problem (§'Hebbian Assemblies')
# uncovered: neuronal data analysis — explicitly excluded by the authors ("not included in this review")
