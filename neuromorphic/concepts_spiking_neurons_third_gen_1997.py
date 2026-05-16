"""
Maass (1997) — "Networks of Spiking Neurons: The Third Generation of Neural Network Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable
import math


# ── Three generations of neural network models ────────────────────────────────

class Generation(Enum):
    """The three generations of neural network models (§1 / Introduction).

    paper: "first generation" = McCulloch-Pitts threshold units (binary output);
    "second generation" = sigmoidal units with real-valued activations and
    backprop; "third generation" = spiking neurons that communicate via the
    precise timing of spikes (action potentials).
    """
    FIRST  = "mcculloch_pitts_threshold"      # binary output; perceptrons
    SECOND = "sigmoidal_real_valued"           # continuous activations; backprop
    THIRD  = "spiking_neurons_spike_timing"    # spike times encode information


# ── Spiking neuron model ───────────────────────────────────────────────────────

@dataclass
class SpikeTrain:
    """A sequence of spike-emission times for one neuron (§2).

    paper: information is encoded in the exact timing of spikes (action
    potentials), not just firing rate. This is what distinguishes the third
    generation from the second.
    """
    spike_times: list[float]    # sorted list of times t at which neuron fires (in ms)

    def firing_rate(self, window: float) -> float:
        """Mean firing rate in spikes/s over a time window of `window` ms."""
        count = sum(1 for t in self.spike_times if 0.0 <= t <= window)
        return count / (window / 1000.0)    # convert ms window to seconds


@dataclass
class SpikingNeuron:
    """A single spiking neuron with leaky integration and threshold (§2).

    paper: the canonical model is the integrate-and-fire neuron. When the
    membrane potential u(t) crosses a threshold ϑ, the neuron fires and u
    is reset. The "third generation" characteristic is that outputs are
    spike trains, not real-valued activations.
    """
    threshold:    float = 1.0     # paper: ϑ (firing threshold)
    reset_potential: float = 0.0  # membrane potential after a spike
    tau_membrane: float = 20.0    # membrane time constant (ms)
    potential:    float = field(default=0.0, repr=False)   # current u(t)

    def integrate(self, input_current: float, dt: float) -> bool:
        """Leaky integration step; returns True if a spike is emitted.

        paper: du/dt = -u/τ_m + I(t)  (leaky integrate-and-fire).
        """
        self.potential += dt * (-self.potential / self.tau_membrane + input_current)
        if self.potential >= self.threshold:
            self.potential = self.reset_potential
            return True          # spike emitted
        return False


# ── Synaptic response kernels ──────────────────────────────────────────────────

def alpha_kernel(t: float, tau: float) -> float:
    """Alpha-function postsynaptic potential kernel (§2).

    paper: s(t) = (t/τ) exp(-t/τ) for t ≥ 0 — a standard kernel used to
    convert a presynaptic spike at t=0 into a smooth postsynaptic current.
    Peaks at t = τ.
    """
    if t < 0.0:
        return 0.0
    return (t / tau) * math.exp(-t / tau)


def epsp_contribution(
    spike_times: list[float],
    weight: float,
    t: float,
    kernel: Callable[[float], float],
) -> float:
    """Total excitatory postsynaptic potential from a presynaptic spike train (§2).

    paper: the postsynaptic potential is a weighted sum over past spikes:
    u_post += w * Σ_f ε(t - t_f) where t_f are presynaptic firing times.
    """
    return weight * sum(kernel(t - tf) for tf in spike_times if t > tf)


# ── Computational power results ───────────────────────────────────────────────

class ComputationalCapability(Enum):
    """Key theoretical results on what spiking networks can compute (§3–§5).

    paper proves:
    - Third-generation networks are at least as powerful as second-generation
      (any sigmoidal network can be simulated by a spiking network).
    - Spiking networks can compute certain functions with FEWER neurons than
      sigmoidal networks.
    - A single spiking neuron can compute some functions that require a
      multi-layer sigmoidal network.
    """
    AT_LEAST_SECOND_GEN    = "simulates_sigmoidal"          # §3
    STRICTLY_MORE_POWERFUL = "fewer_neurons_for_some_fns"   # §4
    SINGLE_NEURON_MULTILAY = "single_spiking_vs_multi_mlp"  # §4


@dataclass
class SimulationResult:
    """How to simulate a second-generation network with spiking neurons (§3).

    paper: a k-neuron sigmoidal network can be simulated by a spiking network
    with the same number of neurons. The key insight: real-valued activations
    in the second generation are encoded as firing rates; weights are mapped
    to synaptic strengths; sigmoid is approximated by the firing-rate transfer
    function of the spiking neuron.
    """
    n_sigmoidal_neurons: int
    n_spiking_neurons:   int       # paper: k-for-k simulation is possible
    encoding:            str = "firing_rate"    # paper: rate coding


# ── Activation functions for spiking neurons ─────────────────────────────────

def piecewise_linear_activation(u: float) -> float:
    """Piecewise linear (PWL) firing-rate function used in §3 proofs.

    paper uses both sigmoidal and PWL activation functions; the PWL case
    simplifies the simulation proof. The output is the neuron's firing rate
    as a function of total synaptic input u.
    """
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u


def exponential_activation(u: float) -> float:
    """Exponential activation for the analog computation result (§4).

    paper: networks of spiking neurons with exponential activation functions
    are universal approximators for analog computation — any continuous
    function on a compact domain can be approximated arbitrarily well.
    """
    return math.exp(u) if u < 700 else math.exp(700)   # clamp to avoid overflow


# ── Threshold circuits analogy ────────────────────────────────────────────────

@dataclass
class ThresholdCircuit:
    """Abstract model of a spiking network as a threshold circuit (§5).

    paper: in the digital (Boolean) computation sense, spiking networks where
    bit 1 is encoded as "neuron fires within a short time window" can simulate
    multi-layer threshold circuits (first generation) with fewer neurons, because
    a single spiking neuron can implement XOR and other functions unreachable by
    a single threshold gate.
    """
    n_layers: int
    n_neurons_per_layer: int
    time_window: float   # ms — the window within which a spike encodes a '1'

    @property
    def total_neurons(self) -> int:
        return self.n_layers * self.n_neurons_per_layer


# ── Encoding schemes ──────────────────────────────────────────────────────────

class SpikeEncoding(Enum):
    """Ways that information is encoded in spike trains (§1, §2).

    paper discusses both rate and temporal coding; the theoretical power results
    in §4 rely on temporal coding (precise spike times), which can be more
    expressive than rate coding alone.
    """
    RATE_CODE      = "rate_code"     # frequency of spikes ≈ analog value
    TEMPORAL_CODE  = "temporal_code" # exact spike times carry information
    POPULATION     = "population"    # distribution over many neurons


@dataclass
class RateCodingScheme:
    """First-generation simulation via rate coding (§3).

    paper: to simulate a sigmoid neuron with output in [0,1], encode that
    output as the firing rate of a spiking neuron over a time window T.
    Weight w_ij in the sigmoidal network maps to synaptic weight in the
    spiking network.
    """
    time_window_ms: float    # T — length of rate-coding window
    max_rate_hz:    float    # maximum firing rate (≙ activation = 1)

    def rate_to_activation(self, spikes_in_window: int) -> float:
        """Convert a spike count over T ms to an equivalent sigmoidal activation."""
        actual_rate = spikes_in_window / (self.time_window_ms / 1000.0)
        return min(actual_rate / self.max_rate_hz, 1.0)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_generation_taxonomy() -> None:
    # The three generations form a strict hierarchy of representational power
    gens = list(Generation)
    assert len(gens) == 3


def test_example_integrate_and_fire_spike() -> None:
    # A large input current should trigger a spike
    neuron = SpikingNeuron(threshold=1.0, tau_membrane=20.0)
    spiked = False
    for _ in range(50):
        spiked = neuron.integrate(input_current=0.1, dt=1.0)
        if spiked:
            break
    assert spiked


def test_example_alpha_kernel_peak() -> None:
    # Alpha kernel peaks at t = tau
    tau = 5.0
    vals = [alpha_kernel(t, tau) for t in [1.0, 5.0, 10.0, 20.0]]
    assert vals[1] >= max(vals)   # peak at t=tau


def test_example_rate_coding() -> None:
    scheme = RateCodingScheme(time_window_ms=100.0, max_rate_hz=100.0)
    # 10 spikes in 100 ms = 100 Hz = activation of 1.0
    act = scheme.rate_to_activation(spikes_in_window=10)
    assert abs(act - 1.0) < 1e-9


def test_example_spike_train_firing_rate() -> None:
    train = SpikeTrain(spike_times=[10.0, 20.0, 30.0, 40.0, 50.0])
    rate = train.firing_rate(window=100.0)
    assert abs(rate - 50.0) < 1e-6   # 5 spikes / 0.1 s = 50 Hz


def test_example_threshold_circuit_total_neurons() -> None:
    circuit = ThresholdCircuit(n_layers=3, n_neurons_per_layer=10, time_window=5.0)
    assert circuit.total_neurons == 30


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal proofs of simulation theorems (§3) — mathematical induction
#   over network depth; code would not add insight beyond the theorem statements
# uncovered: VC-dimension analysis of spiking networks — §5 complexity-theoretic
#   results; requires formal complexity theory machinery
# uncovered: Hebbian and backprop learning rules for spiking networks — §6;
#   gradient-based spike-timing learning is an open research question in 1997
# uncovered: biological realism comparison table — §2 prose discussion; the
#   comparison is qualitative, not algorithmic
# uncovered: delay lines and conduction velocity — §2 models spike propagation
#   delays; would require a full simulation engine to model meaningfully
