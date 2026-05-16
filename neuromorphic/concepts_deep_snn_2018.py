"""
Pfeiffer and Pfeil (2018) — "Deep Learning With Spiking Neurons: Opportunities and Challenges"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple
import numpy as np

# ── Spiking neuron model ──────────────────────────────────────────────────────
# Paper §1.1: membrane potential integrates synaptic currents; spike when ϑ crossed.

@dataclass
class LeakyIntegrateAndFireNeuron:
    """
    Point neuron used throughout the paper (§1.1, Fig. 1E).
    Spike = threshold crossing → reset; axonal delay τ_d before downstream delivery.
    """
    tau_m:     float = 20.0   # membrane time constant (ms)
    threshold: float = 1.0    # ϑ: fire when potential ≥ threshold
    reset:     float = 0.0    # membrane potential after spike
    v_rest:    float = 0.0    # resting potential
    potential: float = 0.0    # u(t): current membrane potential

    def step(self, dt: float, i_syn: float) -> bool:
        """Euler LIF update; returns True when a spike is emitted."""
        dv = (-(self.potential - self.v_rest) + i_syn) / self.tau_m
        self.potential += dt * dv
        if self.potential >= self.threshold:
            self.potential = self.reset
            return True
        return False


# ── Spike encoding schemes ────────────────────────────────────────────────────
# Paper §2: input/output representations for deep SNNs.

class SpikeCode(Enum):
    RATE      = auto()   # activation ≈ firing rate over a window (§2)
    TEMPORAL  = auto()   # information in precise spike timing (§1, §2)
    LATENCY   = auto()   # first-spike latency encodes magnitude (§2)
    PHASE     = auto()   # timing relative to a reference oscillation (§1)

def rate_encode(value: float, max_rate: float, duration_ms: float,
                rng: np.random.Generator) -> np.ndarray:
    """
    Poisson rate coding: sample spike train at probability proportional to value.
    Paper §2: 'activation of an analog neuron ≈ firing rate of a spiking neuron'.
    """
    n_steps    = int(duration_ms)
    spike_prob = (value / max_rate)
    return (rng.random(n_steps) < spike_prob).astype(np.float32)

def latency_encode(value: float, t_max: float = 50.0) -> float:
    """
    First-spike latency: large value → early spike (small latency).
    Paper §2: first output spike rapidly estimates the category (Fig. 1F).
    """
    return t_max * (1.0 - value)


# ── ANN-to-SNN conversion ─────────────────────────────────────────────────────
# Paper §3.1: train a conventional ANN, then map weights to an SNN.
# Key insight: ANN ReLU activation ≈ LIF firing rate after threshold balancing.

@dataclass
class ANNLayer:
    """One layer of a conventional feedforward ANN (paper §3.1)."""
    weights:  np.ndarray   # (out, in)
    biases:   np.ndarray   # (out,)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation used in conversion-compatible ANNs."""
        out: np.ndarray = np.maximum(0.0, self.weights @ x + self.biases)
        return out

@dataclass
class SNNLayer:
    """
    Converted SNN layer (paper §3.1).
    weights copied from ANNLayer; threshold adjusted so firing rate ≈ ReLU output.
    """
    weights:    np.ndarray
    thresholds: np.ndarray   # per-neuron ϑ; paper: 'threshold balancing' §3.1

    def estimate_rate(self, input_rates: np.ndarray) -> np.ndarray:
        """
        Firing rate approximation after conversion.
        Net input ÷ threshold ≈ output rate; valid under high-rate assumption.
        """
        net: np.ndarray = self.weights @ input_rates
        out: np.ndarray = np.maximum(0.0, net / self.thresholds)
        return out


def threshold_balance(ann_layer: ANNLayer, activation_data: np.ndarray) -> np.ndarray:
    """
    Set per-neuron thresholds so that the maximum activation maps to the maximum
    firing rate (paper §3.1: 'weight and threshold normalization').
    activation_data: (batch, out) of ANN outputs collected from training data.
    """
    max_activations = np.max(activation_data, axis=0)
    result: np.ndarray = np.where(max_activations > 0, max_activations, 1.0).astype(np.float32)
    return result


# ── Spiking backpropagation ───────────────────────────────────────────────────
# Paper §3.2: direct training of SNNs via surrogate gradients.
# The spike function is non-differentiable; a smooth surrogate replaces it.

def spike_fn(potential: np.ndarray, threshold: float) -> np.ndarray:
    """Hard threshold: 1 if v ≥ ϑ, else 0. Non-differentiable. (§3.2)"""
    return (potential >= threshold).astype(np.float32)

def surrogate_gradient(potential: np.ndarray, threshold: float,
                        beta: float = 10.0) -> np.ndarray:
    """
    Approximate gradient of spike function for backpropagation.
    Paper §3.2: 'spiking variants of backpropagation'; several surrogate shapes
    proposed in the literature. Here: fast sigmoid derivative.
    dS/dv ≈ β · σ(β(v-ϑ)) · (1 - σ(β(v-ϑ)))
    """
    z   = beta * (potential - threshold)
    sig = 1.0 / (1.0 + np.exp(-z))
    return beta * sig * (1.0 - sig)


# ── STDP for unsupervised layer-wise training ─────────────────────────────────
# Paper §3.3: biologically motivated training using spike-timing-dependent plasticity.

@dataclass
class STDPLayer:
    """
    Unsupervised STDP applied layer-by-layer (paper §3.3).
    Causal (pre-before-post) pairings → potentiation (LTP).
    Anti-causal pairings → depression (LTD).
    """
    weights:   np.ndarray      # (out, in)
    a_plus:    float = 0.01    # LTP amplitude
    a_minus:   float = 0.012   # LTD amplitude
    tau:       float = 20.0    # common time constant (ms)
    w_min:     float = 0.0
    w_max:     float = 1.0

    def update(self, pre_times: np.ndarray, post_times: np.ndarray) -> None:
        """
        Pairwise STDP: Δw_ij = A+ exp(-|Δt|/τ) if t_pre < t_post else -A- exp(-|Δt|/τ).
        Broadcasting over all (pre, post) pairs.
        """
        dt = post_times[:, None] - pre_times[None, :]   # (out, in)
        dw = np.where(dt > 0,
                       self.a_plus  * np.exp(-np.abs(dt) / self.tau),
                      -self.a_minus * np.exp(-np.abs(dt) / self.tau))
        self.weights = np.clip(self.weights + dw, self.w_min, self.w_max)


# ── Relationship to binary networks ──────────────────────────────────────────
# Paper §4: binary networks and SNNs share sparse binary communication;
# key difference is synchronous (binary net) vs. asynchronous (SNN) execution.

class BinaryActivation(NamedTuple):
    """
    Binary network: activations ∈ {-1, +1} (paper §4).
    Shares in-memory compute potential with SNNs; different temporal model.
    """
    value: int   # -1 or +1; replaces floating-point activation

def binarize(x: np.ndarray) -> np.ndarray:
    """Sign binarization used in binary neural networks (BNNs, paper §4)."""
    result: np.ndarray = np.sign(x).astype(np.float32)
    return result


# ── Neuromorphic hardware suitability taxonomy ────────────────────────────────
# Paper §4: compares hardware platforms for running deep SNNs.

class HardwareType(Enum):
    DIGITAL_SYNCHRONOUS = auto()    # TrueNorth, SpiNNaker: precise, less bio
    ANALOG_MIXED        = auto()    # BrainScaleS, ROLLS: bio-realistic, device mismatch
    DIGITAL_ASYNC       = auto()    # Intel Loihi: event-driven digital

@dataclass
class NeuromorphicPlatformSuitability:
    """Paper §4: mapping of deep SNN requirements to hardware capabilities."""
    name:               str
    hw_type:            HardwareType
    supports_stdp:      bool
    on_chip_learning:   bool
    event_driven:       bool
    notes:              str = ""


# ── Use-case taxonomy for deep SNNs ──────────────────────────────────────────
# Paper §5: where deep SNNs offer advantages over conventional DNNs.

class SNNUseCase(Enum):
    EVENT_BASED_SENSOR  = auto()   # DVS camera, silicon cochlea; natural SNN input
    LOW_LATENCY_INFERENCE = auto() # first-spike output; §1.2, Fig. 1F
    ON_CHIP_LEARNING    = auto()   # local STDP; no off-chip gradient
    TEMPORAL_CODING     = auto()   # exploit spike timing beyond rate (§5)
    POWER_CONSTRAINED   = auto()   # edge / IoT; activity-proportional power

@dataclass
class DVSEvent:
    """
    Dynamic Vision Sensor (DVS) event: ON/OFF polarity at a pixel address.
    Paper §5: 'SNNs are ideally suited for processing spatio-temporal event-based
    information from neuromorphic sensors'.
    """
    x:         int
    y:         int
    polarity:  int    # +1 ON, -1 OFF
    timestamp: float  # microseconds


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_lif_spike() -> None:
    """LIF neuron fires when membrane potential crosses threshold."""
    n = LeakyIntegrateAndFireNeuron(threshold=1.0, tau_m=5.0)
    spiked = False
    for _ in range(500):
        spiked = n.step(dt=1.0, i_syn=2.0)
        if spiked:
            break
    assert spiked
    assert n.potential == n.reset

def test_example_rate_encode() -> None:
    """Rate coding: higher value → more spikes in window."""
    rng = np.random.default_rng(0)
    hi = rate_encode(0.9, max_rate=100.0, duration_ms=1000.0, rng=rng).sum()
    rng = np.random.default_rng(0)
    lo = rate_encode(0.1, max_rate=100.0, duration_ms=1000.0, rng=rng).sum()
    assert hi > lo

def test_example_latency_encode() -> None:
    """Larger input value → shorter latency (earlier spike)."""
    assert latency_encode(0.9) < latency_encode(0.1)

def test_example_threshold_balance() -> None:
    """Threshold balancing: max activation mapped to unit threshold."""
    ann = ANNLayer(
        weights=np.eye(3, dtype=np.float32),
        biases=np.zeros(3, dtype=np.float32),
    )
    fake_data = np.array([[1.0, 0.5, 2.0], [0.3, 1.2, 0.7]])
    thresholds = threshold_balance(ann, fake_data)
    assert thresholds[2] == 2.0   # max was 2.0

def test_example_surrogate_gradient() -> None:
    """Surrogate gradient is positive and smooth near threshold."""
    v = np.array([-0.5, 0.0, 0.5, 1.0, 1.5])
    g = surrogate_gradient(v, threshold=1.0, beta=5.0)
    assert np.all(g >= 0)
    assert float(g[3]) > float(g[0])   # peak near threshold

def test_example_stdp_update() -> None:
    """STDP: causal pairing increases weight; anti-causal decreases it."""
    layer = STDPLayer(weights=np.full((2, 2), 0.5), a_plus=0.1, a_minus=0.1)
    pre  = np.array([10.0, 30.0])
    post = np.array([20.0, 10.0])   # post[0] > pre[0] (LTP), post[1] < pre[1] (LTD)
    layer.update(pre, post)
    assert layer.weights[0, 0] > 0.5   # LTP
    assert layer.weights[1, 1] < 0.5   # LTD

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: constrained training before ANN→SNN conversion — paper §3.1 variant; closely related to threshold balancing
# uncovered: temporal credit assignment problem — paper §3.2 discusses why BPTT is hard for SNNs
# uncovered: multi-compartment dendritic models — paper §1.1 mentions; not the focus of deep SNN applications
# uncovered: loihi on-chip learning rules — hardware section §4; requires Loihi SDK
# uncovered: phase coding and oscillatory reference signals — paper §1; complex temporal structure
# uncovered: optical flow and stereo disparity with event cameras — §5 application examples
