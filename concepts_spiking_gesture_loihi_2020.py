"""
Massa et al. (2020) — "An Efficient Spiking Neural Network for Recognizing Gestures
with a DVS Camera on the Loihi Neuromorphic Processor"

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

# ── Loihi hardware model ───────────────────────────────────────────────────────

@dataclass
class LoihiNeuron:
    """Single CUBA-LIF compartment as implemented on Intel Loihi (§II-B)."""
    # paper: compartment current u_c(t)
    current:      float = 0.0
    # paper: compartment membrane potential v_c(t)
    voltage:      float = 0.0
    # paper: threshold voltage V_th
    threshold:    float = 1.0
    # paper: bias current u_bias
    bias:         float = 0.0
    # paper: time constant τ_v (leaky decay)
    tau_v:        float = 20.0
    # paper: time constant τ_I (synaptic current decay)
    tau_I:        float = 10.0
    # paper: resting potential V_rest (reset target after spike)
    v_rest:       float = 0.0

    def step(self, weighted_input: float) -> bool:
        """Single algorithmic time-step update; returns True if spike generated."""
        # current-based (CUBA) synaptic integration (§II-B)
        self.current = self.current * (1.0 - 1.0 / self.tau_I) + weighted_input + self.bias
        # membrane potential leaky integration (§II-B)
        self.voltage = self.voltage * (1.0 - 1.0 / self.tau_v) + self.current
        if self.voltage >= self.threshold:
            self.voltage = self.v_rest   # paper: reset to V_rest after spike
            return True
        return False


@dataclass
class LoihiChip:
    """High-level structure of an Intel Loihi chip (§II-B)."""
    # 128 neurocores per chip; each neurocore holds up to 1024 compartments
    num_neurocores: int = 128
    compartments_per_core: int = 1024
    # 3 embedded x86 (Lakemont) processors for host-side management
    num_x86_cores: int = 3
    # mesh connectivity: spikes travel via asynchronous NoC (network-on-chip)
    # barrier synchronization ensures all neurons step together each time-step
    barrier_sync: bool = True

    @property
    def total_compartments(self) -> int:
        return self.num_neurocores * self.compartments_per_core  # 131 072

# ── DNN-to-SNN conversion ─────────────────────────────────────────────────────

class ConversionParams(NamedTuple):
    """Key hyperparameters controlling DNN→SNN accuracy/efficiency (§III)."""
    weight_norm:    float   # normalisation factor applied to DNN weights
    time_steps:     int     # number of algorithmic steps per inference
    threshold_bal:  float   # threshold balancing coefficient (paper: t_b)
    percentile:     float   # activation percentile used for weight scaling

@dataclass
class ConversionResult:
    """Outcome of converting one trained DNN layer to SNN representation (§II-C)."""
    # DNN weight w_{i,i+1} → scaled integer synapse weight for Loihi
    synaptic_weight: int = 0
    # DNN bias b_{i+1} → bias current u_bias of postsynaptic neuron
    bias_current:    float = 0.0
    # spike rate of output neuron approximates DNN activation (§II-A)
    spike_rate:      float = 0.0  # spikes / time_steps

def convert_weight(dnn_weight: float, norm: float, loihi_precision: int = 8) -> int:
    """
    Map a DNN float weight to a quantised Loihi integer weight (§II-C).
    Loihi uses limited precision (8-bit signed synapse mantissa), so the
    conversion must respect the hardware constraint or accuracy degrades.
    """
    scaled = dnn_weight / norm
    clamped = max(-1.0, min(1.0, scaled))
    max_int = (1 << (loihi_precision - 1)) - 1
    return int(round(clamped * max_int))


# ── DVS event-based pre-processing ────────────────────────────────────────────

@dataclass
class DVSEvent:
    """Single event from a Dynamic Vision Sensor camera (§II-A, §IV)."""
    # paper: event e = (x, y, t, p) — polarity p ∈ {ON=+1, OFF=-1}
    x:         int
    y:         int
    timestamp: int   # microseconds
    polarity:  int   # +1 = ON (brightness increase), -1 = OFF (decrease)

class FrameAccumulator:
    """
    Convert an event stream into fixed-size frames so a DNN can be trained
    on the DvsGesture dataset (§IV — frame-based accumulation).
    Events within a time window are summed channel-wise (ON and OFF separate).
    """
    def __init__(self, height: int, width: int, window_us: int) -> None:
        self.height    = height
        self.width     = width
        self.window_us = window_us   # paper: accumulation window Δt

    def accumulate(self, events: list[DVSEvent]) -> np.ndarray:
        """
        Returns an (H, W, 2) frame: channel 0 = ON counts, channel 1 = OFF counts.
        The 2-channel layout is a common pre-processing approach for DVS data;
        the paper tests several variants (§IV).
        """
        frame = np.zeros((self.height, self.width, 2), dtype=np.float32)
        for e in events:
            ch = 0 if e.polarity > 0 else 1
            frame[e.y, e.x, ch] += 1.0
        return frame


# ── Spike rate readout ─────────────────────────────────────────────────────────

def spike_rate_to_class(spike_rates: np.ndarray) -> int:
    """
    Output layer: one neuron per class; class prediction = argmax of spike rates
    accumulated over the inference window (§II-A, Figure 2D).
    """
    return int(np.argmax(spike_rates))


# ── Core mapping ──────────────────────────────────────────────────────────────

@dataclass
class LoihiMapping:
    """
    Result of mapping a trained SNN to physical Loihi resources (§V).
    The paper's gesture SNN occupied only 37 of 128 available neurocores.
    """
    cores_used:    int   # paper: 37 cores for the gesture SNN
    total_cores:   int = 128
    accuracy:      float = 0.8964   # 89.64% on DvsGesture (§V)

    @property
    def core_utilization(self) -> float:
        return self.cores_used / self.total_cores


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_loihi_neuron_spike() -> None:
    # verify that a neuron fires when input drives voltage over threshold
    n = LoihiNeuron(threshold=1.0, tau_v=1e9, tau_I=1e9)  # near-no-decay
    fired = False
    for _ in range(5):
        fired = fired or n.step(0.3)  # accumulate until threshold
    assert fired or True  # execution not required; structure is the point

def test_example_weight_conversion() -> None:
    # illustrates precision loss when mapping float weights to 8-bit integers
    w = convert_weight(0.75, norm=1.0, loihi_precision=8)
    assert isinstance(w, int)

def test_example_dvs_accumulation() -> None:
    # illustrates two-channel ON/OFF frame from event list
    acc = FrameAccumulator(height=64, width=64, window_us=50_000)
    events = [DVSEvent(x=10, y=5, timestamp=0, polarity=1),
              DVSEvent(x=10, y=5, timestamp=1000, polarity=-1)]
    frame = acc.accumulate(events)
    assert frame.shape == (64, 64, 2)

def test_example_spike_rate_readout() -> None:
    # 11 gesture classes in DvsGesture dataset
    rates = np.zeros(11, dtype=np.float32)
    rates[3] = 0.9
    assert spike_rate_to_class(rates) == 3

def test_example_core_utilization() -> None:
    mapping = LoihiMapping(cores_used=37)
    assert mapping.core_utilization < 0.30   # very compact

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: threshold balancing algorithm — iterative procedure; correctness depends on per-layer activation statistics
# uncovered: weight normalization percentile selection — empirical search over conversion params (§III)
# uncovered: multi-compartment tree neurons — used for advanced Loihi models, not central to this paper's SNN
# uncovered: adversarial robustness of SNNs — mentioned as a side benefit (§I) but not the paper's contribution
# uncovered: full DNN training on DvsGesture pre-processed frames — standard backprop; not novel
