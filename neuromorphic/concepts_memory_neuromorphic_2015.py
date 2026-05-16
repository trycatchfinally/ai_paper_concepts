"""
Indiveri and Liu (2015) — "Memory and information processing in neuromorphic systems"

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

# ── Memory taxonomy: brain vs. von Neumann (Fig. 1) ──────────────────────────
# The paper's central thesis: in brains, memory IS computation (co-located);
# in von Neumann machines, they are physically separated — the 'memory wall'.

class MemoryOrganization(Enum):
    HIERARCHICAL_SEPARATED  = auto()   # CPU cache → RAM → disk (von Neumann)
    DISTRIBUTED_COLOCATED   = auto()   # synapses = memory + compute (neuromorphic)

@dataclass
class MemoryHierarchyLevel:
    """One tier in a conventional CPU memory hierarchy (Fig. 1b)."""
    name:          str
    capacity_bits: int
    latency_ns:    float   # approximate access latency

@dataclass
class NeuromorphicSynapse:
    """
    In a neuromorphic system, the synapse is simultaneously memory storage and
    a non-linear operator performing distributed computation (§Introduction).
    weight encodes the stored value; update_weight() is the 'write' operation.
    """
    weight:      float = 0.0       # synaptic strength (paper: conductance)
    is_volatile: bool  = False     # volatile: weight decays without refresh

    def update_weight(self, delta: float) -> None:
        self.weight += delta

    def current(self, pre_spike: bool) -> float:
        """Post-synaptic current = weight × pre-synaptic activity."""
        return self.weight if pre_spike else 0.0


# ── Neuromorphic processor taxonomy ──────────────────────────────────────────
# Paper §I-IV surveys the design space along two axes:
#   clocking:  synchronous (clocked) vs. asynchronous (event-driven)
#   substrate: digital vs. mixed analog/digital

class ClockingScheme(Enum):
    SYNCHRONOUS  = auto()   # global clock; simpler verification, less bio-realistic
    ASYNCHRONOUS = auto()   # Address-Event Representation (AER); event-driven

class CircuitSubstrate(Enum):
    DIGITAL       = auto()  # SpiNNaker, TrueNorth: bit-exact, high precision
    MIXED_ANALOG  = auto()  # ROLLS, BrainScaleS: more biological, device mismatch

@dataclass
class NeuromorphicProcessorProfile:
    """Compact descriptor of a processor surveyed in the paper."""
    name:              str
    clocking:          ClockingScheme
    substrate:         CircuitSubstrate
    n_neurons:         int
    n_synapses:        int
    on_chip_learning:  bool    # paper distinguishes offline vs. online/on-chip

# Table of representative systems from the paper
SURVEYED_PLATFORMS: list[NeuromorphicProcessorProfile] = [
    NeuromorphicProcessorProfile(
        name="SpiNNaker",
        clocking=ClockingScheme.SYNCHRONOUS,
        substrate=CircuitSubstrate.DIGITAL,
        n_neurons=1_000_000,
        n_synapses=1_000_000_000,
        on_chip_learning=False,   # originally offline; STDP extensions added later
    ),
    NeuromorphicProcessorProfile(
        name="TrueNorth",
        clocking=ClockingScheme.SYNCHRONOUS,
        substrate=CircuitSubstrate.DIGITAL,
        n_neurons=1_048_576,
        n_synapses=268_435_456,
        on_chip_learning=False,
    ),
    NeuromorphicProcessorProfile(
        name="ROLLS (Indiveri lab)",
        clocking=ClockingScheme.ASYNCHRONOUS,
        substrate=CircuitSubstrate.MIXED_ANALOG,
        n_neurons=256,
        n_synapses=128_000,
        on_chip_learning=True,    # on-chip STDP and homeostatic plasticity
    ),
    NeuromorphicProcessorProfile(
        name="BrainScaleS",
        clocking=ClockingScheme.SYNCHRONOUS,
        substrate=CircuitSubstrate.MIXED_ANALOG,
        n_neurons=200_000,
        n_synapses=50_000_000,
        on_chip_learning=False,
    ),
]


# ── Address-Event Representation (AER) ───────────────────────────────────────
# Paper §II-B: asynchronous event-driven communication protocol.
# Each spike is encoded as an address packet; no clock synchronization required.

class AddressEvent(NamedTuple):
    """
    AER spike packet (paper: §II-B, also Liu & Delbruck 2010, ref [12]).
    address encodes the neuron identity; timestamp is relative to receipt.
    """
    address:   int     # neuron/axon address
    timestamp: float   # time of event (ms)

@dataclass
class AERBus:
    """
    Shared asynchronous bus implementing handshake protocol.
    Paper: enables asynchronous inter-core and inter-chip communication.
    """
    pending: list[AddressEvent] = field(default_factory=list)

    def send(self, evt: AddressEvent) -> None:
        self.pending.append(evt)

    def receive_all(self) -> list[AddressEvent]:
        evts = self.pending[:]
        self.pending.clear()
        return evts


# ── Spike-Timing Dependent Plasticity (STDP) ─────────────────────────────────
# Paper §III: on-chip learning; STDP adjusts synaptic weight based on
# relative spike timing of pre- and post-synaptic neurons.

@dataclass
class STDPSynapse:
    """
    Hebbian learning rule sensitive to spike timing (§III, also §ROLLS processor).
    Δw > 0 (potentiation / LTP) when pre fires before post (causal).
    Δw < 0 (depression  / LTD) when post fires before pre (anti-causal).
    """
    weight:      float = 0.5
    a_plus:      float = 0.01   # LTP amplitude
    a_minus:     float = 0.012  # LTD amplitude (slightly asymmetric)
    tau_plus:    float = 20.0   # LTP time constant (ms)
    tau_minus:   float = 20.0   # LTD time constant (ms)
    w_min:       float = 0.0
    w_max:       float = 1.0

    def update(self, pre_time: float, post_time: float) -> float:
        """
        Additive STDP rule: Δw = A+ exp(-|Δt|/τ+) if Δt>0 else -A- exp(-|Δt|/τ-).
        Δt = t_post - t_pre; positive Δt means pre fired first.
        """
        dt = post_time - pre_time
        if dt > 0:
            dw =  self.a_plus  * float(np.exp(-dt / self.tau_plus))
        else:
            dw = -self.a_minus * float(np.exp( dt / self.tau_minus))
        self.weight = float(np.clip(self.weight + dw, self.w_min, self.w_max))
        return dw


# ── Homeostatic plasticity ────────────────────────────────────────────────────
# Paper §III: necessary to stabilize STDP; neurons adjust threshold to maintain
# a target firing rate despite Hebbian weight changes.

@dataclass
class HomeostaticNeuron:
    """
    Neuron with intrinsic plasticity (homeostasis): threshold adapts to maintain
    target_rate (paper: 'adaptation and learning mechanisms analogous to biological
    nervous systems', §Abstract).
    """
    threshold:       float = 1.0
    target_rate:     float = 5.0    # target firing rate (Hz)
    adaptation_rate: float = 0.001  # η for threshold update
    current_rate:    float = 0.0    # estimated mean firing rate (Hz)

    def adapt_threshold(self) -> None:
        """δϑ = η (r - r*); threshold rises when firing too fast, falls when too slow."""
        self.threshold += self.adaptation_rate * (self.current_rate - self.target_rate)


# ── Canonical microcircuit ────────────────────────────────────────────────────
# Paper §Introduction, Fig. 1a: excitatory/inhibitory recurrent networks as
# 'basic computational primitives' for state-dependent processing.

@dataclass
class ExcitatoryInhibitoryMicrocircuit:
    """
    E-I network; paper: recurrent canonical microcircuit (§Introduction, Fig. 1a).
    Excitatory population (E) drives both itself and inhibitory population (I);
    I feeds back inhibition onto E — winner-take-all and attractor dynamics emerge.
    """
    n_exc: int = 100
    n_inh: int = 25
    w_ee:  float = 0.5   # E→E recurrent weight
    w_ei:  float = 0.8   # E→I weight
    w_ie:  float = 1.0   # I→E weight (inhibitory; subtracted)
    w_ii:  float = 0.2   # I→I weight

    def steady_state_rates(self, ext_input_e: float, ext_input_i: float) -> tuple[float, float]:
        """
        Linearised steady-state firing rates for E and I populations (stub).
        Full solution requires solving a self-consistent mean-field equation.
        """
        ...
        return (0.0, 0.0)


# ── Winner-Take-All circuit (sWTA) ───────────────────────────────────────────
# Paper §II: soft winner-take-all (sWTA) is a key primitive in analog neuromorphic
# circuits; implemented via shared inhibitory interneurons.

@dataclass
class SoftWinnerTakeAll:
    """
    soft-WTA (sWTA): all active neurons compete through shared inhibition;
    the most active neuron 'wins' but losers are suppressed, not silenced.
    Paper: 'CCN (cooperative and competitive network)' in ROLLS processor (§II-C).
    """
    n_units:   int
    inhibition: float = 0.3   # shared inhibitory weight

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Soft normalisation; inhibition suppresses below-mean units."""
        mean_act   = float(np.mean(inputs))
        suppressed = inputs - self.inhibition * mean_act
        return np.maximum(suppressed, 0.0)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_memory_co_location() -> None:
    """Synapse acts simultaneously as memory and compute."""
    syn = NeuromorphicSynapse(weight=0.7)
    assert syn.current(pre_spike=True)  == 0.7
    assert syn.current(pre_spike=False) == 0.0
    syn.update_weight(-0.1)
    assert abs(syn.weight - 0.6) < 1e-9

def test_example_aer_protocol() -> None:
    """AER bus collects and dispatches address events."""
    bus = AERBus()
    bus.send(AddressEvent(address=42, timestamp=10.0))
    bus.send(AddressEvent(address=7,  timestamp=10.5))
    evts = bus.receive_all()
    assert len(evts) == 2
    assert evts[0].address == 42

def test_example_stdp_ltp() -> None:
    """Pre fires before post → LTP (weight increase)."""
    syn = STDPSynapse(weight=0.5)
    dw = syn.update(pre_time=10.0, post_time=15.0)   # Δt = +5 ms → LTP
    assert dw > 0
    assert syn.weight > 0.5

def test_example_stdp_ltd() -> None:
    """Post fires before pre → LTD (weight decrease)."""
    syn = STDPSynapse(weight=0.5)
    dw = syn.update(pre_time=15.0, post_time=10.0)   # Δt = -5 ms → LTD
    assert dw < 0
    assert syn.weight < 0.5

def test_example_homeostasis() -> None:
    """Threshold rises when neuron fires too fast."""
    n = HomeostaticNeuron(threshold=1.0, target_rate=5.0, current_rate=20.0)
    old_thr = n.threshold
    n.adapt_threshold()
    assert n.threshold > old_thr

def test_example_swta() -> None:
    """Dominant unit stays high; weaker units suppressed."""
    swta = SoftWinnerTakeAll(n_units=4, inhibition=0.5)
    inputs = np.array([1.0, 0.5, 0.2, 0.1])
    out = swta.forward(inputs)
    assert out[0] > out[3]
    assert out[0] > 0

def test_example_platform_survey() -> None:
    """At least one surveyed platform supports on-chip learning."""
    learners = [p for p in SURVEYED_PLATFORMS if p.on_chip_learning]
    assert len(learners) >= 1

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: DPI (Differential Pair Integrator) circuit — core analog building block; requires transistor-level modeling
# uncovered: BrainScaleS wafer-scale integration — specific packaging, not the architectural concept
# uncovered: NEF (Neural Engineering Framework) mapping — Eliasmith's compiler; separate research lineage
# uncovered: short-term plasticity (STP) dynamics — mentioned in acronym list and §III; detailed equations not extracted
# uncovered: liquid state machines — cited as application but not developed in paper
# uncovered: deep belief networks on neuromorphic hardware — discussed in §IV; training details not in TeX header
