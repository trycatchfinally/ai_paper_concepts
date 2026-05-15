"""
Davies et al. (2018) — "Loihi: A Neuromorphic Manycore Processor with On-Chip Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import IntEnum
from typing import NamedTuple


# ── CUBA LIF neuron model ──────────────────────────────────────────────────────

# Paper adopts the CUBA (current-based) leaky-integrate-and-fire (LIF) model (§Spiking Neural Unit).
# Two continuous ODEs govern each neuron:
#   u_i(t) = Σ_{j≠i} w_{i,j} (α_u * σ_j)(t) + b_i          (eq. 1)
#   dv_i/dt = -v_i(t)/τ_v + u_i(t) − θ_i · σ_i(t)           (eq. 2)
# Loihi approximates these with fixed discrete time-steps.

@dataclass
class CompartmentState:
    u:         int = 0   # paper: u_i — synaptic response current (eq. 1); accumulates filtered input spikes
    v:         int = 0   # paper: v_i — membrane potential (eq. 2); fires when v ≥ θ
    threshold: int = 1   # paper: θ_i — firing threshold; 200 in the King analogy sense


@dataclass
class CompartmentConfig:
    decay_u:   int = 0   # paper: τ_u — controls how fast synaptic current decays each step
    decay_v:   int = 0   # paper: τ_v — controls leakiness of membrane integration (eq. 2)
    bias:      int = 0   # paper: b_i — constant bias injected into u each step (eq. 1)
    refractory: int = 0  # paper: configurable refractory delay per compartment (§Other Computational Primitives)
    noise_u:   bool = False  # paper: optional stochastic noise on u (§Stochastic noise)
    noise_v:   bool = False  # paper: optional stochastic noise on v (§Stochastic noise)


def step_compartment(
    state:  CompartmentState,
    cfg:    CompartmentConfig,
    synaptic_input: int,
) -> tuple[CompartmentState, bool]:
    # Discrete-time update implementing eqs. (1) and (2); returns (new_state, did_spike).
    # "Loihi approximates the above continuous time dynamics using a fixed-size discrete time-step model" (§Spiking Neural Unit)
    u_new = state.u - (state.u >> cfg.decay_u) + synaptic_input + cfg.bias  # leaky integration of current (eq. 1)
    v_new = state.v - (state.v >> cfg.decay_v) + u_new                      # membrane integration (eq. 2)
    fired = v_new >= state.threshold
    if fired:
        v_new = 0   # "v_i is reset to 0 right after a spiking event occurs" (§Spiking Neural Unit)
    return CompartmentState(u=u_new, v=v_new, threshold=state.threshold), fired


# ── Spike encoding ────────────────────────────────────────────────────────────

# Paper: "At some instant in time, one or more neurons might send out single-bit impulses, the spike" (§Spiking Neural Networks)
# Continuous form: σ(t) = Σ_k δ(t − t_k) where t_k is the k-th spike time.
# Discrete form: a 1 in the binary spike train at time-step t.

SpikeTrain = list[int]   # paper: σ_j — binary sequence; 1 = spike at that time-step, 0 = silent


# ── Synapse 5-tuple ───────────────────────────────────────────────────────────

class Synapse(NamedTuple):
    src:  int   # paper: i — source neuron index (§Network Connectivity Architecture)
    dst:  int   # paper: j — destination neuron index
    wgt:  int   # paper: wgt — signed integer weight; precision 1–9 bits depending on format
    dly:  int   # paper: dly — axonal delay in time-steps; supports polychronous dynamics (§Other Computational Primitives)
    tag:  int   # paper: tag — extra per-synapse variable; e.g., used as synaptic tag for reinforcement learning


# ── Spike trace (eq. 5) ───────────────────────────────────────────────────────

@dataclass
class SpikeTrace:
    value:   int   # paper: x[t] — 7-bit approximation computed with stochastic rounding (§Trace Evaluation)
    alpha:   int   # paper: α — per-step decay factor; small α → measures timing, large α → measures rate
    impulse: int   # paper: δ — amount added on each spike; δ=1 gives nearest-spike timing; δ=1−α^T_min gives rate

    def update(self, spike: int) -> None:
        # eq. (5): x[t] = α · x[t-1] + δ · s[t]
        # Hardware computes 7-bit approximation via stochastic rounding (§Trace Evaluation)
        self.value = (self.alpha * self.value >> 8) + self.impulse * spike


# ── Learning rule — product terms (Table 1) ───────────────────────────────────

class LearningTerm(IntEnum):
    # Paper: Table 1 — 4-bit encoding for product terms in the learning microcode (§Learning Rule Functional Form)
    X0  = 0    # presynaptic spike count (5-bit unsigned)
    X1  = 1    # 1st presynaptic trace (7-bit unsigned)
    X2  = 2    # 2nd presynaptic trace (7-bit unsigned)
    Y0  = 3    # postsynaptic spike count (5-bit unsigned)
    Y1  = 4    # 1st postsynaptic trace (7-bit unsigned)
    Y2  = 5    # 2nd postsynaptic trace (7-bit unsigned)
    Y3  = 6    # 3rd postsynaptic trace (7-bit unsigned)
    R0  = 7    # reward spike — 1-bit (§Other Computational Primitives)
    R1  = 8    # reward trace — 8-bit signed
    WGT = 9    # synaptic weight — 9-bit signed
    DLY = 10   # synaptic delay — 6-bit unsigned
    TAG = 11   # synaptic tag — 9-bit signed
    SGN_WGT = 12  # sign of weight (±1)
    SGN_DLY = 13  # sign of delay  (±1)
    SGN_TAG = 14  # sign of tag    (±1)
    CONST   = 15  # constant or scaling term (variant 1: 8-bit signed; variant 2: 4-bit mantissa × 2^exponent)


@dataclass
class LearningProduct:
    # One multiplicative term in the sum-of-products rule (eq. 4)
    terms:    list[LearningTerm]   # paper: V_{i,j} product inputs — each maps to a row in Table 1
    offsets:  list[int]            # paper: C_{i,j} — per-term signed constants added before multiplication
    scale:    int                  # paper: S_i — signed scalar applied to this product


def apply_learning_rule(
    products:  list[LearningProduct],
    term_vals: dict[LearningTerm, int],
    z_current: int,
) -> int:
    # eq. (4): z := z + Σ_i S_i · Π_j (V_{i,j} + C_{i,j})^{T_{i,j}}
    # "Transformations to apply to the synapse's state variables … in sum-of-products form" (§Learning Rule Functional Form)
    delta = 0
    for prod in products:
        val = prod.scale
        for term, offset in zip(prod.terms, prod.offsets):
            val *= (term_vals.get(term, 0) + offset)
    delta += val
    return z_current + delta


# ── Epoch-based STDP (eq. 3) as a special case of eq. 4 ──────────────────────

# Paper: pairwise nearest-neighbor STDP updates weight based on relative spike timing (§Baseline STDP)
#   Δw_{i,j} = −A⁻ · ℱ(t − t_i^post)    if presynaptic spike arrives
#              +A⁺ · ℱ(t − t_j^pre)     if postsynaptic neuron fires
# where ℱ(x) ≈ e^{-x/τ} · H(x)

@dataclass
class STDPConfig:
    A_minus:  float   # paper: A⁻ < 0 — depression amplitude (eq. 3)
    A_plus:   float   # paper: A⁺ > 0 — potentiation amplitude (eq. 3)
    tau:      float   # paper: τ > 0 — time constant for exponential decay (eq. 3)


def stdp_weight_update(
    cfg:            STDPConfig,
    pre_trace:      SpikeTrace,   # paper: x1 — approximates ℱ(t − t_j^pre)
    post_trace:     SpikeTrace,   # paper: y1 — approximates ℱ(t − t_i^post)
    pre_spiked:     bool,
    post_spiked:    bool,
    w_current:      int,
) -> int:
    # Epoch-based weight update; both cases evaluated at epoch boundary rather than event time.
    # "Delays the updating of all synaptic state to the end of a periodic learning epoch time T_epoch" (§Baseline STDP)
    delta = 0
    if pre_spiked:
        delta += int(cfg.A_minus * post_trace.value)   # depression: Δw ∝ A⁻ · y1 (eq. 3)
    if post_spiked:
        delta += int(cfg.A_plus  * pre_trace.value)    # potentiation: Δw ∝ A⁺ · x1 (eq. 3)
    return w_current + delta


# ── Network as directed multigraph ────────────────────────────────────────────

# Paper: "G = (N, S), where N is the set of neurons and S is a set of synapses (edges)" (§Network Connectivity Architecture)

@dataclass
class Network:
    n_neurons:  int                   # paper: |N|
    synapses:   list[Synapse] = field(default_factory=list)   # paper: S — each s ∈ S is a (i,j,wgt,dly,tag) 5-tuple


# ── Core resource constraints ─────────────────────────────────────────────────

NCX     = 1024    # paper: N_cx — max compartments per core (§Network Connectivity Architecture)
NSYN_KB = 128     # paper: N_syn — synaptic memory per core in KB
NAXOUT  = 4096    # paper: N_axout — max output axon slots (core-to-core fan-out edges) per core
NAXIN   = 4096    # paper: N_axin  — max input axon_id slots per core
NSDELAY = 8       # paper: N_sdelay — minimum synaptic delay units supported; larger delays trade against N_cx


@dataclass
class CoreMapping:
    compartments: int   # paper: neurons assigned to this core; must not exceed N_cx
    synaptic_kb:  int   # paper: fan-in synaptic state in KB; must not exceed N_syn (most often the binding constraint)
    axons_out:    int   # paper: core-to-core output edge slots; must not exceed N_axout
    axons_in:     int   # paper: axon_id input slots; must not exceed N_axin (second most limiting constraint)

    def is_valid(self) -> bool:
        return (
            self.compartments <= NCX
            and self.synaptic_kb  <= NSYN_KB
            and self.axons_out    <= NAXOUT
            and self.axons_in     <= NAXIN
        )


# ── Hierarchical (population) connectivity ────────────────────────────────────

# Paper: "hierarchical template network H = (T, E) where T is a set of disjoint neuron population types" (§Network Connectivity Architecture)
# Enables convolutional-style weight sharing; each population instance maps to the same template connectivity.

@dataclass
class PopulationType:
    type_id:  int   # paper: T ∈ T — population type identifier
    size:     int   # number of neurons in each instance of this type


@dataclass
class PopulationEdge:
    src_type:  PopulationType   # paper: T_src — source population type
    dst_type:  PopulationType   # paper: T_dst — destination population type
    synapses:  list[Synapse]    # paper: E ∈ E — template synapses applied to each (P_src, P_dst) instance pair


@dataclass
class PopulationSpike:
    dst_population:  int   # paper: P_dst — destination population (not per-core as in flat routing)
    src_index:       int   # paper: i ∈ P_src — source neuron index within its population
    edge_id:         int   # paper: identifies which edge connects T_src → T_dst when there are multiple


# ── Barrier synchronization ───────────────────────────────────────────────────

# Paper: "barrier synchronization mechanism … cores exchange barrier messages with neighboring cores" (§Mesh Operation)
# Two-phase protocol: (1) flush spikes in-flight; (2) propagate time-step-advance notification to all cores.

@dataclass
class BarrierState:
    time_step:      int        # paper: algorithmic time t; advances to t+1 after both barrier phases complete
    neighbors_acked: set[int] = field(default_factory=set)   # paper: cores that have sent their phase-1 barrier message

    def receive_phase1(self, neighbor_id: int, total_neighbors: int) -> bool:
        # Phase 1: collect acknowledgements from all neighbors, confirming their spikes are sent.
        self.neighbors_acked.add(neighbor_id)
        return len(self.neighbors_acked) == total_neighbors   # ready to broadcast phase 2

    def advance(self) -> None:
        # Phase 2 received: advance algorithmic time and reset for next step.
        # "Cores advance their time-step and proceed to update compartments for time t+1" (§Mesh Operation)
        self.time_step += 1
        self.neighbors_acked.clear()


# ── Dendritic compartment tree ────────────────────────────────────────────────

# Paper: "neurons … decomposed into a tree of compartment units … only the root (soma) generates spike outputs" (§Other Computational Primitives)

@dataclass
class DendriticNode:
    compartment: CompartmentState
    children:    list[DendriticNode] = field(default_factory=list)
    join_fn:     str = "sum"   # paper: configurable join function at each junction; e.g., "sum", "max"

    def is_soma(self) -> bool:
        return len(self.children) > 0   # paper: root of the tree is the soma; only soma fires (§Other Computational Primitives)


# ── Spiking LCA / LASSO sketch ────────────────────────────────────────────────

# Paper: S-LCA (Spiking Locally Competitive Algorithm) solves LASSO — ℓ1-minimizing sparse coding.
# "Average spike rates of the neurons will converge to a fixed point identical to the solution of the optimization problem" (§Computation with Spikes)
# Architecture: each neuron i receives correlation b_i between input data and a dictionary feature;
# lateral inhibitory synapses enforce competition.  Network runs until spike rates stabilize.

@dataclass
class LCANeuron:
    bias:      int   # paper: b_i — correlation of input with this neuron's dictionary feature
    inhibit:   list[tuple[int, int]] = field(default_factory=list)   # paper: (j, w_{i,j}<0) lateral inhibitory synapses


def run_lca_step(neurons: list[LCANeuron], states: list[CompartmentState], cfgs: list[CompartmentConfig]) -> list[bool]:
    # One time-step of S-LCA; returns spike vector.
    # "neuron with the largest external input … spikes earliest, causing immediate inhibition" (§Computation with Spikes)
    synaptic_inputs = [cfg.bias for cfg in cfgs]
    spikes = [False] * len(neurons)
    for i, (state, cfg) in enumerate(zip(states, cfgs)):
        new_state, fired = step_compartment(state, cfg, synaptic_inputs[i])
        states[i] = new_state
        spikes[i] = fired
    # Propagate lateral inhibition for next step (simplified; real chip routes via NoC)
    for i, neuron in enumerate(neurons):
        if spikes[i]:
            for j, w in neuron.inhibit:
                synaptic_inputs[j] += w   # inhibitory weight is negative
    return spikes


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_compartment_fires_at_threshold() -> None:
    # §Spiking Neural Unit: v crosses θ → spike and reset
    cfg   = CompartmentConfig(decay_u=0, decay_v=0, bias=0)
    state = CompartmentState(u=0, v=0, threshold=10)
    state, fired = step_compartment(state, cfg, synaptic_input=10)
    assert fired
    assert state.v == 0   # reset after firing


def test_example_compartment_leaks_without_input() -> None:
    # eq. (2): membrane decays when no input — leaky integration
    cfg   = CompartmentConfig(decay_u=1, decay_v=1, bias=0)   # decay_v=1 → halve v each step
    state = CompartmentState(u=0, v=100, threshold=200)
    state, fired = step_compartment(state, cfg, synaptic_input=0)
    assert not fired
    assert state.v < 100   # leaked


def test_example_spike_trace_timing_mode() -> None:
    # §Trace Evaluation: δ=1 → trace saturates on spike, decays between spikes → measures timing
    trace = SpikeTrace(value=0, alpha=200, impulse=1)
    trace.update(spike=1)
    assert trace.value == 1   # impulse applied
    trace.update(spike=0)
    assert trace.value < 1    # decay between spikes


def test_example_synapse_tuple() -> None:
    # §Network Connectivity Architecture: synapse carries all five fields
    s = Synapse(src=0, dst=5, wgt=7, dly=2, tag=0)
    assert s.wgt == 7
    assert s.dly == 2


def test_example_core_resource_validation() -> None:
    # §Network Connectivity Architecture: mapping violating N_cx must be rejected
    valid   = CoreMapping(compartments=1024, synaptic_kb=128, axons_out=4096, axons_in=4096)
    invalid = CoreMapping(compartments=1025, synaptic_kb=128, axons_out=4096, axons_in=4096)
    assert valid.is_valid()
    assert not invalid.is_valid()


def test_example_stdp_potentiation() -> None:
    # §Baseline STDP: postsynaptic spike with non-zero pre-trace → weight increase
    cfg        = STDPConfig(A_minus=-1.0, A_plus=1.0, tau=20.0)
    pre_trace  = SpikeTrace(value=50, alpha=200, impulse=1)
    post_trace = SpikeTrace(value=0,  alpha=200, impulse=1)
    w_new = stdp_weight_update(cfg, pre_trace, post_trace, pre_spiked=False, post_spiked=True, w_current=10)
    assert w_new > 10   # potentiation


def test_example_stdp_depression() -> None:
    # §Baseline STDP: presynaptic spike with non-zero post-trace → weight decrease
    cfg        = STDPConfig(A_minus=-1.0, A_plus=1.0, tau=20.0)
    pre_trace  = SpikeTrace(value=0,  alpha=200, impulse=1)
    post_trace = SpikeTrace(value=50, alpha=200, impulse=1)
    w_new = stdp_weight_update(cfg, pre_trace, post_trace, pre_spiked=True, post_spiked=False, w_current=10)
    assert w_new < 10   # depression


def test_example_barrier_advance() -> None:
    # §Mesh Operation: barrier advances time-step after all neighbors acknowledged
    b = BarrierState(time_step=0)
    ready = b.receive_phase1(neighbor_id=1, total_neighbors=2)
    assert not ready
    ready = b.receive_phase1(neighbor_id=2, total_neighbors=2)
    assert ready
    b.advance()
    assert b.time_step == 1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: NoC dimension-order routing — message routing algorithm; hardware detail, not a data model
# uncovered: sparse synapse compression formats — three compressed matrix forms; encoding detail
# uncovered: variable synaptic weight precision (1–9 bits) — packing logic, not a conceptual structure
# uncovered: stochastic rounding for 7-bit trace approximation — arithmetic detail (§Trace Evaluation)
# uncovered: asynchronous bundled-data pipeline (CAST/CSP) — circuit methodology; no Python analogue
# uncovered: x86 embedded core management — software interface layer, not the SNN model
# uncovered: LASSO convergence proof — mathematical result; code adds no insight (§Computation with Spikes)
# uncovered: polychronous dynamics — spike synchronization over multiple timescales; no closed form given (§Other Computational Primitives)
# uncovered: Neural Sampling / MCMC via stochastic noise — algorithm sketch only; full treatment in cited ref [9]
# uncovered: hierarchical population spike routing with compression factor — described qualitatively; no algorithm given
