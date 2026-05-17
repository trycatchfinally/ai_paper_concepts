"""
Markovic, Mizrahi, Querlioz, Grollier (2020) — "Physics for Neuromorphic Computing"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple, cast
import numpy as np

# ── Von Neumann Bottleneck ──────────────────────────────────────────────────────
# Paper: "von Neumann bottleneck" — current electronics separates memory (synapses)
# from computing (neurons), forcing data to shuttle between them. In-memory computing
# colocates both, as in the biological brain.

class ComputingParadigm(Enum):
    VON_NEUMANN    = "von_neumann"    # memory + compute separated; data must move
    IN_MEMORY      = "in_memory"      # memory and compute colocated (neuromorphic goal)

# ── Energy Comparison: Brain vs. Supercomputer ─────────────────────────────────
# Box 1: Brain operates for 6 years on 1,000 kW·h; BERT trains in 80 hours on
# 64 Tesla V100 GPUs using the same energy budget.

class EnergyBudget(NamedTuple):
    label:            str
    power_watts:      float   # steady-state power draw
    neurons:          int     # biological neurons or network parameters
    synapses:         int     # biological synapses or tunable weights
    spike_energy_pJ:  float   # energy per spike / weight update (pJ)

HUMAN_BRAIN = EnergyBudget(
    label           = "Human Brain",
    power_watts     = 20.0,          # ~20 W (Box 1)
    neurons         = 100_000_000_000,   # 10^11
    synapses        = 1_000_000_000_000_000,  # 10^15
    spike_energy_pJ = 60.0,          # 60 pJ per neuron spike (Box 1)
)

BERT_GPU_CLUSTER = EnergyBudget(
    label           = "BERT on 64×V100",
    power_watts     = 1_000_000 / 0.0889,  # 1,000 kW·h / 80 h ≈ 12.5 MW (Box 1)
    neurons         = 0,
    synapses        = 100_000_000,   # 10^8 tunable weights (Box 1)
    spike_energy_pJ = 100.0,         # ~100 pJ per weight modification (Box 1)
)

# ── Memristive Synapse ──────────────────────────────────────────────────────────
# "Memristive devices, also called resistive switching devices, are nanoscale resistors
# with non-volatile analog conductance states tunable by an applied voltage." (§ CMOS/memristive)
# A synapse is modelled as a conductance G (Siemens); two devices per signed weight.

@dataclass
class Memristor:
    conductance: float        # G_ij — paper uses G; units Siemens
    volatile:    bool = False # volatile → short-term memory; non-volatile → long-term

    # Physical mechanisms that produce resistive switching (Fig. 2):
    #   filamentary (oxide/conductive bridge), chalcogenide phase-change,
    #   van der Waals heterostructure, organic electrochemical, Josephson junction,
    #   magnetic tunnel junction — all mapped to a single conductance value here.

    def apply_voltage(self, voltage: float, delta_G: float) -> None:
        """Simplified weight-update stub; real devices are non-linear (§ device challenges)."""
        # Paper: non-linearity "will indeed typically prevent backpropagation to converge"
        self.conductance = max(0.0, self.conductance + delta_G)

class MemristorState(Enum):
    HIGH_CONDUCTANCE = "HRS→LRS"   # low-resistance state — Fig. 2 top row (green)
    LOW_CONDUCTANCE  = "LRS→HRS"   # high-resistance state — Fig. 2 bottom row (red)

# ── Memristive Crossbar: MAC via Kirchhoff's Laws ──────────────────────────────
# Fig. 1b: crossbar array where current at column j = Σ_i V_i × G_ij
# This is the Multiply-And-Accumulate (MAC) operation realized in physics,
# not in silicon logic. "Two memristors are necessary for one signed weight."

@dataclass
class CrossbarArray:
    """
    Rows = pre-synaptic neurons (voltage sources V_i).
    Columns = post-synaptic neurons (current collectors I_j).
    conductances[i][j] = G_ij for the memristor at (row i, col j).
    """
    conductances: np.ndarray  # shape (n_pre, n_post); dtype float

    def forward(self, voltages: np.ndarray) -> np.ndarray:
        """
        I_j = Σ_i V_i · G_ij  — Kirchhoff's current law (KCL).
        paper: "directly implement the multiply-and-accumulate operation
                through Kirchhoff's laws"
        """
        return cast(np.ndarray, voltages @ self.conductances)  # shape (n_post,)

    @property
    def sneak_path_limited_size(self) -> str:
        """
        Paper: "purely resistive arrays have a limited size due to current sneak paths"
        Max practical size ~few hundred × few hundred for devices with nonlinear I–V.
        """
        return "~hundreds×hundreds without selector devices"

# ── Artificial Neuron Activation ────────────────────────────────────────────────
# In deep AI networks: formal neuron = non-linear function on a real-valued input.
# Activation must be non-linear (sigmoid, ReLU) to regulate information across layers.

def relu(x: float) -> float:
    """ReLU — paper: "such as a sigmoid or a Rectified-Linear Unit (ReLu)" (§ AI approach)."""
    return max(0.0, x)

def sigmoid(x: float) -> float:
    """Sigmoid — alternative activation mentioned alongside ReLU."""
    import math
    return 1.0 / (1.0 + math.exp(-x))

# ── Leaky Integrate-and-Fire (LIF) Neuron ──────────────────────────────────────
# Biological neurons spike when membrane potential crosses a threshold; between spikes
# the membrane potential decays (leaks). Mott insulators can implement this in physics:
# "locally triggers the transition to a conductive state ... slowly relaxes back"
# Paper §: Matching neuroscience-inspired concepts to hardware; Ref. 48, 49.

@dataclass
class LIFNeuron:
    threshold:    float = 1.0    # V_th — spike emitted when potential ≥ threshold
    leak:         float = 0.1    # τ_leak — fraction of potential lost per time step
    potential:    float = 0.0    # V_m — membrane potential; paper: "soma dynamics"
    refractory:   int   = 0      # steps remaining in refractory period (post-spike)

    def step(self, input_current: float) -> bool:
        """
        Returns True if neuron fires a spike.
        Physical analogue: Mott insulator avalanche → conductive state (depolarisation)
        followed by relaxation to insulating state (repolarisation).
        """
        if self.refractory > 0:
            self.refractory -= 1
            return False
        self.potential = self.potential * (1.0 - self.leak) + input_current
        if self.potential >= self.threshold:
            self.potential = 0.0    # reset after spike
            self.refractory = 2
            return True             # spike emitted
        return False

# ── Short-Term vs. Long-Term Synaptic Memory ───────────────────────────────────
# Conductive bridge devices (Fig. 2a) emulate dual timescales:
# infrequent pulses → filament shrinks → short-term (volatile) memory
# frequent pulses   → filament stabilises → long-term (non-volatile) memory

@dataclass
class ConductiveBridgeSynapse:
    conductance:   float = 0.0
    filament_size: float = 0.0   # proxy for conductive filament extent

    def pulse(self, amplitude: float, dt_since_last: float) -> None:
        """
        Low amplitude / infrequent → short-term potentiation (STP).
        High amplitude / frequent  → long-term potentiation (LTP).
        Paper Refs. 46, 47: "filament shrinks back, giving rise to short-term, leaky memory"
        """
        decay = self.filament_size * dt_since_last * 0.1   # leaky relaxation
        self.filament_size = max(0.0, self.filament_size - decay + amplitude)
        self.conductance = self.filament_size              # conductance tracks filament

# ── Spike-Timing-Dependent Plasticity (STDP) ───────────────────────────────────
# Fig. 3b: "synaptic weight of synapses is modified solely depending on the timing
# of spikes occurring on both sides of a synapse"
# ΔW > 0 when pre-synaptic spike arrives before post-synaptic spike (Δt > 0).
# ΔW < 0 when pre-synaptic spike arrives after  post-synaptic spike (Δt < 0).
# Memristors implement this locally without backpropagation (§ unsupervised learning).

@dataclass
class STDPSynapse:
    weight:   float = 0.5    # synaptic weight; paper: ΔW
    A_plus:   float = 0.05   # potentiation amplitude
    A_minus:  float = 0.05   # depression amplitude
    tau:      float = 20.0   # time constant (ms)

    def update(self, delta_t: float) -> None:
        """
        delta_t = t_post − t_pre  (ms).
        delta_t > 0 → pre before post → potentiation (Hebb rule: fire together, wire together).
        delta_t < 0 → post before pre → depression.
        Paper: "unlike error backpropagation, this learning strategy is spatially local"
        """
        import math
        if delta_t > 0:
            self.weight += self.A_plus  * math.exp(-delta_t / self.tau)
        else:
            self.weight -= self.A_minus * math.exp( delta_t / self.tau)
        self.weight = max(0.0, min(1.0, self.weight))   # clip to [0, 1]

# ── Reservoir Computing with a Single Oscillator ───────────────────────────────
# Fig. 4a: one physical oscillator multiplexed in time emulates a full recurrent
# network. The oscillator output is sampled at N "virtual neuron" time steps;
# a linear readout combines these samples.
# Paper Ref. 71: spintronic nano-oscillator demonstrated state-of-the-art performance.

@dataclass
class ReservoirComputer:
    """
    Time-multiplexed reservoir: one oscillator, N virtual nodes.
    Input u(t) is masked before injection; output = W_out @ state.
    Paper: "emulate a full neural network with a single oscillator multiplexed in time"
    """
    n_virtual_nodes: int
    theta:           float            # time between virtual nodes (sampling interval)
    W_out:           np.ndarray       # readout weights; shape (n_classes, n_virtual_nodes)

    def collect_states(self, oscillator_output: np.ndarray) -> np.ndarray:
        """
        Sample oscillator at n_virtual_nodes evenly spaced points.
        oscillator_output: 1-D array of raw voltage samples at fine resolution.
        Returns state vector of shape (n_virtual_nodes,).
        """
        step = len(oscillator_output) // self.n_virtual_nodes
        return oscillator_output[::step][:self.n_virtual_nodes]

    def classify(self, state: np.ndarray) -> int:
        """Linear combination of states → class index. Paper: "linear readout." """
        scores = self.W_out @ state
        return int(np.argmax(scores))

# ── Stochasticity as a Feature ──────────────────────────────────────────────────
# Box 2: ion channels open/close stochastically (10% fluctuations); synaptic release
# probability ~25%. Paper interprets this as maximising information/energy ratio.
# Superparamagnetic tunnel junctions are fully stochastic nano-neurons (Fig. 2j, Ref. 72).
# Variability of memristors exploited for Markov Chain Monte Carlo sampling (Ref. 94).

class StochasticDevice(Enum):
    SUPERPARAMAGNETIC_TUNNEL_JUNCTION = "SMTJ"  # fully stochastic; natural RNG
    VOLATILE_MEMRISTOR                = "volatile_memristor"  # noise as a feature
    PHASE_CHANGE_NEURON               = "PCM_neuron"          # stochastic phase transition

def population_coding(
    basis_outputs: np.ndarray,   # outputs of N stochastic oscillators
    W_decode:      np.ndarray,   # shape (n_functions, N)
) -> np.ndarray:
    """
    Average over a population of noisy devices to suppress individual noise.
    Paper Ref. 96: "neural-like computing with populations of superparamagnetic basis functions"
    basis_outputs: shape (N,); W_decode: shape (n_functions, N).
    """
    return cast(np.ndarray, W_decode @ basis_outputs)  # linear combination of population responses

# ── Technology Comparison (Table 1) ────────────────────────────────────────────

class NeuromorphicTechnology(NamedTuple):
    name:              str
    connection_type:   str
    min_neuron_um:     float   # minimum lateral neuron size (µm)
    min_synapse_um:    float   # minimum lateral synapse size (µm)
    on_chip_learning:  bool
    advantages:        str
    disadvantages:     str

TECHNOLOGIES: list[NeuromorphicTechnology] = [
    NeuromorphicTechnology(
        name            = "CMOS neurons+synapses",
        connection_type = "wires",
        min_neuron_um   = 10.0,
        min_synapse_um  = 10.0,
        on_chip_learning= True,       # commercial, mature
        advantages      = "commercial maturity",
        disadvantages   = "large area, no in-memory computing",
    ),
    NeuromorphicTechnology(
        name            = "Resistive switching synapses + CMOS neurons",
        connection_type = "wires",
        min_neuron_um   = 100.0,      # CMOS neuron still large
        min_synapse_um  = 10e-3,      # ~10 nm
        on_chip_learning= False,      # inference chips exist; learning still challenging
        advantages      = "nanoscale synapse, technology-ready",
        disadvantages   = "large neuron size, complex wiring",
    ),
    NeuromorphicTechnology(
        name            = "Photonic synapses+neurons",
        connection_type = "light",
        min_neuron_um   = 10.0,
        min_synapse_um  = 1.0,
        on_chip_learning= False,
        advantages      = "wavelength multiplexing, can be totally passive (zero energy)",
        disadvantages   = "large neuron/synapse, laser dissipation",
    ),
    NeuromorphicTechnology(
        name            = "Spintronic synapses+neurons",
        connection_type = "microwaves",
        min_neuron_um   = 0.020,      # ~20 nm
        min_synapse_um  = 0.010,      # ~10 nm
        on_chip_learning= False,      # chips coming; scalability to be demonstrated
        advantages      = "nanoscale synapses and neurons, near-commercial",
        disadvantages   = "scalability to be demonstrated",
    ),
    NeuromorphicTechnology(
        name            = "Superconductive synapses+neurons (Josephson junction)",
        connection_type = "microwaves",
        min_neuron_um   = 0.020,      # ~20 nm
        min_synapse_um  = 0.020,
        on_chip_learning= False,
        advantages      = "ultra-low energy, all-identical spikes (flux quanta)",
        disadvantages   = "scalability unproven, cryogenic requirement",
    ),
]

# ── Algorithm–Hardware Co-design Challenges ─────────────────────────────────────
# Paper §: "Algorithms and physical computing substrates should be developed hand in hand"
# Two core device-level learning challenges:
#   1. Precision: backprop requires weight updates < 0.1% of weight value (vanishing gradients).
#      Noisy nanodevices cannot vary continuously enough for standard 32-bit float updates.
#   2. Linearity: non-linear memristor I–V prevents backprop convergence.
# Mitigations catalogued by the paper:
#   - binary weights (simplifies hardware, inference-phase state-of-the-art)
#   - multi-device synapses (average out non-linearity, Ref. 58)
#   - capacitor-for-learning + periodic transfer to non-volatile memristor (Ref. 34)
#   - device variability as asset: Braindrop, MCMC sampling (Refs. 100, 94)

@dataclass
class BackpropChallenge:
    weight:           float         # current weight value (e.g. 0.5)
    required_delta:   float         # target Δw from gradient (e.g. 0.0003)
    device_step_size: float         # smallest achievable conductance step

    def is_achievable(self) -> bool:
        """Returns False when device granularity is too coarse for the required update."""
        return abs(self.required_delta) >= self.device_step_size

# ── 3-D Crossnet Interconnect ───────────────────────────────────────────────────
# Paper Ref. 33, 98: stacking crossbar arrays vertically to exceed 2-D fan-out limits.
# Brain: ~10,000 synapses per neuron; CMOS 2-D wiring cannot match this density.

class CrossnetLayer(NamedTuple):
    layer_index:     int
    n_rows:          int    # pre-synaptic neurons per layer
    n_cols:          int    # post-synaptic neurons per layer

def build_3d_crossnet(
    layer_specs: list[tuple[int, int]],
) -> list[CrossnetLayer]:
    """
    Returns a stack of crossbar layers.
    Paper: "3-D crossnets in which memristor crossbar arrays are stacked on top of each other"
    """
    return [CrossnetLayer(i, rows, cols) for i, (rows, cols) in enumerate(layer_specs)]

# ── Examples ────────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_crossbar_mac() -> None:
    # MAC via Kirchhoff's laws: weighted sum of voltages × conductances
    G = np.array([[0.8, 0.2], [0.3, 0.7]])
    crossbar = CrossbarArray(conductances=G)
    V = np.array([1.0, 0.5])
    I = crossbar.forward(V)
    assert I.shape == (2,)
    # I[0] = 1.0*0.8 + 0.5*0.3 = 0.95; I[1] = 1.0*0.2 + 0.5*0.7 = 0.55
    assert abs(I[0] - 0.95) < 1e-9
    assert abs(I[1] - 0.55) < 1e-9

def test_example_lif_spike() -> None:
    # LIF neuron fires when membrane potential crosses threshold
    neuron = LIFNeuron(threshold=1.0, leak=0.0)
    fired = False
    for _ in range(20):
        fired = neuron.step(0.1)
        if fired:
            break
    assert fired, "LIF neuron should have fired after sufficient input"

def test_example_stdp_potentiation() -> None:
    # pre before post (Δt > 0) → weight increases
    syn = STDPSynapse(weight=0.5)
    syn.update(delta_t=10.0)     # pre fires 10 ms before post
    assert syn.weight > 0.5

def test_example_stdp_depression() -> None:
    # post before pre (Δt < 0) → weight decreases
    syn = STDPSynapse(weight=0.5)
    syn.update(delta_t=-10.0)    # post fires 10 ms before pre
    assert syn.weight < 0.5

def test_example_conductive_bridge_stm_ltm() -> None:
    # infrequent weak pulses → small filament (STP); frequent large pulses → large filament (LTP)
    syn_stp = ConductiveBridgeSynapse()
    syn_stp.pulse(amplitude=0.1, dt_since_last=5.0)   # large gap → decay dominates
    syn_ltp = ConductiveBridgeSynapse()
    syn_ltp.pulse(amplitude=1.0, dt_since_last=0.01)  # tiny gap → filament grows
    assert syn_ltp.conductance > syn_stp.conductance

def test_example_reservoir_classify() -> None:
    # single oscillator time-multiplexed into N virtual nodes → linear readout
    rng = np.random.default_rng(0)
    N = 8
    W_out = rng.standard_normal((3, N))
    rc = ReservoirComputer(n_virtual_nodes=N, theta=1.0, W_out=W_out)
    raw = rng.standard_normal(100)
    state = rc.collect_states(raw)
    assert state.shape == (N,)
    label = rc.classify(state)
    assert 0 <= label < 3

def test_example_energy_comparison() -> None:
    # brain energy per spike (60 pJ) is lower than estimated GPU weight update (100 pJ)
    assert HUMAN_BRAIN.spike_energy_pJ < BERT_GPU_CLUSTER.spike_energy_pJ
    # brain has far more synapses than BERT
    assert HUMAN_BRAIN.synapses > BERT_GPU_CLUSTER.synapses * 1_000_000

def test_example_technology_table() -> None:
    # spintronic and superconductive devices have sub-100 nm feature sizes
    small = [t for t in TECHNOLOGIES if t.min_synapse_um < 0.1]
    assert len(small) >= 2

def test_example_backprop_challenge() -> None:
    # device step 0.01 cannot achieve required update of 0.0003 (vanishing gradient)
    challenge = BackpropChallenge(weight=0.5, required_delta=0.0003, device_step_size=0.01)
    assert not challenge.is_achievable()

def test_example_3d_crossnet() -> None:
    # stacking three crossbar layers for higher connectivity
    net = build_3d_crossnet([(100, 200), (200, 150), (150, 10)])
    assert len(net) == 3
    assert net[0].n_cols == 200

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: photonic neural network architectures (interferometers, waveguides, phase-change coatings) — spatial/optical setup is hard to model in pure Python without a photonics library
# uncovered: Josephson junction rapid single flux quantum (RSFQ) circuits — requires superconductor circuit simulation beyond numpy
# uncovered: van der Waals heterostructure memristors (2-D material ionic switching) — physics of oxygen vacancy concentration needs PDE/FEM solver
# uncovered: quantum neuromorphic crossover (quantum superposition for parallelism, Refs. 101-103) — needs quantum circuit simulator
# uncovered: Braindrop mixed-signal architecture (transistor mismatch as basis functions, Ref. 100) — circuit-level, not algorithmically representable in Python
# uncovered: spintronic nano-oscillator vowel recognition experiment (4 coupled oscillators, Ref. 97) — detailed RF coupling physics omitted; reservoir computing example captures the spirit
# uncovered: backpropagation convergence proofs for non-linear devices — mathematical argument; code adds no insight
