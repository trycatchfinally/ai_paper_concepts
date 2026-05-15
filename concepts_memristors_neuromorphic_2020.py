"""
Mehonic et al. (2020) — "Memristors -- from In-memory computing, Deep Learning
Acceleration, Spiking Neural Networks, to the Future of Neuromorphic and Bio-inspired
Computing"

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

# ── Memristive device fundamentals (§1) ──────────────────────────────────────
# A memristor is a two-terminal device whose resistance depends on the history
# of applied electrical stimuli — a 'resistor with memory' (§1.1).

class ResistanceState(Enum):
    HRS = auto()   # High-Resistance State (logic '0' / RESET state)
    LRS = auto()   # Low-Resistance State  (logic '1' / SET state)

@dataclass
class MemristorDevice:
    """
    Abstract memristive device (§1.1).
    Two key classes covered in the paper:
      - ReRAM (Resistive Random Access Memory): conductive filament formation
      - PCM  (Phase-Change Memory): amorphous ↔ crystalline phase transitions
    resistance_state serves as the additional logic state variable (§2)
    that complements the voltage-based logic of CMOS.
    """
    device_type:       str             # 'ReRAM' | 'PCM' | 'MRAM'
    hrs_resistance:    float = 1e6     # Ω; high-resistance (insulating) state
    lrs_resistance:    float = 1e3     # Ω; low-resistance (conducting) state
    state:             ResistanceState = ResistanceState.HRS
    conductance:       float = 1e-6    # G (Siemens); programmed analog value

    @property
    def resistance(self) -> float:
        """Discrete binary resistance (ignores multi-level analog state)."""
        return self.hrs_resistance if self.state == ResistanceState.HRS else self.lrs_resistance

    def set_pulse(self) -> None:
        """SET: HRS → LRS transition; §1.1 'SET process'."""
        self.state = ResistanceState.LRS
        self.conductance = 1.0 / self.lrs_resistance

    def reset_pulse(self) -> None:
        """RESET: LRS → HRS transition; §1.1 'RESET process'."""
        self.state = ResistanceState.HRS
        self.conductance = 1.0 / self.hrs_resistance

    def program_conductance(self, target_g: float) -> None:
        """
        Analog programming to a target conductance (§1, Fig. 3b).
        Real devices require iterative closed-loop pulse application.
        Paper: 'it is possible to program a memristive device to a certain
        desired resistance value through iterative programming' (§2).
        """
        self.conductance = float(np.clip(
            target_g,
            1.0 / self.hrs_resistance,
            1.0 / self.lrs_resistance,
        ))


# ── Accumulative (spike-like) behaviour of PCM (§2, Fig. 3c) ─────────────────

@dataclass
class AccumulativePCMDevice:
    """
    PCM device with accumulative behaviour (§2, Fig. 3c).
    Successive SET pulses progressively decrease resistance (increase conductance).
    This accumulation maps naturally to synaptic potentiation in STDP learning.
    """
    conductance:    float = 1e-7    # initial (fully amorphous = HRS)
    step_size:      float = 5e-8    # conductance increment per SET pulse
    g_max:          float = 1e-3    # fully crystalline (LRS)

    def apply_set_pulse(self) -> None:
        """One SET pulse → incremental conductance increase (paper §2)."""
        self.conductance = min(self.conductance + self.step_size, self.g_max)


# ── Memristive crossbar: matrix-vector multiplication (§2, §3) ───────────────
# Core primitive: Ohm's law (I = GV) + Kirchhoff's current law (I_col = Σ G_ij V_j).
# Result: y = Ax in O(1) parallel time — replaces O(N²) sequential multiply-accumulate.

@dataclass
class MemristiveCrossbar:
    """
    2-D crossbar array (§2, §3).
    Rows = input voltages (x); columns = output currents (y ∝ Ax).
    conductances[i, j] is the device at row i, column j.
    Paper §2: 'elements of A are mapped linearly to conductance values;
    x values mapped to read voltages; result is proportional to resulting current'.
    """
    conductances: np.ndarray   # shape (n_out, n_in), units Siemens

    @classmethod
    def from_weight_matrix(cls, W: np.ndarray,
                            g_min: float = 1e-6,
                            g_max: float = 1e-3) -> MemristiveCrossbar:
        """
        Map weight matrix W (possibly signed) to conductance pairs.
        Signed weights require differential pair (G+ - G-); simplified here to
        positive conductances mapped from [min(W), max(W)] → [g_min, g_max].
        """
        w_min, w_max = float(W.min()), float(W.max())
        g = g_min + (g_max - g_min) * (W - w_min) / max(w_max - w_min, 1e-12)
        return cls(conductances=g.astype(np.float64))

    def multiply(self, input_voltages: np.ndarray) -> np.ndarray:
        """
        Analogue matrix-vector multiply: y_j = Σ_i G_ji · V_i.
        Kirchhoff's current summation law — O(1) in hardware (§2).
        """
        result: np.ndarray = self.conductances @ input_voltages
        return result


# ── In-memory computing logic (§2) ───────────────────────────────────────────
# Resistance as an additional logic state variable enables operations that
# interact voltage and resistance — 'memristive logic' (§2).

class MemristiveLogicOp(NamedTuple):
    """
    Abstract memristive logic gate (§2).
    input_states: tuple of resistances states feeding the gate.
    output_state: resulting resistance state (logic output).
    """
    op_name:       str
    input_states:  tuple[ResistanceState, ...]
    output_state:  ResistanceState


def implication_logic(s: ResistanceState, t: ResistanceState) -> ResistanceState:
    """
    Material implication (IMP) gate — the simplest universal primitive for
    memristive logic (§2 reference to memristive logic work).
    s IMP t = NOT s OR t.
    """
    s_bit = 0 if s == ResistanceState.LRS else 1
    t_bit = 0 if t == ResistanceState.LRS else 1
    result_bit = (not bool(s_bit)) or bool(t_bit)
    return ResistanceState.LRS if result_bit else ResistanceState.HRS


# ── Compressed sensing with in-memory computing (§2, Fig. 4) ─────────────────

@dataclass
class CompressedSensingUnit:
    """
    Compressed sensing M×N measurement matrix stored in crossbar (§2, Fig. 4).
    Compression: y = Mx (M < N) performed in O(1) via crossbar.
    Recovery: iterative AMP algorithm reuses the same crossbar for Mᵀ multiply.
    Paper: 50% compression of 128×128 image demonstrated.
    """
    measurement_matrix: np.ndarray   # shape (M, N); M < N

    def compress(self, signal: np.ndarray) -> np.ndarray:
        """y = Mx; O(1) in memristive hardware via Ohm+Kirchhoff."""
        result: np.ndarray = self.measurement_matrix @ signal
        return result

    def approx_recover(self, y: np.ndarray, n_iter: int = 10) -> np.ndarray:
        """
        Approximate message passing (AMP) recovery (stub).
        Each iteration performs both M and Mᵀ multiplications — both stored in crossbar.
        """
        result: np.ndarray = self.measurement_matrix.T @ y   # single back-projection stub
        return result


# ── Deep learning acceleration: crossbar-based forward pass (§3) ─────────────

@dataclass
class CrossbarLinearLayer:
    """
    ANN linear layer implemented as a memristive crossbar (§3).
    Forward pass = vector-matrix multiplication in O(1) analogue time.
    Paper §3: 'memristive crossbar arrays physically represent weights as conductances;
    vector-matrix multiplication performed using Ohm's and Kirchhoff's laws'.
    """
    crossbar: MemristiveCrossbar
    bias:     np.ndarray

    def forward(self, x: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.maximum(0.0, self.crossbar.multiply(x) + self.bias)   # ReLU
        return out


# ── STDP learning with memristors (§4) ───────────────────────────────────────
# Memristors implement synaptic plasticity because their conductance changes
# depend on the history of voltage pulses — mapping directly to STDP Δt rule.

@dataclass
class MemristiveSynapse:
    """
    Memristive synapse implementing STDP via overlapping voltage pulses (§4).
    Paper: 'conductance increased or decreased depending on degree of overlap
    between pre- and post-synaptic voltage pulses'.
    """
    device: MemristorDevice = field(default_factory=lambda: MemristorDevice(device_type="PCM"))

    def stdp_update(self, delta_t: float,
                    a_plus: float = 0.01,
                    a_minus: float = 0.012,
                    tau: float = 20.0) -> float:
        """
        STDP rule via pulse overlap (§4).
        Δt = t_post - t_pre; positive → LTP (increase G), negative → LTD (decrease G).
        """
        if delta_t > 0:
            dg = a_plus  * float(np.exp(-delta_t / tau))
        else:
            dg = -a_minus * float(np.exp(delta_t / tau))
        self.device.conductance = float(np.clip(
            self.device.conductance + dg,
            1.0 / self.device.hrs_resistance,
            1.0 / self.device.lrs_resistance,
        ))
        return dg


# ── Reservoir computing (§5) ─────────────────────────────────────────────────
# Paper §5: reservoir computing as example of bio-inspired architecture beyond
# simple deep learning; rich memristor dynamics provide a natural reservoir.

@dataclass
class EchoStateNetwork:
    """
    Reservoir computing / echo state network (§5).
    A fixed random recurrent reservoir projects input into a high-dimensional
    space; only the readout weights are trained.
    Paper: memristor dynamics are a natural substrate for the reservoir's
    'rich switching dynamics and many state variables'.
    """
    n_reservoir:  int
    n_in:         int
    n_out:        int
    spectral_radius: float = 0.9   # scale W_rec for echo-state property
    W_in:    np.ndarray = field(init=False)
    W_rec:   np.ndarray = field(init=False)
    W_out:   np.ndarray = field(init=False)
    state:   np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(0)
        self.W_in  = rng.standard_normal((self.n_reservoir, self.n_in))
        W          = rng.standard_normal((self.n_reservoir, self.n_reservoir))
        eig        = np.max(np.abs(np.linalg.eigvals(W)))
        self.W_rec = W * (self.spectral_radius / eig)
        self.W_out = np.zeros((self.n_out, self.n_reservoir))
        self.state = np.zeros(self.n_reservoir)

    def step(self, u: np.ndarray, leak: float = 0.1) -> np.ndarray:
        """One time step of reservoir dynamics with leaky integration."""
        pre = self.W_rec @ self.state + self.W_in @ u
        self.state = (1.0 - leak) * self.state + leak * np.tanh(pre)
        out: np.ndarray = self.W_out @ self.state
        return out


# ── Von Neumann bottleneck framing (§1, §2) ───────────────────────────────────

class BottleneckMetrics(NamedTuple):
    """
    Quantifies the memory-bandwidth problem motivating memristors (§1).
    Paper: AI compute demand doubled every 3.4 months since 2012;
    Moore's law gave only 7× improvement over the same period.
    """
    ai_demand_growth_factor:  float   # 300 000× since 2012 (§1)
    moores_law_growth_factor: float   # 7× over same period (§1)
    demand_doubling_months:   float   # 3.4 months (§1)

COMPUTE_BOTTLENECK = BottleneckMetrics(
    ai_demand_growth_factor  = 300_000.0,
    moores_law_growth_factor = 7.0,
    demand_doubling_months   = 3.4,
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_set_reset_cycle() -> None:
    """SET transitions to LRS; RESET returns to HRS."""
    dev = MemristorDevice(device_type="ReRAM")
    dev.set_pulse()
    state_after_set: ResistanceState = dev.state
    assert state_after_set == ResistanceState.LRS
    dev.reset_pulse()
    state_after_reset: ResistanceState = dev.state
    assert state_after_reset == ResistanceState.HRS

def test_example_crossbar_mvm() -> None:
    """Crossbar matrix-vector multiply matches numpy result."""
    W = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    cb = MemristiveCrossbar(conductances=W)
    x  = np.array([3.0, 4.0])
    y  = cb.multiply(x)
    assert np.allclose(y, W @ x)

def test_example_accumulative_pcm() -> None:
    """Successive SET pulses increase conductance monotonically."""
    dev = AccumulativePCMDevice()
    g0  = dev.conductance
    for _ in range(5):
        dev.apply_set_pulse()
    assert dev.conductance > g0

def test_example_stdp_memristive() -> None:
    """Causal spike pair → LTP (conductance increase)."""
    syn = MemristiveSynapse()
    g0  = syn.device.conductance
    dg  = syn.stdp_update(delta_t=10.0)   # post fires 10 ms after pre → LTP
    assert dg > 0
    assert syn.device.conductance > g0

def test_example_reservoir_step() -> None:
    """Echo state network produces output vector of correct shape."""
    esn = EchoStateNetwork(n_reservoir=100, n_in=2, n_out=3)
    out = esn.step(np.array([0.5, -0.3]))
    assert out.shape == (3,)

def test_example_bottleneck_metrics() -> None:
    """AI demand growth vastly outpaces Moore's law."""
    m = COMPUTE_BOTTLENECK
    assert m.ai_demand_growth_factor > m.moores_law_growth_factor

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: electroforming and conductive filament physics — §1.1 device mechanisms; requires solid-state physics
# uncovered: iterative closed-loop programming details — §2; analog calibration loop, hardware-specific
# uncovered: PCM crystallisation/amorphisation kinetics — §1.1; materials science, not algorithmic
# uncovered: hyperdimensional computing with in-memory logic — §2 mention; separate research area
# uncovered: physically unclonable functions (PUFs) — §2 stochastic application; security domain
# uncovered: MRAM (spin-transfer torque) specifics — §1.1 mentioned; magnetic physics
# uncovered: online learning details for deep networks on memristors — §3; training with device imperfections
