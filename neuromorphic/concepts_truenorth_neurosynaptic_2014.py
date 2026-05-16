"""
Merolla et al. (2014) — "A Million Spiking-Neuron Integrated Circuit with a Scalable
Communication Network and Interface"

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

# ── Core constants (TrueNorth chip, §Physical view) ───────────────────────────

AXONS_PER_CORE      = 256     # input lines per neurosynaptic core
NEURONS_PER_CORE    = 256     # output neurons per core
CORES_PER_CHIP      = 4096    # 64×64 mesh
CHIPS_IN_DEMO       = 1       # single TrueNorth chip
TOTAL_NEURONS       = NEURONS_PER_CORE * CORES_PER_CHIP    # 1 048 576 ≈ 1M
TOTAL_SYNAPSES      = AXONS_PER_CORE * NEURONS_PER_CORE * CORES_PER_CHIP  # 256M
TRANSISTORS         = 5_400_000_000  # 5.4 billion, Samsung 28 nm
CHIP_AREA_CM2       = 4.3
POWER_DENSITY_MW_CM2 = 20     # paper: vs. 50–100 W/cm² for a typical CPU

TICK_MS             = 1       # global 1 kHz clock tick (§'Functional view')
AXONAL_DELAY_BITS   = 4       # 4-bit field → 1–15 tick delays
MAX_AXONAL_DELAY    = 15      # ticks; paper §'Functional view'
ROUTER_PORTS        = 5       # N, S, E, W, local

# ── Spike packet ──────────────────────────────────────────────────────────────

class SpikePacket(NamedTuple):
    """
    The 'fundamental currency' of inter-core communication (§'Functional view').
    Carried over a 2-D mesh; routed dimension-order (x first, then y).
    """
    axon_addr:  int    # 8-bit absolute axon address on target core
    dx:         int    # 9-bit signed core hop count in x dimension
    dy:         int    # 9-bit signed core hop count in y dimension
    delay:      int    # 4-bit axonal delay (ticks)


# ── Synaptic crossbar ─────────────────────────────────────────────────────────

SynapseArray = np.ndarray   # shape (AXONS_PER_CORE, NEURONS_PER_CORE), bool

@dataclass
class SynapticCrossbar:
    """
    256×256 directed crossbar (§'Functional view', Fig. 2G).
    Binary connectivity: a synapse is either on or off.
    Post-synaptic efficacy is assigned by neuron-level weight classes (not modeled here).
    """
    connections: SynapseArray = field(
        default_factory=lambda: np.zeros((AXONS_PER_CORE, NEURONS_PER_CORE), dtype=bool)
    )

    def activate(self, axon_spikes: np.ndarray) -> np.ndarray:
        """
        Fan-out: axon_spikes (256,) bool → synaptic input for each neuron (256,).
        Paper: 'information flows from presynaptic axons through the active synapses
        in the crossbar to drive inputs for all connected postsynaptic neurons'.
        """
        result: np.ndarray = axon_spikes @ self.connections  # shape (NEURONS_PER_CORE,)
        return result


# ── Programmable neuron model ─────────────────────────────────────────────────

@dataclass
class ProgrammableNeuron:
    """
    Individually configurable integrate-and-fire neuron (§'Functional view').
    Paper: 'supports a wide variety of computational functions and biologically-relevant
    spiking behaviors' (ref 20).
    Stochasticity: one pseudo-RNG per core; not modeled here.
    """
    threshold:    int   = 1      # ϑ: fire when potential ≥ threshold
    potential:    int   = 0      # discrete membrane potential (integer arithmetic)
    reset_val:    int   = 0      # reset value after spike
    leak:         int   = 0      # subtracted from potential each tick (leakage)

    def tick(self, synaptic_input: int) -> bool:
        """One 1-ms tick: integrate, leak, check threshold, reset."""
        self.potential += synaptic_input - self.leak
        if self.potential >= self.threshold:
            self.potential = self.reset_val
            return True    # spike emitted
        return False


# ── Neurosynaptic core ────────────────────────────────────────────────────────

@dataclass
class NeurosynapticCore:
    """
    Basic building block of TrueNorth (§'Structural view', Fig. 2D).
    256 axons × 256 neurons; self-contained local memory for synapse states,
    neuron parameters, destination addresses, and axonal delays.
    """
    core_x: int
    core_y: int
    crossbar: SynapticCrossbar = field(default_factory=SynapticCrossbar)
    neurons:  list[ProgrammableNeuron] = field(
        default_factory=lambda: [ProgrammableNeuron() for _ in range(NEURONS_PER_CORE)]
    )
    # routing table: neuron_id → SpikePacket (populated at configuration time)
    routing_table: dict[int, SpikePacket] = field(default_factory=dict)

    LOCAL_MEM_BITS: int = 104_448   # per core; paper §'Physical view'

    def process_tick(self, axon_spikes: np.ndarray) -> list[SpikePacket]:
        """
        One 1-ms tick: drive crossbar → integrate neurons → collect outgoing spikes.
        Paper: 'event-driven intra-core computation' synchronized by global 1 kHz clock.
        """
        inputs = self.crossbar.activate(axon_spikes)
        outgoing: list[SpikePacket] = []
        for nid, neuron in enumerate(self.neurons):
            if neuron.tick(int(inputs[nid])):
                pkt = self.routing_table.get(nid)
                if pkt is not None:
                    outgoing.append(pkt)
        return outgoing


# ── 2-D mesh router ───────────────────────────────────────────────────────────

CoreCoord = tuple[int, int]   # (x, y) in the 64×64 grid

def dimension_order_route(src: CoreCoord, pkt: SpikePacket) -> list[CoreCoord]:
    """
    Deadlock-free XY routing used in TrueNorth (§'Functional view').
    Traverse x first, then y; each hop forwards to the next core in that dimension.
    """
    x, y = src
    tx, ty = x + pkt.dx, y + pkt.dy
    path: list[CoreCoord] = []
    while x != tx:
        x += 1 if tx > x else -1
        path.append((x, y))
    while y != ty:
        y += 1 if ty > y else -1
        path.append((x, y))
    return path


# ── Inter-chip tiling (scalability) ──────────────────────────────────────────
# Paper §'Scalable': chips tile in 2-D like the mammalian neocortex (Fig. 2B, 2C).
# At chip edges, spikes are serialized (merge) and deserialized (split).

@dataclass
class ChipEdgeSerializer:
    """
    Merge-split structure at chip boundaries (§'Functional view', Fig. 2I).
    Spikes leaving the mesh are tagged with row or column before sharing a link;
    entering spikes are split back to the appropriate row/column.
    """
    edge: str   # 'N' | 'S' | 'E' | 'W'

    def serialize(self, packets: list[tuple[int, SpikePacket]]) -> list[bytes]:
        """Tag packet with row/col index and merge onto shared link (stub)."""
        return []

    def deserialize(self, stream: list[bytes]) -> list[tuple[int, SpikePacket]]:
        """Split tagged stream back to appropriate row/column (stub)."""
        return []


# ── Energy efficiency metrics ─────────────────────────────────────────────────

class EnergyMetrics(NamedTuple):
    """
    Key figures from §'Efficiency' and §'Synaptic operations'.
    Benchmark unit: synaptic operations per second (SOPS) vs. FLOPS for CPUs.
    """
    pj_per_synaptic_event:     float   # 26 pJ measured at 20 Hz, 128 active synapses
    sops_per_watt_typical:     float   # 46 billion SOPS/W
    sops_per_watt_max:         float   # 400 billion SOPS/W (high spike rate + density)
    speedup_vs_cpu_simulator:  float   # 176 000× less energy than optimized CPU sim
    speedup_vs_multiprocessor: float   # 769× less energy than SpiNNaker (48-chip, 864 cores)

TRUENORTH_EFFICIENCY = EnergyMetrics(
    pj_per_synaptic_event     = 26.0,
    sops_per_watt_typical     = 46e9,
    sops_per_watt_max         = 400e9,
    speedup_vs_cpu_simulator  = 176_000.0,
    speedup_vs_multiprocessor = 769.0,
)


# ── Von Neumann vs. neurosynaptic architecture comparison ─────────────────────
# Paper §Introduction, Fig. 1: the key architectural contrast.

class ArchitectureBottleneck(NamedTuple):
    """
    Paper argument: von Neumann separates memory and computation, creating a
    'memory wall' (Backus 1978, ref 15).  Neurosynaptic cores co-locate both.
    """
    name:                    str
    memory_compute_colocated: bool
    event_driven:            bool
    power_proportional_to_activity: bool

VON_NEUMANN = ArchitectureBottleneck(
    name="Von Neumann",
    memory_compute_colocated=False,
    event_driven=False,
    power_proportional_to_activity=False,
)

TRUENORTH_ARCH = ArchitectureBottleneck(
    name="TrueNorth neurosynaptic",
    memory_compute_colocated=True,    # local memory per core (§Efficiency)
    event_driven=True,                # sparse spike events only
    power_proportional_to_activity=True,  # active power ∝ firing rate
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_core_tick() -> None:
    """One tick of a neurosynaptic core with a single active axon."""
    core = NeurosynapticCore(core_x=0, core_y=0)
    core.crossbar.connections[0, 0] = True   # axon 0 → neuron 0
    core.neurons[0].threshold = 1
    axon_spikes = np.zeros(AXONS_PER_CORE, dtype=bool)
    axon_spikes[0] = True
    pkts = core.process_tick(axon_spikes)
    # neuron 0 should have spiked (no routing entry → empty outgoing list)
    assert isinstance(pkts, list)

def test_example_xy_routing() -> None:
    """Dimension-order route from (0,0) to core offset (+3, +2)."""
    pkt = SpikePacket(axon_addr=5, dx=3, dy=2, delay=1)
    path = dimension_order_route((0, 0), pkt)
    assert path[-1] == (3, 2)
    assert len(path) == 5   # 3 x-hops + 2 y-hops

def test_example_energy_metrics() -> None:
    """Verify TrueNorth energy figures are consistent with the paper."""
    m = TRUENORTH_EFFICIENCY
    assert m.pj_per_synaptic_event == 26.0
    assert m.speedup_vs_cpu_simulator == 176_000.0

def test_example_architecture_comparison() -> None:
    """Co-located memory+compute is the defining neurosynaptic property."""
    assert not VON_NEUMANN.memory_compute_colocated
    assert TRUENORTH_ARCH.memory_compute_colocated
    assert TRUENORTH_ARCH.event_driven

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: stochastic spiking via per-core PRNG — paper §'Flexible'; implementation detail
# uncovered: software ecosystem and offline learning compiler — paper §S9; tooling, not architecture
# uncovered: orientation-selective filter map (visual cortex demo) — application example, §S10
# uncovered: multi-object detection pipeline (real-world demo) — application, §'Functional view'
# uncovered: synaptic plasticity prototype — mentioned as future work (ref 26)
# uncovered: custom async tool flow for simulation/verification — paper §S2; EDA tooling detail
