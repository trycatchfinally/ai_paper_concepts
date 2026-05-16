"""
Hopfield, J. J. (1982) — "Neural Networks and Physical Systems with Emergent
Collective Computational Abilities"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import random
from dataclasses import dataclass, field
from typing import NamedTuple

# ── Neuron state model (§The model system) ────────────────────────────────────

# Paper: Vi ∈ {0, 1} (McCullough-Pitts: "not firing" / "firing at maximum rate")
# For Hopfield storage rule it is convenient to use the {-1, +1} encoding;
# paper uses Tij formula with (2Vi - 1) to map 0/1 → -1/+1 internally.
NeuronState = int   # 0 or 1

@dataclass
class HopfieldNetwork:
    """
    N neurons, symmetric weight matrix T with T_ii = 0.
    Spontaneous content-addressable memory: stable states are stored memories.
    Physical analogy: Ising spin glass with the network energy as Lyapunov function.
    """
    n:          int                    # number of neurons
    weights:    list[list[float]]      # T_ij: synaptic connection strength
    thresholds: list[float]            # U_i: firing threshold for each neuron (§model)
    state:      list[NeuronState] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.state:
            self.state = [0] * self.n
        assert self.weights[0][0] == 0.0, "T_ii must be 0 (no self-connection)"

    def net_input(self, i: int) -> float:
        """Σ_j T_ij · V_j  (eq. 5 in paper: synaptic current into neuron i)."""
        return sum(self.weights[i][j] * self.state[j] for j in range(self.n))

    def update_neuron(self, i: int) -> None:
        """
        Asynchronous update rule (§The model system):
          V_i ← 1 if Σ_j T_ij · V_j > U_i  else 0
        Neurons update randomly and independently — no global clock.
        """
        self.state[i] = 1 if self.net_input(i) > self.thresholds[i] else 0

    def energy(self) -> float:
        """
        E = -½ Σ_{i≠j} T_ij · V_i · V_j  (Lyapunov / energy function).
        Each asynchronous update can only decrease or maintain E.
        Stored memories are local minima of E — content-addressable attractors.
        """
        e = 0.0
        for i in range(self.n):
            for j in range(self.n):
                if i != j:
                    e -= 0.5 * self.weights[i][j] * self.state[i] * self.state[j]
        return e

# ── Hebbian storage rule (§The information storage algorithm) ─────────────────

def store_patterns(patterns: list[list[NeuronState]], n: int) -> list[list[float]]:
    """
    Outer-product / Hebb rule (eq. 2 in paper):
      T_ij = Σ_s (2V^s_i - 1)(2V^s_j - 1)   with T_ii = 0

    Converts {0,1} patterns to {-1,+1} encoding for the product.
    Pseudo-orthogonality (eq. 3–4): cross-terms average to 0 for random patterns,
    so each stored pattern is a stable fixed point with high probability.
    Capacity: approximately 0.15·N patterns before spurious states dominate.
    """
    weights: list[list[float]] = [[0.0] * n for _ in range(n)]
    for pat in patterns:
        bipolar = [2 * v - 1 for v in pat]  # {0,1} → {-1,+1}
        for i in range(n):
            for j in range(n):
                if i != j:
                    weights[i][j] += bipolar[i] * bipolar[j]
    return weights

# ── Recall / retrieval (§Studies of the collective behaviors) ─────────────────

def recall(
    net:        HopfieldNetwork,
    probe:      list[NeuronState],
    max_steps:  int = 100,
) -> list[NeuronState]:
    """
    Initialize state to a partial or noisy version of a stored pattern (probe).
    Run asynchronous updates until the network converges to a fixed point.
    The fixed point is (with high probability) the stored memory closest to probe —
    content-addressable error-correcting retrieval.
    """
    net.state = list(probe)
    indices = list(range(net.n))
    for _ in range(max_steps * net.n):
        i = random.choice(indices)
        prev = net.state[i]
        net.update_neuron(i)
        # convergence not guaranteed in finite steps, but energy is monotone non-increasing
    return list(net.state)

# ── Spurious states and capacity (§Studies) ───────────────────────────────────

@dataclass
class CapacityBound:
    """
    Theoretical storage capacity of a Hopfield network.
    Hopfield (1982): reliable recall for ~0.15·N memories in an N-neuron network.
    Spurious stable states (mixtures of stored patterns) appear beyond this limit.
    """
    n_neurons: int

    @property
    def approx_capacity(self) -> int:
        """0.15·N: approximate number of patterns storable with reliable recall."""
        return int(0.15 * self.n_neurons)

    @property
    def mixture_states_possible(self) -> bool:
        """Odd linear combinations of stored patterns can also be stable (spurious attractors)."""
        return True

# ── Generalization and categorization (§Abstract, §Studies) ──────────────────

class EmergentProperty(NamedTuple):
    """Collective computational properties that arise without being explicitly programmed."""
    name:        str
    description: str

EMERGENT_PROPERTIES: list[EmergentProperty] = [
    EmergentProperty("content_addressable_memory",
                     "retrieve full pattern from partial cue"),
    EmergentProperty("error_correction",
                     "converge to stored memory even from noisy probe"),
    EmergentProperty("generalization",
                     "categorize new inputs by attractor basin membership"),
    EmergentProperty("familiarity_recognition",
                     "distinguish seen from unseen patterns via energy depth"),
    EmergentProperty("time_sequence_retention",
                     "asymmetric T_ij can encode temporal sequences"),
]

# ── Biological interpretation (§The biological interpretation) ────────────────

@dataclass
class SynapticModification:
    """
    Hebbian plasticity rule (Hebb 1949, Eccles): synapse T_ij strengthens when
    pre- and post-synaptic neurons are co-active.
    ΔT_ij = [V_i(t) · V_j(t)]_average   (eq. 6 in paper)
    Paper assumes T has already been built by prior experience / inheritance;
    the storage rule of eq. 2 is the idealized Hebb learning outcome.
    """
    pre_id:  int
    post_id: int
    delta:   float   # weight change; positive for correlated activity

# ── Key distinctions from Perceptron (§The model system) ─────────────────────

class HopfieldVsPerceptron(NamedTuple):
    """Paper explicitly contrasts its model with Perceptrons (Rosenblatt) in three ways."""
    aspect: str
    perceptron: str
    hopfield: str

DISTINCTIONS: list[HopfieldVsPerceptron] = [
    HopfieldVsPerceptron(
        aspect="connectivity",
        perceptron="feedforward A→B→C→D; backward coupling intractable",
        hopfield="strong symmetric back-coupling; essential for emergent properties",
    ),
    HopfieldVsPerceptron(
        aspect="task",
        perceptron="classify real-world inputs; no abstract collective questions",
        hopfield="abstract emergent computational properties of the network itself",
    ),
    HopfieldVsPerceptron(
        aspect="timing",
        perceptron="synchronous like a digital computer",
        hopfield="asynchronous; no global clock; biologically plausible",
    ),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_store_and_check_symmetry() -> None:
    # stored weight matrix should be symmetric with zero diagonal
    n = 4
    patterns: list[list[NeuronState]] = [[1, 0, 1, 0], [0, 1, 0, 1]]
    T = store_patterns(patterns, n)
    for i in range(n):
        assert T[i][i] == 0.0
        for j in range(n):
            assert abs(T[i][j] - T[j][i]) < 1e-9

def test_example_capacity_bound() -> None:
    net_size = 100
    cap = CapacityBound(n_neurons=net_size)
    assert cap.approx_capacity == 15

def test_example_energy_decreases_on_update() -> None:
    # manually construct a 3-neuron network where one update lowers energy
    n = 3
    T: list[list[float]] = [
        [0.0,  1.0,  1.0],
        [1.0,  0.0,  1.0],
        [1.0,  1.0,  0.0],
    ]
    net = HopfieldNetwork(n=n, weights=T, thresholds=[0.0]*n, state=[1, 0, 0])
    e_before = net.energy()
    net.update_neuron(1)   # neuron 1: net_input = T[1][0]*1 + T[1][2]*0 = 1 > 0 → fires
    e_after = net.energy()
    assert e_after <= e_before

def test_example_emergent_properties_count() -> None:
    assert len(EMERGENT_PROPERTIES) == 5

def test_example_distinctions_from_perceptron() -> None:
    assert len(DISTINCTIONS) == 3
    aspects = [d.aspect for d in DISTINCTIONS]
    assert "connectivity" in aspects

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full pseudoorthogonality proof (eq. 3–4) — linear algebra argument; no code insight
# uncovered: continuous-state neuron variant (sigmoid firing rate) — mentioned in §biological, not modeled
# uncovered: asymmetric T_ij for time-sequence retention — mentioned in abstract; details not in paper
# uncovered: temperature / stochastic dynamics variant — paper notes as limiting-region extension
# uncovered: integrated-circuit implementation notes — hardware engineering, not algorithmic
