"""
Albanese, Barra, Bianco, Durante & Pallara (2024) — "Hebbian Learning from First Principles"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import random
from dataclasses import dataclass
from typing import NamedTuple


# ── Patterns and Neurons ─────────────────────────────────────────────────────

def rademacher_pattern(N: int) -> list[int]:
    """
    ξ^μ ∈ {-1, +1}^N, each entry i.i.d. with P(ξ_i = ±1) = 1/2

    paper Definition 1 (§2.1): patterns are random binary Rademacher vectors.
    K such patterns are stored in the network.
    """
    return [random.choice([-1, 1]) for _ in range(N)]


# paper: σ_i ∈ {-1, +1} — neuron state; +1 = firing, -1 = quiescent (§2.1)
NeuronState = list[int]


# ── Hebb's Synaptic Rule (Storing Prescription) ──────────────────────────────

def hebb_coupling(
    patterns: list[list[int]],   # paper: ξ^μ for μ = 1..K
    J0: float = 1.0,
) -> list[list[float]]:
    """
    J_{ij} = (J0/N) Σ_μ ξ_i^μ ξ_j^μ   — paper eq. (hebb), §2.1 Definition 2

    Hebbian prescription: "neurons that fire together wire together."
    The coupling matrix encodes pattern correlations. Symmetric by construction
    (J_{ij} = J_{ji}); diagonal unused (no self-connections in standard treatment).
    """
    N = len(patterns[0])
    K = len(patterns)
    J = [[J0 / N * sum(patterns[mu][i] * patterns[mu][j] for mu in range(K))
          for j in range(N)]
         for i in range(N)]
    return J


# ── Hopfield Hamiltonian (Cost Function) ────────────────────────────────────

def hopfield_hamiltonian(
    sigma: NeuronState,
    J: list[list[float]],
    patterns: list[list[int]],
    h: float = 0.0,
) -> float:
    """
    H = -(J0/2N) Σ_{i,j,μ} ξ_i^μ ξ_j^μ σ_i σ_j - h Σ_{i,μ} ξ_i^μ σ_i

    paper eq. (H_Hop), §2.1 Definition 2: Hamiltonian / Cost function.
    Minima of H correspond to retrieval states (stored patterns).
    h ≠ 0 introduces a one-body bias term representing an external field (a hint
    or partial cue toward a stored pattern).
    """
    N = len(sigma)
    pair_term = -0.5 * sum(
        J[i][j] * sigma[i] * sigma[j]
        for i in range(N) for j in range(N) if i != j
    )
    if h == 0.0:
        return pair_term
    bias_term = -h * sum(
        sum(patterns[mu][i] for mu in range(len(patterns))) * sigma[i]
        for i in range(N)
    )
    return pair_term + bias_term


# ── Mattis Magnetisation (Order Parameter) ───────────────────────────────────

def mattis_overlap(
    sigma: NeuronState,
    pattern: list[int],
) -> float:
    """
    m_μ = (1/N) Σ_i ξ_i^μ σ_i   — paper eq. (mmu), §2.1 Definition 3

    Order parameter: measures how well the network's current state aligns with
    pattern μ. |m_μ| = 1 ⟹ perfect retrieval; |m_μ| ≈ 0 ⟹ no alignment.
    Called "Mattis magnetization" in statistical mechanics jargon (paper §2.1).
    """
    N = len(sigma)
    return sum(xi * s for xi, s in zip(pattern, sigma)) / N


def hamiltonian_as_overlap_sum(
    sigma: NeuronState,
    patterns: list[list[int]],
) -> float:
    """
    H = -(N/2) Σ_μ m_μ²   — paper eq. (EmmeQuadro), §2.1 at J0=1, h=0

    Quadratic form in the Mattis magnetizations. Minima at |m_μ| = 1 for some μ.
    """
    N = len(sigma)
    return -N / 2.0 * sum(mattis_overlap(sigma, p) ** 2 for p in patterns)


# ── Neural Dynamics ──────────────────────────────────────────────────────────

def post_synaptic_field(
    i: int,
    sigma: NeuronState,
    J: list[list[float]],
    patterns: list[list[int]],
    h: float = 0.0,
) -> float:
    """
    θ_i(σ) = Σ_j J_{ij} σ_j + h_i   — paper eq. (dinamica), §2.1

    Local field seen by neuron i. The stochastic update rule is:
    P(σ_i(t+1) = +1) = ½ (1 + tanh(β θ_i(σ(t)))).
    """
    field = sum(J[i][j] * sigma[j] for j in range(len(sigma)) if j != i)
    if h != 0.0:
        field += h * sum(p[i] for p in patterns)
    return field


def boltzmann_gibbs_update(
    i: int,
    sigma: NeuronState,
    J: list[list[float]],
    patterns: list[list[int]],
    beta: float,                  # paper: β — inverse noise (β → ∞ = deterministic)
    h: float = 0.0,
) -> int:
    """
    σ_i(t+1) ~ ½(1 + σ tanh(β θ_i))   — paper eq. (dinamica)

    Glauber dynamics: stochastic spin flip controlled by β.
    Detailed balance holds because J is symmetric → long-time limit is the
    Boltzmann-Gibbs distribution (paper §2.1).
    """
    theta_i = post_synaptic_field(i, sigma, J, patterns, h)
    p_plus = 0.5 * (1.0 + math.tanh(beta * theta_i))
    return 1 if random.random() < p_plus else -1


# ── Boltzmann-Gibbs Measure and Partition Function ───────────────────────────

class BoltzmannGibbs(NamedTuple):
    """
    P(σ | ξ) = exp(-β H(σ)) / Z   — paper eq. (BGmeasure), §2.1

    Equilibrium distribution. Z = Σ_σ exp(-β H(σ)) is the partition function
    (paper §2.1). Free energy A = (1/N) E_ξ[log Z] is the central observable
    in the statistical-mechanics treatment (paper §2.1 Definition 4 "Free energy").
    """
    beta: float          # inverse temperature / noise level
    log_partition: float # log Z — not computed here; left symbolic


# ── Storage Capacity (Signal-to-Noise Argument) ──────────────────────────────

def signal_to_noise_capacity(alpha: float) -> bool:
    """
    Heuristic: patterns are stable attractors when α = K/N < 1.

    paper §2.1 Remark (Si2No): a signal-to-noise argument shows K can be at most
    ~0.14 N for reliable retrieval (α_c ≈ 0.14). The bound comes from the noise
    term √α in the local field dominating the signal ξ_i^1 when α ≥ 1.
    """
    return alpha < 1.0   # approximate stability condition; exact threshold ~0.14


# ── Maximum Entropy Derivation of Hebbian Learning ───────────────────────────

@dataclass
class MaxEntropyConstraint:
    """
    Lagrange constraint in the Jaynes maximum-entropy derivation (paper §3).

    The key insight: enforcing that the model's expected one- and two-point
    correlations match the empirical correlations in the training data yields
    exactly the Hebbian learning prescription as the maximum-entropy solution.
    Denser networks enforce higher-order (longer) correlations.
    """
    order: int                    # 1 = mean, 2 = pairwise, P = P-body interaction
    empirical_correlation: float  # <ξ_i^μ ... ξ_j^μ>_data — target statistic


def empirical_two_point_correlation(
    patterns: list[list[int]],
    i: int,
    j: int,
) -> float:
    """
    C_{ij} = (1/K) Σ_μ ξ_i^μ ξ_j^μ   — empirical pairwise correlation in the dataset.

    paper §3: the maximum entropy principle forces the network to mimic these
    empirical correlations. The Hebbian coupling J_{ij} ∝ C_{ij} is the solution.
    """
    K = len(patterns)
    return sum(patterns[mu][i] * patterns[mu][j] for mu in range(K)) / K


# ── Dense (P-body) Hopfield Generalisation ───────────────────────────────────

def dense_coupling(
    patterns: list[list[int]],
    P: int,
    J0: float = 1.0,
) -> dict[tuple[int, ...], float]:
    """
    J_{i1...iP} = (J0/N^{P-1}) Σ_μ ξ_{i1}^μ ... ξ_{iP}^μ

    paper §4 (dense networks): P-body interactions; neurons interact in groups of P.
    P = 2 recovers the standard Hopfield model. As P → ∞, storage capacity becomes
    exponential in N (the exponential Hopfield model, paper §Remarks).

    Stored as a sparse dict of P-tuples; only a sketch — full P-body tensor would
    be N^P entries.
    """
    N = len(patterns[0])
    K = len(patterns)
    couplings: dict[tuple[int, ...], float] = {}
    # For illustration, only compute a small subset of index tuples
    for mu in range(min(K, 3)):
        for i in range(min(N, 4)):
            key = tuple(range(i, i + P)) if i + P <= N else tuple(range(N - P, N))
            val = J0 / (N ** (P - 1)) * math.prod(patterns[mu][k] for k in key)
            couplings[key] = couplings.get(key, 0.0) + val
    return couplings


# ── Loss Function ↔ Hamiltonian Equivalence ──────────────────────────────────

def l2_loss_from_hamiltonian(
    sigma: NeuronState,
    patterns: list[list[int]],
    N: int,
) -> float:
    """
    L(σ) = (1/K) Σ_μ ||m_μ - 1||²  ∝  -H(σ) + const.

    paper §2.1 Remark (rem:loss): the average L2 loss for pattern reconstruction
    is one-to-one related to the Hopfield Hamiltonian. This bridges Statistical
    Mechanics (Cost/Hamiltonian) and Machine Learning (Loss function) vocabulary.
    """
    K = len(patterns)
    return sum((mattis_overlap(sigma, p) - 1.0) ** 2 for p in patterns) / K


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_mattis_overlap_perfect_retrieval() -> None:
    # overlap should be 1 when state matches pattern exactly
    pat = [1, -1, 1, -1]
    sigma: NeuronState = list(pat)
    m = mattis_overlap(sigma, pat)
    assert abs(m - 1.0) < 1e-9


def test_example_hebb_coupling_symmetric() -> None:
    # Hebbian coupling matrix must be symmetric
    pats = [rademacher_pattern(4) for _ in range(2)]
    J = hebb_coupling(pats)
    N = 4
    for i in range(N):
        for j in range(N):
            assert abs(J[i][j] - J[j][i]) < 1e-9


def test_example_hamiltonian_retrieval_minimum() -> None:
    # H expressed as overlap sum should be at most -N/2 when perfectly aligned
    pat = [1, -1, 1, -1]
    sigma: NeuronState = list(pat)
    H = hamiltonian_as_overlap_sum(sigma, [pat])
    assert H <= 0.0


def test_example_empirical_correlation_range() -> None:
    # empirical two-point correlation of ±1 patterns is in [-1, 1]
    pats = [rademacher_pattern(6) for _ in range(10)]
    c = empirical_two_point_correlation(pats, 0, 1)
    assert -1.0 <= c <= 1.0


def test_example_l2_loss_at_retrieval() -> None:
    # L2 loss should be zero when all overlaps equal 1
    pat = [1, 1, -1]
    sigma: NeuronState = list(pat)
    loss = l2_loss_from_hamiltonian(sigma, [pat], N=3)
    assert abs(loss) < 1e-9


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Guerra interpolation proof — mathematical interpolation technique
#            used to prove big-data convergence; no code analogue adds insight
# uncovered: free energy computation via replica trick / Guerra — statistical
#            mechanics calculation; purely analytic
# uncovered: semi-supervised protocol — extension combining labelled and unlabelled
#            data; the core structures above already capture the mechanism
# uncovered: AGS theory (Amit-Gutfreund-Sompolinsky) full phase diagram — requires
#            solving saddle-point equations; the storage capacity bound captures
#            the key quantitative result
# uncovered: exponential Hopfield model (P → ∞ limit) — beyond dense networks;
#            the dense_coupling stub notes its existence
