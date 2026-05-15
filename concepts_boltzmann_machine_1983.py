"""
Hinton & Sejnowski (1983) — "Optimal Perceptual Inference"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import random
from dataclasses import dataclass, field
from typing import NamedTuple


# ── Unit and Network ─────────────────────────────────────────────────────────

@dataclass
class Unit:
    """One binary hypothesis unit in the Boltzmann machine."""
    state: int = 0          # paper: truth value; 0 = false, 1 = true
    threshold: float = 0.0  # paper: θ_i — bias / threshold
    bias: float = 0.0       # external input q_i (sustained sensory input)


@dataclass
class BoltzmannNetwork:
    """
    Symmetric, fully-connected binary-unit network.

    Hinton & Sejnowski introduce this as a variant of Hopfield's system (§ "Searching
    for minimum energy states") where sustained external inputs define the task and
    interactions implement perceptual constraints between hypotheses.
    """
    units: list[Unit]
    weights: list[list[float]]   # paper: w_{ij} — symmetric, w_{ij} == w_{ji}
    temperature: float = 1.0     # paper: T — annealing temperature (eq. 3)


# ── Energy ────────────────────────────────────────────────────────────────────

def global_energy(net: BoltzmannNetwork) -> float:
    """
    E = -½ Σ_{i,j} w_{ij} s_i s_j - Σ_i q_i s_i + Σ_i θ_i s_i

    Paper eq. (1): energy of a global state. Minimising this is equivalent to
    maximising the fit of a perceptual interpretation to the input data while
    satisfying inter-hypothesis constraints.
    """
    n = len(net.units)
    e = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                e -= 0.5 * net.weights[i][j] * net.units[i].state * net.units[j].state
        e -= net.units[i].bias * net.units[i].state
        e += net.units[i].threshold * net.units[i].state
    return e


def energy_gap(net: BoltzmannNetwork, k: int) -> float:
    """
    ΔE_k = Σ_j w_{kj} s_j + q_k - θ_k

    Paper eq. (2): local energy difference seen by unit k.  The unit can compute
    this purely from its own connections — no global communication required.
    """
    total = sum(net.weights[k][j] * net.units[j].state for j in range(len(net.units)))
    return total + net.units[k].bias - net.units[k].threshold


# ── Stochastic Update (Metropolis / Boltzmann sampling) ──────────────────────

def acceptance_probability(delta_e: float, temperature: float) -> float:
    """
    P(s_k = 1) = 1 / (1 + exp(-ΔE_k / T))

    Paper eq. (3): sigmoid probability of adopting the true state. At T → 0 this
    becomes the deterministic threshold rule; at high T the unit randomises. This
    is the mechanism that allows escape from local energy minima (§ "Using
    probabilistic decisions to escape from local minima").
    """
    return 1.0 / (1.0 + math.exp(-delta_e / temperature))


def stochastic_update(net: BoltzmannNetwork, k: int) -> None:
    """Asynchronous probabilistic update of unit k (paper: Metropolis operator)."""
    delta_e = energy_gap(net, k)
    p = acceptance_probability(delta_e, net.temperature)
    net.units[k].state = 1 if random.random() < p else 0


# ── Boltzmann Distribution ────────────────────────────────────────────────────

def boltzmann_probability(energy: float, temperature: float, log_z: float) -> float:
    """
    P_α ∝ exp(-E_α / T)

    The probability of being in global state α is an exponential function of energy,
    analogous to the Boltzmann distribution in statistical mechanics. The network
    uses this distribution to represent a probability over perceptual interpretations
    (§ "Searching for minimum energy states").
    """
    return math.exp(-energy / temperature - log_z)


# ── Simulated Annealing Schedule ─────────────────────────────────────────────

class AnnealingSchedule(NamedTuple):
    """
    Temperature schedule for simulated annealing search.

    The paper borrows the Metropolis algorithm from thermodynamic simulation
    (§ "Using probabilistic decisions to escape from local minima"): start at high T
    to explore freely, lower T to settle into a good minimum.
    """
    temperatures: list[float]   # decreasing sequence
    steps_per_temp: int         # sweeps at each temperature level


def run_annealing(net: BoltzmannNetwork, schedule: AnnealingSchedule) -> None:
    """Simulated annealing search over the network's state space (pseudocode)."""
    n = len(net.units)
    for temp in schedule.temperatures:
        net.temperature = temp
        for _ in range(schedule.steps_per_temp):
            for k in range(n):
                stochastic_update(net, k)


# ── Bayesian Interpretation ───────────────────────────────────────────────────

def bayesian_weight(p_h: float, p_e_given_h: float, p_e: float) -> float:
    """
    P(h | e) = P(e | h) P(h) / P(e)   — Bayes' theorem (§ "Bayesian inference")

    The paper shows that synaptic weights w_{ij} have a Bayesian interpretation:
    they encode how the truth of one hypothesis modifies the probability of another.
    The weight w_{ij} = log[ P(h_i true | h_j true) / P(h_i true | h_j false) ]
    (up to a temperature factor).
    """
    return (p_e_given_h * p_h) / p_e if p_e > 0.0 else 0.0


# ── Hebbian-style Weight Learning ────────────────────────────────────────────

class PhaseStats(NamedTuple):
    """
    Co-activation statistics collected in each annealing phase.

    The learning rule (§ "A learning rule") is: Δw_{ij} ∝ <s_i s_j>_+ - <s_i s_j>_-
    where + is the 'clamped' (data-driven) phase and - is the 'free-running' phase.
    This is later formalised as Contrastive Hebbian Learning (CHL).
    """
    clamped_corr: list[list[float]]    # <s_i s_j> with input clamped
    free_corr: list[list[float]]       # <s_i s_j> with network free-running


def weight_update(
    stats: PhaseStats,
    learning_rate: float,
) -> list[list[float]]:
    """
    Δw_{ij} = ε ( <s_i s_j>_+ - <s_i s_j>_- )

    Paper's learning rule: weights are incremented when units co-activate more under
    the data distribution than under the model's own distribution.  Converges to
    weights that make the model's internal distribution match the data distribution.
    """
    n = len(stats.clamped_corr)
    return [
        [learning_rate * (stats.clamped_corr[i][j] - stats.free_corr[i][j])
         for j in range(n)]
        for i in range(n)
    ]


# ── Probability Representation Encoding ──────────────────────────────────────

def represent_probability_directly(p: float, n_samples: int) -> float:
    """
    Paper (§ "Representing probabilities"): instead of storing a real-valued
    probability, a unit with probability p is simply in the 'true' state with
    probability p. This avoids decoding delays — the identity function suffices
    for probability propagation between units.
    """
    hits = sum(1 for _ in range(n_samples) if random.random() < p)
    return hits / n_samples


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_energy_minimum() -> None:
    # verify that the local energy-gap rule drives units toward lower global energy
    units = [Unit(state=0, threshold=0.0, bias=1.0),
             Unit(state=0, threshold=0.0, bias=0.0)]
    weights = [[0.0, 1.0], [1.0, 0.0]]
    net = BoltzmannNetwork(units=units, weights=weights, temperature=0.01)
    e_before = global_energy(net)
    for _ in range(20):
        for k in range(len(net.units)):
            stochastic_update(net, k)
    e_after = global_energy(net)
    assert e_after <= e_before + 0.1   # at near-zero T must settle near minimum


def test_example_boltzmann_prob_range() -> None:
    # acceptance probability must be in (0, 1) for any finite temperature
    for delta_e in [-2.0, 0.0, 2.0]:
        p = acceptance_probability(delta_e, temperature=1.0)
        assert 0.0 < p < 1.0


def test_example_weight_update_sign() -> None:
    # weights should increase when clamped correlation exceeds free correlation
    stats = PhaseStats(
        clamped_corr=[[0.8, 0.6], [0.6, 0.8]],
        free_corr=   [[0.5, 0.3], [0.3, 0.5]],
    )
    delta_w = weight_update(stats, learning_rate=0.1)
    assert delta_w[0][1] > 0.0


def test_example_annealing_run() -> None:
    # smoke test: annealing completes without error
    units = [Unit() for _ in range(4)]
    weights = [[0.0 if i == j else 1.0 for j in range(4)] for i in range(4)]
    net = BoltzmannNetwork(units=units, weights=weights)
    schedule = AnnealingSchedule(temperatures=[5.0, 2.0, 0.5], steps_per_temp=3)
    run_annealing(net, schedule)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal proof of Bayesian weight interpretation — mathematical derivation,
#            not illuminated by code
# uncovered: population-coding / pool-averaging as decoding strategy — described
#            qualitatively in paper; the code stub above captures the key idea
# uncovered: convergence proof for the learning rule — statistical mechanics argument,
#            not translatable to illustrative code
# uncovered: multi-level hypothesis hierarchies — only described conceptually in paper
