"""
Shwartz-Ziv and Tishby (2017) — "Opening the Black Box of Deep Neural Networks via Information"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

import numpy as np


# ── Information Plane ─────────────────────────────────────────────────────────
# §Abstract and Introduction: each hidden layer of a DNN is represented as a point
# in the Information Plane — a 2D space with axes:
#   X-axis: I(X; T_k) — mutual information between input X and layer k's representation T_k
#   Y-axis: I(T_k; Y) — mutual information between layer k's representation T_k and label Y
#
# The layers form a Markov chain: X → T_1 → T_2 → ... → T_k → Ŷ
# Data Processing Inequality (DPI) ensures: I(T_{k+1}; Y) ≤ I(T_k; Y)  and
#                                           I(X; T_{k+1}) ≤ I(X; T_k).
# Lower layers are in the upper-right; higher layers move toward the IB bound.

@dataclass(frozen=True)
class InformationPlanePoint:
    """
    A layer's position in the Information Plane during training.
    Tracked over epochs to reveal training dynamics.
    """
    layer_index:  int
    epoch:        int
    i_x_t:       float   # I(X; T_k) — how much of input X is retained
    i_t_y:       float   # I(T_k; Y) — how much about label Y is preserved


class TrainingPhase(str, Enum):
    ERM_DRIFT    = "ERM"          # Empirical Risk Minimization: fast error decrease
    COMPRESSION  = "compression"  # slow I(X; T) decrease; "stochastic relaxation"


# ── Two Phases of SGD Training ────────────────────────────────────────────────
# §Abstract, §Introduction (main result i, ii):
# SGD has two distinct phases observable in the Information Plane.
#
# Phase 1 — ERM (fast drift): large gradient norms >> gradient fluctuations.
#   I(T_k; Y) increases rapidly (fitting labels).
#   I(X; T_k) may increase or stay roughly constant.
#   This phase is short.
#
# Phase 2 — Compression (stochastic relaxation): gradient fluctuations >> gradient means.
#   SGD behaves like Wiener process / random diffusion constrained by training error.
#   I(X; T_k) decreases slowly (compressing the representation).
#   I(T_k; Y) stays roughly constant (labels are fit; now compressing).
#   Most training epochs are spent here.
#
# This diffusive behavior is unique to Deep Neural Networks (absent in single-layer).

@dataclass
class TrainingSnapshot:
    """State of a layer at one training epoch."""
    epoch:          int
    layer:          int
    phase:          TrainingPhase
    gradient_norm:  float    # ||∇W||
    gradient_noise: float    # std(∇W) across mini-batches
    i_x_t:          float
    i_t_y:          float

    @property
    def signal_to_noise(self) -> float:
        """||mean ∇W|| / std(∇W). High in ERM phase, < 1 in compression phase."""
        if self.gradient_noise == 0:
            return float("inf")
        return self.gradient_norm / self.gradient_noise

    @property
    def inferred_phase(self) -> TrainingPhase:
        """Infer phase from SNR: SNR > 1 → ERM; SNR ≤ 1 → compression."""
        return TrainingPhase.ERM_DRIFT if self.signal_to_noise > 1 else TrainingPhase.COMPRESSION


# ── Data Processing Inequality (DPI) ─────────────────────────────────────────
# §Introduction: the Markov chain X → T_1 → T_2 → ... → T_k → Ŷ implies DPI:
# I(X; T_{k+1}) ≤ I(X; T_k)  — each layer can only lose information about X
# I(T_k; Y) ≥ I(T_{k+1}; Y) — each layer can only lose information about Y
# The input layer has I(X; T_0) = H(X); the output layer has I(T_K; Y) = I(X; Y).
# Information can only decrease along the chain — not increase.

def verify_dpi_x(layers: list[InformationPlanePoint]) -> bool:
    """
    DPI constraint: I(X; T_k) is non-increasing as layers deepen.
    Layers must be sorted by index.
    """
    sorted_layers = sorted(layers, key=lambda l: l.layer_index)
    for i in range(1, len(sorted_layers)):
        if sorted_layers[i].i_x_t > sorted_layers[i-1].i_x_t + 1e-9:
            return False
    return True

def verify_dpi_y(layers: list[InformationPlanePoint]) -> bool:
    """DPI constraint: I(T_k; Y) is non-increasing as layers deepen."""
    sorted_layers = sorted(layers, key=lambda l: l.layer_index)
    for i in range(1, len(sorted_layers)):
        if sorted_layers[i].i_t_y > sorted_layers[i-1].i_t_y + 1e-9:
            return False
    return True


# ── Convergence to the IB Bound ───────────────────────────────────────────────
# §Abstract (result iii): converged layers lie on or near the Information Bottleneck
# theoretical bound (Tishby et al., 1999).
# The IB bound is the optimal trade-off curve in the Information Plane.
# Converged DNN layers satisfy the IB self-consistent equations approximately:
#   p(t|x) depends on x only through p(y|x) — the relevant statistics of x.
# Implication: DNNs implicitly solve the IB optimization, layer by layer.

@dataclass(frozen=True)
class IBBoundProximity:
    """
    Characterizes how close a set of layer representations are to the IB optimal bound.
    Paper: converged layers lie at or very close to the IB bound.
    """
    layer_points: tuple[InformationPlanePoint, ...]
    ib_bound_points: tuple[tuple[float, float], ...]  # (I(X;T), I(T;Y)) on the bound

    def distances_to_bound(self) -> list[float]:
        """Euclidean distance from each layer point to the nearest IB bound point."""
        distances: list[float] = []
        for lp in self.layer_points:
            min_dist = min(
                math.sqrt((lp.i_x_t - bx)**2 + (lp.i_t_y - by)**2)
                for bx, by in self.ib_bound_points
            )
            distances.append(min_dist)
        return distances

import math


# ── Computational Benefit of Hidden Layers ────────────────────────────────────
# §Abstract (result iv, v): the main advantage of hidden layers is COMPUTATIONAL.
# Training time is dramatically reduced when adding more hidden layers.
# Explanation: diffusive (random-walk) compression takes time that scales
# super-linearly (exponentially for simple diffusion) with the amount of
# information to compress in a single step.
# More layers → each layer needs to compress less → total compression is faster.
# Critical slowing down near IB curve phase transitions → layers converge
# to "critical points" on the IB curve.

@dataclass(frozen=True)
class ComputationalBenefitAnalysis:
    """
    Why more hidden layers speeds up training (§Abstract result iv).
    """
    explanation: str = (
        "Diffusive compression (SGD in phase 2) scales super-linearly with the "
        "information to compress. More hidden layers → each layer compresses less → "
        "total training time decreases dramatically."
    )
    phase_transition: str = (
        "Critical slowing down occurs near phase transitions on the IB curve. "
        "Layers converge to critical points — information-theoretically optimal "
        "representations for their depth in the network."
    )
    absent_in_shallow: str = (
        "This generalization-through-noise mechanism is unique to DNNs. "
        "Single-layer networks do not exhibit the compression phase."
    )


# ── Generalization Without Regularization ────────────────────────────────────
# §Introduction: the compression phase provides a theoretical explanation for
# why DNNs generalize despite being overparameterized (no explicit regularization).
# During diffusive compression, SGD explores a large set of equivalent weight
# configurations (exponentially many randomized networks with similar performance).
# This diversity implies good generalization: no single configuration is memorized.
# Consequence: interpreting individual neurons or weights is "practically meaningless."

@dataclass(frozen=True)
class GeneralizationMechanism:
    """
    The IB / compression-phase explanation for DNN generalization (§Introduction).
    """
    mechanism: str = (
        "During compression phase, SGD performs random diffusion among exponentially "
        "many nearly-equivalent weight configurations, all achieving similar training error. "
        "This flat region in weight space ensures generalization without overfitting."
    )
    implication_for_interpretability: str = (
        "Since many different random networks achieve optimal performance, "
        "individual neuron/weight interpretation is practically meaningless."
    )


# ── Layer Trajectory in Information Plane ────────────────────────────────────
# A conceptual model of how a single layer's (I(X;T), I(T;Y)) point moves
# during training — capturing the two-phase dynamics.

def simulate_layer_trajectory(
    n_epochs:          int,
    erm_epochs:        int,
    initial_i_x_t:     float,
    initial_i_t_y:     float,
    target_i_t_y:      float,
    compression_rate:  float = 0.01,
) -> list[tuple[float, float]]:
    """
    Conceptual simulation of a layer's trajectory in the Information Plane.
    Phase 1 (ERM): I(T;Y) increases rapidly; I(X;T) roughly stable.
    Phase 2 (compression): I(X;T) decreases slowly; I(T;Y) roughly stable.
    Returns list of (I(X;T), I(T;Y)) per epoch.
    """
    trajectory: list[tuple[float, float]] = []
    i_x_t, i_t_y = initial_i_x_t, initial_i_t_y

    for epoch in range(n_epochs):
        if epoch < erm_epochs:
            # ERM phase: rapid increase in I(T;Y)
            fraction = (epoch + 1) / erm_epochs
            i_t_y = initial_i_t_y + fraction * (target_i_t_y - initial_i_t_y)
        else:
            # Compression phase: slow decrease in I(X;T)
            i_x_t = max(i_t_y, i_x_t - compression_rate)   # DPI: I(X;T) ≥ I(T;Y)
        trajectory.append((i_x_t, i_t_y))

    return trajectory


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_two_phase_dynamics() -> None:
    # ERM phase: high SNR; compression phase: low SNR
    erm_snapshot = TrainingSnapshot(
        epoch=5, layer=1, phase=TrainingPhase.ERM_DRIFT,
        gradient_norm=0.5, gradient_noise=0.05,
        i_x_t=5.0, i_t_y=0.3,
    )
    comp_snapshot = TrainingSnapshot(
        epoch=500, layer=1, phase=TrainingPhase.COMPRESSION,
        gradient_norm=0.02, gradient_noise=0.1,
        i_x_t=2.0, i_t_y=0.95,
    )
    assert erm_snapshot.inferred_phase  == TrainingPhase.ERM_DRIFT
    assert comp_snapshot.inferred_phase == TrainingPhase.COMPRESSION


def test_example_dpi_constraints() -> None:
    # Verify DPI holds for a series of layers (deeper layers have less information)
    layers_at_epoch = [
        InformationPlanePoint(layer_index=0, epoch=100, i_x_t=6.0, i_t_y=0.95),
        InformationPlanePoint(layer_index=1, epoch=100, i_x_t=4.5, i_t_y=0.90),
        InformationPlanePoint(layer_index=2, epoch=100, i_x_t=2.0, i_t_y=0.88),
    ]
    assert verify_dpi_x(layers_at_epoch)   # I(X;T) decreases with depth
    assert verify_dpi_y(layers_at_epoch)   # I(T;Y) decreases with depth


def test_example_information_plane_trajectory() -> None:
    # Simulate 2-phase trajectory for one layer
    traj = simulate_layer_trajectory(
        n_epochs        = 100,
        erm_epochs      = 10,
        initial_i_x_t   = 6.0,
        initial_i_t_y   = 0.1,
        target_i_t_y    = 0.9,
        compression_rate= 0.05,
    )
    assert len(traj) == 100
    # After ERM phase, I(T;Y) should be near target
    _, i_t_y_after_erm = traj[9]
    assert abs(i_t_y_after_erm - 0.9) < 0.01
    # During compression, I(X;T) should decrease
    i_x_t_early, _ = traj[10]
    i_x_t_late, _  = traj[-1]
    assert i_x_t_late <= i_x_t_early + 1e-9


def test_example_ib_bound_proximity() -> None:
    # Converged layers should lie close to the IB bound
    converged_layers = (
        InformationPlanePoint(0, 1000, 4.5, 0.9),
        InformationPlanePoint(1, 1000, 2.0, 0.88),
    )
    # Mock IB bound points (in reality computed from the IB algorithm)
    ib_bound = ((4.6, 0.91), (2.1, 0.89), (1.0, 0.80))
    proximity = IBBoundProximity(
        layer_points     = converged_layers,
        ib_bound_points  = ib_bound,
    )
    distances = proximity.distances_to_bound()
    assert all(d < 0.5 for d in distances)  # all layers close to bound


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: mutual information estimation for continuous representations —
#            computing I(X; T) for continuous hidden layer activations requires
#            binning or kernel density estimation; the paper uses binning;
#            this is a major methodological detail with known controversies
# uncovered: critical slowing down and phase transitions on the IB curve —
#            the prediction (result v) requires analysis of the IB curve's
#            geometric properties; connects to statistical physics of phase transitions
# uncovered: sample complexity bound using IB (§Introduction) —
#            new finite-sample bound on generalization using known IB bounds;
#            the result requires the full IB theory developed elsewhere
# uncovered: experimental validation details (network architecture, dataset) —
#            specific MNIST/synthetic experiments; domain-specific, not algorithmic
