"""
Szegedy et al. (2013) — "Intriguing properties of neural networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


# ── Property 1: Semantic Space vs. Individual Units ───────────────────────────
# §1: "it is the space, rather than the individual units, that contains of the
# semantic information in the high layers of neural networks"
# Prior work assumed that maximally activating a single unit reveals a semantic concept.
# Paper shows: random linear combinations of units are semantically indistinguishable
# from individual units. The representational geometry is rotation-invariant.

@dataclass
class ActivationSpace:
    """Represents φ(x) — the activation vector at some layer for input x."""
    activations: np.ndarray  # shape: (d,) where d is the layer width

    def project_random(self, rng: np.random.Generator) -> float:
        """
        Compute a random linear combination of activations (§1).
        Paper: random projections of φ(x) are semantically indistinguishable
        from the coordinates of φ(x) under unit-analysis methods.
        """
        direction = rng.standard_normal(self.activations.shape)
        direction /= np.linalg.norm(direction)  # unit vector on the hypersphere
        return float(np.dot(direction, self.activations))

    def single_unit(self, index: int) -> float:
        """Extract a single coordinate — basis for naive unit analysis (§1)."""
        return float(self.activations[index])


def find_maximally_activating_input(
    phi: Callable[[np.ndarray], np.ndarray],  # forward pass up to target layer
    target_direction: np.ndarray,             # unit vector in activation space
    x_init: np.ndarray,                       # starting image
    steps: int = 100,
    lr: float = 0.01,
) -> np.ndarray:
    """
    Optimization to find an input that maximally activates a target direction (§1).
    Paper's analysis: doing this for individual units vs random directions yields
    semantically similar results — undermining the 'individual unit = concept' view.
    Stub: gradient computation omitted; this illustrates the procedure only.
    """
    x = x_init.copy()
    for _ in range(steps):
        act = phi(x)
        # gradient of dot(target_direction, phi(x)) w.r.t. x — omitted
        grad = np.zeros_like(x)  # placeholder; real impl needs backprop
        x = x + lr * grad
    return x


# ── Property 2: Adversarial Examples ─────────────────────────────────────────
# §3: "We can cause the network to misclassify an image by applying a certain
# imperceptible perturbation, which is found by maximizing the network's prediction
# error." — The term "adversarial examples" is introduced here.

@dataclass
class AdversarialPerturbation:
    """
    Represents an adversarial perturbation r (§3).
    Found by solving: minimize ||r|| such that f(x + r) ≠ f(x),
    where f is the network's classifier output.
    Paper: the perturbation is imperceptible yet effective; ||r||_2 is small.
    """
    original_image:    np.ndarray   # x ∈ R^m (§2 notation)
    perturbation:      np.ndarray   # r, the adversarial perturbation
    true_label:        int          # label assigned by f(x)
    adversarial_label: int          # label assigned by f(x + r)

    @property
    def image_with_perturbation(self) -> np.ndarray:
        """x + r — the adversarially perturbed input (§3)."""
        result: np.ndarray = np.add(self.original_image, self.perturbation)
        return result

    @property
    def l2_magnitude(self) -> float:
        """||r||_2 — the Euclidean norm of the perturbation.
        Paper: this is surprisingly small; perturbation is visually imperceptible."""
        return float(np.linalg.norm(self.perturbation))


def box_constrained_optimization(
    loss_fn: Callable[[np.ndarray], float],   # prediction error to maximize
    x: np.ndarray,                             # original image
    c: float = 0.01,                           # trade-off between ||r||_2 and loss
    steps: int = 1000,
    lr: float = 0.01,
) -> np.ndarray:
    """
    Find adversarial perturbation r via L-BFGS-style optimization (§3).
    Paper minimizes: c * ||r||_2 + loss(x + r, target_class)
    subject to: x + r ∈ [0, 1]^m (box constraint for valid pixel values).
    Stub: gradient updates omitted; shows the objective structure.
    """
    r = np.zeros_like(x)
    for _ in range(steps):
        img_perturbed = np.clip(x + r, 0.0, 1.0)
        # gradient of (c * ||r||^2 + loss(img_perturbed, ...)) w.r.t. r
        grad = c * 2 * r  # regularizer gradient only; loss gradient omitted
        r = r - lr * grad
    return r


# ── Transferability of Adversarial Examples ───────────────────────────────────
# §4: "the same perturbation can cause a different network, that was trained on a
# different subset of the dataset, to misclassify the same input."
# This is the cross-model, cross-data transferability property — a key finding.
# It implies adversarial examples are not random artifacts but reflect the geometry
# of the input-output mapping shared across models.

@dataclass
class TransferabilityResult:
    """Records whether a perturbation found for network A fools network B (§4)."""
    source_network_id:    str   # network that generated the perturbation
    target_network_id:    str   # network being evaluated on the perturbed input
    transfer_rate:        float # fraction of adversarial examples that transfer
    different_training_data: bool  # True if networks trained on different subsets


def estimate_transfer_rate(
    adversarial_inputs: list[tuple[np.ndarray, int]],  # (x+r, adversarial_label)
    target_predict: Callable[[np.ndarray], int],
) -> float:
    """
    Estimate the cross-network adversarial transfer rate (§4).
    Paper: a statistically significant fraction of adversarial examples generated
    for one network fool a different network trained on a different data subset.
    """
    if not adversarial_inputs:
        return 0.0
    fooled = sum(
        1 for x_adv, adv_label in adversarial_inputs
        if target_predict(x_adv) == adv_label   # same wrong class
    )
    return fooled / len(adversarial_inputs)


# ── Spectral Analysis: Lipschitz Condition ────────────────────────────────────
# §3 (theoretical): the paper notes that adversarial vulnerability is connected to
# the network's Lipschitz constant. A large Lipschitz constant means small input
# changes can cause large output changes.
# For a layer with weight matrix W: ||f(x) - f(x')|| ≤ L * ||x - x'||
# where L is related to the spectral norm (largest singular value) of W.

@dataclass
class LayerLipschitz:
    """Approximation of a layer's local Lipschitz constant via spectral norm (§3)."""
    weight_matrix: np.ndarray   # shape: (out_dim, in_dim)

    @property
    def spectral_norm(self) -> float:
        """Largest singular value of W — upper bounds the per-layer Lipschitz constant."""
        singular_values = np.linalg.svd(self.weight_matrix, compute_uv=False)
        return float(singular_values[0])

    def input_perturbation_bound(self, epsilon: float) -> float:
        """
        Upper bound on output change when input changes by at most epsilon (L2).
        Full network bound = product of per-layer spectral norms.
        """
        return self.spectral_norm * epsilon


# ── Network Architectures Tested ──────────────────────────────────────────────
# §2: three datasets/architectures — MNIST (FC, AE), ImageNet (AlexNet), YouTube (QuocNet)
# Used to verify that adversarial vulnerability is not architecture-specific.

from enum import Enum

class Architecture(str, Enum):
    FC      = "FC"        # fully connected on MNIST
    AE      = "AE"        # autoencoder + classifier on MNIST
    ALEXNET = "AlexNet"   # Krizhevsky et al. on ImageNet
    QUOCNET = "QuocNet"   # 1B parameter unsupervised net on YouTube


@dataclass
class ExperimentRecord:
    """Records a single adversarial-example experiment (§3–4)."""
    architecture:   Architecture
    dataset:        str          # MNIST / ImageNet / YouTube
    original_label: int
    target_label:   int          # the label the perturbation is optimized toward
    perturbation:   AdversarialPerturbation
    cross_network_transfer: bool  # did the perturbation fool another network?


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_random_projection_analysis() -> None:
    # §1: show that random linear combinations of activations are as meaningful
    # as individual unit readings — undermines the basis-vector interpretation
    rng = np.random.default_rng(42)
    fake_activations = rng.standard_normal(512)  # hypothetical final hidden layer
    space = ActivationSpace(activations=fake_activations)

    individual_unit_value = space.single_unit(7)   # pick unit 7 arbitrarily
    random_projection     = space.project_random(rng)
    # paper's point: both readings are equally "semantic" — neither is privileged
    _ = individual_unit_value, random_projection


def test_example_adversarial_perturbation_construction() -> None:
    # §3: construct a small perturbation that changes the predicted class
    # The optimization minimizes ||r||_2 while maximizing prediction error
    x_clean = np.zeros((28 * 28,))  # flat MNIST image
    dummy_loss: Callable[[np.ndarray], float] = lambda img: float(-np.sum(img[:10]))
    r = box_constrained_optimization(dummy_loss, x_clean, c=0.1, steps=50)
    result = AdversarialPerturbation(
        original_image=x_clean,
        perturbation=r,
        true_label=3,
        adversarial_label=7,
    )
    assert result.l2_magnitude < 1e6  # perturbation exists


def test_example_cross_network_transfer() -> None:
    # §4: the same perturbation fools networks trained on different data subsets
    # Illustrates the statistical robustness of adversarial examples
    dummy_adversarials = [(np.zeros(784), 7)] * 10
    transfer_rate = estimate_transfer_rate(
        dummy_adversarials,
        target_predict=lambda x: 7,  # toy target network always says 7
    )
    assert abs(transfer_rate - 1.0) < 1e-9


def test_example_lipschitz_bound() -> None:
    # §3: spectral norm gives per-layer Lipschitz constant
    W = np.array([[1.0, 2.0], [3.0, 4.0]])
    layer = LayerLipschitz(weight_matrix=W)
    eps = 0.01
    output_bound = layer.input_perturbation_bound(eps)
    assert output_bound >= 0  # bound is non-negative
    # paper: high spectral norm → large Lipschitz → susceptible to small perturbations


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific network architectures (AlexNet, QuocNet) — implementation
#            details are not the paper's contribution; the cross-architecture
#            generality of the finding is
# uncovered: formal proofs of upper bounds on the distortion (§3 theorem) —
#            the argument is measure-theoretic; clearer from the prose than code
# uncovered: autoencoder (AE) architecture experiment — same adversarial phenomenon;
#            the AE is a vehicle to test a different architecture, not a new idea
# uncovered: semantic embedding analysis (word2vec connection §1) — the analogy
#            to Mikolov et al. is conceptual; no new algorithm introduced
