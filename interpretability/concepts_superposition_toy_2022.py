"""
Elhage et al. (2022) — "Toy Models of Superposition"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

# ── Core concepts: features and representations ───────────────────────────────

class LinearRepresentationHypothesis:
    """Two-part hypothesis about how neural networks store information. §Definitions.

    Decomposability: activations can be decomposed into independently understandable features.
    Linearity:       each feature f_i corresponds to a direction W_i in activation space.

    Feature vector: x_f1 * W_f1 + x_f2 * W_f2 + ...
    Whether this is a linear representation depends on what counts as "features".
    """
    decomposability: bool = True   # can we describe activations as a sum of features?
    linearity:       bool = True   # do features correspond to directions (not e.g. manifolds)?

class BasisType(Enum):
    """Whether the activation basis encourages features to align with neurons. §Definitions.

    privileged:     activation function breaks symmetry; basis directions are special ("neurons")
                    → features may or may not align with neurons
    non_privileged: no privileged directions (e.g. word embeddings before any nonlinearity)
                    → asking if a neuron is "interpretable" is not meaningful here
    """
    PRIVILEGED      = "privileged"      # e.g. post-ReLU neuron activations
    NON_PRIVILEGED  = "non_privileged"  # e.g. residual stream, word embeddings

@dataclass
class Feature:
    """A single feature in the idealized large model. §Definitions and Experiment Setup.

    paper: feature x_i — one dimension of the high-dimensional feature vector x ∈ R^n.
    In a vision model: a Gabor filter, curve detector, or floppy-ear detector.
    In a language model: a token referring to a specific person, or a clause type.

    importance I_i: how much reducing reconstruction loss on this feature is worth.
    sparsity    S_i: probability that x_i = 0 on any given input (1 − S_i = feature frequency).
    """
    importance: float  # paper: I_i; higher = more valuable to represent
    sparsity:   float  # paper: S_i; probability that this feature is absent (0.0 = always active)

    @property
    def frequency(self) -> float:
        """1 − S_i: probability the feature is non-zero on any input."""
        return 1.0 - self.sparsity

# ── Toy model architecture ────────────────────────────────────────────────────

@dataclass
class ToyModel:
    """Small ReLU network that demonstrates superposition. §Experiment Setup.

    Compression bottleneck: n features → m hidden dimensions → reconstruction.
    n > m is the setting where superposition can occur.

    Two variants:
    - Linear model:     x' = W^T W x + b          (no nonlinearity; PCA baseline)
    - ReLU output model: x' = ReLU(W^T W x + b)   (exhibits superposition)

    W has shape (m, n): column W_i is the direction representing feature i.
    The same W is used for both encoder (h = Wx) and decoder (x' = W^T h + b)
    — this is a "weight-tied" autoencoder structure.
    """
    n_features:  int    # paper: n — number of features in the full representation
    n_hidden:    int    # paper: m — number of hidden (bottleneck) dimensions, m < n
    use_relu:    bool = True   # True → ReLU output model; False → linear model

    W: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))  # shape: (m, n)
    b: np.ndarray = field(default_factory=lambda: np.zeros(1))       # shape: (n,)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """h = W x.  shape: (m,). Compression step."""
        return self.W @ x  # type: ignore[no-any-return]

    def decode(self, h: np.ndarray) -> np.ndarray:
        """x' = W^T h + b, then optionally ReLU.  shape: (n,). Reconstruction."""
        x_recon = self.W.T @ h + self.b
        if self.use_relu:
            return np.maximum(0.0, x_recon)  # type: ignore[no-any-return]  # ReLU: only this nonlinearity matters
        return x_recon  # type: ignore[no-any-return]

    def loss(self, x: np.ndarray, importances: np.ndarray) -> float:
        """Weighted MSE reconstruction loss: L = Σ_i I_i (x_i − x'_i)^2. §Experiment Setup."""
        x_recon = self.decode(self.encode(x))
        return float(np.sum(importances * (x - x_recon) ** 2))

# ── Feature geometry in superposition ─────────────────────────────────────────

class SuperpositionGeometry(Enum):
    """Geometric configurations that features adopt under increasing sparsity. §Geometry section.

    paper: as sparsity increases, features pack into geometric structures in R^m.
    digon     → antipodal pair (2 features in 1 dim, +/− directions)
    triangle  → 3 features in 2 dims at 120° (vertices of equilateral triangle)
    pentagon  → 5 features in 2 dims (vertices of regular pentagon)
    tetrahedron → 4 features in 3 dims (vertices of tetrahedron)

    Connected to uniform polytopes — the "Thomson Problem" analogy (§Mathematical Understanding).
    """
    ORTHOGONAL   = "orthogonal"   # dense features; no superposition; each feature gets own dim
    DIGON        = "digon"        # 2 features in 1 dim — antipodal pair
    TRIANGLE     = "triangle"     # 3 features in 2 dims — 120° apart
    PENTAGON     = "pentagon"     # 5 features in 2 dims
    TETRAHEDRON  = "tetrahedron"  # 4 features in 3 dims

@dataclass
class SuperpositionPhase:
    """Phase diagram: when does superposition occur vs. not? §Mathematical Understanding.

    Whether a feature is stored in superposition depends on:
    - feature importance I_i (benefit of representing it)
    - feature frequency 1 − S_i (cost: how often interference matters)

    A phase change separates two regimes:
    - monosemantic neuron:  feature occupies its own dimension (||W_i|| = 1, orthogonal to rest)
    - superposed feature:   feature shares a dimension (||W_i|| < 1, non-zero cosine similarity)

    The phase boundary is set by the balance of feature_benefit vs. interference.
    """
    feature_importance: float   # I_i
    feature_frequency:  float   # 1 − S_i
    in_superposition:   bool = False   # whether the phase diagram predicts superposition here

    def phase(self) -> str:
        """Which phase this (I, freq) coordinate falls in. Schematic only."""
        # high importance or high frequency → dedicated dimension (no superposition)
        # low importance and low frequency → superposition profitable
        if self.feature_importance * self.feature_frequency > 0.5:
            return "monosemantic"
        return "superposed"

# ── Measuring superposition ────────────────────────────────────────────────────

def feature_norm(W: np.ndarray, feature_idx: int) -> float:
    """||W_i|| — norm of the embedding vector for feature i. §Demonstrating Superposition.

    If ||W_i|| ≈ 1: feature is fully represented.
    If ||W_i|| ≈ 0: feature is not represented.
    Intermediate values arise in superposition (partial representation).
    """
    return float(np.linalg.norm(W[:, feature_idx]))

def feature_interference(W: np.ndarray, feature_idx: int) -> float:
    """Σ_{j≠i} (W_hat_i · W_j)^2 — total squared projection of other features onto i. §Demonstrating.

    0   → feature i is orthogonal to all others (no interference)
    ≥1  → some group of other features can activate feature i as strongly as feature i itself
    """
    W_hat_i = W[:, feature_idx] / (np.linalg.norm(W[:, feature_idx]) + 1e-8)
    other_cols = np.delete(W, feature_idx, axis=1)
    projections = W_hat_i @ other_cols   # shape: (n-1,)
    return float(np.sum(projections ** 2))

# ── Superposition hypothesis: hierarchy of properties ─────────────────────────

class RepresentationProperty(Enum):
    """Four progressively stronger properties a representation can have. §Summary hierarchy.

    Decomposability:  activations can be described as a sum of features (the most important)
    Linearity:        features correspond to directions W_i
    Non-superposition: W^T W is invertible (no more features than dimensions)
    Basis-aligned:    all W_i are one-hot (features = neurons); requires privileged basis

    paper argues Decomposability + Linearity are widespread; Non-superposition and
    Basis-alignment only sometimes occur.
    """
    DECOMPOSABILITY     = "decomposability"
    LINEARITY           = "linearity"
    NON_SUPERPOSITION   = "non_superposition"   # W^T W invertible
    BASIS_ALIGNED       = "basis_aligned"        # W_i are sparse one-hot vectors

def is_in_superposition(W: np.ndarray) -> bool:
    """Check if W^T W is (approximately) non-invertible → superposition. §Summary hierarchy.

    Non-superposition requires W^T W to be invertible (full rank, n ≤ m).
    If n > m the matrix W^T W (shape n×n) is necessarily rank-deficient.
    """
    WtW: np.ndarray = W.T @ W
    rank = int(np.linalg.matrix_rank(WtW))
    return bool(rank < WtW.shape[0])

# ── Computation in superposition ──────────────────────────────────────────────

@dataclass
class SuperposedAbsoluteValue:
    """Toy circuit showing that computation can occur in superposition. §Computation in superposition.

    paper: small circuits computing the absolute value function can be put in superposition.
    This supports the hypothesis that real networks may noisily simulate larger sparse networks.
    The model can implement |x_i| for multiple features using fewer neurons than features.
    """
    n_features: int
    n_neurons:  int   # n_neurons < n_features → superposed computation

# ── Adversarial examples connection ───────────────────────────────────────────

@dataclass
class SuperpositionAdversarialLink:
    """Preliminary evidence linking superposition to adversarial examples. §Adversarial discussion.

    Superposition creates interference: activating feature i slightly activates feature j.
    Adversarial perturbations may exploit this interference to trigger spurious feature activations.
    The toy model provides a controlled setting to study this connection.
    """
    interference_threshold: float  # above this interference, adversarial vulnerability may rise

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_relu_vs_linear() -> None:
    # illustrates that only the ReLU model exhibits superposition
    rng = np.random.default_rng(42)
    n, m = 20, 5
    linear_model = ToyModel(n_features=n, n_hidden=m, use_relu=False,
                             W=rng.normal(size=(m, n)))
    relu_model   = ToyModel(n_features=n, n_hidden=m, use_relu=True,
                             W=rng.normal(size=(m, n)))
    # linear model can only represent top-m principal components (no superposition)
    # relu model can represent more than m features via superposition
    assert linear_model.use_relu is False
    assert relu_model.use_relu is True

def test_example_feature_sparsity() -> None:
    # illustrates that high sparsity makes superposition profitable
    dense_feature  = Feature(importance=1.0, sparsity=0.0)   # always active → no superposition
    sparse_feature = Feature(importance=0.5, sparsity=0.99)  # rarely active → superposition ok
    assert dense_feature.frequency == 1.0
    assert sparse_feature.frequency < 0.02

def test_example_feature_norm_and_interference() -> None:
    # illustrates measuring how much a feature is represented vs. shared
    rng = np.random.default_rng(0)
    n, m = 5, 2
    W = rng.normal(size=(m, n))
    # feature 0's norm: how fully it is represented
    norm_0 = feature_norm(W, 0)
    # feature 0's interference: how much other features bleed into its direction
    interf_0 = feature_interference(W, 0)
    assert norm_0 >= 0.0
    assert interf_0 >= 0.0

def test_example_superposition_detection() -> None:
    # illustrates that W^T W non-invertibility signals superposition
    n, m = 5, 2
    rng = np.random.default_rng(1)
    W = rng.normal(size=(m, n))   # m < n → always in superposition
    assert is_in_superposition(W) is True

def test_example_phase_diagram() -> None:
    # illustrates the two phases in the superposition phase diagram
    high_importance_dense  = SuperpositionPhase(feature_importance=1.0, feature_frequency=1.0)
    low_importance_sparse  = SuperpositionPhase(feature_importance=0.1, feature_frequency=0.01)
    assert high_importance_dense.phase() == "monosemantic"
    assert low_importance_sparse.phase() == "superposed"

def test_example_geometry() -> None:
    # illustrates that different sparsity levels produce different geometric structures
    geometries = [
        SuperpositionGeometry.ORTHOGONAL,   # dense features
        SuperpositionGeometry.DIGON,        # 2 features packed in 1 dim (antipodal)
        SuperpositionGeometry.TRIANGLE,     # 3 features in 2 dims
        SuperpositionGeometry.PENTAGON,     # 5 features in 2 dims
        SuperpositionGeometry.TETRAHEDRON,  # 4 features in 3 dims
    ]
    assert len(geometries) == 5

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Thomson Problem connection — minimizing electrostatic energy of n charges
#            on a sphere gives the same geometric structures; paper discusses this as a
#            mathematical analogy but deriving the equivalence requires physics machinery
# uncovered: fractional quantum Hall effect analogy — qualitative similarity to energy
#            level jumps during training; mentioned but not developed mathematically
# uncovered: mixture-of-experts connection — superposition may explain why MoE works;
#            highly speculative discussion in paper, not suitable for code
# uncovered: grokking connection — preliminary suggestion that superposition relates
#            to grokking; not developed in this paper (see Nanda et al. 2023)
# uncovered: exact training dynamics — energy-level jumps observed during training;
#            would require running the actual toy model to demonstrate
