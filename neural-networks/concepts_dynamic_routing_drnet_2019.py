"""
Cai, Shu, Wang, Ooi (2019) — "Dynamic Routing Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar, Sequence, cast

import numpy as np


# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------

@dataclass
class Branch:
    """One candidate transformation branch F^l_{c,b}.  (§3.1, Eq. 2)

    Branches are homogeneous or heterogeneous:
    - skip_connection (identity): zero FLOPs, zero parameters — the fast-forward branch
    - pooling layers: no parameters, cheap
    - separable-conv (sep_conv_3x3, sep_conv_5x5): dominates parameter count

    The candidate operation set is {skip, avg_pool_3x3, max_pool_3x3,
    sep_conv_3x3, sep_conv_5x5}.  (§4.1)
    """
    name: str
    flops: float      # estimated inference FLOPs (relative units)
    num_params: int   # parameter count


# Standard candidate operation set from §4.1
CANDIDATE_OPERATIONS: list[Branch] = [
    Branch("skip_connection", flops=0.0,  num_params=0),
    Branch("avg_pool_3x3",    flops=0.1,  num_params=0),
    Branch("max_pool_3x3",    flops=0.1,  num_params=0),
    Branch("sep_conv_3x3",    flops=1.0,  num_params=256),
    Branch("sep_conv_5x5",    flops=1.5,  num_params=512),
]


@dataclass
class NodeConnection:
    """Connection from node x^l_j to x^l_i, carrying B+1 candidate branches.  (§3.1)

    During training: all branches run; importance weights are dense (Gumbel-Softmax, τ high).
    During inference: only branches whose cumulative weight exceeds threshold T are run.
    """
    branches: list[Branch]
    cell_idx: int       # l  — which cell this connection belongs to
    conn_idx: int       # c  — connection index within the cell


@dataclass
class Cell:
    """Directed acyclic graph of N intermediate nodes.  (§3.1, Figure 1a)

    Each cell receives inputs x^{l-2}_out and x^{l-1}_out from the two
    preceding cells (or raw input for the first cells).  Output is the
    concatenation of all intermediate node outputs.

    C = n × N connections per cell (n = number of predecessor nodes per node).
    """
    cell_idx: int        # l
    num_nodes: int       # N (paper uses N=4)
    connections: list[NodeConnection] = field(default_factory=list)

    @property
    def num_connections(self) -> int:
        """C = n * N, where n=2 (each node connects to 2 predecessors).  (§3.1)"""
        return len(self.connections)


# ---------------------------------------------------------------------------
# RouterNet — the lightweight hypernetwork  (§3.2)
# ---------------------------------------------------------------------------

@dataclass
class RouterNet:
    """Lightweight hypernetwork that generates branch importance weights.  (§3.2)

    RouterNet^l receives the same inputs as Cell^l and outputs
    W^l ∈ R^{C × (B+1)}: one importance weight per branch per connection.

    Architecture: 2 separable-conv blocks → global average pooling → affine.
    Separable convolutions with large stride (2) and kernel (5×5) extract
    routing-relevant features cheaply.
    """
    cell_idx: int
    num_connections: int   # C
    num_branches: int      # B + 1

    def forward(
        self,
        cell_input: np.ndarray,   # (C_in, H, W) — shared with the corresponding cell
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Produce raw importance weights W^l ∈ R^{C × (B+1)}.  (§3.2, Eq. 3)

        Real implementation: 2×(point-wise + depth-wise conv) → GAP → affine.
        Here we stub with random values to illustrate the shape contract.
        """
        return rng.standard_normal(
            (self.num_connections, self.num_branches)
        ).astype(np.float32)


# ---------------------------------------------------------------------------
# Gumbel-Softmax recalibration  (§3.2, Eq. 4)
# ---------------------------------------------------------------------------

def gumbel_softmax(
    logits: np.ndarray,   # raw importance weights; shape (B+1,)
    temperature: float,   # τ > 0; annealed from high → low during training
    rng: np.random.Generator,
) -> np.ndarray:
    """Recalibrate branch importance weights with the Concrete Distribution.  (Eq. 4)

    Properties (from the paper):
    - τ → +∞  ⟹  uniform weights (all branches trained equally)
    - τ → 0   ⟹  one-hot argmax (discrete branch selection)

    Two-stage training scheme (§3.3):
    1. Pre-train: τ fixed high → all branches specialize.
    2. Fine-tune: τ annealed low → sparse routing emerges naturally.

    The Gumbel noise g^l_{c,b} = -log(-log(u)), u ~ Uniform(0,1) provides the
    reparameterization trick that makes the categorical sampling differentiable.
    """
    u: np.ndarray = rng.uniform(1e-8, 1.0 - 1e-8, size=logits.shape).astype(np.float32)
    gumbel_noise = -np.log(-np.log(u)).astype(np.float32)
    shifted = (logits + gumbel_noise) / temperature
    shifted -= shifted.max()   # numerical stability
    exp_vals = np.exp(shifted)
    return cast(np.ndarray, (exp_vals / exp_vals.sum()).astype(np.float32))


# ---------------------------------------------------------------------------
# Branch selection during inference  (§3.3)
# ---------------------------------------------------------------------------

def select_branches(
    importance_weights: np.ndarray,   # recalibrated; shape (B+1,)
    threshold: float,                 # T — cumulative-weight threshold (e.g., 0.8)
) -> list[int]:
    """Route input to the top-k branches whose cumulative weight exceeds T.  (§3.3)

    Branches are sorted by weight (descending).  The smallest set of branches
    whose summed weight >= T are selected; the rest are skipped.
    This trades a small accuracy drop for a large FLOPs reduction.
    DRNet(M)-R-0.1-T-0.8 achieves 3.71× parameter and 4.53× FLOP reduction
    vs. DARTS with only 0.44% accuracy decrease.  (§4.2, Table 1)
    """
    order = np.argsort(-importance_weights)   # descending
    cumulative: float = 0.0
    selected: list[int] = []
    for idx in order:
        selected.append(int(idx))
        cumulative += float(importance_weights[idx])
        if cumulative >= threshold:
            break
    # Rescale selected weights by 1/s^l_c to stabilize connection output scale
    return selected


# ---------------------------------------------------------------------------
# Resource-aware regularization  (§3.3, Eq. 8)
# ---------------------------------------------------------------------------

def resource_regularizer(
    importance_weights: np.ndarray,    # w̃^l_{c,b}; shape (L, C, B+1)
    branch_flops: np.ndarray,          # R(F^l_{c,b}); shape (L, C, B+1)
    prediction_correct: bool,          # 1_{ŷ = y}
    lambda_reg: float,
) -> float:
    """Expected FLOPs regularization term added during fine-tuning.  (Eq. 8)

    Only applied to correctly-classified instances (1_{ŷ=y} indicator).
    Encourages the model to route easy inputs to lightweight branches without
    sacrificing accuracy on hard inputs.
    """
    if not prediction_correct:
        return 0.0
    expected_flops = float(np.sum(importance_weights * branch_flops))
    return float(lambda_reg * math.log(max(expected_flops, 1e-9)))


# ---------------------------------------------------------------------------
# Node aggregation  (§3.1, Eq. 2)
# ---------------------------------------------------------------------------

def node_aggregate(
    branch_outputs: list[np.ndarray],    # one per branch; each shape (D,)
    branch_weights: list[float],         # w^l_{c,b} after recalibration
) -> np.ndarray:
    """Weighted sum of branch outputs: F_{j,i}(x^l_j) = Σ_b w_b · F_b(x^l_j).  (Eq. 2)

    Training efficiency trick: pre-aggregate transformation weights before the
    heavy convolution: Σ w_b · (W_b * x) = (Σ w_b · W_b) * x.
    """
    assert len(branch_outputs) == len(branch_weights)
    result = np.zeros_like(branch_outputs[0])
    for out, w in zip(branch_outputs, branch_weights):
        result = result + w * out
    return result


# ---------------------------------------------------------------------------
# Examples / tests
# ---------------------------------------------------------------------------

def test_example_gumbel_softmax_sum_to_one() -> None:
    """Gumbel-Softmax output always sums to 1."""
    rng = np.random.default_rng(42)
    logits: np.ndarray = rng.standard_normal(5).astype(np.float32)
    for tau in [3.0, 1.0, 0.5]:
        weights = gumbel_softmax(logits, tau, rng)
        assert abs(float(weights.sum()) - 1.0) < 1e-5, f"τ={tau}: sum={weights.sum()}"


def test_example_high_temp_approaches_uniform() -> None:
    """At very high temperature, weights converge toward 1/(B+1)."""
    rng = np.random.default_rng(0)
    logits = np.zeros(5, dtype=np.float32)   # balanced logits
    weights = gumbel_softmax(logits, temperature=1000.0, rng=rng)
    for w in weights:
        assert abs(float(w) - 0.2) < 0.05, f"Expected ~0.2, got {w}"


def test_example_branch_selection_threshold() -> None:
    """Top branches are selected until cumulative weight >= T."""
    weights = np.array([0.05, 0.50, 0.30, 0.10, 0.05], dtype=np.float32)
    selected = select_branches(weights, threshold=0.8)
    # Sorted descending: 0.50, 0.30, 0.10 → cumulative 0.90 >= 0.8 after 3
    assert 1 in selected   # branch idx 1 (weight 0.50)
    assert 2 in selected   # branch idx 2 (weight 0.30)
    total = sum(float(weights[i]) for i in selected)
    assert total >= 0.8


def test_example_skip_branch_always_cheap() -> None:
    """The skip connection branch has zero FLOPs — fast-forward path."""
    skip = CANDIDATE_OPERATIONS[0]
    assert skip.name == "skip_connection"
    assert skip.flops == 0.0
    assert skip.num_params == 0


def test_example_node_aggregate_weighted() -> None:
    """Weighted branch sum is correct."""
    b0 = np.array([1.0, 0.0], dtype=np.float32)
    b1 = np.array([0.0, 1.0], dtype=np.float32)
    result = node_aggregate([b0, b1], [0.6, 0.4])
    np.testing.assert_allclose(result, [0.6, 0.4], rtol=1e-5)


def test_example_resource_regularizer_incorrect() -> None:
    """Regularizer is zero when prediction is wrong."""
    weights = np.ones((5, 8, 5), dtype=np.float32) / 5
    flops   = np.ones((5, 8, 5), dtype=np.float32)
    reg = resource_regularizer(weights, flops, prediction_correct=False, lambda_reg=0.1)
    assert reg == 0.0


# uncovered: cell connection topology (DAG structure, N=4 nodes, n=2 predecessors) — spatial wiring detail
# uncovered: auxiliary classifier at 2L/3 cell — training regularization infrastructure
# uncovered: temperature annealing schedule (τ decay by exp(−0.0006) each epoch) — training hyperparameter
# uncovered: drop-connection and drop-branch regularization — augmentation infrastructure
# uncovered: ImageNet experiments (Table 2) — replication of CIFAR findings at scale; same mechanisms
