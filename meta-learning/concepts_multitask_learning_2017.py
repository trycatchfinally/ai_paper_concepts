"""
Ruder (2017) — "An Overview of Multi-Task Learning in Deep Neural Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable
import numpy as np


# ── Core idea: Multi-Task Learning (MTL) ──────────────────────────────────────
# §1: MTL improves generalization by leveraging domain-specific information
# contained in training signals of related tasks.
# As soon as you optimize more than one loss function → you are doing MTL.
# MTL provides an inductive bias: prefers hypotheses that explain multiple tasks.

@dataclass
class MTLSetup:
    """
    §1: MTL problem setup — T tasks share at least some hidden representation.
    Main task A benefits from auxiliary task B's training signal.
    """
    n_tasks:         int
    main_task_idx:   int   # the task we ultimately care about
    task_names:      list[str] = field(default_factory=list)


# ── Hard parameter sharing ─────────────────────────────────────────────────────
# §2.1: most common MTL approach in deep learning (Caruana 1993).
# Shared hidden layers for all tasks; task-specific output layers.
# Key property: risk of overfitting shared parameters is O(1/N) smaller than
# overfitting task-specific parameters, where N = number of tasks.

@dataclass
class HardParameterSharing:
    """
    §2.1: shared backbone → per-task output heads.
    Reduces overfitting risk by N× (N = number of tasks) for shared parameters.
    """
    shared_layers:     list[int]   # hidden layer sizes shared across all tasks
    task_head_sizes:   list[int]   # output size per task (one per task)

    def n_tasks(self) -> int:
        return len(self.task_head_sizes)


# ── Soft parameter sharing ─────────────────────────────────────────────────────
# §2.2: each task has its own model and parameters; similarity is enforced via
# regularization on the distance between parameters across tasks.
# Duong et al. use ℓ2 distance; Yang & Hospedales use trace norm.

@dataclass
class SoftParameterSharing:
    """
    §2.2: each task has its own model; task parameter similarity is regularized.
    The distance between task parameter matrices is penalized during training.
    """
    regularization:   str    # "l2" | "trace_norm" | "l1_lq"
    lambda_reg:       float  # regularization coefficient


def soft_sharing_penalty(
    params_task1: np.ndarray,   # parameter vector for task 1
    params_task2: np.ndarray,   # parameter vector for task 2
    reg_type:     str = "l2",
) -> float:
    """Regularization penalty encouraging similar parameters across tasks (§2.2)."""
    diff = params_task1 - params_task2
    if reg_type == "l2":
        return float(np.sum(diff ** 2))
    if reg_type == "l1":
        return float(np.sum(np.abs(diff)))
    return float(np.sum(diff ** 2))   # default to l2


# ── Why MTL works: mechanisms ──────────────────────────────────────────────────
# §3: five mechanisms explaining MTL's generalization benefit.

class MTLMechanism(str, Enum):
    IMPLICIT_DATA_AUGMENTATION = "implicit_data_augmentation"
    # §3.1: averaging noise patterns from multiple tasks → more general representation.
    # Multitask model sees more data; learns to ignore task-specific noise.

    ATTENTION_FOCUSING = "attention_focusing"
    # §3.2: other tasks provide additional evidence for feature relevance.
    # Helpful when task A is noisy/high-dimensional; B confirms which features matter.

    EAVESDROPPING = "eavesdropping"
    # §3.3: feature G easy for task B but hard for A; A "eavesdrops" through shared rep.
    # Corresponds to using task B as a hint about task A's relevant features.

    REPRESENTATION_BIAS = "representation_bias"
    # §3.4: MTL biases toward representations that work for many tasks →
    # better hypothesis space for novel tasks from same environment.

    REGULARIZATION = "regularization"
    # §3.5: MTL acts as regularizer — reduces Rademacher complexity of the model.


# ── Block-sparse regularization (non-neural MTL) ──────────────────────────────
# §4: key linear-model MTL technique.  T tasks, each model m_t has parameters a_t ∈ ℝ^d.
# Stack into matrix A ∈ ℝ^{d×T}.  Block-sparse regularization forces entire rows of A to 0:
# forces all tasks to use only a few shared features.
#
# ℓ1/ℓ_q norm: compute ℓ_q norm across each row, then ℓ1 norm of the result.

def block_sparse_regularizer(
    A: np.ndarray,    # parameter matrix ∈ ℝ^{d × T}
    q: int = 2,       # inner norm (q=2 → group lasso; q=∞ → row max)
) -> float:
    """
    §4.1: ℓ1/ℓ_q block-sparse regularizer on task parameter matrix A (d × T).
    Forces most rows to zero → tasks share only a few features.
    """
    if q == 2:
        row_norms = np.sqrt(np.sum(A ** 2, axis=1))     # ℓ2 norm per row
    elif q == np.inf or q == 0:
        row_norms = np.max(np.abs(A), axis=1)            # ℓ∞ norm per row
    else:
        row_norms = np.sum(np.abs(A) ** q, axis=1) ** (1.0 / q)
    return float(np.sum(row_norms))   # ℓ1 of the row norms


# ── Task relationship / clustering regularization ─────────────────────────────
# §4.2: instead of assuming all tasks share features, model task relationships.
# Cluster regularization (Jacob et al.): decompose into three penalty terms.

def cluster_regularization(
    A:         np.ndarray,   # parameter matrix (d × T)
    cluster_assignments: list[int],   # which cluster each task belongs to
    lambda1:   float = 1.0,   # weight on global mean penalty
    lambda2:   float = 1.0,   # weight on between-cluster variance
    lambda3:   float = 1.0,   # weight on within-cluster variance
) -> float:
    """
    §4.2: three-term cluster regularization on task parameter matrix (Jacob et al.).
    Ω = λ1 * ||ā||^2 + λ2 * Σ_c T_c||ā_c - ā||^2 + λ3 * Σ_c Σ_{t∈c} ||a_t - ā_c||
    """
    d, T = A.shape
    mean_all = A.mean(axis=1)                    # ā ∈ ℝ^d
    omega_mean = float(np.sum(mean_all ** 2))    # Ω_mean

    clusters = set(cluster_assignments)
    omega_between = 0.0
    omega_within  = 0.0
    for c in clusters:
        task_ids  = [t for t, g in enumerate(cluster_assignments) if g == c]
        T_c       = len(task_ids)
        mean_c    = A[:, task_ids].mean(axis=1)  # ā_c
        omega_between += T_c * float(np.sum((mean_c - mean_all) ** 2))
        for t in task_ids:
            omega_within += float(np.sum(np.abs(A[:, t] - mean_c)))

    return lambda1 * omega_mean + lambda2 * omega_between + lambda3 * omega_within


# ── Deep MTL architectures: Cross-stitch networks ────────────────────────────
# §5.2: each task has its own network; cross-stitch units allow the model to learn
# a linear combination of the outputs of the previous layers of both networks.
# x̃_A^{l} = α_AA * x_A^{l} + α_AB * x_B^{l}
# x̃_B^{l} = α_BA * x_A^{l} + α_BB * x_B^{l}
# α parameters are learned end-to-end.

@dataclass
class CrossStitchUnit:
    """
    §5.2: linear combination of task representations at a shared layer (Misra et al.).
    Allows the model to learn what to share at each layer for each task pair.
    """
    alpha: np.ndarray   # (2, 2) matrix of learned mixing weights

    def forward(
        self,
        x_a: np.ndarray,   # task A activation at this layer
        x_b: np.ndarray,   # task B activation at this layer
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply cross-stitch mixing (§5.2)."""
        x_a_out = self.alpha[0, 0] * x_a + self.alpha[0, 1] * x_b
        x_b_out = self.alpha[1, 0] * x_a + self.alpha[1, 1] * x_b
        return x_a_out, x_b_out


# ── Uncertainty-based loss weighting ──────────────────────────────────────────
# §5.5: Kendall et al. weight each task's loss by learned task-dependent uncertainty.
# Multi-task loss: L = Σ_i (1 / 2σ_i^2) * L_i + log σ_i
# σ_i is a learned noise parameter per task; tasks with higher uncertainty get lower weight.

def uncertainty_weighted_loss(
    task_losses: list[float],
    log_sigmas:  list[float],   # log σ_i per task (learned parameters)
) -> float:
    """
    §5.5: uncertainty-weighted multi-task loss (Kendall et al.).
    Automatically downweights tasks with high uncertainty.
    """
    total = 0.0
    for loss_i, log_sigma_i in zip(task_losses, log_sigmas):
        sigma_sq = np.exp(2 * log_sigma_i)
        total   += (1.0 / (2 * sigma_sq)) * loss_i + log_sigma_i
    return float(total)


# ── Auxiliary task selection heuristics ───────────────────────────────────────
# §6: guidelines for choosing auxiliary tasks.

class AuxiliaryTaskType(str, Enum):
    RELATED_TASK     = "related_task"      # §6.1: closely related task (most common)
    ADVERSARIAL      = "adversarial"       # §6.2: task that is "opposite" of main task
    HINTS            = "hints"             # §6.3: predict features useful for main task
    FOCUS_ATTENTION  = "focus_attention"   # §6.4: force model to attend to key features
    FUTURE_PREDICT   = "future_predict"    # §6.6: predict future states as supervision
    REPR_LEARNING    = "repr_learning"     # §6.7: language modeling, autoencoder, etc.


@dataclass
class AuxiliaryTask:
    """§6: a secondary task added to improve the main task through shared representations."""
    task_type:   AuxiliaryTaskType
    loss_weight: float = 1.0    # how much this auxiliary task contributes to total loss
    note:        str   = ""     # e.g. reason this task was chosen


# ── Task similarity (open problem) ────────────────────────────────────────────
# §6.8: what makes two tasks "related"?  No fully satisfactory answer exists.
# Various definitions proposed:
# - Caruana (1997): tasks use the same features to make decisions.
# - Baxter (2000): tasks share a common optimal hypothesis class.
# - Ben-David & Schuller: tasks are ε-related via transformations Υ.
# - Zhang & Yeung (2014): tasks are similar if classification boundaries are close.

@dataclass
class TaskSimilarityHeuristic:
    """§6.8: competing definitions of task relatedness (none fully accepted)."""
    name:         str
    definition:   str
    limitation:   str


TASK_SIMILARITY_HEURISTICS = [
    TaskSimilarityHeuristic(
        name="feature sharing",
        definition="tasks use the same features to make decisions (Caruana 1997)",
        limitation="requires knowing which features are relevant",
    ),
    TaskSimilarityHeuristic(
        name="hypothesis class",
        definition="tasks share a common optimal hypothesis class (Baxter 2000)",
        limitation="only theoretical; hard to verify in practice",
    ),
    TaskSimilarityHeuristic(
        name="parameter distance",
        definition="classification boundaries (parameter vectors) are close (Zhang & Yeung)",
        limitation="assumes linear/comparable parameter spaces across tasks",
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_hard_vs_soft_sharing() -> None:
    # §2: hard sharing → one set of shared weights; soft sharing → separate + penalty
    hard = HardParameterSharing(shared_layers=[512, 256], task_head_sizes=[10, 5, 8])
    soft = SoftParameterSharing(regularization="l2", lambda_reg=0.01)
    assert hard.n_tasks() == 3
    p1 = np.random.randn(100)
    p2 = np.random.randn(100)
    penalty = soft_sharing_penalty(p1, p2, reg_type="l2")
    assert penalty >= 0.0


def test_example_block_sparse_regularizer() -> None:
    # §4.1: group lasso (ℓ1/ℓ2) forces rows of A to zero
    A = np.random.randn(50, 5)   # 50 features, 5 tasks
    omega = block_sparse_regularizer(A, q=2)
    assert omega >= 0.0
    # sparse A → lower penalty
    A_sparse = np.zeros_like(A)
    A_sparse[0, :] = 1.0          # only first feature is nonzero
    assert block_sparse_regularizer(A_sparse, q=2) < omega


def test_example_cross_stitch() -> None:
    # §5.2: cross-stitch unit learns to combine activations from two task networks
    unit = CrossStitchUnit(alpha=np.array([[0.9, 0.1], [0.1, 0.9]]))   # near-identity
    x_a  = np.array([1.0, 2.0, 3.0])
    x_b  = np.array([0.5, 1.5, 2.5])
    out_a, out_b = unit.forward(x_a, x_b)
    # with near-identity α, outputs should stay close to respective inputs
    assert np.allclose(out_a, 0.9 * x_a + 0.1 * x_b)


def test_example_uncertainty_weighting() -> None:
    # §5.5: tasks with higher σ get automatically downweighted in the total loss
    task_losses = [0.5, 2.0, 0.1]
    log_sigmas  = [0.0, 1.0, 0.0]   # task 2 has high uncertainty σ≈2.7
    loss = uncertainty_weighted_loss(task_losses, log_sigmas)
    assert isinstance(loss, float)
    # increasing uncertainty should change the loss (less weight on high-σ task)
    log_sigmas_equal = [0.0, 0.0, 0.0]
    loss_equal = uncertainty_weighted_loss(task_losses, log_sigmas_equal)
    assert abs(loss - loss_equal) > 1e-3


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: fully adaptive feature sharing (bottom-up network widening) (§5.1)
#            — dynamically branches network during training; procedure-heavy, no new structure
# uncovered: Deep Relationship Networks (matrix priors on FC layers) (§5.1)
#            — extends standard architecture with Bayesian priors; notation-heavy
# uncovered: Sluice Networks (§5.7) — generalizes cross-stitch + block-sparse;
#            fully described in a companion paper; referencing rather than reproducing
# uncovered: Bayesian MTL methods (Gaussian processes, Dirichlet processes) (§4.2)
#            — mathematical frameworks that don't map cleanly to typed Python structures
# uncovered: MTL for NLP task hierarchies (§5.3–5.4) — NLP-specific task ordering;
#            conceptually captured by hard/soft sharing + auxiliary task taxonomy above
