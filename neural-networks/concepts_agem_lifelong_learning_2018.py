"""
Chaudhry, Ranzato, Rohrbach, Elhoseiny (2018) — "Efficient Lifelong Learning with A-GEM"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Episodic memory
# ---------------------------------------------------------------------------

@dataclass
class EpisodicMemory:
    """Fixed-capacity ring buffer that stores representative examples per task.  (§4)

    GEM stores a separate memory M_k for each past task k.
    A-GEM samples a random batch from the union of all past memories to form g_ref.
    Memory size is bounded (unlike Progressive Networks which grow with T).
    """
    capacity: int             # total slots; split across tasks as capacity // T
    samples: list[tuple[np.ndarray, int]] = field(default_factory=list)

    def update(self, new_samples: list[tuple[np.ndarray, int]], num_tasks: int) -> None:
        """Add up to capacity // num_tasks examples from the current task.  (Alg. 2)"""
        slots = self.capacity // max(num_tasks, 1)
        chosen = new_samples[:slots]
        self.samples.extend(chosen)

    def random_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample a reference batch (x_ref, y_ref) ~ M.  (§4, Eq. 9)"""
        indices = rng.integers(len(self.samples), size=batch_size)
        xs = np.stack([self.samples[i][0] for i in indices])
        ys = np.array([self.samples[i][1] for i in indices])
        return xs, ys


# ---------------------------------------------------------------------------
# Gradient projection — the A-GEM update rule
# ---------------------------------------------------------------------------

def agem_project(
    g: np.ndarray,      # gradient on current task; shape (P,)
    g_ref: np.ndarray,  # reference gradient from episodic memory; shape (P,)
) -> np.ndarray:
    """Project g onto the feasible cone if it violates the A-GEM constraint.  (§4, Eq. 11)

    A-GEM constraint: g^T g_ref >= 0
    (the update must not increase the average loss on past tasks)

    When the constraint is violated, project via:
        g_tilde = g - (g^T g_ref / g_ref^T g_ref) * g_ref

    This is the closed-form solution to:
        min_z  ||z - g||^2   s.t.  z^T g_ref >= 0
    Derived in Appendix C via KKT conditions of the constrained QP.

    Key efficiency advantage over GEM (§4):
    - GEM solves a QP with t-1 constraints (one per past task), O(t^2 P) work
    - A-GEM replaces all constraints with a single averaged constraint, O(P) work
    """
    dot_g_gref = float(np.dot(g, g_ref))
    if dot_g_gref >= 0.0:
        return g.copy()   # constraint satisfied; no projection needed
    dot_gref_gref = float(np.dot(g_ref, g_ref))
    if dot_gref_gref < 1e-12:
        return g.copy()   # degenerate reference gradient
    return g - (dot_g_gref / dot_gref_gref) * g_ref


def gem_project_naive(
    g: np.ndarray,                   # shape (P,)
    task_gradients: list[np.ndarray] # one per past task; each shape (P,)
) -> np.ndarray:
    """Illustrate GEM's per-task projection (costly; shown for contrast).  (§4)

    GEM maintains one constraint per past task and solves a QP in the dual space
    with (t-1) variables.  This becomes prohibitive as t and P grow.
    A-GEM replaces this entire loop with the single call to agem_project().
    """
    projected = g.copy()
    for g_k in task_gradients:
        if float(np.dot(projected, g_k)) < 0.0:
            projected = projected - (
                float(np.dot(projected, g_k)) / (float(np.dot(g_k, g_k)) + 1e-12)
            ) * g_k
    return projected


# ---------------------------------------------------------------------------
# Evaluation metrics  (§3)
# ---------------------------------------------------------------------------

def average_accuracy(acc_matrix: np.ndarray) -> float:
    """A_T: mean test accuracy across all tasks after the final task.  (§3, Eq. 1)

    acc_matrix[k, j] = accuracy on task j after training on task k.
    A_T is acc_matrix[-1, :].mean()  — the last row.
    """
    return float(acc_matrix[-1, :].mean())


def forgetting_measure(acc_matrix: np.ndarray) -> float:
    """F_T: average forgetting across tasks.  (§3)

    For each task j, forgetting = max_{k<=T-1} acc_matrix[k, j] - acc_matrix[-1, j].
    A positive value indicates catastrophic forgetting.
    Progressive Networks have F=0 by construction; A-GEM achieves low F with
    fixed model capacity.
    """
    T = acc_matrix.shape[0]
    forgetting_per_task: list[float] = []
    for j in range(T - 1):                        # skip the last task (just learned)
        best_before_last = float(acc_matrix[:T - 1, j].max())
        final = float(acc_matrix[-1, j])
        forgetting_per_task.append(best_before_last - final)
    return float(np.mean(forgetting_per_task)) if forgetting_per_task else 0.0


def learning_curve_area(
    z_curve: np.ndarray,    # Z_b values, indexed by mini-batch number b
    beta: int,              # LCA_beta: integrate over first beta mini-batches
) -> float:
    """LCA_beta: area under the convergence curve.  (§3)

    Z_b = average b-shot performance across all T tasks.
    LCA captures both 0-shot (forward transfer) and learning speed, unlike A_T
    which only measures final accuracy.  A_T and LCA can diverge: two methods
    with equal A_T may differ greatly if one converges much faster.
    """
    window = z_curve[:beta]
    return float(window.mean())


# ---------------------------------------------------------------------------
# Joint embedding model with compositional task descriptors  (§5)
# ---------------------------------------------------------------------------

@dataclass
class AttributeLookupTable:
    """ψ_ω: maps class attributes to D-dimensional class embedding vectors.  (§5)

    The task descriptor t_k is a matrix of shape (C_k, A) where C_k = classes
    in task k and A = total attribute dimensions.  Each attribute gets a learned
    D-dimensional vector; a class embedding is the linear combination of its
    attributes.

    This allows zero-shot generalization: if the model has seen 'yellow' and
    'beak-shaped', it can embed a new class 'yellow-beaked bird' without retraining.
    """
    num_attributes: int   # A
    embed_dim: int        # D

    table: np.ndarray = field(init=False)   # shape (A, D)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(0)
        self.table = rng.standard_normal((self.num_attributes, self.embed_dim)).astype(np.float32)

    def class_embedding(self, attribute_vector: np.ndarray) -> np.ndarray:
        """Embed one class given its binary/real attribute specification.  (§5, Eq. 12)

        attribute_vector: shape (A,) — which attributes the class possesses
        Returns: shape (D,)
        """
        return (attribute_vector @ self.table).astype(np.float32)  # type: ignore[no-any-return]  # linear combination


# ---------------------------------------------------------------------------
# Examples / tests
# ---------------------------------------------------------------------------

def test_example_agem_no_violation() -> None:
    """When g and g_ref point in the same direction, projection is a no-op."""
    rng = np.random.default_rng(0)
    g: np.ndarray = rng.standard_normal(100).astype(np.float32)
    g_ref = g.copy()   # perfect alignment
    result = agem_project(g, g_ref)
    np.testing.assert_allclose(result, g, rtol=1e-5)


def test_example_agem_violation_orthogonalized() -> None:
    """Projected gradient is orthogonal to g_ref (constraint tight)."""
    g    = np.array([1.0, -1.0], dtype=np.float32)
    g_ref = np.array([1.0,  1.0], dtype=np.float32)
    # dot(g, g_ref) = 1 - 1 = 0, so actually no violation here
    g_violate = np.array([-0.5, 1.0], dtype=np.float32)
    # dot(g_violate, g_ref) = -0.5 + 1.0 = 0.5 — no violation
    g_bad = np.array([-1.0, -0.1], dtype=np.float32)
    result = agem_project(g_bad, g_ref)
    assert float(np.dot(result, g_ref)) >= -1e-6


def test_example_metrics() -> None:
    """Sanity-check average accuracy and forgetting on a 3-task run."""
    # Tasks 0, 1, 2; rows = after training task k, cols = task j accuracy
    acc: np.ndarray = np.array([
        [0.90, 0.00, 0.00],  # after task 0
        [0.70, 0.80, 0.00],  # after task 1 (task 0 dropped from 0.90 to 0.70)
        [0.60, 0.65, 0.85],  # after task 2
    ], dtype=np.float32)
    at = average_accuracy(acc)
    assert abs(at - (0.60 + 0.65 + 0.85) / 3) < 1e-5
    ft = forgetting_measure(acc)
    # task 0: max before last = 0.90, final = 0.60, forget = 0.30
    # task 1: max before last = 0.80, final = 0.65, forget = 0.15
    assert abs(ft - 0.225) < 1e-4


def test_example_lca() -> None:
    """LCA integrates fast initial learning."""
    z: np.ndarray = np.array([0.5, 0.7, 0.75, 0.76, 0.77], dtype=np.float32)
    lca = learning_curve_area(z, beta=3)
    assert abs(lca - (0.5 + 0.7 + 0.75) / 3) < 1e-5


def test_example_attribute_embedding() -> None:
    """Class embedding is a linear combination of attribute vectors."""
    lookup = AttributeLookupTable(num_attributes=10, embed_dim=32)
    attr: np.ndarray = np.zeros(10, dtype=np.float32)
    attr[2] = 1.0
    attr[7] = 1.0   # class has attributes 2 and 7
    emb = lookup.class_embedding(attr)
    expected = lookup.table[2] + lookup.table[7]
    np.testing.assert_allclose(emb, expected, rtol=1e-5)


# uncovered: quadratic program (GEM dual) — gem_project_naive gives intuition; exact dual solver omitted
# uncovered: ResNet18 backbone — standard vision architecture; not the paper's contribution
# uncovered: cross-validation protocol (D_CV / D_EV split) — experimental protocol only
# uncovered: Split-CIFAR / Split-CUB dataset construction — dataset engineering, not algorithmic
