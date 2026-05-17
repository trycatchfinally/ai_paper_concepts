"""
Lopez-Paz & Ranzato (2017) — "Gradient Episodic Memory for Continual Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
import numpy as np


# ── Continual Learning Framework ──────────────────────────────────────────────
# §2: the paper formalizes continual learning as learning from a "continuum of data."
# Learner sees one example at a time: (x_i, t_i, y_i) triplets where t_i is a task descriptor.
# Never sees the same example twice; tasks stream in sequence.
# Goal: construct f: X × T → Y that predicts y for any past, present, or future task.
#
# Contrast with standard ERM: iid assumption violated; tasks not all available simultaneously.

@dataclass(frozen=True)
class ContinualLearningSetup:
    """§2: formal definition of the continual learning problem."""
    # Learner receives (x_i, t_i, y_i) where x_i ~ P_{t_i}
    # t_i: task descriptor (integer index, or richer structured object)
    # goal: predict y for any (x, t) pair at test time
    # Never re-visits example; each seen once.
    one_pass:        bool = True    # each example observed exactly once
    task_descriptor: str = "integer"  # simplest case: t_i ∈ {1,...,T}


# ── Evaluation Metrics ────────────────────────────────────────────────────────
# §2: three metrics derived from the T×T accuracy matrix R.
# R_{i,j} = test accuracy on task t_j after last sample of task t_i is observed.
#
# ACC = average test performance (last row of R).
# BWT = backward transfer = how learning task t affects past task k accuracy.
#       Negative BWT = catastrophic forgetting.
#       Positive BWT = beneficial backwards transfer.
# FWT = forward transfer = how learning task t affects future task k accuracy.
#       Positive FWT = zero-shot generalization to unseen tasks.

def compute_acc_bwt_fwt(
    R:  np.ndarray,   # shape (T, T); R[i,j] = accuracy on task j after task i
    b:  np.ndarray,   # shape (T,); baseline accuracy at random init
) -> tuple[float, float, float]:
    """
    §2: three continual learning evaluation metrics.
    Requires the full R matrix.
    """
    T     = R.shape[0]
    # ACC: average of last-row test accuracies (diagonal = during-training performance)
    acc   = float(np.mean(R[T-1, :]))
    # BWT: influence of learning task t on previously learned task k < t
    # BWT = (1/(T-1)) Σ_{i=2}^T (R_{T,i-1} - R_{i-1,i-1})
    bwt   = float(np.mean([R[T-1, k] - R[k, k] for k in range(T-1)]))
    # FWT: influence of past tasks on future task k (zero-shot generalization)
    # FWT = (1/(T-1)) Σ_{k=2}^T (R_{k-1,k} - b_k)
    fwt   = float(np.mean([R[k-1, k] - b[k] for k in range(1, T)]))
    return acc, bwt, fwt


# ── Episodic Memory ───────────────────────────────────────────────────────────
# §3 GEM: the key data structure. M total memory slots; divided across T tasks.
# Each task k stores a subset M_k of observed examples.
# Purpose: compute gradient constraints (not for replay training directly).
# Memory not replayed for training; used only as gradient constraint anchors.
# Contrast with CLEAR (replay for training) and EWC (no stored examples needed).

@dataclass
class EpisodicMemory:
    """§3: memory bank per task for gradient constraint computation."""
    total_budget:     int           # M; total memory slots
    n_tasks:          int           # T (if known); else grows dynamically
    # memories[k] = list of (x, y) examples for task k
    memories:         dict[int, list[tuple[np.ndarray, np.ndarray]]] = field(
                          default_factory=dict)

    def per_task_budget(self) -> int:
        """§3: allocate M/T slots per task (if T known)."""
        return self.total_budget // max(self.n_tasks, 1)

    def add_task_examples(
        self,
        task_id: int,
        xs:      np.ndarray,   # shape (m, d)
        ys:      np.ndarray,   # shape (m, c)
    ) -> None:
        """Store last m = M/T examples from completed task (§3)."""
        m = self.per_task_budget()
        self.memories[task_id] = list(zip(xs[:m], ys[:m]))

    def memory_gradients(self, task_id: int, model_params: np.ndarray) -> np.ndarray:
        """
        §3: compute gradient of loss at task k's memories w.r.t. model params.
        These are the g_k vectors used in the gradient projection constraint.
        """
        ...   # requires model forward pass; stub
        return np.zeros_like(model_params)


# ── Gradient Projection: Core Algorithm ──────────────────────────────────────
# §3 GEM algorithm:
# At each step for current task t, proposed gradient g = ∇_θ L_t(θ).
# Constraint: for each past task k < t, ⟨g, g_k⟩ ≥ 0
# Interpretation: update g must not increase loss on ANY previous task.
# (Angle between proposed gradient and memory gradient must be ≤ 90°)
#
# If all constraints satisfied: use g directly.
# If any violated: project g to nearest g̃ satisfying all constraints.
# Projection formulated as a Quadratic Program (QP).
#
# Key efficiency trick: dual of QP has t-1 variables (tasks seen so far)
# instead of p variables (millions of model parameters).
# Dual: min_{v≥0} ½v^T G G^T v - g^T G^T v
# Once dual v* is found: g̃ = G^T v* + g

@dataclass
class GEMUpdate:
    """§3: one gradient update step with episodic memory constraint."""
    proposed_grad:    np.ndarray    # g; unconstrained gradient on current task
    memory_grads:     np.ndarray    # G; shape (t-1, p); gradients for past tasks
    gamma:            float = 0.0   # bias toward beneficial backward transfer (§3)

    def constraints_satisfied(self) -> bool:
        """§3: check ⟨g, g_k⟩ ≥ 0 for all k."""
        dots = self.memory_grads @ self.proposed_grad
        return bool(np.all(dots >= 0))

    def projected_gradient(self) -> np.ndarray:
        """
        §3: project g to satisfy all memory constraints.
        Solve dual QP on (t-1) variables, then recover g̃ = G^T v* + g.
        Full QP solver omitted; returns projected gradient stub.
        """
        if self.constraints_satisfied():
            return self.proposed_grad.copy()
        # Dual QP: v* = argmin_{v≥0} ½v^T (G G^T) v - g^T G^T v
        # g̃ = G^T v* + g
        # In practice: use quadprog or similar solver
        ...   # stub
        return self.proposed_grad.copy()   # placeholder


# ── Positive vs Negative Backward Transfer ────────────────────────────────────
# §3: GEM allows POSITIVE backward transfer (performance on past tasks may improve).
# This distinguishes GEM from approaches that simply "freeze" past performance.
# Mechanism: if projected gradient g̃ makes past task loss DECREASE, that's OK.
# Only INCREASES are forbidden (one-sided constraint).

@dataclass(frozen=True)
class BackwardTransferProperty:
    """§3: GEM's asymmetric constraint enables beneficial transfer."""
    forbids:  str = "increases in past task loss after update"
    allows:   str = "decreases in past task loss (positive backward transfer)"
    contrast: str = "distillation locks past predictions; GEM only prevents degradation"


# ── GEM vs EWC Comparison ─────────────────────────────────────────────────────
# EWC: protects important weights via quadratic penalty; no stored examples.
#      Does not guarantee monotone improvement on past tasks.
# GEM: stores examples; enforces gradient constraints per past task.
#      Guarantees no increase in past task loss; allows positive BWT.
#      More memory overhead but stronger guarantee.

@dataclass(frozen=True)
class GEMvsEWC:
    gem_memory:    str = "stores examples per task (O(M) space)"
    ewc_memory:    str = "stores Fisher diagonal + anchor params per task (O(KP) space)"
    gem_guarantee: str = "no loss increase on past tasks (gradient constraint)"
    ewc_guarantee: str = "soft regularization; no hard guarantee"
    gem_bwt:       str = "allows positive backward transfer"
    ewc_bwt:       str = "only prevents forgetting, not designed to improve past tasks"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_bwt_fwt_metrics() -> None:
    # §2: compute ACC, BWT, FWT from a 4x4 accuracy matrix
    T   = 4
    R   = np.eye(T) * 0.8    # diagonal: during-task performance
    # Add some backward transfer effects
    R[T-1, :] = [0.75, 0.80, 0.78, 0.82]   # last-row: final performance
    b = np.zeros(T)   # random init baseline
    acc, bwt, fwt = compute_acc_bwt_fwt(R, b)
    _ = acc, bwt, fwt

def test_example_episodic_memory_budget() -> None:
    # §3: M=1000 total slots, T=10 tasks → 100 slots per task
    mem = EpisodicMemory(total_budget=1000, n_tasks=10)
    assert mem.per_task_budget() == 100

def test_example_constraint_check() -> None:
    # §3: gradient projection constraint — inner product with memory grads must be ≥ 0
    p = 5   # parameter count
    g = np.array([1.0, 2.0, -0.5, 0.3, 1.0])   # proposed gradient
    G = np.array([
        [0.5, 1.0, 0.2, -0.1, 0.8],  # memory grad for task 1
        [0.1, 0.5, 0.0,  0.2, 0.3],  # memory grad for task 2
    ])
    update = GEMUpdate(proposed_grad=g, memory_grads=G)
    satisfied = update.constraints_satisfied()
    _ = satisfied   # True if all inner products ≥ 0

def test_example_gem_allows_bwt() -> None:
    # §3: GEM's one-sided constraint allows improvements on past tasks
    prop = BackwardTransferProperty()
    assert "decreases" in prop.allows   # decreasing past-task loss is permitted
    assert "increases" in prop.forbids


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full QP solver implementation — requires quadprog or CVXPY;
#            the dual problem structure is illustrated in GEMUpdate stub
# uncovered: A-GEM (averaged GEM) — later simplification of GEM using mean memory
#            gradient rather than per-task constraints; follow-on work, not in this paper
# uncovered: MNIST permuted/split experiment tables — tabular accuracy comparisons;
#            engineering setup, not conceptual
# uncovered: causal inference connection (§3 last paragraph) — GEM as learning
#            invariant correlations across distributions; brief mention, not developed
