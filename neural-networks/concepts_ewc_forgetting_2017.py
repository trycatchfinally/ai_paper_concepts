"""
Kirkpatrick, Pascanu et al. (2017) — "Overcoming catastrophic forgetting in neural networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
import numpy as np


# ── Catastrophic Forgetting ───────────────────────────────────────────────────
# §Introduction: when a network is trained sequentially on tasks A then B,
# weights important for A are overwritten to meet B's objectives.
# Result: abrupt loss of task-A performance.
# Contrast: brains consolidate important synapses (enlarged dendritic spines persist
# for months despite subsequent learning; §Introduction neuroscience motivation).


# ── Bayesian Motivation for EWC ──────────────────────────────────────────────
# §Elastic weight consolidation: probabilistic framing.
# Goal: maximize log p(θ | D_A, D_B) = log p(D_B | θ) + log p(θ | D_A) + const
# The posterior p(θ | D_A) encodes everything important about task A.
# This posterior is intractable → approximate as Gaussian via Laplace approximation
# with mean θ*_A and diagonal precision = diagonal of Fisher information matrix F.
#
# Result: minimize L_B(θ) + (λ/2) Σ_i F_i (θ_i − θ*_A,i)²
# This is a quadratic penalty with F_i weighting how important weight i was for A.


# ── Fisher Information Matrix ──────────────────────────────────────────────────
# §Elastic weight consolidation: F has three key properties (§):
#   (a) equivalent to second derivative of loss near a minimum (curvature)
#   (b) computable from first-order derivatives alone → cheap to compute
#   (c) guaranteed to be positive semi-definite
# Diagonal approximation: each parameter gets a scalar importance F_i.
# F_i ≈ E[(∂ log p(y|x,θ) / ∂θ_i)²] averaged over the data distribution.

def compute_fisher_diagonal(
    model_params: np.ndarray,     # θ*_A; parameters after training on task A
    log_likelihoods: np.ndarray,  # shape (n_samples, n_params); ∂ log p(y|x,θ)/∂θ_i
) -> np.ndarray:
    """
    §Elastic weight consolidation: diagonal Fisher information matrix.
    F_i = E[(∂ log p / ∂θ_i)²] ≈ mean of squared gradients over data.
    Used as importance weights in EWC penalty.
    """
    result: np.ndarray = np.mean(log_likelihoods ** 2, axis=0)
    return result   # shape (n_params,); diagonal only


# ── EWC Loss Function ─────────────────────────────────────────────────────────
# §Elastic weight consolidation eq 3:
# L(θ) = L_B(θ) + (λ/2) Σ_i F_i (θ_i − θ*_A,i)²
#
# L_B: cross-entropy / task loss for current task B
# F_i: diagonal Fisher for task A; acts as spring stiffness per weight
# θ*_A: anchor point (parameters that solved task A)
# λ: overall regularization strength (hyperparameter tuned per task)
#
# Analogy: "elastic spring" anchoring parameters to θ*_A.
# Stiff springs where F_i large → important weights are constrained.
# Loose springs where F_i small → unimportant weights can change freely.

@dataclass
class EWCPenalty:
    """Elastic Weight Consolidation regularization for one previous task (§)."""
    anchor_params:  np.ndarray   # θ*_A; stored after task A training finishes
    fisher_diag:    np.ndarray   # F_i per parameter; computed at end of task A
    lam:            float        # λ; overall importance of old task vs new

    def penalty(self, current_params: np.ndarray) -> float:
        """
        §EWC eq 3: per-parameter spring penalty.
        (λ/2) Σ_i F_i (θ_i − θ*_A,i)²
        """
        diff   = current_params - self.anchor_params
        return float(0.5 * self.lam * np.sum(self.fisher_diag * diff ** 2))

    def penalty_gradient(self, current_params: np.ndarray) -> np.ndarray:
        """Gradient of EWC penalty w.r.t. current parameters."""
        result: np.ndarray = self.lam * self.fisher_diag * (current_params - self.anchor_params)
        return result


# ── Multi-Task EWC ────────────────────────────────────────────────────────────
# §Elastic weight consolidation: extending to K tasks.
# When moving to task C, EWC adds penalties for BOTH task A and task B.
# Can be maintained as: (a) separate penalties per task (sum of springs), or
# (b) one combined penalty — since sum of quadratics is quadratic, this works:
#    combined F = F_A + F_B, combined anchor = running mean.
# Paper uses separate penalties per task; combined is an equivalence.

@dataclass
class MultiTaskEWC:
    """EWC extended to K previous tasks (§extension)."""
    task_penalties: list[EWCPenalty]   # one EWCPenalty per completed task

    def total_penalty(self, current_params: np.ndarray) -> float:
        """Sum of EWC penalties across all previous tasks."""
        return sum(p.penalty(current_params) for p in self.task_penalties)

    def add_task(self, anchor: np.ndarray, fisher: np.ndarray, lam: float) -> None:
        """Store penalty for a newly completed task."""
        self.task_penalties.append(EWCPenalty(anchor, fisher, lam))


# ── Comparison: L2 vs EWC ────────────────────────────────────────────────────
# §Experiments: L2 regularization (uniform spring stiffness) fails.
# L2: (λ/2) Σ_i (θ_i − θ*_A,i)² — all weights equally constrained
# EWC: (λ/2) Σ_i F_i (θ_i − θ*_A,i)² — stiffness proportional to importance
#
# L2 failure mode: constrains unimportant weights too, leaving no capacity for B.
# EWC success: frees up unimportant weights while protecting important ones.

@dataclass
class L2Penalty:
    """Uniform quadratic penalty (baseline that fails; §Experiments)."""
    anchor_params: np.ndarray
    lam:           float

    def penalty(self, current_params: np.ndarray) -> float:
        diff = current_params - self.anchor_params
        return float(0.5 * self.lam * np.sum(diff ** 2))


# ── Task-Specific Biases and Gains (RL Extension) ────────────────────────────
# §EWC in RL: agent includes task-specific bias and gain at each layer.
# These allow the shared backbone to be shifted per task without full parameter duplication.
# Similar to Feature-wise Linear Modulation (FiLM) used in later work.

@dataclass
class TaskSpecificModulation:
    """Per-task bias and gain at each layer (§RL section)."""
    task_id:  int
    biases:   list[np.ndarray]   # one per layer; added to hidden activations
    gains:    list[np.ndarray]   # one per layer; multiplied with hidden activations

    def modulate(self, layer_idx: int, activation: np.ndarray) -> np.ndarray:
        """Apply task-specific gain and bias to a layer's activation."""
        result: np.ndarray = self.gains[layer_idx] * activation + self.biases[layer_idx]
        return result


# ── Task Recognition (RL Extension) ──────────────────────────────────────────
# §EWC in RL: agent doesn't know which task is currently running.
# Task context treated as latent variable in a Hidden Markov Model.
# Each task has a generative model of observations.
# New tasks added when existing models don't explain recent data well.
# Prefrontal cortex analogy: context inference enabling rapid switching (§Introduction).

@dataclass
class TaskRecognizer:
    """HMM-based task identity inference (§RL experiment)."""
    n_tasks_known:  int       # current number of known task models
    # Each task has a generative model; task = argmax_t p(observation | task=t)
    # If no task explains data: add new task model ("forget me not" process).

    def infer_task(self, observation: np.ndarray) -> int:
        """Return most likely current task id."""
        ...   # stub: requires likelihood evaluation under each task model
        return 0


# ── Weight Overlap Analysis ──────────────────────────────────────────────────
# §Experiments: measuring how much two tasks share parameters.
# Overlap = normalized dot product of Fisher matrices for two tasks.
# Low overlap: EWC uses separate weight regions for different tasks.
# High overlap: tasks share representations (e.g. output layers for same label space).

def task_weight_overlap(
    fisher_a: np.ndarray,   # diagonal Fisher for task A
    fisher_b: np.ndarray,   # diagonal Fisher for task B
) -> float:
    """
    §Experiments: degree of parameter sharing between two tasks.
    Implemented as normalized dot product of importance vectors.
    """
    norm_a = np.linalg.norm(fisher_a)
    norm_b = np.linalg.norm(fisher_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(fisher_a, fisher_b) / (norm_a * norm_b))


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ewc_penalty_shape() -> None:
    # §EWC: verify penalty grows with parameter deviation, weighted by Fisher
    n_params   = 100
    anchor     = np.zeros(n_params)
    fisher     = np.ones(n_params)
    fisher[0]  = 10.0   # weight 0 is very important
    penalty    = EWCPenalty(anchor_params=anchor, fisher_diag=fisher, lam=1.0)
    theta_near = np.zeros(n_params)
    theta_near[0] = 1.0   # move important weight by 1
    theta_near[1] = 1.0   # move unimportant weight by 1
    p = penalty.penalty(theta_near)
    # penalty ≈ 0.5 * (10*1² + 1*1²) = 5.5
    assert abs(p - 5.5) < 1e-6

def test_example_l2_vs_ewc() -> None:
    # §Experiments: illustrate why L2 fails and EWC succeeds
    n_params   = 10
    anchor     = np.zeros(n_params)
    fisher     = np.zeros(n_params)
    fisher[:3] = 10.0   # only first 3 weights matter for task A
    lam        = 1.0
    ewc = EWCPenalty(anchor_params=anchor, fisher_diag=fisher, lam=lam)
    l2  = L2Penalty(anchor_params=anchor, lam=lam)
    # EWC allows free movement in weights 3..9 (fisher=0 → zero penalty there)
    delta = np.zeros(n_params)
    delta[5] = 5.0   # move an unimportant weight
    assert ewc.penalty(delta) == 0.0   # unimportant weight: no penalty
    assert l2.penalty(delta) > 0.0    # L2 penalizes this movement

def test_example_multi_task_ewc() -> None:
    # §extension: accumulate penalties for multiple tasks
    mt_ewc = MultiTaskEWC(task_penalties=[])
    for t in range(3):
        anchor = np.random.randn(50)
        fisher = np.abs(np.random.randn(50))
        mt_ewc.add_task(anchor, fisher, lam=0.5)
    total = mt_ewc.total_penalty(np.zeros(50))
    assert total >= 0.0

def test_example_fisher_diagonal_computation() -> None:
    # §EWC: Fisher diagonal ≈ mean of squared gradient contributions
    n_params   = 20
    n_samples  = 100
    log_grads  = np.random.randn(n_samples, n_params)   # ∂ log p / ∂θ_i per sample
    fisher     = compute_fisher_diagonal(np.zeros(n_params), log_grads)
    assert fisher.shape == (n_params,)
    assert np.all(fisher >= 0)   # squared → non-negative


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Laplace approximation derivation — mathematical justification
#            for Gaussian posterior; better read as probability theory than code
# uncovered: exact Atari DQN setup with EWC penalty (§RL experiment) — game-specific
#            engineering; hyperparameter details in paper appendix
# uncovered: HMM task inference details (forget-me-not process) — generative model
#            complexity; conceptually captured in TaskRecognizer stub
# uncovered: Fisher matrix overlap quantification (detailed formula, §Experiments)
#            — the task_weight_overlap function captures the idea; exact normalization
#            varies by implementation
