"""
Kirkpatrick et al. (2017) — "Overcoming catastrophic forgetting in neural networks"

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

# ── Core problem: catastrophic forgetting ──────────────────────────────────────
# When a network trained on task A is then trained on task B via plain SGD, the
# weights important to task A drift freely and performance on A collapses.
# §1: "weights in the network that are important for task A are changed to meet
#      the objectives of task B"

@dataclass
class TaskDataset:
    """Minimal representation of one sequential task (e.g. a permuted-MNIST variant)."""
    task_id:  int
    x_train:  np.ndarray   # shape (N, D)
    y_train:  np.ndarray   # shape (N,)
    x_test:   np.ndarray
    y_test:   np.ndarray

def make_permuted_mnist_task(task_id: int, pixels: int = 784) -> TaskDataset:
    """Generate a task by applying a fixed random pixel permutation (§2.1).
    All tasks are equally difficult but require different solutions.
    """
    rng = np.random.default_rng(seed=task_id)
    perm = rng.permutation(pixels)   # paper: "fixed, random permutation of input pixels"
    n = 100                          # placeholder; real MNIST has 60k train
    x = rng.standard_normal((n, pixels))
    x = x[:, perm]                   # apply permutation
    y = rng.integers(0, 10, size=n)
    return TaskDataset(task_id, x[:80], y[:80], x[80:], y[80:])


# ── Fisher information matrix (diagonal approximation) ────────────────────────
# EWC uses the diagonal of the Fisher to estimate parameter importance.
# §2: "it is equivalent to the second derivative of the loss near a minimum,
#      it can be computed from first-order derivatives alone, and it is
#      guaranteed to be positive semi-definite"
#
# For a model with parameters θ the Fisher diagonal element i is:
#   F_i = E[ (∂ log p(y|x,θ) / ∂θ_i)^2 ]
# estimated by averaging squared gradients over a sample from the model's
# own output distribution (or the training data) at the current θ.

def compute_fisher_diagonal(
    params:       np.ndarray,             # θ_A* — parameters after training task A
    log_prob_fn:  Callable[[np.ndarray, np.ndarray], np.ndarray],
    # log_prob_fn(params, x_batch) -> per-sample log-probs, shape (B,)
    x_samples:    np.ndarray,             # sample from data or model; shape (N, D)
    n_batches:    int = 100,              # paper §4.2 Atari: "one hundred mini-batches"
) -> np.ndarray:
    """Diagonal Fisher information estimate via Monte Carlo gradient squares (§2).

    Returns F ∈ R^{|θ|}, the per-parameter importance weights for task A.
    """
    n = len(x_samples)
    batch_size = max(1, n // n_batches)
    grad_sq_accum = np.zeros_like(params)

    for start in range(0, n, batch_size):
        batch = x_samples[start : start + batch_size]
        # In practice: compute ∂ log p / ∂θ via autograd and square element-wise.
        # Here we stub the gradient call; real implementation uses backprop.
        grads = np.ones_like(params)  # placeholder: shape (|θ|,)
        grad_sq_accum += grads ** 2

    n_steps = math.ceil(n / batch_size)
    return grad_sq_accum / n_steps   # paper: diagonal F_i averaged over samples


# ── Bayesian motivation (§2) ───────────────────────────────────────────────────
# Eq. (2): log p(θ|D) = log p(D_B|θ) + log p(θ|D_A) − log p(D_B)
#
# The posterior on task A, p(θ|D_A), acts as a prior when learning task B.
# EWC approximates this posterior as a Gaussian:
#   p(θ|D_A) ≈ N(θ_A*, diag(F)^{-1})
# so each parameter's "spring stiffness" is its Fisher information value.

@dataclass
class TaskAnchor:
    """Saved anchor for one completed task, used to build the EWC penalty."""
    task_id:  int
    theta_star: np.ndarray   # θ_A* — optimal parameters after task A; paper §2 Eq. (3)
    fisher:     np.ndarray   # F    — diagonal Fisher at θ_A*; paper §2


# ── EWC loss (Eq. 3) ───────────────────────────────────────────────────────────
# L(θ) = L_B(θ) + (λ/2) Σ_i F_i (θ_i − θ_{A,i}*)^2
#
# Each parameter θ_i is pulled back to θ_{A,i}* with spring stiffness F_i.
# λ trades off plasticity on B vs. retention of A.  §2: "λ sets how important
# the old task is compared to the new one".

def ewc_penalty(
    theta:    np.ndarray,        # current parameters
    anchors:  list[TaskAnchor],  # one anchor per previously learned task
    lam:      float,             # λ — EWC scaling factor; §2 Eq. (3)
) -> float:
    """Compute the EWC regularization penalty (§2 Eq. 3).

    For task C onward, each prior task contributes its own quadratic penalty;
    the sum of quadratics is itself a quadratic (§2 paragraph after Eq. 3).
    """
    penalty = 0.0
    for anchor in anchors:
        diff = theta - anchor.theta_star          # θ_i − θ_{A,i}*
        penalty += float(np.sum(anchor.fisher * diff ** 2))
    return (lam / 2.0) * penalty


def ewc_total_loss(
    task_b_loss: float,
    theta:       np.ndarray,
    anchors:     list[TaskAnchor],
    lam:         float,
) -> float:
    """L(θ) = L_B(θ) + EWC penalty; §2 Eq. (3)."""
    return task_b_loss + ewc_penalty(theta, anchors, lam)


# ── Comparison: L2 vs EWC (§2.1, Figure 1) ────────────────────────────────────
# L2 regularization uses a uniform spring constant for every parameter,
# which is too rigid — it prevents learning task B.
# EWC uses per-parameter stiffness (the Fisher), allowing flexible reuse
# of weights that are unimportant to task A.

def l2_penalty(
    theta:       np.ndarray,
    theta_star:  np.ndarray,   # anchor weights (same for all params in L2)
    lam:         float,
) -> float:
    """Uniform quadratic penalty — ignores per-parameter importance.
    Paper §2.1 (green curves): restricts all weights equally, can't learn B.
    """
    return (lam / 2.0) * float(np.sum((theta - theta_star) ** 2))


# ── Task-specific gains and biases (§2.2, Atari) ──────────────────────────────
# For the RL setting each layer gets per-task scalar gains g^c and biases b^c
# so the shared convolutional trunk can be steered per game context.
# Paper §2.2 Eq. (4): y_i = (Σ_j W_{ij} x_j + b_i^c) * g_i^c

@dataclass
class TaskSpecificGating:
    """Per-task gain and bias vectors for one layer (§2.2 Eq. 4)."""
    task_id: int
    gains:   np.ndarray   # g^c — multiplicative, initialized to 1; §4.2
    biases:  np.ndarray   # b^c — additive,       initialized to 0; §4.2

def apply_task_gating(
    pre_activation: np.ndarray,   # Σ_j W_{ij} x_j  — shared computation
    gating: TaskSpecificGating,
) -> np.ndarray:
    """Apply task-specific gain and bias: y = (Wx + b^c) * g^c; §2.2 Eq. (4)."""
    return np.asarray((pre_activation + gating.biases) * gating.gains)


# ── Task recognition: Hidden Markov Model over contexts (§2.2, Appendix 4.2) ──
# The Atari agent must infer *which* game it is currently playing from
# raw observations, without an explicit task label.
# Task context c is the hidden variable; observations are modelled by
# per-task Dirichlet-multinomial generative models over pixel states.

@dataclass
class TaskContext:
    """One inferred game context with its Dirichlet observation model."""
    context_id:     int
    dirichlet_counts: np.ndarray   # sufficient statistics for pixel priors; §4.2

@dataclass
class HMMTaskRecognizer:
    """Flat Hidden Markov Model for task inference (Appendix 4.2).

    State evolution (§4.2):
      p(c, t+1) = Σ_{c'} p(c', t) Γ(c, c')
      Γ(c, c') = δ(c, c')(1−α) + (1−δ(c, c')) α
    where α = 1/t (time-decaying switch rate from [Veness et al., 2012]).
    """
    contexts:       list[TaskContext]
    alpha:          float   # switch probability; decays as 1/t in paper

    def transition(self, probs: np.ndarray, t: int) -> np.ndarray:
        """Apply the HMM transition kernel for one time step (§4.2)."""
        alpha = 1.0 / t    # paper: α = 1/t guarantees asymptotic performance
        n = len(probs)
        stay = (1.0 - alpha) * probs
        switch = alpha * (np.ones(n) - probs) / max(n - 1, 1)
        return np.asarray(stay + switch)

    def infer_context(
        self,
        belief: np.ndarray,         # p(c, t−1) — posterior at previous step
        log_likelihoods: np.ndarray, # log p(o_t | c) for each context
        t: int,
    ) -> tuple[np.ndarray, int]:
        """One step of Bayesian context inference (§4.2).

        Returns updated belief and the argmax context id.
        """
        prior = self.transition(belief, t)   # p(c, t) after transition
        # log p(c|o_1..t) ∝ log p(c,t) + log p(o_t|c)
        log_posterior = np.log(prior + 1e-12) + log_likelihoods
        log_posterior -= log_posterior.max()
        posterior = np.exp(log_posterior)
        posterior /= posterior.sum()
        return posterior, int(np.argmax(posterior))


# ── Fisher overlap metric (Appendix 4.3) ──────────────────────────────────────
# Measures whether two tasks share the same important weights.
# Uses the Fréchet distance on normalized diagonal Fisher matrices.
# A large overlap means shared representation; small overlap means
# the network allocated separate weights per task.

def normalize_fisher(f: np.ndarray) -> np.ndarray:
    """Normalize diagonal Fisher to unit trace: F̂ = F / tr(F); §4.3."""
    trace = float(f.sum())
    if trace == 0.0:
        return f
    return f / trace

def fisher_overlap(f1: np.ndarray, f2: np.ndarray) -> float:
    """Overlap ∈ [0,1] between two diagonal Fisher matrices (§4.3, Eq. after Fig 2C).

    For diagonal matrices the Fréchet distance simplifies to:
      d²(F̂₁, F̂₂) = ½ ||F̂₁^{1/2} − F̂₂^{1/2}||_F²
    Overlap = 1 − d²  (1 = identical importance pattern, 0 = disjoint).
    """
    f1_hat = normalize_fisher(f1)
    f2_hat = normalize_fisher(f2)
    # For diagonal matrices: (F̂^{1/2})_i = sqrt(F̂_i)
    sqrt_diff = np.sqrt(f1_hat) - np.sqrt(f2_hat)
    d_sq = 0.5 * float(np.sum(sqrt_diff ** 2))
    return 1.0 - d_sq


# ── Multi-task accumulation (§2, paragraph after Eq. 3) ───────────────────────
# When learning task C after A and B, EWC maintains one anchor per prior task.
# "This can be enforced either with two separate penalties, or as one by noting
#  that the sum of two quadratic penalties is itself a quadratic penalty."

@dataclass
class EWCAgent:
    """Accumulates task anchors and computes the composite EWC penalty."""
    params:  np.ndarray
    anchors: list[TaskAnchor] = field(default_factory=list)
    lam:     float = 400.0    # λ; paper §4.2: Fisher multiplier = 400 for Atari

    def finish_task(
        self,
        task_id: int,
        fisher:  np.ndarray,  # diagonal F computed at current params
    ) -> None:
        """Save anchor after completing a task; called at each task boundary."""
        self.anchors.append(TaskAnchor(task_id, self.params.copy(), fisher))

    def loss(self, task_loss: float) -> float:
        """Total EWC loss = new-task loss + accumulated penalty (§2 Eq. 3)."""
        return ewc_total_loss(task_loss, self.params, self.anchors, self.lam)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ewc_penalty_zero_at_anchor() -> None:
    # EWC penalty is 0 when θ equals the saved anchor — no forgetting penalty.
    theta = np.array([1.0, 2.0, -0.5])
    anchor = TaskAnchor(task_id=0, theta_star=theta.copy(), fisher=np.array([3.0, 1.0, 5.0]))
    penalty = ewc_penalty(theta, [anchor], lam=1.0)
    assert abs(penalty) < 1e-9

def test_example_ewc_penalty_proportional_to_fisher() -> None:
    # A parameter with higher Fisher incurs a larger penalty for the same deviation.
    base = np.array([0.0, 0.0])
    anchor = TaskAnchor(
        task_id=0,
        theta_star=base.copy(),
        fisher=np.array([10.0, 1.0]),  # param 0 is 10× more important
    )
    theta_deviated = np.array([1.0, 1.0])  # same absolute deviation for both
    penalty = ewc_penalty(theta_deviated, [anchor], lam=2.0)
    # penalty = (2/2) * (10*1^2 + 1*1^2) = 11.0
    assert abs(penalty - 11.0) < 1e-9

def test_example_l2_vs_ewc_equal_fisher() -> None:
    # When Fisher is uniform, EWC == L2 (both penalize all params equally).
    theta      = np.array([1.0, 2.0])
    theta_star = np.array([0.0, 0.0])
    uniform_fisher = np.ones(2)
    anchor = TaskAnchor(task_id=0, theta_star=theta_star, fisher=uniform_fisher)
    ewc_p = ewc_penalty(theta, [anchor], lam=1.0)
    l2_p  = l2_penalty(theta, theta_star, lam=1.0)
    assert abs(ewc_p - l2_p) < 1e-9

def test_example_fisher_overlap_identical() -> None:
    # Two identical Fishers → overlap = 1.
    f = np.array([1.0, 2.0, 0.5, 3.0])
    assert abs(fisher_overlap(f, f) - 1.0) < 1e-9

def test_example_fisher_overlap_disjoint() -> None:
    # Non-overlapping support → overlap near 0.
    f1 = np.array([1.0, 0.0])
    f2 = np.array([0.0, 1.0])
    ov = fisher_overlap(f1, f2)
    # F̂1 = [1,0], F̂2 = [0,1]; sqrt_diff = [1,-1]; d²=1; overlap=0
    assert abs(ov - 0.0) < 1e-9

def test_example_task_gating_identity() -> None:
    # Gains=1, biases=0 → gating is identity (initial state per §4.2).
    d = 8
    pre = np.ones(d) * 3.0
    gating = TaskSpecificGating(task_id=0, gains=np.ones(d), biases=np.zeros(d))
    out = apply_task_gating(pre, gating)
    assert np.allclose(out, pre)

def test_example_hmm_transition_sum_to_one() -> None:
    # Posterior belief must sum to 1 after transition.
    recognizer = HMMTaskRecognizer(contexts=[], alpha=0.0)  # alpha unused; uses 1/t
    belief = np.array([0.7, 0.2, 0.1])
    new_belief = recognizer.transition(belief, t=100)
    assert abs(new_belief.sum() - 1.0) < 1e-9

def test_example_agent_accumulates_anchors() -> None:
    # EWCAgent appends one anchor per completed task.
    params = np.zeros(4)
    agent = EWCAgent(params=params, lam=1.0)
    agent.finish_task(task_id=0, fisher=np.ones(4))
    agent.finish_task(task_id=1, fisher=np.ones(4) * 2)
    assert len(agent.anchors) == 2
    assert agent.anchors[0].task_id == 0
    assert agent.anchors[1].task_id == 1

def test_example_permuted_mnist_shape() -> None:
    # Permuted MNIST task produces training data with correct shape.
    task = make_permuted_mnist_task(task_id=42, pixels=784)
    assert task.x_train.shape[1] == 784
    assert len(task.x_train) == len(task.y_train)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Laplace approximation derivation — mathematical proof that the
#   Gaussian posterior approximation is valid near a loss minimum (MacKay 1992
#   cited in §2); code doesn't add insight over the equation in the paper.
# uncovered: DQN architecture details (§4.2) — convolutional layers, RMSProp
#   training schedule, replay buffer; standard RL plumbing, not the EWC idea.
# uncovered: Forget Me Not (FMN) algorithm — the full non-parametric Bayesian
#   context creation / merging algorithm from Kieran et al. (2016) cited in §2.2;
#   a faithful implementation needs significant RL infrastructure.
# uncovered: weight perturbation experiment (§2.2, Figure 3C) — empirical
#   validation that inverse-Fisher perturbations are more robust; illustration
#   requires a trained DQN checkpoint.
# uncovered: Fréchet distance full-matrix form — Appendix 4.3 gives a general
#   formula; diagonal simplification covers the EWC use case entirely.
# uncovered: multi-task score aggregation — human-normalized score clipping and
#   averaging across 10 random game sets (§2.2); purely experimental bookkeeping.
