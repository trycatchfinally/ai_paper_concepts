"""
Finn, Abbeel, Levine (2017) — "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, NamedTuple


# ── Task definition ───────────────────────────────────────────────────────────

@dataclass
class Task:
    """
    §2.1: each task T = {L, q(x_1), q(x_{t+1}|x_t, a_t), H}.
    In i.i.d. supervised learning H=1 (no temporal dependencies).
    In RL, H > 1 and the transition distribution governs state evolution.
    """
    loss_fn:       Callable[..., float]          # paper: L — task-specific feedback
    horizon:       int                           # paper: H; 1 for supervised, >1 for RL
    # q(x_1): initial observation distribution (stub as string label)
    obs_dist:      str = "unknown"
    # q(x_{t+1}|x_t, a_t): transition distribution; relevant for RL
    transition:    str = "unknown"


@dataclass
class KShotDataset:
    """
    §2.1: in K-shot learning, exactly K samples are drawn from task T_i.
    For N-way classification: N*K total examples (K per class).
    """
    inputs:   list[np.ndarray]
    targets:  list[np.ndarray]
    k_shot:   int

    def __post_init__(self) -> None:
        assert len(self.inputs) == len(self.targets)


# ── MAML algorithm parameters ─────────────────────────────────────────────────

@dataclass
class MAMLConfig:
    """
    Hyperparameters for the MAML algorithm. §2.2, Algorithm 1.
    alpha: inner-loop step size (task adaptation).
    beta: outer-loop (meta) step size (meta-parameter update).
    """
    inner_lr:    float  # paper: α — inner gradient step size
    outer_lr:    float  # paper: β — meta step size
    inner_steps: int    # number of gradient updates per task at meta-train time; §2.2
    k_shot:      int    # K in K-shot; controls how much task data is available


# ── Core MAML update equations ────────────────────────────────────────────────

class Params(NamedTuple):
    """Model parameter vector θ (any architecture: FC, conv, RNN). §2.2."""
    values: np.ndarray


def inner_update(
    theta: Params,
    task_gradient: np.ndarray,
    alpha: float,
) -> Params:
    """
    §2.2 Eq. (1): task-adapted parameters after one gradient step.
    θ'_i = θ - α ∇_θ L_{T_i}(f_θ)
    The step size α may be fixed or meta-learned (footnote).
    """
    return Params(theta.values - alpha * task_gradient)


def meta_objective(
    theta: Params,
    tasks: list[tuple[Params, float]],   # (adapted_theta, task_loss) pairs
) -> float:
    """
    §2.2: meta-objective = sum over tasks of L_{T_i}(f_{θ'_i}).
    Crucially, this is evaluated at the *adapted* θ'_i, not θ.
    The meta-optimization is performed over θ.
    """
    return sum(loss for _, loss in tasks)


def meta_update(
    theta: Params,
    meta_gradient: np.ndarray,
    beta: float,
) -> Params:
    """
    §2.2 Eq. (2): outer-loop parameter update.
    θ ← θ - β ∇_θ Σ_{T_i} L_{T_i}(f_{θ'_i})
    """
    return Params(theta.values - beta * meta_gradient)


# ── Second-order gradient note ────────────────────────────────────────────────

class GradientOrder(NamedTuple):
    """
    §2.2: the MAML meta-gradient involves a gradient through a gradient —
    i.e. requires computing Hessian-vector products (second-order).
    Supported by TensorFlow autodiff.
    The paper also evaluates a first-order approximation (FOMAML) that drops
    the second-order term; shown to work well in practice (§5).
    """
    second_order: bool   # True = full MAML; False = FOMAML approximation


# ── MAML algorithm (general) ──────────────────────────────────────────────────

def maml_training_step(
    theta: Params,
    task_batch: list[tuple[KShotDataset, KShotDataset]],  # (support, query) per task
    config: MAMLConfig,
    gradient_fn: Callable[[Params, KShotDataset], np.ndarray],
    loss_fn:     Callable[[Params, KShotDataset], float],
) -> Params:
    """
    §2.2, Algorithm 1: one meta-training iteration.
    1. Sample batch of tasks T_i.
    2. For each T_i: compute adapted θ'_i using K examples (support set).
    3. Meta-update θ using query-set performance under adapted θ'_i.
    Pseudocode — does not execute correctly but typechecks.
    """
    adapted: list[tuple[Params, float]] = []
    for support, query in task_batch:
        # inner loop: adapt to task
        grad = gradient_fn(theta, support)
        theta_prime = inner_update(theta, grad, config.inner_lr)
        # evaluate adapted model on held-out query set
        task_loss = loss_fn(theta_prime, query)
        adapted.append((theta_prime, task_loss))

    # outer loop: meta-gradient (second-order through inner_update)
    meta_grad = np.zeros_like(theta.values)   # stub: real impl uses autodiff
    return meta_update(theta, meta_grad, config.outer_lr)


# ── Supervised learning instantiation ─────────────────────────────────────────

def mse_loss(
    model_output: np.ndarray,
    target: np.ndarray,
) -> float:
    """§3.1 Eq. (3): MSE loss for regression tasks."""
    return float(np.sum((model_output - target) ** 2))


def cross_entropy_loss(
    log_probs: np.ndarray,
    target: np.ndarray,
) -> float:
    """§3.1 Eq. (4): cross-entropy loss for classification tasks."""
    return float(-np.sum(target * log_probs + (1 - target) * np.log(1 - np.exp(log_probs))))


# ── Reinforcement learning instantiation ──────────────────────────────────────

@dataclass
class RLTask:
    """
    §3.2: RL task T_i is an MDP with reward function R_i.
    Loss = negative expected cumulative reward.
    Policy π_θ maps states x_t to distribution over actions a_t.
    K-shot RL: K rollout trajectories used for adaptation.
    """
    reward_fn: Callable[[np.ndarray, np.ndarray], float]  # paper: R_i(x_t, a_t)
    horizon:   int     # paper: H — episode length


@dataclass
class Trajectory:
    """One rollout trajectory used in K-shot RL adaptation. §3.2."""
    observations: list[np.ndarray]   # x_1, ..., x_H
    actions:      list[np.ndarray]   # a_1, ..., a_H
    rewards:      list[float]        # R(x_t, a_t)

    def cumulative_reward(self) -> float:
        return sum(self.rewards)


# ── Interpretations of MAML ───────────────────────────────────────────────────

class MAMLInterpretation:
    """
    §1: two complementary views of what MAML is doing.
    """
    FEATURE_LEARNING: str = (
        "MAML learns an internal representation broadly suitable for all tasks in p(T). "
        "Fine-tuning modifies mainly top-layer weights."
    )
    SENSITIVITY_MAXIMIZATION: str = (
        "MAML maximizes sensitivity of new-task losses w.r.t. θ: "
        "small parameter changes → large loss improvements on any task from p(T)."
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_inner_update() -> None:
    # one gradient step adapts θ toward a specific task
    theta = Params(np.array([1.0, 2.0, 3.0]))
    grad  = np.array([0.1, -0.2, 0.3])
    alpha = 0.01
    theta_prime = inner_update(theta, grad, alpha)
    expected = np.array([0.999, 2.002, 2.997])
    assert np.allclose(theta_prime.values, expected)


def test_example_meta_objective_shape() -> None:
    # meta-objective sums task losses evaluated at adapted parameters, not θ
    theta = Params(np.zeros(4))
    tasks = [(theta, 1.5), (theta, 2.0), (theta, 0.8)]
    total_loss = meta_objective(theta, tasks)
    assert abs(total_loss - 4.3) < 1e-9


def test_example_trajectory_reward() -> None:
    # illustrates K-shot RL: adapt from K trajectories, measure cumulative reward
    traj = Trajectory(
        observations=[np.zeros(4), np.ones(4)],
        actions=[np.array([1.0]), np.array([0.0])],
        rewards=[1.0, 0.5],
    )
    assert traj.cumulative_reward() == 1.5


def test_example_gradient_order_choice() -> None:
    # FOMAML (first-order) drops Hessian term; cheaper but still works well (§5)
    fomaml = GradientOrder(second_order=False)
    full_maml = GradientOrder(second_order=True)
    assert not fomaml.second_order
    assert full_maml.second_order


def test_example_kshot_dataset() -> None:
    # 5-shot 3-way classification: 15 support examples total
    n_way, k_shot = 3, 5
    inputs  = [np.zeros(10)] * (n_way * k_shot)
    targets = [np.zeros(n_way)] * (n_way * k_shot)
    ds = KShotDataset(inputs, targets, k_shot=k_shot)
    assert len(ds.inputs) == n_way * k_shot


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: sinusoidal regression experiment details — specific experiment, not core algorithm
# uncovered: Omniglot / miniImageNet architecture details — dataset-specific, not conceptual
# uncovered: TRPO policy gradient specifics — referenced improvement, not paper's contribution
# uncovered: Hessian-vector product autodiff implementation — computational plumbing
# uncovered: ablation on number of inner gradient steps — empirical result
