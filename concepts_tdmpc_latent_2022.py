"""
Hansen et al. (2022) — "Temporal Difference Learning for Model Predictive Control"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np

# ── MDP formulation ────────────────────────────────────────────────────────────
# §2 'Problem formulation': infinite-horizon MDP (S, A, T, R, γ, p_0).
# TD-MPC targets continuous action spaces; action dim can be up to 38 (Humanoid).

@dataclass
class MDPSpec:
    state_dim:   int     # paper: S ⊆ R^n
    action_dim:  int     # paper: A ⊆ R^m
    discount:    float = 0.99  # paper: γ ∈ [0,1)


# ── TOLD: Task-Oriented Latent Dynamics model ─────────────────────────────────
# §4 'Task-Oriented Latent Dynamics Model': five jointly learned MLP components.
# Unlike prior work (Dreamer, PETS), TOLD learns only what is predictive of reward —
# it does NOT reconstruct images or states.  All components are deterministic MLPs.
# Paper §4 eq. (component list).

LATENT_DIM = 512   # paper: latent dimension for z_t

class TOLDPredictions(NamedTuple):
    z_next: np.ndarray   # paper: d_θ(z_t, a_t); latent dynamics prediction
    reward: float        # paper: R_θ(z_t, a_t); predicted single-step reward
    q_value: float       # paper: Q_θ(z_t, a_t); predicted state-action value
    action:  np.ndarray  # paper: π_θ(z_t);      policy action

class TOLD:
    """
    Task-Oriented Latent Dynamics model; paper §4.
    Five components h_θ, d_θ, R_θ, Q_θ, π_θ all deterministic MLPs.
    Jointly trained by TD-learning (not alternating model/policy updates).
    """
    def encode(self, obs: np.ndarray) -> np.ndarray:
        """h_θ(s_t) → z_t; representation network; paper §4."""
        return np.zeros(LATENT_DIM)  # stub

    def dynamics(self, z: np.ndarray, action: np.ndarray) -> np.ndarray:
        """d_θ(z_t, a_t) → z_{t+1}; latent transition; paper §4."""
        return np.zeros(LATENT_DIM)  # stub

    def reward(self, z: np.ndarray, action: np.ndarray) -> float:
        """R_θ(z_t, a_t) → r̂_t; reward head; paper §4."""
        return 0.0  # stub

    def value(self, z: np.ndarray, action: np.ndarray) -> float:
        """Q_θ(z_t, a_t) → q̂_t; terminal value function; paper §4."""
        return 0.0  # stub

    def policy(self, z: np.ndarray) -> np.ndarray:
        """π_θ(z_t) → â_t; deterministic policy head; paper §4."""
        return np.zeros(4)  # stub; action_dim varies by task

    def rollout_predictions(self, z0: np.ndarray, actions: list[np.ndarray]) -> list[TOLDPredictions]:
        """
        Recurrent multi-step prediction; paper §4 'Objective'.
        Only s_0 is encoded; subsequent z_t are produced by d_θ (latent rollout).
        Gradients flow through all steps.
        """
        preds: list[TOLDPredictions] = []
        z = z0
        for a in actions:
            z_next = self.dynamics(z, a)
            preds.append(TOLDPredictions(
                z_next  = z_next,
                reward  = self.reward(z, a),
                q_value = self.value(z, a),
                action  = self.policy(z),
            ))
            z = z_next
        return preds


# ── Latent state consistency loss ─────────────────────────────────────────────
# §4 'Latent state consistency': Instead of predicting images or states, TOLD
# is regularized by matching d_θ(z_t, a_t) to h_{θ^-}(s_{t+1}), where θ^- is
# the target (EMA) network.  This is modality-agnostic (works for pixels or state).
# Paper eq. (consistency-loss).

def latent_consistency_loss(
    z_pred:   np.ndarray,   # d_θ(z_t, a_t); online latent prediction
    s_next:   np.ndarray,   # s_{t+1}; actual next observation
    target_encoder: TOLD,   # θ^-; target network (EMA of θ)
) -> float:
    """
    ||d_θ(z_t, a_t) - h_{θ^-}(s_{t+1})||²₂; paper §4 eq. (consistency-loss).
    Avoids pixel-level reconstruction; makes model learning modality-agnostic.
    """
    z_target = target_encoder.encode(s_next)   # paper: h_{θ^-}(s_{t+1})
    return float(np.sum((z_pred - z_target) ** 2))


# ── TD (fitted Q-iteration) value loss ────────────────────────────────────────
# §2 'Fitted Q-iteration': standard Bellman backup using target network θ^-.
# Paper eq. (value-loss):
#   Q_θ(z_i, a_i) ≈ r_i + γ Q_{θ^-}(z_{i+1}, π_θ(z_{i+1}))

def td_value_loss(
    q_pred:   float,   # Q_θ(z_t, a_t)
    r:        float,   # observed reward
    z_next:   np.ndarray,
    told:     TOLD,
    target:   TOLD,
    discount: float = 0.99,
) -> float:
    """TD target with target network; paper §2 eq. (fitted-value-iteration)."""
    a_next    = told.policy(z_next)                         # π_θ(z_{t+1})
    q_target  = r + discount * target.value(z_next, a_next) # paper: y
    return float((q_pred - q_target) ** 2)


# ── Temporally weighted joint objective ───────────────────────────────────────
# §4 'Objective': TOLD is trained with a temporally-decayed joint loss over H steps.
# J(θ; Γ) = Σ_{i=t}^{t+H} λ^{i-t} L(θ; Γ_i)
# where L is sum of reward loss + value loss + consistency loss.

@dataclass
class TrainingConfig:
    horizon:          int   = 5      # paper: H; number of rollout steps for training
    decay:            float = 0.9    # paper: λ; near-term predictions weighted higher
    c1:               float = 1.0    # paper: c_1; reward loss weight
    c2:               float = 0.5    # paper: c_2; value loss weight
    c3:               float = 1.0    # paper: c_3; consistency loss weight
    learning_rate:    float = 3e-4   # paper: η
    target_ema_coeff: float = 0.01   # paper: τ

def joint_loss(
    told:   TOLD,
    target: TOLD,
    traj:   list[tuple[np.ndarray, np.ndarray, float, np.ndarray]],  # (s,a,r,s')
    cfg:    TrainingConfig,
) -> float:
    """
    Temporally-weighted joint objective; paper §4 eq. (objective).
    Combines reward prediction, value prediction, and latent consistency losses.
    Only the first obs is encoded via h_θ; subsequent z are rolled out via d_θ.
    """
    total = 0.0
    z = told.encode(traj[0][0])   # h_θ(s_0) — only first obs encoded online
    for i, (s, a, r, s_next) in enumerate(traj[:cfg.horizon]):
        weight = cfg.decay ** i   # paper: λ^{i-t}

        z_next   = told.dynamics(z, a)
        r_pred   = told.reward(z, a)
        q_pred   = told.value(z, a)

        r_loss   = cfg.c1 * (r_pred - r) ** 2                             # paper eq. reward-loss
        v_loss   = cfg.c2 * td_value_loss(q_pred, r, z_next, told, target)# paper eq. value-loss
        c_loss   = cfg.c3 * latent_consistency_loss(z_next, s_next, target)# paper eq. consistency-loss

        total   += weight * (r_loss + v_loss + c_loss)
        z        = z_next
    return total


# ── Policy objective ──────────────────────────────────────────────────────────
# §4 'Computing TD-targets': A deterministic policy π_θ is learned to approximate
# argmax Q_θ, enabling efficient TD-target computation without planning.
# J_π = -Σ λ^{i-t} Q_θ(z_i, π_θ(sg(z_i))); sg = stop-gradient.
# Paper eq. (policy-objective).

def policy_loss(
    told:  TOLD,
    zs:    list[np.ndarray],   # latent states from rollout
    cfg:   TrainingConfig,
) -> float:
    """
    Policy gradient loss; paper §4 eq. (policy-objective).
    Stop-gradient on z prevents policy updates from affecting the encoder.
    """
    total = 0.0
    for i, z in enumerate(zs[:cfg.horizon]):
        a      = told.policy(z)                  # π_θ(sg(z_i))
        q      = told.value(z, a)                # Q_θ(z_i, π_θ(sg(z_i)))
        total -= (cfg.decay ** i) * q            # maximize Q → minimize negative Q
    return total


# ── MPPI planning ─────────────────────────────────────────────────────────────
# §3: At inference time TD-MPC uses MPPI (Model Predictive Path Integral) to plan.
# Iteratively fits a Gaussian over action sequences by importance-weighting top-k
# sampled trajectories estimated via TOLD rollouts + terminal Q value.
# Paper eq. (mppi-return): φ_Γ = Σ_{t=0}^{H-1} γ^t R_θ(z_t,a_t) + γ^H Q_θ(z_H,a_H)

@dataclass
class MPPIConfig:
    horizon:      int   = 5      # paper: H
    num_samples:  int   = 512    # paper: N
    num_policy:   int   = 24     # paper: N_π (trajectories from π_θ)
    top_k:        int   = 64     # paper: k
    iterations:   int   = 6      # paper: J; optimization iterations
    temperature:  float = 0.5    # paper: τ; sharpness of return-weighted update

def mppi_trajectory_return(
    told:   TOLD,
    z0:     np.ndarray,
    actions: np.ndarray,  # (H, action_dim); one sampled trajectory
    cfg:    MPPIConfig,
    discount: float = 0.99,
) -> float:
    """
    Estimate total return of a trajectory; paper §3 eq. (mppi-return).
    Short-horizon reward from R_θ + terminal value from Q_θ.
    """
    z   = z0
    ret = 0.0
    for t in range(cfg.horizon - 1):
        a    = actions[t]
        ret += (discount ** t) * told.reward(z, a)
        z    = told.dynamics(z, a)
    # terminal value: Q_θ(z_H, a_H)
    a_last = actions[cfg.horizon - 1]
    ret   += (discount ** cfg.horizon) * told.value(z, a_last)  # paper: terminal value
    return ret

def mppi_update(
    returns:  np.ndarray,   # (N,); per-trajectory return estimates
    actions:  np.ndarray,   # (N, H, action_dim); sampled trajectories
    cfg:      MPPIConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Update distribution parameters μ, σ from top-k trajectories; paper §3 eq. (mppi-return-norm).
    Ω_i = exp(τ · φ_Γ,i) ; importance weights.
    """
    top_k_idx = np.argsort(returns)[-cfg.top_k:]
    top_returns = returns[top_k_idx]
    top_actions = actions[top_k_idx]  # (k, H, action_dim)
    weights = np.exp(cfg.temperature * top_returns)  # paper: Ω_i
    weights = weights / weights.sum()                # normalize
    new_mu  = (weights[:, None, None] * top_actions).sum(axis=0)     # paper: μ^j
    diff    = top_actions - new_mu[None]
    new_sig = np.sqrt((weights[:, None, None] * diff ** 2).sum(axis=0))  # paper: σ^j
    return new_mu, new_sig


# ── Exploration via std floor ──────────────────────────────────────────────────
# §3 'Exploration by planning': σ is floored at linearly annealed ε to prevent
# premature convergence to low-variance local optima; paper eq. (mppi-exploration).

def floor_sigma(
    sigma: np.ndarray,  # current σ^j
    epsilon: float,     # paper: ε; linearly decayed lower bound
) -> np.ndarray:
    """paper §3 eq. (mppi-exploration): σ^j = max(empirical_σ, ε)."""
    return np.array(np.maximum(sigma, epsilon))


# ── Target network EMA update ─────────────────────────────────────────────────
# §2: θ^- is a slow-moving EMA of θ used for both value target and latent
# consistency target.  Paper: θ^- ← (1-τ)θ^- + τθ.

def ema_update(
    target_params: np.ndarray,
    online_params: np.ndarray,
    tau: float = 0.01,
) -> np.ndarray:
    """EMA update for target network; paper §2 and §4."""
    return (1.0 - tau) * target_params + tau * online_params


# ── Replay buffer ─────────────────────────────────────────────────────────────
# §4 / Algorithm 2: experience replay stores (s_t, a_t, r_t, s_{t+1}) transitions.

@dataclass
class ReplayBuffer:
    capacity: int = 1_000_000
    _transitions: list[tuple[np.ndarray, np.ndarray, float, np.ndarray]] = field(default_factory=list)

    def add(self, s: np.ndarray, a: np.ndarray, r: float, s_next: np.ndarray) -> None:
        if len(self._transitions) >= self.capacity:
            self._transitions.pop(0)
        self._transitions.append((s, a, r, s_next))

    def sample_trajectory(self, horizon: int) -> list[tuple[np.ndarray, np.ndarray, float, np.ndarray]]:
        """Sample a contiguous trajectory of length H; paper Algorithm 2."""
        if len(self._transitions) < horizon:
            return self._transitions[:]
        start = np.random.randint(0, len(self._transitions) - horizon)
        return self._transitions[start : start + horizon]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_told_rollout() -> None:
    # Illustrates recurrent latent rollout (only first obs encoded, rest via dynamics)
    told   = TOLD()
    z0     = told.encode(np.random.randn(24))  # proprioceptive state
    actions = [np.random.randn(4) for _ in range(5)]
    preds   = told.rollout_predictions(z0, actions)
    assert len(preds) == 5
    assert preds[0].z_next.shape == (LATENT_DIM,)

def test_example_latent_consistency_loss() -> None:
    # Illustrates the modality-agnostic consistency regularizer
    told   = TOLD()
    target = TOLD()
    z_pred = np.random.randn(LATENT_DIM)
    s_next = np.random.randn(24)
    loss   = latent_consistency_loss(z_pred, s_next, target)
    assert loss >= 0.0

def test_example_mppi_update() -> None:
    # Illustrates importance-weighted distribution update in MPPI
    N, H, A = 512, 5, 4
    cfg     = MPPIConfig(num_samples=N, horizon=H, top_k=64)
    returns = np.random.randn(N)
    actions = np.random.randn(N, H, A)
    mu, sig = mppi_update(returns, actions, cfg)
    assert mu.shape  == (H, A)
    assert sig.shape == (H, A)

def test_example_joint_loss() -> None:
    # Illustrates the temporally-weighted multi-component training objective
    told   = TOLD()
    target = TOLD()
    traj   = [(np.random.randn(24), np.random.randn(4), 0.1, np.random.randn(24))
              for _ in range(5)]
    cfg    = TrainingConfig()
    loss   = joint_loss(told, target, traj, cfg)
    assert isinstance(loss, float)

def test_example_ema_update() -> None:
    # Illustrates the target network slow-moving average update
    theta  = np.random.randn(100)
    theta_ = np.zeros(100)
    updated = ema_update(theta_, theta, tau=0.01)
    assert updated.shape == (100,)
    assert abs(updated[0]) < abs(theta[0])  # still closer to zero after one step

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: image-based encoder (pixel → latent) — uses standard CNN; identical TOLD structure
# uncovered: warm-start trajectory optimization — reuses previous μ shifted by one step; minor implementation detail
# uncovered: multi-task and transfer experiments — evaluation results, not algorithmic concepts
# uncovered: horizon annealing schedule — linearly grows H from 1 to H_max early in training; implementation detail
# uncovered: full DMControl / Meta-World benchmark results — experimental evaluation, not model design
