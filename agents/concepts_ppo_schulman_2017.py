"""
Schulman et al., 2017 — "Proximal Policy Optimization Algorithms"
OpenAI: John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov
arXiv:1707.06347

NOTE: Learning artifact. Illustrates the major algorithmic ideas from the paper through
typed, runnable Python. Not a production RL implementation; no neural-network training occurs.
"""
# fmt: off
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple


# ── Core data structures ──────────────────────────────────────────────────────

@dataclass
class Trajectory:
    """One length-T segment collected by a single actor."""
    states:     list[int]    # s_t indices (opaque; real code would be arrays)
    actions:    list[int]    # a_t
    rewards:    list[float]  # r_t
    values:     list[float]  # V(s_t) from current value-function head
    log_probs_old: list[float]  # log π_θ_old(a_t | s_t) at collection time


@dataclass
class PPOHyperparams:
    """Hyperparameters from Table 3 (MuJoCo) and Table 5 (Atari) in the paper."""
    horizon: int          = 2048    # T: steps per actor per iteration
    n_actors: int         = 1       # N: parallel actors
    n_epochs: int         = 10      # K: SGD passes over collected data
    minibatch: int        = 64      # M: minibatch size
    gamma: float          = 0.99    # discount factor
    gae_lambda: float     = 0.95    # λ for GAE
    clip_eps: float       = 0.2    # ε for clipped objective
    vf_coeff: float       = 1.0    # c1: value-function loss coefficient
    entropy_coeff: float  = 0.01   # c2: entropy bonus coefficient


class GradientEstimate(NamedTuple):
    """Surrogate objective value and its decomposition for one minibatch."""
    l_clip: float          # E_t[min(r_t A_t, clip(r_t, 1-ε, 1+ε) A_t)]
    l_vf:   float          # E_t[(V(s_t) - V_targ)^2]
    l_ent:  float          # E_t[H(π(·|s_t))]  (entropy bonus, positive)
    total:  float          # l_clip - c1*l_vf + c2*l_ent


# ── Contribution 1: Clipped surrogate objective ───────────────────────────────

def probability_ratio(log_prob_new: float, log_prob_old: float) -> float:
    """
    r_t(θ) = π_θ(a_t | s_t) / π_θ_old(a_t | s_t)

    Computed in log-space for numerical stability. When θ == θ_old, r_t == 1.
    """
    return math.exp(log_prob_new - log_prob_old)


def l_clip_single(r: float, advantage: float, eps: float = 0.2) -> float:
    """
    One-timestep term of the clipped surrogate objective (Eq. 7):

        L^CLIP_t = min(r_t * A_t,  clip(r_t, 1-ε, 1+ε) * A_t)

    Intuition:
    - When A > 0: we want to increase the probability of the action, but cap the
      ratio so we don't over-commit. The min removes incentive to push r beyond 1+ε.
    - When A < 0: we want to decrease the probability, but clip at 1-ε prevents
      collapse. The min again ensures we only *use* the constraint when it tightens.
    In both cases the result is a pessimistic (lower-bound) estimate of L^CPI.
    """
    unclipped = r * advantage
    clipped   = max(1.0 - eps, min(1.0 + eps, r)) * advantage
    return min(unclipped, clipped)


def l_clip_batch(
    log_probs_new: list[float],
    log_probs_old: list[float],
    advantages: list[float],
    eps: float = 0.2,
) -> float:
    """Batch-average of the clipped surrogate objective."""
    assert len(log_probs_new) == len(log_probs_old) == len(advantages)
    terms = [
        l_clip_single(probability_ratio(ln, lo), a, eps)
        for ln, lo, a in zip(log_probs_new, log_probs_old, advantages)
    ]
    return sum(terms) / len(terms)


def test_example_clipped_objective_positive_advantage() -> None:
    """
    For A > 0 the ratio is beneficial to increase, but LCLIP saturates at 1+ε.
    Beyond 1+ε, the clipped term is smaller than the unclipped term, so min picks
    the clipped (lower) value — removing the incentive to keep pushing.
    """
    eps = 0.2
    advantage = 1.0

    # r = 1 (no change): both terms equal; LCLIP == L^CPI
    r_equal = 1.0
    assert abs(l_clip_single(r_equal, advantage, eps) - 1.0) < 1e-9

    # r = 1.1 (moderate increase, within clip window): unclipped < clipped
    # unclipped = 1.1, clipped = 1.1; both the same → min = 1.1
    r_within = 1.1
    assert abs(l_clip_single(r_within, advantage, eps) - 1.1) < 1e-9

    # r = 1.4 (too large, outside clip): unclipped = 1.4, clipped term = 1.2
    # min picks 1.2, discouraging further ratio growth
    r_outside = 1.4
    assert abs(l_clip_single(r_outside, advantage, eps) - 1.2) < 1e-9


def test_example_clipped_objective_negative_advantage() -> None:
    """
    For A < 0 the ratio should decrease (action was bad). LCLIP clips at 1-ε
    so if the ratio already went below 1-ε there is no extra reward for pushing
    it further down.
    """
    eps = 0.2
    advantage = -1.0

    # r = 1 (no change): LCLIP = -1.0
    assert abs(l_clip_single(1.0, advantage, eps) - (-1.0)) < 1e-9

    # r = 0.9 (mild decrease, within window): unclipped = -0.9, clipped = -0.9
    assert abs(l_clip_single(0.9, advantage, eps) - (-0.9)) < 1e-9

    # r = 0.7 (too small): unclipped = -0.7, clipped term = (0.8)*(-1) = -0.8
    # min(-0.7, -0.8) = -0.8  ← the clipped value is more negative, so pessimistic
    assert abs(l_clip_single(0.7, advantage, eps) - (-0.8)) < 1e-9


# ── Contribution 2: Adaptive KL penalty (Section 4) ──────────────────────────

@dataclass
class AdaptiveKLState:
    """Mutable state for the adaptive β controller described in Section 4."""
    beta: float = 1.0   # KL penalty coefficient, updated each policy iteration
    d_targ: float = 0.01  # target KL divergence


def update_beta(state: AdaptiveKLState, observed_kl: float) -> float:
    """
    Update β after one policy update (Section 4):

      if d < d_targ / 1.5:  β ← β / 2   (KL too small → allow larger steps)
      if d > d_targ * 1.5:  β ← β * 2   (KL too large → tighten constraint)

    The factors 1.5 and 2 are chosen heuristically; the algorithm is not
    sensitive to them. Returns the new β.
    """
    if observed_kl < state.d_targ / 1.5:
        state.beta /= 2.0
    elif observed_kl > state.d_targ * 1.5:
        state.beta *= 2.0
    return state.beta


def l_kl_pen(r: float, advantage: float, kl: float, beta: float) -> float:
    """
    One-timestep KL-penalized surrogate (Eq. 8):

        L^KLPEN_t = r_t * A_t − β * KL[π_old(·|s_t) ‖ π(·|s_t)]

    The paper found this variant underperforms LCLIP in most settings,
    but it is an important baseline and shares the same multi-epoch update loop.
    """
    return r * advantage - beta * kl


def test_example_adaptive_kl_beta_update() -> None:
    """Beta doubles when observed KL is too large and halves when too small."""
    state = AdaptiveKLState(beta=1.0, d_targ=0.01)

    # KL well above 1.5 * d_targ → β doubles
    new_beta = update_beta(state, observed_kl=0.03)
    assert abs(new_beta - 2.0) < 1e-9

    # KL well below d_targ / 1.5 → β halves
    new_beta = update_beta(state, observed_kl=0.001)
    assert abs(new_beta - 1.0) < 1e-9

    # KL right at d_targ → no change
    state2 = AdaptiveKLState(beta=1.0, d_targ=0.01)
    new_beta2 = update_beta(state2, observed_kl=0.01)
    assert abs(new_beta2 - 1.0) < 1e-9


# ── Contribution 3: Truncated GAE advantage estimation (Eqs. 11–12) ──────────

def compute_gae(
    rewards: list[float],
    values: list[float],
    gamma: float = 0.99,
    lam: float = 0.95,
    next_value: float = 0.0,
) -> list[float]:
    """
    Generalized Advantage Estimation (GAE, Schulman et al. 2015a), truncated at
    horizon T as used in PPO (Eq. 11):

        δ_t = r_t + γ V(s_{t+1}) − V(s_t)
        Â_t = δ_t + (γλ)δ_{t+1} + … + (γλ)^{T-t-1} δ_{T-1}

    Setting λ=1 recovers the finite-horizon return estimator from A3C (Eq. 10).
    Setting λ=0 gives the one-step TD error.

    λ ∈ (0,1) trades off bias (λ→0, less variance) vs. variance (λ→1, less bias).
    """
    T = len(rewards)
    advantages: list[float] = [0.0] * T
    last_gae = 0.0
    # Walk backwards: each δ_t depends on V(s_{t+1}), which we keep from prior step.
    for t in reversed(range(T)):
        next_val = values[t + 1] if t + 1 < T else next_value
        delta = rewards[t] + gamma * next_val - values[t]
        last_gae = delta + gamma * lam * last_gae
        advantages[t] = last_gae
    return advantages


def test_example_gae_lambda_zero_is_td_error() -> None:
    """λ=0 collapses GAE to the one-step TD residual δ_t = r_t + γV(s_{t+1}) - V(s_t)."""
    rewards = [1.0, 0.0, 1.0]
    values  = [0.5, 0.5, 0.5]
    gamma, lam = 0.99, 0.0

    adv = compute_gae(rewards, values, gamma=gamma, lam=lam, next_value=0.0)

    # δ_0 = 1.0 + 0.99*0.5 - 0.5 = 0.995
    # δ_1 = 0.0 + 0.99*0.5 - 0.5 = -0.005
    # δ_2 = 1.0 + 0.99*0.0 - 0.5 = 0.5
    assert abs(adv[0] - (1.0 + 0.99 * 0.5 - 0.5)) < 1e-9
    assert abs(adv[1] - (0.0 + 0.99 * 0.5 - 0.5)) < 1e-9
    assert abs(adv[2] - (1.0 + 0.0         - 0.5)) < 1e-9


def test_example_gae_lambda_one_is_return_minus_baseline() -> None:
    """λ=1 gives the discounted return G_t minus the value baseline V(s_t)."""
    rewards = [1.0, 1.0]
    values  = [0.0, 0.0]
    gamma, lam = 1.0, 1.0  # γ=1 for easy arithmetic

    adv = compute_gae(rewards, values, gamma=gamma, lam=lam, next_value=0.0)

    # G_0 = 1 + 1 = 2;  Â_0 = G_0 - V(s_0) = 2
    # G_1 = 1;          Â_1 = G_1 - V(s_1) = 1
    assert abs(adv[0] - 2.0) < 1e-9
    assert abs(adv[1] - 1.0) < 1e-9


# ── Contribution 4: Combined PPO objective (Eq. 9) ───────────────────────────

def combined_ppo_loss(
    log_probs_new: list[float],
    log_probs_old: list[float],
    advantages: list[float],
    values_new: list[float],
    value_targets: list[float],
    entropies: list[float],
    eps: float = 0.2,
    c1: float = 1.0,
    c2: float = 0.01,
) -> GradientEstimate:
    """
    Full PPO objective (Eq. 9) with shared policy / value network:

        L = E_t[L^CLIP_t  −  c1 * (V(s_t) − V^targ_t)^2  +  c2 * H[π(·|s_t)]]

    This is *maximized* (gradient ascent), so the value-function term is subtracted
    (smaller MSE is better) and the entropy bonus is added (more exploration is better).
    """
    T = len(log_probs_new)
    assert T == len(log_probs_old) == len(advantages) == len(values_new) \
           == len(value_targets) == len(entropies)

    lc = l_clip_batch(log_probs_new, log_probs_old, advantages, eps)
    lv = sum((v - vt) ** 2 for v, vt in zip(values_new, value_targets)) / T
    le = sum(entropies) / T
    total = lc - c1 * lv + c2 * le
    return GradientEstimate(l_clip=lc, l_vf=lv, l_ent=le, total=total)


def test_example_combined_loss_no_ratio_change() -> None:
    """
    When θ == θ_old (r=1 everywhere), L^CLIP reduces to E[A_t].
    Value error and entropy terms still contribute to the total.
    """
    T = 4
    log_p = [0.0] * T        # log π_new == log π_old → ratio = 1
    adv    = [1.0, -0.5, 0.3, 0.8]
    values = [0.5] * T
    v_targ = [1.0] * T       # constant MSE = 0.25
    entropy= [0.5] * T       # constant entropy

    est = combined_ppo_loss(log_p, log_p, adv, values, v_targ, entropy,
                            eps=0.2, c1=1.0, c2=0.01)

    expected_clip = sum(adv) / T  # = 0.4
    expected_vf   = 0.25
    expected_ent  = 0.5
    assert abs(est.l_clip - expected_clip) < 1e-9
    assert abs(est.l_vf   - expected_vf)   < 1e-9
    assert abs(est.l_ent  - expected_ent)  < 1e-9
    assert abs(est.total  - (expected_clip - 1.0 * expected_vf + 0.01 * expected_ent)) < 1e-9


# ── Contribution 5: PPO outer loop structure (Algorithm 1) ───────────────────

@dataclass
class PPOIteration:
    """Snapshot of one PPO outer iteration (Algorithm 1)."""
    iteration:    int
    n_transitions: int   # N * T transitions collected
    n_sgd_steps:  int    # K * ceil(N*T / M) gradient steps taken


def ppo_iteration_count(hp: PPOHyperparams) -> int:
    """Number of minibatch SGD steps per outer iteration."""
    n_transitions = hp.n_actors * hp.horizon
    steps_per_epoch = math.ceil(n_transitions / hp.minibatch)
    return hp.n_epochs * steps_per_epoch


def simulate_ppo_outer_loop(
    hp: PPOHyperparams,
    total_timesteps: int,
) -> list[PPOIteration]:
    """
    Enumerate PPO outer iterations without actually training anything.
    Shows the data-collection → multi-epoch-SGD alternation from Algorithm 1.
    """
    iters: list[PPOIteration] = []
    timesteps_so_far = 0
    iteration = 0
    while timesteps_so_far < total_timesteps:
        n_trans = hp.n_actors * hp.horizon
        iters.append(PPOIteration(
            iteration=iteration,
            n_transitions=n_trans,
            n_sgd_steps=ppo_iteration_count(hp),
        ))
        timesteps_so_far += n_trans
        iteration += 1
    return iters


def test_example_ppo_outer_loop_mujoco_settings() -> None:
    """
    With MuJoCo hyperparameters (T=2048, N=1, K=10, M=64), each outer iteration
    collects 2048 transitions and runs 10 * ceil(2048/64) = 320 gradient steps.
    """
    hp = PPOHyperparams(
        horizon=2048, n_actors=1, n_epochs=10, minibatch=64,
        gamma=0.99, gae_lambda=0.95, clip_eps=0.2,
    )
    iters = simulate_ppo_outer_loop(hp, total_timesteps=1_000_000)
    # Each iteration covers 2048 steps; we need ceil(1M / 2048) = 489 iterations
    assert len(iters) == math.ceil(1_000_000 / 2048)
    for it in iters:
        assert it.n_transitions == 2048
        # 2048 / 64 = 32 minibatches per epoch × 10 epochs
        assert it.n_sgd_steps == 10 * 32


def test_example_ppo_outer_loop_atari_settings() -> None:
    """
    With Atari hyperparameters (T=128, N=8, K=3, M=256), each outer iteration
    collects 1024 transitions and runs 3 * ceil(1024/256) = 12 gradient steps.
    """
    hp = PPOHyperparams(
        horizon=128, n_actors=8, n_epochs=3, minibatch=256,
        gamma=0.99, gae_lambda=0.95, clip_eps=0.1,
    )
    iters = simulate_ppo_outer_loop(hp, total_timesteps=10_000_000)
    for it in iters:
        assert it.n_transitions == 128 * 8   # = 1024
        assert it.n_sgd_steps == 3 * 4       # = 12  (1024/256 = 4 per epoch)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# - Actual neural-network policy and value-function implementations (requires a
#   deep-learning framework; out of scope for stdlib-only learning artifact).
# - Trust Region Policy Optimization (TRPO) solver with conjugate gradient and
#   Fisher-vector products (the baseline PPO improves upon; see Schulman 2015b).
# - Recurrent policy architectures (LSTM) and their interaction with truncated
#   trajectories (mentioned but not the paper's focus).
# - Linear annealing of clip_eps and learning-rate for Atari (Table 5, α schedule).
# - Full Atari / MuJoCo benchmark results; the paper tested 49 Atari games and
#   7 MuJoCo environments — not reproducible here without training infrastructure.
# - Roboschool humanoid experiments (Sections 6.3); require Roboschool simulator.
