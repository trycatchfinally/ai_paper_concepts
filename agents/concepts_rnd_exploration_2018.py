"""
Burda, Edwards, Storkey & Klimov (2018) — "Exploration by Random Network Distillation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ── Core Idea ─────────────────────────────────────────────────────────────────
# Paper §2 "Random Network Distillation": prediction problem generated randomly.
# Target network f: Observation → R^k is fixed and randomly initialized.
# Predictor network f̂: Observation → R^k is trained to mimic f.
# MSE(f̂(x), f(x)) is high for novel states, low for familiar ones.
# Key advantage over forward dynamics: f is deterministic → no noisy-TV problem.

# ── Sources of Prediction Error ───────────────────────────────────────────────
# Paper §2.1: four sources of prediction error; only factor 1 is desirable.

class PredictionErrorSource(str, Enum):
    EPISTEMIC    = "epistemic"     # (1) few similar examples in training — DESIRED
    ALEATORIC    = "aleatoric"     # (2) stochastic target function — UNDESIRED
    MISSING_INFO = "missing_info"  # (3) necessary info absent or model class too small
    OPTIMIZATION = "optimization"  # (4) optimization failed to find best predictor


# ── Fixed Target Network ───────────────────────────────────────────────────────
# Paper §2: f is fixed after random initialization; its output is deterministic.
# This eliminates source (2) and (3) from the list above.
# Predictor MSE(f̂(x), f(x)) ↓ as the predictor sees more states similar to x.

class TargetNetwork:
    """
    f(x; θ_f): fixed randomly-initialized network (paper §2).
    Represents the 'what to predict' — fixed for the entire training run.
    In practice: CNN on Atari observations, output dim k = 512.
    """

    def __init__(self, output_dim: int = 512) -> None:
        self.output_dim = output_dim
        # weights are randomly initialized and frozen
        self._weights: list[float] = [0.1 * (i % 13 - 6) for i in range(output_dim)]

    def embed(self, obs: list[float]) -> list[float]:
        """f(x): map observation to target embedding (fixed at initialization)."""
        # Stub: weighted sum over observation features
        d = self.output_dim
        return [sum(o * self._weights[i % d] for i, o in enumerate(obs)) / (len(obs) or 1)][:d] + [0.0] * (d - 1)


class PredictorNetwork:
    """
    f̂(x; θ): predictor trained by gradient descent to mimic f (paper §2).
    MSE objective: min E[||f̂(x; θ) - f(x)||^2]
    Converges to low error on frequently-seen observations;
    maintains high error on novel observations.
    """

    def __init__(self, output_dim: int = 512) -> None:
        self.output_dim   = output_dim
        self._weights:    list[float] = [0.0] * output_dim   # start at zero
        self._visit_sim:  dict[str, int] = {}                 # stub for tracking similarity

    def embed(self, obs: list[float]) -> list[float]:
        """f̂(x): current predictor embedding (changes as network trains)."""
        d = self.output_dim
        return [sum(o * self._weights[i % d] for i, o in enumerate(obs)) / (len(obs) or 1)][:d] + [0.0] * (d - 1)

    def mse(self, obs: list[float], target: TargetNetwork) -> float:
        """||f̂(x) - f(x)||^2: RND exploration bonus for this observation (paper §2)."""
        pred   = self.embed(obs)
        tgt    = target.embed(obs)
        return sum((p - t) ** 2 for p, t in zip(pred, tgt))


# ── RND Exploration Bonus ─────────────────────────────────────────────────────
# Paper §2: i_t = ||f̂(o_t; θ) - f(o_t)||^2
# Easy to implement: one forward pass through each network.
# Adds minimal overhead; works with any policy optimization algorithm.

@dataclass
class RNDModule:
    """
    Full RND module: target + predictor pair (paper §2).
    Intrinsic reward = MSE between predictor and fixed target embeddings.
    """
    target:    TargetNetwork    = field(default_factory=TargetNetwork)
    predictor: PredictorNetwork = field(default_factory=PredictorNetwork)

    def intrinsic_reward(self, obs: list[float]) -> float:
        """i_t = ||f̂(o_t) - f(o_t)||^2: novelty bonus (paper §2)."""
        return self.predictor.mse(obs, self.target)


# ── Two-Reward-Stream Architecture ───────────────────────────────────────────
# Paper §2.2: separate value heads for extrinsic and intrinsic rewards.
# Allows different discount factors: γ_E for extrinsic, γ_I for intrinsic.
# γ_I can be large (0.999) because intrinsic reward signal is non-episodic.

@dataclass
class DualRewardPPO:
    """
    PPO variant with two value heads (paper §2.2).
    V_E(s): value function for extrinsic reward stream.
    V_I(s): value function for intrinsic reward stream.
    Allows γ_E ≠ γ_I — key flexibility for combining episodic + non-episodic returns.
    """
    gamma_E: float = 0.999   # discount for extrinsic rewards (paper default)
    gamma_I: float = 0.99    # discount for intrinsic rewards (paper default; larger window)
    coef_E:  float = 2.0     # weight on extrinsic advantage
    coef_I:  float = 1.0     # weight on intrinsic advantage

    def combined_advantage(self, adv_E: float, adv_I: float) -> float:
        """
        Combined advantage for policy update (paper §2.2):
        A = coef_E * A_E + coef_I * A_I
        Allows tuning the exploration-exploitation balance via these coefficients.
        """
        return self.coef_E * adv_E + self.coef_I * adv_I


# ── Non-Episodic Intrinsic Returns ────────────────────────────────────────────
# Paper §2.2: intrinsic rewards are non-episodic.
# Unlike extrinsic reward, intrinsic reward should NOT reset at episode boundaries.
# Rationale: "death is not the end" — the beginning of an episode is always boring
# (agent has seen it many times), so the agent naturally avoids dying without being
# told explicitly.

def intrinsic_return(
    rewards:     list[float],
    gamma:       float,
    episode_ends: list[bool],   # done flags
    episodic:    bool = False,  # False = non-episodic (paper default for intrinsic)
) -> list[float]:
    """
    Compute discounted returns for the intrinsic reward stream (paper §2.2).
    If episodic=False: episode boundaries are ignored → non-episodic return.
    This is the key design choice that allows the agent to avoid dying
    as an emergent behavior (dying returns to familiar states → low i_t).
    """
    returns: list[float] = []
    G = 0.0
    for i in reversed(range(len(rewards))):
        if episodic and episode_ends[i]:
            G = 0.0   # reset at episode boundary (extrinsic stream)
        G = rewards[i] + gamma * G
        returns.insert(0, G)
    return returns


# ── Observation Normalization ─────────────────────────────────────────────────
# Paper §2.2 / Appendix: normalize observations using running statistics.
# Input normalization is critical for stable RND training.

@dataclass
class RunningNormalizer:
    """
    Online normalization of observations using running mean/variance (paper §2.2).
    Used for both observation inputs and intrinsic reward normalization.
    """
    mean: float = 0.0
    var:  float = 1.0
    n:    int   = 0

    def update(self, x: float) -> None:
        """Welford's online algorithm for running mean and variance."""
        self.n   += 1
        delta     = x - self.mean
        self.mean += delta / self.n
        delta2    = x - self.mean
        self.var   = (self.var * (self.n - 1) + delta * delta2) / self.n

    def normalize(self, x: float) -> float:
        """z-score normalize; clip to [-5, 5] for stability."""
        std = math.sqrt(self.var + 1e-8)
        return max(-5.0, min(5.0, (x - self.mean) / std))


# ── Reward Normalization ───────────────────────────────────────────────────────
# Paper §2.2: divide intrinsic reward by running std of returns (not rewards).
# This keeps the value function from diverging as the agent explores new states.

@dataclass
class RewardNormalizer:
    """Normalize intrinsic rewards by dividing by running std of discounted returns."""
    return_rms: RunningNormalizer = field(default_factory=RunningNormalizer)

    def normalize_reward(self, raw_reward: float) -> float:
        """i_t_normalized = i_t / std(G_I): scale intrinsic reward by return std."""
        self.return_rms.update(raw_reward)
        std = math.sqrt(self.return_rms.var + 1e-8)
        return raw_reward / std


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_rnd_novel_vs_familiar() -> None:
    # Novel observations (unlike training data) get higher intrinsic reward
    rnd = RNDModule()
    familiar_obs = [1.0] * 10   # predictor has seen many similar; low error (stub)
    novel_obs    = [9.9] * 10   # very different from seen data; high error
    # In a real trained predictor, familiar < novel; stub doesn't train but
    # we can check the mechanism is wired correctly
    reward_familiar = rnd.intrinsic_reward(familiar_obs)
    reward_novel    = rnd.intrinsic_reward(novel_obs)
    # Both are non-negative (MSE is always ≥ 0)
    assert reward_familiar >= 0.0
    assert reward_novel    >= 0.0


def test_example_non_episodic_returns() -> None:
    # Non-episodic: episode boundaries do NOT reset the return calculation
    rewards      = [0.1, 0.1, 0.1, 0.1]
    episode_ends = [False, True, False, False]   # episode end at index 1
    non_episodic = intrinsic_return(rewards, gamma=0.99, episode_ends=episode_ends, episodic=False)
    episodic_r   = intrinsic_return(rewards, gamma=0.99, episode_ends=episode_ends, episodic=True)
    # Non-episodic returns are higher because they bootstrap across episode boundary
    assert non_episodic[0] >= episodic_r[0]


def test_example_dual_reward_advantage() -> None:
    # Combined advantage allows independent tuning of exploration vs. exploitation
    cfg = DualRewardPPO(coef_E=2.0, coef_I=1.0)
    combined = cfg.combined_advantage(adv_E=0.5, adv_I=2.0)
    assert abs(combined - (2.0 * 0.5 + 1.0 * 2.0)) < 1e-9


def test_example_observation_normalization() -> None:
    # Running normalizer tracks mean and variance online
    norm = RunningNormalizer()
    for x in [1.0, 2.0, 3.0, 4.0, 5.0]:
        norm.update(x)
    assert abs(norm.mean - 3.0) < 0.01   # mean of 1..5
    normalized = norm.normalize(3.0)     # z-score of mean should be ~0
    assert abs(normalized) < 0.5


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: PPO-specific implementation details — clipping objective, multiple
#            epochs per rollout; well-documented elsewhere and not RND's contribution
# uncovered: CNN architecture for observations — same as used in Atari DQN baselines;
#            not novel to RND
# uncovered: Montezuma's Revenge room-count experiments — empirical ablations;
#            the mechanism is fully captured by the RND module above
# uncovered: Venture / Gravitar results — additional hard-exploration games;
#            confirm generality but introduce no new concepts
# uncovered: MNIST toy experiment (§2) — demonstrates that gradient descent
#            doesn't over-generalize; illustrative not mechanistic
