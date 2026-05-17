"""
Christiano, Leike, Brown, Martic, Legg, and Amodei (2017) —
"Deep Reinforcement Learning from Human Preferences"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable
import numpy as np


# ── Problem setting ───────────────────────────────────────────────────────────
# §Preliminaries and Method (Setting and Goal): the agent operates without a
# reward signal; a human overseer expresses preferences over trajectory segments.
#
# paper: "In traditional reinforcement learning, the environment would also supply
# a reward rₜ. Instead of assuming the environment produces a reward signal,
# we assume there is a human overseer who can express preferences between segments."
#
# Trajectory segment: σ = ((o₀, a₀), (o₁, a₁), …, (o_{k-1}, a_{k-1})) ∈ (O×A)^k
# Preference notation: σ¹ ≻ σ² means the human preferred segment σ¹ to σ².

@dataclass(frozen=True)
class TrajectorySegment:
    """
    §Preliminaries: a short sequence of (observation, action) pairs.
    paper: "a trajectory segment is a sequence of observations and actions."
    Each clip is 1–2 seconds long in the paper's experiments.
    """
    observations: tuple[np.ndarray, ...]   # paper: o₀, …, o_{k-1}
    actions:      tuple[int, ...]          # paper: a₀, …, a_{k-1}


def segment_cumulative_reward(
    segment: TrajectorySegment,
    reward_fn: Callable[[np.ndarray, int], float],
) -> float:
    """
    §Preliminaries (quantitative evaluation): sum rewards over a segment.
    paper: σ¹ ≻ σ² iff Σ r(o¹ᵢ, a¹ᵢ) > Σ r(o²ᵢ, a²ᵢ)
    Used when the true reward is known (oracle / synthetic oracle experiments).
    """
    return sum(reward_fn(o, a) for o, a in zip(segment.observations, segment.actions))


# ── Bradley-Terry preference model ───────────────────────────────────────────
# §Method (Fitting the Reward Function): the reward model r̂ is fitted by
# treating it as a latent factor explaining human preferences via the
# Bradley-Terry model.
#
# paper: "we assume that the human's probability of preferring a segment σⁱ
# depends exponentially on the value of the latent reward summed over the clip:
#
#   P̂[σ¹ ≻ σ²] = exp(Σ r̂(o¹ᵢ, a¹ᵢ)) / (exp(Σ r̂(o¹ᵢ, a¹ᵢ)) + exp(Σ r̂(o²ᵢ, a²ᵢ)))
#
# This follows the Bradley-Terry model for estimating score functions from
# pairwise preferences; analogous to the Elo chess ranking system."

def bradley_terry_preference_prob(
    reward_hat: Callable[[np.ndarray, int], float],
    seg1: TrajectorySegment,
    seg2: TrajectorySegment,
) -> float:
    """
    §Method: P̂[σ¹ ≻ σ²] under the Bradley-Terry model.
    paper: exponential of cumulative reward sums; numerically stable via softmax trick.
    """
    sum1 = sum(reward_hat(o, a) for o, a in zip(seg1.observations, seg1.actions))
    sum2 = sum(reward_hat(o, a) for o, a in zip(seg2.observations, seg2.actions))
    # numerically stable softmax: subtract max
    m = max(sum1, sum2)
    e1 = np.exp(sum1 - m)
    e2 = np.exp(sum2 - m)
    return float(e1 / (e1 + e2))


# ── Human label with noise model ─────────────────────────────────────────────
# §Method (Fitting the Reward Function): the paper adds a 10% uniform noise term
# to account for human rater errors.
# paper: "we assume there is a 10% chance that the human responds uniformly at
# random. Conceptually this adjustment is needed because human raters have a
# constant probability of making an error."
#
# Adjusted preference probability:
#   P̂_noisy[σ¹ ≻ σ²] = (1 − ε) P̂[σ¹ ≻ σ²] + ε/2
# where ε = 0.1.

HUMAN_ERROR_RATE = 0.1   # paper: 10% chance of uniform random response

def noisy_preference_prob(
    p_clean: float,
    error_rate: float = HUMAN_ERROR_RATE,
) -> float:
    """
    §Method: P̂_noisy = (1 − ε) P̂ + ε/2.
    paper: accounts for constant human rater error rate.
    """
    return (1 - error_rate) * p_clean + error_rate / 2.0


# ── Preference database ───────────────────────────────────────────────────────
# §Method (Preference Elicitation): human labels are stored as triples.
# paper: "the human judgments are recorded in a database D of triples (σ¹, σ², μ)
# where σ¹ and σ² are the two segments and μ is a distribution over {1, 2}
# indicating which segment the user preferred."
#
# μ semantics:
#   σ¹ preferred:   μ = (1, 0)
#   σ² preferred:   μ = (0, 1)
#   equally good:   μ = (0.5, 0.5)
#   incomparable:   record excluded from database

@dataclass
class PreferenceLabel:
    """
    §Method: one human preference triple (σ¹, σ², μ).
    paper: μ is a distribution over {1, 2} indicating preference.
    """
    seg1: TrajectorySegment
    seg2: TrajectorySegment
    mu:   tuple[float, float]   # paper: (μ(1), μ(2)) summing to 1.0


@dataclass
class PreferenceDatabase:
    """
    §Method: database D of preference triples collected from human overseer.
    paper: comparisons flow from process (2) to reward model training (process 3).
    """
    labels: list[PreferenceLabel] = field(default_factory=list)

    def add(self, label: PreferenceLabel) -> None:
        self.labels.append(label)

    def __len__(self) -> int:
        return len(self.labels)


# ── Cross-entropy reward model loss ──────────────────────────────────────────
# §Method (Fitting the Reward Function): the reward model r̂ is trained by
# minimizing cross-entropy between predicted preference probabilities and labels.
#
# paper:
#   L(r̂) = −Σ_{(σ¹,σ²,μ)∈D} [ μ(1) log P̂[σ¹≻σ²] + μ(2) log P̂[σ²≻σ¹] ]
#
# This is the standard cross-entropy loss applied to pairwise comparisons.

def reward_model_loss(
    reward_hat: Callable[[np.ndarray, int], float],
    database: PreferenceDatabase,
) -> float:
    """
    §Method: cross-entropy loss for the reward model over the preference database.
    paper: minimized by supervised learning to fit the collected human comparisons.
    """
    total_loss = 0.0
    for label in database.labels:
        p12 = bradley_terry_preference_prob(reward_hat, label.seg1, label.seg2)
        p21 = 1.0 - p12
        # paper: μ(1) log P̂[σ¹≻σ²] + μ(2) log P̂[σ²≻σ¹]
        total_loss -= (
            label.mu[0] * np.log(p12 + 1e-12) +
            label.mu[1] * np.log(p21 + 1e-12)
        )
    return float(total_loss)


# ── Ensemble of reward models ─────────────────────────────────────────────────
# §Method (Fitting the Reward Function): the paper fits an ensemble of reward
# predictors to improve robustness and estimate uncertainty.
# paper: "we fit an ensemble of predictors, each trained on |D| triples sampled
# from D with replacement. The estimate r̂ is defined by independently
# normalizing each predictor and then averaging the results."
# paper: 1/e fraction held out as validation; L2 regularization with adaptive
# coefficient to keep val_loss between 1.1× and 1.5× train_loss.

@dataclass
class RewardEnsemble:
    """
    §Method: ensemble of reward models for uncertainty estimation.
    paper: each member trained on a bootstrap sample of D; variance used for
    query selection.
    """
    predictors: list[Callable[[np.ndarray, int], float]]   # paper: K independent r̂ᵢ

    def mean_reward(self, obs: np.ndarray, action: int) -> float:
        """§Method: ensemble mean reward — the r̂ used for policy optimization."""
        return float(np.mean([f(obs, action) for f in self.predictors]))

    def std_reward(self, obs: np.ndarray, action: int) -> float:
        """
        §Method (Selecting Queries): ensemble standard deviation used as
        uncertainty proxy for active query selection.
        paper: "use each reward predictor to predict which segment will be
        preferred and select trajectories for which predictions have highest
        variance across ensemble members."
        """
        preds = np.array([f(obs, action) for f in self.predictors])
        return float(np.std(preds))


# ── Query selection via uncertainty ──────────────────────────────────────────
# §Method (Selecting Queries): pairs of segments are chosen for human comparison
# based on the ensemble's disagreement — highest variance segments are queried.
# paper: "we sample a large number of pairs of trajectory segments of length k,
# use each reward predictor to predict which is preferred, and select those
# trajectories for which the predictions have the highest variance."

def select_query_pair(
    candidate_pairs: list[tuple[TrajectorySegment, TrajectorySegment]],
    ensemble: RewardEnsemble,
) -> tuple[TrajectorySegment, TrajectorySegment]:
    """
    §Method Selecting Queries: return the pair with highest reward variance.
    paper: approximation to expected value of information for query selection.
    """
    best_pair = candidate_pairs[0]
    best_var = -1.0
    for seg1, seg2 in candidate_pairs:
        # compute variance across ensemble for each segment's total reward
        def total_for(seg: TrajectorySegment) -> float:
            return float(np.var([
                sum(pred(o, a) for o, a in zip(seg.observations, seg.actions))
                for pred in ensemble.predictors
            ]))
        var = total_for(seg1) + total_for(seg2)
        if var > best_var:
            best_var = var
            best_pair = (seg1, seg2)
    return best_pair


# ── Asynchronous training loop ────────────────────────────────────────────────
# §Method (Our Method): three processes run asynchronously.
# paper: "These processes run asynchronously, with:
#   trajectories flowing from process (1) to process (2),
#   human comparisons flowing from process (2) to process (3),
#   parameters for r̂ flowing from process (3) to process (1)."
#
# Process 1: RL agent collects trajectories using current policy π.
# Process 2: human labels pairs of segments → updates database D.
# Process 3: supervised learning on D → updates reward model r̂.
#
# Policy optimization uses A2C (Atari) or TRPO (MuJoCo).
# Reward normalization: r̂ values normalized to zero mean, constant std.
# paper: "normalization is particularly appropriate because the position of
# rewards is underdetermined by our learning problem."

@dataclass
class RLHFTrainingState:
    """
    §Method: the full RLHF system state at a point in time.
    Three components are updated asynchronously.
    """
    reward_ensemble: RewardEnsemble
    preference_db:   PreferenceDatabase
    policy_params:   np.ndarray   # paper: parameters of π (e.g., A2C or TRPO weights)
    reward_mean:     float = 0.0  # paper: running mean for normalization
    reward_std:      float = 1.0  # paper: running std for normalization


def normalize_reward(
    r: float,
    mean: float,
    std: float,
    eps: float = 1e-8,
) -> float:
    """
    §Method (Optimizing the Policy): normalize r̂ to zero mean, constant std.
    paper: "we normalized the rewards produced by r̂ to have zero mean and
    constant standard deviation."
    """
    return (r - mean) / (std + eps)


# ── Synthetic oracle for evaluation ──────────────────────────────────────────
# §Experiments: to evaluate the approach without human time, the paper uses a
# synthetic oracle that always prefers whichever segment gets higher true reward.
# paper: "instead of sending the query to a human, we immediately reply by
# indicating a preference for whichever trajectory segment actually receives a
# higher reward in the underlying task."

def synthetic_oracle_label(
    seg1: TrajectorySegment,
    seg2: TrajectorySegment,
    true_reward_fn: Callable[[np.ndarray, int], float],
) -> PreferenceLabel:
    """
    §Experiments: create a preference label using the true reward (oracle).
    Used for ablation and comparison studies.
    """
    sum1 = segment_cumulative_reward(seg1, true_reward_fn)
    sum2 = segment_cumulative_reward(seg2, true_reward_fn)
    if sum1 > sum2:
        mu: tuple[float, float] = (1.0, 0.0)
    elif sum2 > sum1:
        mu = (0.0, 1.0)
    else:
        mu = (0.5, 0.5)
    return PreferenceLabel(seg1=seg1, seg2=seg2, mu=mu)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_bradley_terry_symmetry() -> None:
    # §Method: P̂[σ¹≻σ²] + P̂[σ²≻σ¹] = 1.
    dummy_obs = (np.zeros(4),)
    seg1 = TrajectorySegment(observations=dummy_obs, actions=(0,))
    seg2 = TrajectorySegment(observations=dummy_obs, actions=(1,))

    def reward_hat(obs: np.ndarray, a: int) -> float:
        return 1.0 if a == 0 else 0.0   # action 0 gets higher reward

    p12 = bradley_terry_preference_prob(reward_hat, seg1, seg2)
    p21 = bradley_terry_preference_prob(reward_hat, seg2, seg1)
    assert abs(p12 + p21 - 1.0) < 1e-9
    assert p12 > 0.5   # seg1 should be preferred


def test_example_noisy_preference_prob() -> None:
    # §Method: with 10% noise, extreme preferences are pulled toward 0.5.
    p_extreme = noisy_preference_prob(1.0)   # human always right
    p_random  = noisy_preference_prob(0.5)   # indifferent human
    assert abs(p_extreme - 0.95) < 1e-9   # (1-0.1)*1.0 + 0.1*0.5 = 0.95
    assert abs(p_random  - 0.5)  < 1e-9   # noise doesn't move 0.5


def test_example_preference_label_semantics() -> None:
    # §Method: μ = (1, 0) means σ¹ preferred; μ = (0.5, 0.5) means equally good.
    dummy = TrajectorySegment(observations=(np.zeros(4),), actions=(0,))
    prefer_1 = PreferenceLabel(seg1=dummy, seg2=dummy, mu=(1.0, 0.0))
    prefer_eq = PreferenceLabel(seg1=dummy, seg2=dummy, mu=(0.5, 0.5))
    assert prefer_1.mu[0] == 1.0
    assert abs(prefer_eq.mu[0] - prefer_eq.mu[1]) < 1e-9


def test_example_reward_normalization() -> None:
    # §Method: normalize reward so it has zero mean and unit std.
    r_norm = normalize_reward(r=5.0, mean=3.0, std=2.0)
    assert abs(r_norm - 1.0) < 1e-7   # (5 - 3) / (2 + eps) ≈ 1.0
    r_at_mean = normalize_reward(r=3.0, mean=3.0, std=2.0)
    assert abs(r_at_mean) < 1e-9   # at mean → normalized to 0


def test_example_synthetic_oracle_prefers_higher_reward() -> None:
    # §Experiments: synthetic oracle always prefers higher-rewarding segment.
    s_good = TrajectorySegment(observations=(np.zeros(4),), actions=(1,))
    s_bad  = TrajectorySegment(observations=(np.zeros(4),), actions=(0,))

    def true_reward(obs: np.ndarray, a: int) -> float:
        return 2.0 if a == 1 else 0.0   # action 1 is genuinely better

    label = synthetic_oracle_label(s_good, s_bad, true_reward)
    assert label.mu == (1.0, 0.0)   # oracle prefers s_good (action 1)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: A2C / TRPO policy gradient implementations (§Method Optimizing the
#            Policy) — the paper uses standard RL algorithms as the policy
#            optimizer; implementing these requires actor-critic or trust region
#            machinery beyond the scope of this sketch
# uncovered: MuJoCo environment wrappers (§Experiments Simulated Robotics) —
#            the paper modifies MuJoCo tasks to hide reward signals and uses
#            domain-specific wrappers; reproducing requires a MuJoCo license
#            and environment-specific engineering
# uncovered: full ablation study (§Experiments ablation) — the paper ablates
#            ensemble size, query selection strategy, and online vs. offline
#            feedback; each condition requires independent training runs
# uncovered: cooperative inverse RL connection (§Related Work) — the paper
#            notes RLHF fits the CIRL framework (two-player game to maximize
#            human reward); formalizing this equivalence requires CIRL theory
# uncovered: novel behavior experiments (§Experiments) — backflip and traffic-
#            following behaviors require 1 hour of human time; no automatic
#            evaluation is possible without human raters
