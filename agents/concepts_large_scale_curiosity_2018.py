"""
Burda, Edwards, Pathak et al. (2018) — "Large-Scale Study of Curiosity-Driven Learning"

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


# ── Core Contribution ─────────────────────────────────────────────────────────
# Paper §1: first large-scale study of *purely* curiosity-driven learning across
# 54 standard environments (48 Atari games + Mario + Roboschool + Unity mazes)
# without *any* extrinsic rewards.
# Three systematic findings:
# (a) Surprisingly good performance — curiosity often aligns with extrinsic reward
# (b) Random features are sufficient for many benchmarks (but learned features generalize better)
# (c) Prediction-based rewards fail in stochastic setups (agent-as-source-of-stochasticity)

# ── Dynamics-Based Curiosity Formulation ─────────────────────────────────────
# Paper §2: use forward-dynamics prediction error as intrinsic reward.
# r_t = -log p(φ(x_{t+1}) | x_t, a_t) = ||f(x_t, a_t) - φ(x_{t+1})||^2_2 (Gaussian)
# where φ is an observation embedding and f is a learned dynamics model.

class ObsEmbedding:
    """φ(x): embedding network applied to observations (paper §2)."""

    def embed(self, obs: list[float]) -> list[float]:
        raise NotImplementedError


class ForwardDynamicsNet:
    """f(x_t, a_t): learned forward model predicting φ(x_{t+1}) (paper §2)."""

    def predict(self, embedded_obs: list[float], action: int) -> list[float]:
        raise NotImplementedError


def surprisal_reward(
    embedded_obs_t1:  list[float],   # φ(x_{t+1}): actual next embedding
    predicted_t1:     list[float],   # f(x_t, a_t): predicted next embedding
) -> float:
    """
    r_t = ||f(x_t, a_t) - φ(x_{t+1})||^2_2: prediction error as curiosity reward (§2).
    Called 'surprisal' in paper (negative log-likelihood under fixed-variance Gaussian).
    High in unexplored / complex-dynamics areas; decreases as agent sees more of a region.
    """
    return sum((p - a) ** 2 for p, a in zip(predicted_t1, embedded_obs_t1))


# ── Feature Space Taxonomy ─────────────────────────────────────────────────────
# Paper §2.1, Table 1: systematic comparison of four feature spaces.
# Three desired properties: compact, sufficient, stationary.

class FeatureSpaceKind(str, Enum):
    PIXELS          = "pixels"           # φ(x) = x (no compression)
    RANDOM_FEATURES = "random_features"  # fixed random CNN (paper key finding)
    VAE             = "vae"              # variational autoencoder latent mean
    INVERSE_DYNAMICS = "inverse_dynamics" # learned from predicting actions (ICM-style)


@dataclass
class FeatureSpaceProperties:
    """
    Summary of properties for each embedding type (paper §2.1 Table 1).
    compact    = lower-dimensional than raw obs
    sufficient = retains all relevant information
    stationary = distribution does not change during training
    """
    kind:       FeatureSpaceKind
    compact:    bool
    sufficient: bool
    stationary: bool

    @classmethod
    def for_pixels(cls) -> FeatureSpaceProperties:
        # Pixels: sufficient (no info lost) and stationary (no learning), not compact
        return cls(FeatureSpaceKind.PIXELS, compact=False, sufficient=True,  stationary=True)

    @classmethod
    def for_random(cls) -> FeatureSpaceProperties:
        # Random features: compact (lower dim), stationary (fixed weights), may not be sufficient
        return cls(FeatureSpaceKind.RANDOM_FEATURES, compact=True, sufficient=False, stationary=True)

    @classmethod
    def for_vae(cls) -> FeatureSpaceProperties:
        # VAE: compact, approximately sufficient, but non-stationary (training changes features)
        return cls(FeatureSpaceKind.VAE, compact=True, sufficient=True, stationary=False)

    @classmethod
    def for_inverse_dynamics(cls) -> FeatureSpaceProperties:
        # IDF: compact, sufficient for action-relevant info, non-stationary
        return cls(FeatureSpaceKind.INVERSE_DYNAMICS, compact=True, sufficient=False, stationary=False)


# ── Key Finding: Random Features Suffice for Many Games ──────────────────────
# Paper §2.1, §3: random features perform comparably to learned features on
# most Atari benchmarks, suggesting many popular RL games are not as visually
# sophisticated as commonly thought.
# Exception: learned features (IDF/VAE) generalize better across Mario levels.

def random_feature_sufficiency_note() -> str:
    """
    Interpretation of paper finding §3:
    If a randomly-initialized CNN can produce features useful for curiosity,
    then the visual diversity that drives exploration does not depend on semantics
    learned from the data — simple random projections capture enough structure.
    Implication: many Atari benchmarks may be solvable by structural novelty alone.
    """
    return (
        "Random features sufficient for Atari because games have stereotyped visual patterns. "
        "Mario level generalization requires semantic features (IDF), not just pixel novelty."
    )


# ── Training Stability Choices ─────────────────────────────────────────────────
# Paper §2.2: five practical choices for stable pure-curiosity training.

@dataclass
class CuriosityTrainingConfig:
    """
    Engineering choices for stable large-scale curiosity-driven training (paper §2.2).
    """
    policy_algo:          str   = "PPO"    # robust baseline; little hyperparameter tuning
    reward_normalization: bool  = True     # divide rewards by running std of discounted returns
    advantage_norm:       bool  = True     # normalize advantages to mean=0, std=1 in batch
    obs_norm_steps:       int   = 10_000  # steps of random agent to compute obs statistics
    n_parallel_envs:      int   = 128     # stability greatly increases with more parallel actors
    batch_norm_features:  bool  = True    # batch-normalize feature embedding for reward scale consistency


@dataclass
class RunningStats:
    """Running mean and variance for reward / observation normalization (paper §2.2)."""
    mean: float = 0.0
    var:  float = 1.0
    n:    int   = 0

    def update(self, x: float) -> None:
        self.n   += 1
        delta     = x - self.mean
        self.mean += delta / self.n
        delta2    = x - self.mean
        self.var   = (self.var * (self.n - 1) + delta * delta2) / self.n

    def normalize(self, x: float) -> float:
        return (x - self.mean) / math.sqrt(self.var + 1e-8)


def normalized_curiosity_reward(raw_reward: float, return_stats: RunningStats) -> float:
    """
    Intrinsic reward normalized by running std of discounted returns (paper §2.2).
    Prevents value function divergence when the agent moves into novel regions.
    """
    return_stats.update(raw_reward)
    std = math.sqrt(return_stats.var + 1e-8)
    return raw_reward / std


# ── Non-Episodic Setting ("Death is not the End") ─────────────────────────────
# Paper §2.2: remove episode-done signal for intrinsic-reward-only agents.
# If done is used: agent learns to maximize episode length → inflated scores on some games.
# Without done: agent avoids dying as emergent behavior (dying → familiar → low reward).

def non_episodic_return(
    rewards:     list[float],
    gamma:       float,
) -> list[float]:
    """
    Compute discounted return without resetting at episode boundaries (paper §2.2).
    Called 'infinite horizon' setting; death is treated as any other transition.
    """
    G       = 0.0
    returns: list[float] = []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns


# ── Limitation: Agent-as-Source-of-Stochasticity ─────────────────────────────
# Paper §3 (limitations): if the agent itself causes stochasticity (e.g., via a
# button that changes random parts of the environment), it can reward itself without
# making real progress.
# Named "agent-as-source-of-stochasticity" problem (distinct from noisy-TV which is
# pure environmental stochasticity).
# Demonstrated empirically on a Unity maze with an agent-controlled TV.

def agent_stochasticity_scenario() -> str:
    """
    Paper §3 limitation scenario:
    Agent controls a button → button changes randomly-rendered output.
    Forward model cannot predict the output → high surprisal permanently.
    Agent exploits this: press button repeatedly to maximize curiosity reward
    without exploring the rest of the maze.
    """
    return (
        "Agent-as-stochasticity: agent controls a source of environmental randomness. "
        "Prediction error stays high regardless of genuine exploration progress. "
        "Mitigation: use features that ignore agent-uncontrollable variation (cf. ICM)."
    )


# ── Alignment Finding ─────────────────────────────────────────────────────────
# Paper §3: surprisingly high alignment between curiosity objective and extrinsic game rewards.
# On many Atari games, pure curiosity achieves a significant fraction of the score
# that a reward-driven agent achieves — without any reward signal.
# Interpretation: game designers made games that reward exploration → curiosity and
# score are naturally correlated.

@dataclass
class AlignmentMeasure:
    """
    Measures alignment between curiosity performance and extrinsic-reward performance (§3).
    High alignment = game designed so that curiosity naturally leads to reward-earning states.
    """
    game:               str
    curiosity_score:    float   # score achieved by pure-curiosity agent
    extrinsic_score:    float   # score achieved by reward-driven agent (baseline)

    def alignment_ratio(self) -> float:
        """Fraction of extrinsic score achieved by curiosity alone."""
        if self.extrinsic_score == 0.0:
            return 0.0
        return self.curiosity_score / self.extrinsic_score


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_feature_space_properties() -> None:
    # Table 1: characterize each feature space type
    pixel_props  = FeatureSpaceProperties.for_pixels()
    random_props = FeatureSpaceProperties.for_random()
    vae_props    = FeatureSpaceProperties.for_vae()
    idf_props    = FeatureSpaceProperties.for_inverse_dynamics()

    assert pixel_props.stationary and pixel_props.sufficient  # stable but high-dim
    assert random_props.stationary and not random_props.sufficient  # stable, may miss info
    assert not vae_props.stationary   # features shift as VAE trains


def test_example_reward_normalization() -> None:
    # Normalizing by running std prevents value function divergence
    stats  = RunningStats()
    rewards = [1.0, 0.5, 2.0, 0.1, 3.0]
    for r in rewards:
        normalized = normalized_curiosity_reward(r, stats)
        assert not math.isnan(normalized)   # stable, never NaN


def test_example_non_episodic_vs_episodic() -> None:
    # Non-episodic returns are higher because they accumulate across episode boundaries
    rewards = [0.1, 0.1, 0.1, 0.1]
    non_ep  = non_episodic_return(rewards, gamma=0.99)
    # All four rewards contribute; sum ≈ 0.1 * (1 + 0.99 + 0.99^2 + 0.99^3) ≈ 0.394
    assert abs(non_ep[0] - sum(0.1 * 0.99 ** i for i in range(4))) < 0.01


def test_example_alignment_ratio() -> None:
    # Paper finding: many games have >50% alignment
    pong = AlignmentMeasure(game="Pong", curiosity_score=4.0, extrinsic_score=10.0)
    assert pong.alignment_ratio() == 0.4


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: VAE architecture and ELBO training — orthogonal to curiosity mechanism;
#            used only as one candidate embedding method
# uncovered: Roboschool experiments (Ant, Juggling) — validates curiosity in
#            continuous control; mechanism is identical to Atari version
# uncovered: multi-player Pong — shows curiosity can produce emergent competitive
#            behavior; interesting result but no new concepts
# uncovered: per-game ablation results — 48 Atari games × 4 feature types;
#            summary captured in the alignment and random-feature findings above
# uncovered: Unity maze architecture details — 3D navigation; same curiosity
#            formula, different visual complexity
