"""
Pathak, Agrawal, Efros & Darrell (2017) — "Curiosity-driven Exploration by Self-supervised Prediction"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import NamedTuple


# ── Core Problem ──────────────────────────────────────────────────────────────
# Paper §1: prediction error in *raw pixel space* is a bad curiosity signal because:
# 1. Hard to predict pixels directly
# 2. Stochastic / irrelevant parts of the environment (TV noise, leaf motion)
#    generate permanently high error → agent gets stuck ("noisy TV problem")
# Key insight: predict only in a feature space where only agent-controllable
# factors are represented.

# ── Three Categories of Environmental Variation ───────────────────────────────
# Paper §2 "Prediction error as curiosity reward":
# (1) Things the agent can control → should be modeled
# (2) Things the agent can't control but that affect it → should be modeled
# (3) Things outside agent control with no effect on agent → should be IGNORED

class VariationSource:
    AGENT_CONTROLLED   = "agent_controlled"    # (1): agent's actions
    EXTERNAL_RELEVANT  = "external_relevant"   # (2): other agents, moving objects
    EXTERNAL_IRRELEVANT = "external_irrelevant" # (3): TV noise, leaves, shadows


# ── Intrinsic Curiosity Module (ICM) ─────────────────────────────────────────
# Paper §2.2, Fig. 2: ICM has two sub-modules.
# Inverse model g: (φ(s_t), φ(s_{t+1})) → â_t   (predict action from state pair)
# Forward model f: (φ(s_t), a_t)        → φ̂(s_{t+1})  (predict next feature from current)
# Feature encoder φ: s_t → φ(s_t) ∈ R^288 (4 conv layers)

class ObsVector(NamedTuple):
    """Raw observation s_t (e.g., stacked grayscale frames 42×42)."""
    frames: tuple[float, ...]   # flattened pixel values; 4 stacked frames in paper


class FeatureVector(NamedTuple):
    """Learned feature embedding φ(s_t); dimensionality 288 in paper (§2.2)."""
    values: tuple[float, ...]


@dataclass
class InverseDynamicsModel:
    """
    Inverse model g (paper §2.2):
    g(φ(s_t), φ(s_{t+1})) = â_t ∈ {a_1, ..., a_k}
    Trained with cross-entropy loss on (s_t, a_t, s_{t+1}) tuples.
    Because g only needs to predict the *action*, it learns features that
    capture only the agent-controllable aspects of the state.
    """

    def encode(self, obs: ObsVector) -> FeatureVector:
        """φ(s_t): encode raw observation into feature space (paper eq. 1-ish)."""
        # 4 conv layers, each: 32 filters, 3×3 kernel, stride 2, padding 1, ELU
        # Stub: identity-like mapping
        return FeatureVector(values=obs.frames[:288])

    def predict_action(
        self,
        phi_t:    FeatureVector,
        phi_t1:   FeatureVector,
        n_actions: int,
    ) -> list[float]:
        """
        â_t: probability over actions given consecutive feature states (paper §2.2).
        Output: softmax over n_actions (multinomial cross-entropy training).
        """
        # Stub: uniform distribution
        return [1.0 / n_actions] * n_actions

    def loss_inverse(
        self,
        predicted_action_probs: list[float],
        actual_action:          int,
    ) -> float:
        """L_I: cross-entropy loss for inverse dynamics training (paper §2.2)."""
        import math
        p = predicted_action_probs[actual_action]
        return -math.log(max(p, 1e-9))


@dataclass
class ForwardDynamicsModel:
    """
    Forward model f (paper §2.2):
    f(φ(s_t), a_t) = φ̂(s_{t+1}) — predict next feature state.
    Trained to minimize L_F = ||φ̂(s_{t+1}) - φ(s_{t+1})||^2_2.
    """

    def predict_next_feature(
        self,
        phi_t:  FeatureVector,
        action: int,
    ) -> FeatureVector:
        """
        φ̂(s_{t+1}): predicted feature embedding of next state (paper §2.2).
        Two FC layers (256, 288 units) in paper implementation.
        """
        # Stub: return slightly modified feature (real impl uses learned weights)
        shifted = tuple(v + action * 0.01 for v in phi_t.values)
        return FeatureVector(values=shifted)

    def loss_forward(
        self,
        predicted: FeatureVector,
        actual:    FeatureVector,
    ) -> float:
        """L_F = ||φ̂(s_{t+1}) - φ(s_{t+1})||^2_2 (paper §2.2 eq. 4)."""
        return sum((p - a) ** 2 for p, a in zip(predicted.values, actual.values))


# ── Intrinsic Reward Signal ────────────────────────────────────────────────────
# Paper §2.2: r^i_t = (η/2) * ||φ̂(s_{t+1}) - φ(s_{t+1})||^2
# where η is a scaling factor.
# Key: reward is computed in φ-space, not pixel space.
# Uncontrollable / stochastic factors are absent from φ → no noisy-TV trap.

def intrinsic_curiosity_reward(
    predicted_feature: FeatureVector,
    actual_feature:    FeatureVector,
    eta:               float = 1.0,   # η: scaling factor (paper §2.2)
) -> float:
    """
    r^i_t: curiosity reward = forward prediction error in feature space (paper §2.2 eq. 5).
    High in areas the agent cannot yet predict → drives exploration of novel / learnable regions.
    """
    error = sum((p - a) ** 2 for p, a in zip(predicted_feature.values, actual_feature.values))
    return eta / 2.0 * error


# ── Combined Training Objective ────────────────────────────────────────────────
# Paper §2.2 eq. 7: minimize over (θ_P, θ_I, θ_F):
# min [–λ E[Σ r_t] + (1-β) L_I + β L_F]
# β weighs inverse vs. forward; λ weighs policy gradient vs. intrinsic reward learning.

@dataclass
class ICMTrainingConfig:
    """Hyperparameters for the combined ICM objective (paper §2.2 eq. 7)."""
    beta:    float = 0.2    # weight on forward model loss vs. inverse model loss
    lam:     float = 0.1    # λ: weight of policy gradient vs. intrinsic reward learning
    eta:     float = 1.0    # scaling factor for curiosity reward magnitude
    lr:      float = 1e-3   # Adam learning rate (paper §2.2)

    def combined_loss(
        self,
        policy_loss: float,    # –E[Σ r_t]: policy gradient loss (A3C)
        loss_inverse: float,   # L_I: inverse dynamics loss
        loss_forward: float,   # L_F: forward dynamics loss
    ) -> float:
        """
        Combined objective (paper §2.2 eq. 7).
        Note: policy_loss is negated because RL maximizes reward = minimizes negative reward.
        """
        return (-self.lam * (-policy_loss)            # policy gradient term
                + (1.0 - self.beta) * loss_inverse    # inverse model term
                + self.beta         * loss_forward)   # forward model term


# ── Total Reward ───────────────────────────────────────────────────────────────
# Paper §2: agent trained to maximize r_t = r^i_t + r^e_t
# r^e_t is usually 0 (paper tests mostly no-reward setting).

def total_reward(r_intrinsic: float, r_extrinsic: float = 0.0) -> float:
    """r_t = r^i_t + r^e_t: total reward for policy training (paper §2 eq. 1-ish)."""
    return r_intrinsic + r_extrinsic


# ── Full ICM Architecture ─────────────────────────────────────────────────────
# Paper §2.2, Fig. 2: the two sub-modules share the encoder φ.

@dataclass
class ICM:
    """
    Intrinsic Curiosity Module (ICM): the paper's central contribution (§2.2).
    Contains inverse model (for feature learning) and forward model (for curiosity).
    The encoder φ is trained only through the inverse model's gradient signal,
    ensuring features represent only agent-controllable state.
    """
    inverse_model: InverseDynamicsModel
    forward_model: ForwardDynamicsModel
    config:        ICMTrainingConfig

    def compute_intrinsic_reward(
        self,
        obs_t:  ObsVector,
        action: int,
        obs_t1: ObsVector,
    ) -> float:
        """
        Full ICM forward pass: encode states, predict next feature, compute reward (§2.2).
        """
        phi_t   = self.inverse_model.encode(obs_t)
        phi_t1  = self.inverse_model.encode(obs_t1)
        phi_hat = self.forward_model.predict_next_feature(phi_t, action)
        return intrinsic_curiosity_reward(phi_hat, phi_t1, self.config.eta)

    def training_losses(
        self,
        obs_t:   ObsVector,
        action:  int,
        obs_t1:  ObsVector,
        n_actions: int,
    ) -> tuple[float, float]:
        """Returns (L_I, L_F) for the combined training step (§2.2 eq. 7)."""
        phi_t  = self.inverse_model.encode(obs_t)
        phi_t1 = self.inverse_model.encode(obs_t1)

        # Inverse model: predict action
        action_probs = self.inverse_model.predict_action(phi_t, phi_t1, n_actions)
        l_i = self.inverse_model.loss_inverse(action_probs, action)

        # Forward model: predict next feature
        phi_hat = self.forward_model.predict_next_feature(phi_t, action)
        l_f = self.forward_model.loss_forward(phi_hat, phi_t1)

        return l_i, l_f


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_icm_reward_computation() -> None:
    # Novel state (high forward error) → high curiosity reward
    inv  = InverseDynamicsModel()
    fwd  = ForwardDynamicsModel()
    cfg  = ICMTrainingConfig(eta=1.0)
    icm  = ICM(inverse_model=inv, forward_model=fwd, config=cfg)
    obs_t  = ObsVector(frames=tuple([0.1] * 288))
    obs_t1 = ObsVector(frames=tuple([0.9] * 288))  # very different → high forward error
    reward = icm.compute_intrinsic_reward(obs_t, action=0, obs_t1=obs_t1)
    assert reward > 0.0


def test_example_combined_loss() -> None:
    # Combined objective balances policy gradient, inverse, and forward losses
    cfg = ICMTrainingConfig(beta=0.2, lam=0.1)
    loss = cfg.combined_loss(policy_loss=1.0, loss_inverse=0.5, loss_forward=0.8)
    # Forward gets weight beta=0.2, inverse gets (1-beta)=0.8, policy gets lam=0.1
    expected = -0.1 * (-1.0) + 0.8 * 0.5 + 0.2 * 0.8
    assert abs(loss - expected) < 1e-9


def test_example_intrinsic_reward_in_feature_space() -> None:
    # In feature space, stochastic irrelevant changes do NOT inflate reward
    # because φ encodes only agent-controllable factors
    phi_predicted = FeatureVector(values=(0.0,) * 50)
    phi_actual    = FeatureVector(values=(0.0,) * 50)   # φ ignores TV noise → match
    reward = intrinsic_curiosity_reward(phi_predicted, phi_actual, eta=1.0)
    assert reward == 0.0   # no prediction error → no spurious curiosity


def test_example_policy_and_icm_total_reward() -> None:
    # Agent maximizes r^i + r^e; in no-extrinsic-reward setting, only curiosity drives training
    r_int = 0.75
    r_ext = 0.0   # paper: mostly zero during training
    r_total = total_reward(r_intrinsic=r_int, r_extrinsic=r_ext)
    assert r_total == 0.75


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: A3C training protocol — policy learning algorithm; orthogonal to ICM
# uncovered: VizDoom environment details — 3D navigation map with 9 rooms; the
#            experimental setup validates the mechanism but adds no new concepts
# uncovered: Super Mario Bros generalization experiments — shows transfer across
#            levels; validates that φ captures structure, not level-specific details
# uncovered: action repeat scheduling — 4× in VizDoom, 6× in Mario; engineering choice
# uncovered: LSTM value/policy heads — architecture for temporal dependency modeling;
#            not ICM's contribution
