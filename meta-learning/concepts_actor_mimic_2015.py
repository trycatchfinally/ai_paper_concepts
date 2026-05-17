"""
Parisotto, Ba, Salakhutdinov (2015) — "Actor-Mimic: Deep Multitask and Transfer Reinforcement Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any, Callable
import numpy as np


# ── MDP and Q-learning background ─────────────────────────────────────────────
# §2: standard MDP tuple (S, A, T, R, γ); DQN parameterizes Q(s,a) with a deep CNN
# Q-learning loss over replay memory D: L = E_{(s,a,r,s')~D}[(r + γ max_a' Q(s',a') - Q(s,a))^2]

@dataclass
class Transition:
    state:      np.ndarray   # raw pixel frame (84×84×4 in DQN)
    action:     int
    reward:     float
    next_state: np.ndarray

@dataclass
class ReplayMemory:
    capacity: int
    buffer:   list[Transition] = field(default_factory=list)

    def push(self, t: Transition) -> None:
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(t)

    def sample(self, batch_size: int) -> list[Transition]:
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in idx]


# ── Expert DQN (teacher) and AMN (student) ───────────────────────────────────
# §3: N expert DQN networks {E_1, …, E_N}, each specialized in source game G_i.
# Actor-Mimic Network (AMN) is the single student policy trained across all games.

PolicyFn   = Callable[[np.ndarray], np.ndarray]  # state → action probability vector
QValueFn   = Callable[[np.ndarray], np.ndarray]  # state → Q-value vector
FeatureFn  = Callable[[np.ndarray], np.ndarray]  # state → hidden activations

@dataclass
class ExpertDQN:
    game_id:        int         # which source game G_i this expert specializes in
    action_space:   list[int]   # subset of the 18 Atari actions valid for this game
    get_q_values:   QValueFn    # stub: returns Q(s, a) for all a
    get_features:   FeatureFn   # stub: returns pre-output hidden layer h_{E_i}(s)


@dataclass
class ActorMimicNetwork:
    """AMN: single student policy network trained to mimic N experts simultaneously.
    §3: same architecture as a DQN but with 18-unit output (full Atari action set).
    Per-game invalid actions are masked before the softmax during training and testing.
    """
    get_q_values:  QValueFn   # stub: AMN Q-values for all 18 actions
    get_features:  FeatureFn  # stub: AMN pre-output hidden layer h_{AMN}(s)


# ── Boltzmann / softmax temperature transformation ───────────────────────────
# §3 §3.1: expert DQN is converted to a policy by a Boltzmann distribution.
# π_E_i(a|s) = exp(Q_{E_i}(s,a) / τ) / Σ_a' exp(Q_{E_i}(s,a') / τ)
# Temperature τ controls "hardness"; τ=1 used in all AMN experiments (App. A).

def boltzmann_policy(q_values: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert Q-values to a stochastic policy via softmax at given temperature (§3.1)."""
    scaled   = q_values / temperature
    shifted  = scaled - np.max(scaled)          # numerical stability
    exp_vals = np.exp(shifted)
    result: np.ndarray[Any, np.dtype[Any]] = exp_vals / exp_vals.sum()
    return result


def mask_and_renormalize(probs: np.ndarray, valid_actions: list[int]) -> np.ndarray:
    """Restrict a full 18-action distribution to the game's valid action subset (App. A)."""
    masked          = np.zeros_like(probs)
    masked[valid_actions] = probs[valid_actions]
    total = masked.sum()
    return masked / total if total > 0 else masked


# ── Policy regression objective ───────────────────────────────────────────────
# §3.1: primary loss — cross-entropy between expert policy and AMN policy.
# L_policy(θ) = Σ_a π_{E_i}(a|s) log π_{AMN}(a|s; θ)
# Stable because expert outputs are bounded in [0,1] (unlike raw Q-values).
# Paper shows linear-AMN convergence theorems (§4) under this objective.

def policy_regression_loss(
    expert_probs: np.ndarray,   # π_{E_i}(a|s) — Boltzmann-transformed expert Q-values
    amn_probs:    np.ndarray,   # π_{AMN}(a|s; θ)
    eps:          float = 1e-8,
) -> float:
    """Cross-entropy between expert policy and AMN policy (§3.1 Eq. 2)."""
    return -float(np.sum(expert_probs * np.log(amn_probs + eps)))


# ── Feature regression objective ──────────────────────────────────────────────
# §3.2: secondary loss — learn a mapping f_i that predicts expert hidden features
# from AMN hidden features.  Encourages shared intermediate representations.
# L_feat_i(θ, θ_{f_i}) = ||f_i(h_{AMN}(s)) - h_{E_i}(s)||^2
# β controls relative weight; β=0.01 in transfer experiments (App. A).

@dataclass
class FeatureRegressionNetwork:
    """Linear or MLP mapping from AMN feature space to expert i's feature space (§3.2)."""
    game_id: int               # which expert's features this network predicts
    # f_i: h_AMN → h_{E_i}; can handle different feature dimensions


def feature_regression_loss(
    amn_features:    np.ndarray,     # h_{AMN}(s)
    expert_features: np.ndarray,     # h_{E_i}(s)
    project_fn:      Callable[[np.ndarray], np.ndarray],  # f_i linear projection stub
) -> float:
    """Squared L2 loss between projected AMN features and expert features (§3.2 Eq. 3)."""
    predicted = project_fn(amn_features)
    return float(np.sum((predicted - expert_features) ** 2))


# ── Combined Actor-Mimic objective ────────────────────────────────────────────
# §3.3: L_{AM} = L_policy + β * L_feat
# Intuition: policy term = teacher tells student *what* to do;
#            feature term = teacher tells student *why* (mimic internal reasoning).

@dataclass
class AMNObjective:
    beta: float = 0.01   # weighting of feature regression vs. policy regression (§3.3)

    def compute(
        self,
        policy_loss: float,
        feature_loss: float,
    ) -> float:
        """Combined Actor-Mimic loss (§3.3 Eq. 4)."""
        return policy_loss + self.beta * feature_loss


# ── Transfer via pretraining ──────────────────────────────────────────────────
# §3.4: after multitask training, AMN weights initialize a DQN on the target task.
# The final softmax layer is removed; remaining weights are the pretrained features.
# AMN-policy: trained with policy regression only.
# AMN-feature: trained with both objectives.

@dataclass
class TransferConfig:
    source_games:     list[int]   # indices of source games used for pretraining
    target_game:      int         # new task to fine-tune on
    amn_variant:      str         # "policy" | "feature" — which AMN objective was used
    pretrain_frames:  int = 4_000_000   # 4M frames per source game (App. C)


def initialize_dqn_from_amn(
    amn: ActorMimicNetwork,
    target_action_space: list[int],
) -> dict[str, object]:
    """
    Build a DQN for the target task initialized from the AMN's pretrained weights (§3.4).
    In practice: strip the 18-unit output layer; add a fresh output matching target actions.
    Returns a stub config dict.
    """
    return {
        "pretrained_backbone": amn,
        "output_size":          len(target_action_space),
        "action_space":         target_action_space,
    }


# ── ε-greedy exploration ──────────────────────────────────────────────────────
# App. A: AMN uses ε=0.1 constant throughout training (annealing gave no benefit).
# Actions are sampled from the AMN (not the expert) during data collection.

def epsilon_greedy(q_values: np.ndarray, epsilon: float = 0.1) -> int:
    """Select action ε-greedily from AMN Q-values (App. A)."""
    if np.random.random() < epsilon:
        return int(np.random.randint(len(q_values)))
    return int(np.argmax(q_values))


# ── Convergence result (sketch) ───────────────────────────────────────────────
# §4 Theorem: under irreducible/aperiodic MDP and Lipschitz-continuous Γ operator,
# the iterative policy update sequence converges almost surely to a unique (π*, θ*).
# Proof strategy: contraction mapping on the space of policies (Appendix §4 proof).
# Proposition: cost-to-go grows linearly in T when sampling from AMN (not expert),
# vs. quadratic growth when sampling from the expert alone.

@dataclass
class ConvergenceSketch:
    """Placeholder capturing the key conditions for Theorem 1 (§4)."""
    mdp_irreducible:    bool   # Markov chain is irreducible and aperiodic for any π
    gamma_lipschitz:    bool   # Γ: ε-greedy policy operator is Lipschitz with constant c_ε
    lambda_l2_reg:      float  # L2 regularization coefficient λ (needed for Lemma 1)
    # Result: sequence {π^1, π^2, ...} converges to unique π* almost surely


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_boltzmann_policy() -> None:
    # §3.1: convert DQN Q-values to a stochastic policy via Boltzmann distribution
    q_vals = np.array([1.5, 0.3, -0.2, 2.1, 0.0])
    probs  = boltzmann_policy(q_vals, temperature=1.0)
    assert abs(probs.sum() - 1.0) < 1e-6
    # higher Q-value → higher probability
    assert probs[3] > probs[0] > probs[1] > probs[2]


def test_example_action_masking() -> None:
    # App. A: AMN has 18 outputs, but only a game-specific subset is valid
    q_vals = np.random.randn(18)
    probs  = boltzmann_policy(q_vals)
    valid  = [0, 1, 3, 4]   # e.g. Pong uses 4 actions
    masked = mask_and_renormalize(probs, valid)
    # only valid actions have nonzero probability
    for i in range(18):
        if i not in valid:
            assert masked[i] == 0.0
    assert abs(masked.sum() - 1.0) < 1e-6


def test_example_policy_regression_loss() -> None:
    # §3.1: cross-entropy between expert softmax policy and AMN softmax policy
    expert_probs = np.array([0.7, 0.2, 0.1])
    amn_probs    = np.array([0.5, 0.3, 0.2])
    loss         = policy_regression_loss(expert_probs, amn_probs)
    # loss should be positive
    assert loss > 0.0
    # perfect match → minimum loss
    perfect_loss = policy_regression_loss(expert_probs, expert_probs)
    assert perfect_loss <= loss


def test_example_combined_objective() -> None:
    # §3.3: combine policy and feature regression losses with β weighting
    obj          = AMNObjective(beta=0.01)
    policy_loss  = 0.45
    feature_loss = 10.0
    total        = obj.compute(policy_loss, feature_loss)
    assert abs(total - (0.45 + 0.01 * 10.0)) < 1e-9


def test_example_transfer_initialization() -> None:
    # §3.4: pretrained AMN weights become the initialization for a target-task DQN
    amn    = ActorMimicNetwork(
        get_q_values=lambda s: np.zeros(18),
        get_features=lambda s: np.zeros(512),
    )
    config = initialize_dqn_from_amn(amn, target_action_space=[0, 1, 2, 3, 4, 5])
    assert config["output_size"] == 6
    assert config["pretrained_backbone"] is amn


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Lemma 1–3 and full Theorem 1 proof (§4 + Appendix) — contraction
#            mapping argument on policy space; math-heavy, no additional code insight
# uncovered: Proposition (§4.3 performance guarantee) — linear vs. quadratic
#            cost-to-go bound; a bound statement, not a structure to model
# uncovered: multitask DQN baselines (MDQN, MCDQN) (App. B) — simple architectural
#            variants, no new concepts beyond standard DQN
# uncovered: convolutional architecture details (8x8x4x32-4 → … → 512 FC) (App. D)
#            — engineering choices, not conceptual contributions
