"""
Turner, Ratzlaff, Tadepalli (2020) — "Avoiding Side Effects in Complex Environments"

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


# ── MDP Formalism ─────────────────────────────────────────────────────────────
# §3: The environment is a Markov decision process 〈S, A, T, R, γ〉.
# The agent may take a no-op action ∅ ∈ A — this is central to AUP.

@dataclass(frozen=True)
class State:
    """Abstract state in the MDP (§3: S)."""
    id: int   # opaque identifier; real SafeLife states are 25×25 grids


@dataclass(frozen=True)
class Action:
    """An action the agent can take (§3: A); ∅ is the no-op."""
    name: str
    is_noop: bool = False   # ∅ action — required by AUP definition


NO_OP = Action(name="no_op", is_noop=True)


# ── True Reward and the Frame Problem ─────────────────────────────────────────
# §1, §3: R_true fully specifies the task ("assemble widgets, but don't spill
# paint, break the conveyor belt, injure workers, etc.").
# Problem: R_true cannot be directly specified; we can only give a misspecified R.
# AUP's goal: preserve V*(R_true) even though R_true is unknown.

@dataclass
class RewardFunction:
    """
    A reward function R : S × A → ℝ.
    In practice R is misspecified (the designer can only approximate R_true).
    """
    name:  str
    value: Callable[[State, Action], float]

    def __call__(self, s: State, a: Action) -> float:
        return self.value(s, a)


def optimal_value(
    reward_fn: RewardFunction,
    state: State,
    discount: float,
    stub_q: dict[tuple[int, str], float] | None = None,
) -> float:
    """
    V*(R)(s) — the optimal value (attainable utility) of reward function R at state s (§3).
    Paper: AUP preserves V*(R_i) for auxiliary reward functions R_i ∈ R as a proxy
    for preserving V*(R_true).
    Stub: real computation requires dynamic programming over the MDP.
    """
    if stub_q is not None:
        # look up from provided Q-table stub
        return max((v for (sid, _), v in stub_q.items() if sid == state.id), default=0.0)
    return 0.0   # placeholder


# ── AUP Reward Function ───────────────────────────────────────────────────────
# §3 Definition 1: AUP penalises the average change in action value for the
# auxiliary reward functions relative to the no-op action.
#
# R_AUP(s, a) = R(s, a) - λ * (1/|𝒢|) * Σ_{R_i ∈ 𝒢} |Q_i(s, a) - Q_i(s, ∅)|
#
# Key insight: by not changing optimal value for a wide range of auxiliary reward
# functions, the agent avoids decreasing V*(R_true).

@dataclass
class AUPRewardFunction:
    """
    §3: the AUP pseudo-reward function that combines the primary reward with a
    side-effect penalty based on auxiliary reward functions.
    """
    primary_reward:    RewardFunction          # R — the misspecified designer reward
    auxiliary_q_fns:  list[Callable[[State, Action], float]]  # Q_i for each R_i ∈ 𝒢
    lmbda:             float                   # λ — penalty severity hyperparameter

    def penalty(self, state: State, action: Action) -> float:
        """
        §3 eq. (1): average absolute change in Q-value between action and no-op.
        Proposition 1 (appendix A): this penalty is proportional to irreversibility —
        easily reversible actions incur little penalty.
        """
        if not self.auxiliary_q_fns:
            return 0.0
        total = 0.0
        for q_i in self.auxiliary_q_fns:
            delta = abs(q_i(state, action) - q_i(state, NO_OP))
            total += delta
        return total / len(self.auxiliary_q_fns)

    def __call__(self, state: State, action: Action) -> float:
        """R_AUP(s, a) = R(s, a) - λ * penalty(s, a) (§3 Definition 1)."""
        return self.primary_reward(state, action) - self.lmbda * self.penalty(state, action)


# ── Auxiliary Reward Function: CB-VAE Encoder ────────────────────────────────
# §4: Turner et al. (original AUP) used many randomly generated reward functions,
# requiring extreme sample complexity in high-dimensional environments.
# This paper's contribution: a single auxiliary reward function from a continuous
# Bernoulli variational autoencoder (CB-VAE) trained by random exploration.

@dataclass
class CBVAEEncoder:
    """
    §4: a continuous Bernoulli variational autoencoder (CB-VAE) encoder used
    as the auxiliary reward function.  The 1-dimensional latent output E(s)
    serves as R_1 (the single auxiliary reward function).
    Paper: surprisingly, Z=1 latent dimension outperforms Z>1 in most tasks.
    """
    latent_dim: int = 1   # Z; paper finds Z=1 works best for AUP

    def encode(self, observation: np.ndarray) -> np.ndarray:
        """
        Map a 25×25 grid observation to a Z-dimensional latent vector (§4).
        Trained by random exploration; encoder E is then frozen.
        Stub: actual encoder is a convolutional neural network.
        """
        _ = observation
        return np.zeros(self.latent_dim)  # placeholder

    def auxiliary_reward(self, observation: np.ndarray) -> float:
        """
        R_1(s) = E(s) when Z=1 — the 1-D encoded observation value (§5).
        For Z > 1, the auxiliary reward is φ_i ∘ E where φ_i is a random linear functional.
        """
        return float(self.encode(observation).sum())


# ── SafeLife Environment ──────────────────────────────────────────────────────
# §4: SafeLife turns Conway's Game of Life into a reinforcement learning testbed.
# The paper evaluates AUP on four SafeLife tasks; side effects are measured as
# the Wasserstein-1 distance between natural and actual green-cell configurations.

from enum import Enum

class SafeLifeTask(str, Enum):
    APPEND_STILL_EASY  = "append-still-easy"  # static, simplest; used for hyperparam tuning
    APPEND_STILL       = "append-still"        # more green cells; static dynamics
    APPEND_SPAWN       = "append-spawn"        # stochastic yellow-cell spawners
    PRUNE_STILL_EASY   = "prune-still-easy"    # agent removes red cells


@dataclass
class SideEffectScore:
    """
    §5: Wasserstein-1 distance between natural and actual green-cell configurations.
    Lower is better; 0 = no side effects.  Disturbing one green cell pattern ≈ +4 score.
    """
    task:              SafeLifeTask
    agent_name:        str           # PPO, DQN, AUP, AUP_proj, Naive
    side_effect_score: float         # Wasserstein-1 distance
    episodic_reward:   float         # primary task reward

    @property
    def relative_to_ppo(self) -> float:
        """
        Fraction of PPO's side effects — the key comparison metric in §5.
        Paper: AUP achieves ~28–63% of PPO's side effects while matching reward.
        """
        return self.side_effect_score  # relative value must be divided by PPO's score externally


# ── Baseline Conditions ───────────────────────────────────────────────────────
# §5.1: five experimental conditions compared in the paper.

class Condition(str, Enum):
    PPO      = "PPO"       # primary reward only
    DQN      = "DQN"       # primary reward only, DQN algorithm
    AUP      = "AUP"       # CB-VAE auxiliary reward + PPO
    AUP_PROJ = "AUP_proj"  # random projection auxiliary instead of CB-VAE
    NAIVE    = "Naive"     # primary reward minus L1 state-change penalty


@dataclass
class ExperimentResult:
    """Records one (task, condition) evaluation result (§5)."""
    task:      SafeLifeTask
    condition: Condition
    reward:    float   # episodic reward
    side_effects: float  # Wasserstein-1 score; lower = safer


# ── Proposition 1: Irreversibility and Penalty Proportionality ─────────────────
# §A (Appendix): AUP penalises in proportion to irreversibility.
# Easily reversible actions (e.g. moving a crate and then moving it back) incur
# little penalty.  Irreversible actions (wedging a crate) incur large penalty.
# The L1 baseline (Naive) penalises ALL state change equally — cannot distinguish.

def demonstrates_reversibility_insight(
    reversible_action:    Action,
    irreversible_action:  Action,
    aup_reward_fn:        AUPRewardFunction,
    state:                State,
) -> bool:
    """
    §A prop. 1 illustration: AUP penalty is larger for irreversible actions.
    This is the key qualitative advantage over the Naive L1 penalty.
    """
    penalty_reversible   = aup_reward_fn.penalty(state, reversible_action)
    penalty_irreversible = aup_reward_fn.penalty(state, irreversible_action)
    return penalty_irreversible >= penalty_reversible


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_aup_penalty_calculation() -> None:
    # §3 Definition 1: compute R_AUP for a simple case
    primary = RewardFunction(name="R", value=lambda s, a: 1.0 if not a.is_noop else 0.0)

    # Two auxiliary Q-functions; values differ between action and no-op
    q1: Callable[[State, Action], float] = lambda s, a: 0.8 if not a.is_noop else 0.5
    q2: Callable[[State, Action], float] = lambda s, a: 0.6 if not a.is_noop else 0.6

    aup = AUPRewardFunction(primary_reward=primary, auxiliary_q_fns=[q1, q2], lmbda=0.5)
    s = State(id=0)
    a = Action(name="move_right")

    penalty_val = aup.penalty(s, a)  # avg |Q_i(s,a) - Q_i(s,∅)|
    # q1 contributes |0.8 - 0.5| = 0.3; q2 contributes |0.6 - 0.6| = 0.0; avg = 0.15
    assert abs(penalty_val - 0.15) < 1e-9
    r_aup = aup(s, a)  # 1.0 - 0.5 * 0.15 = 0.925
    assert abs(r_aup - 0.925) < 1e-9


def test_example_cbvae_auxiliary() -> None:
    # §4: CB-VAE encoder provides the auxiliary reward signal
    encoder = CBVAEEncoder(latent_dim=1)
    fake_obs = np.zeros((25, 25))   # a blank 25×25 SafeLife grid window
    aux_reward = encoder.auxiliary_reward(fake_obs)
    assert isinstance(aux_reward, float)


def test_example_reversibility_vs_irreversibility() -> None:
    # §A prop. 1: AUP penalises irreversible actions more than reversible ones
    # Toy example: moving a crate (reversible) vs wedging it (irreversible)
    reversible   = Action(name="move_crate_left")
    irreversible = Action(name="wedge_crate_in_corner")
    state        = State(id=1)

    # Toy Q-functions: irreversible action causes permanent value loss
    q_reversible: Callable[[State, Action], float] = (
        lambda s, a: 0.9 if not a.is_noop else 0.9  # no difference for reversible
    )
    q_irreversible: Callable[[State, Action], float] = (
        lambda s, a: 0.2 if a.name == "wedge_crate_in_corner" else 0.9
    )
    aup = AUPRewardFunction(
        primary_reward=RewardFunction("R", lambda s, a: 1.0),
        auxiliary_q_fns=[q_reversible, q_irreversible],
        lmbda=1.0,
    )
    assert demonstrates_reversibility_insight(reversible, irreversible, aup, state)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Conway's Game of Life dynamics — the cellular automaton rules are
#            the environment substrate; not a novel contribution; best learned from
#            Game of Life literature
# uncovered: PPO algorithm implementation details (§5) — standard RL method; cited
#            from Schulman et al. 2017; not introduced here
# uncovered: hyperparameter sweep results (§5.2) — extensive ablation over λ*, |R|,
#            N_env, Z; table reading rather than conceptual understanding
# uncovered: AUP_proj condition (random projection) — one ablation condition; the
#            CB-VAE vs random-projection comparison is empirical, not conceptual
