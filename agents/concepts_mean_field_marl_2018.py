"""
Yang, Luo et al. (2018) — "Mean Field Multi-Agent Reinforcement Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
import numpy as np


# ── Problem: Scalability in Large Multi-Agent Systems ────────────────────────
# §1 Introduction: standard MARL scales poorly because:
#   - Q-function over joint actions: |A|^N exponential in agent count N
#   - Computing Nash equilibria: intractable for large N
#   - Real applications: MMORPGs, stock markets, ad bidding — all need large N

# Mean Field Theory (from physics/stat mech) offers a solution:
# Replace N-body interactions with one-body interaction + mean-field effect.
# Key approximation: interactions within a population ≈ interaction between a single
# agent and the average effect from the overall population.


# ── Stochastic Game Framework ─────────────────────────────────────────────────
# §2.1: N-agent stochastic game Γ = (S, A^1,...,A^N, r^1,...,r^N, p, γ).
# Standard MARL setup. Q-function for agent j under joint policy π⃗:
#   Q_π^j(s, a^1,...,a^N) — depends on ALL N agents' actions

@dataclass(frozen=True)
class StochasticGame:
    n_agents:    int      # N
    state_dim:   int      # |S|
    action_dim:  int      # |A^j| per agent (assumed homogeneous here)
    gamma:       float    # discount factor


# ── Mean Field Approximation ──────────────────────────────────────────────────
# §3: Core theoretical contribution.
# Instead of Q^j(s, a^1,...,a^N), approximate as Q^j(s, a^j, ā^j)
# where ā^j is the MEAN ACTION of agent j's neighbors.
#
# Two-entity interaction: replace N-body with pairwise (agent j, mean neighbor).
# Mean field Q: Q^j(s, a^j, ā^j) — linear in agent count rather than exponential.
#
# ā^j = (1/N(j)) Σ_{k ∈ N(j)} a^k
# N(j) = neighborhood of agent j (local or global).

def compute_mean_action(
    neighbor_actions: np.ndarray,  # shape (n_neighbors, action_dim)
) -> np.ndarray:
    """
    §3: compute mean action ā^j from neighbors' actions.
    Central approximation: replaces interaction with all N agents by interaction
    with a single mean-field representative.
    """
    result: np.ndarray = np.mean(neighbor_actions, axis=0)
    return result   # ā^j = mean over neighborhood


# ── Mean Field Q-Learning ─────────────────────────────────────────────────────
# §3.1: MF-Q algorithm.
# Standard Q-update but with augmented state (s, a^j, ā^j):
#   Q^j_{t+1}(s, a^j, ā^j) ← r^j + γ · E_{a^j'}[Q^j_t(s', a^j', ā^j')]
# The mean action ā^j is updated at each step based on neighbors' current policies.
#
# Mutual reinforcement between two learning loops:
#   (1) Individual policy π^j optimized given ā^j (population dynamics)
#   (2) Population mean ā^j updated based on collective individual policies

@dataclass
class MFQState:
    """Augmented state for mean field Q-learning (§3.1)."""
    env_state:    np.ndarray   # s
    own_action:   np.ndarray   # a^j
    mean_action:  np.ndarray   # ā^j; average of neighboring agents' actions


def mf_q_target(
    reward:       float,
    next_state:   np.ndarray,
    next_mean:    np.ndarray,    # updated mean action for next step
    q_network:    object,        # callable Q^j(s, a, ā) → float; stub type
    gamma:        float = 0.95,
) -> float:
    """
    §3.1: Bellman target for MF-Q.
    y = r + γ · max_{a'} Q^j(s', a', ā^j')
    """
    ...   # concrete update requires network call; stub
    return reward + gamma * 0.0   # placeholder


# ── Mean Field Actor-Critic (MF-AC) ──────────────────────────────────────────
# §3.2: extends MF-Q to actor-critic for continuous action spaces.
# Critic: centralized with mean action ā^j → Q^j(s, a^j, ā^j)
# Actor: local policy π^j(a^j | o^j, ā^j) — conditioned on mean neighbor action
#
# Mutual reinforcement still applies:
#   - Actor improves given current mean-field approximation
#   - Mean-field approximation updated from actor's new policy

@dataclass
class MFACAgent:
    """One agent in MF-AC system (§3.2)."""
    agent_id:     int
    action_dim:   int
    # actor: π^j(a^j | o^j, ā^j)  — local observation + mean neighbor action
    # critic: Q^j(s, a^j, ā^j)    — needs env state + own action + mean action
    actor_params:  np.ndarray   # θ^j
    critic_params: np.ndarray   # φ^j

    def act(self, obs: np.ndarray, mean_neighbor_action: np.ndarray) -> np.ndarray:
        """Sample action from local policy conditioned on mean-field (§3.2)."""
        ...   # stub
        return np.zeros(self.action_dim)

    def update_mean_action(self, neighbor_actions: np.ndarray) -> np.ndarray:
        """Update ā^j estimate from current neighbors (§3.2 mutual reinforcement)."""
        return compute_mean_action(neighbor_actions)


# ── Nash Equilibrium Convergence ─────────────────────────────────────────────
# §3: paper proves MF-Q converges to Nash equilibrium under assumptions.
# Key assumptions: finite state/action space, stationary environment, agent
# interactions local (chain structure), learning rates satisfying Robbins-Monro.
# Nash equilibrium: no agent can improve reward by unilaterally changing policy,
# given mean-field approximation of others.

@dataclass(frozen=True)
class ConvergenceAssumptions:
    """Conditions under which MF-Q converges to Nash equilibrium (§3 Theorem)."""
    finite_state_action:   bool = True   # required for tabular analysis
    stationary_env:        bool = True   # transition p is fixed
    local_interactions:    bool = True   # neighborhood structure is sparse/chained
    robbins_monro_lr:      bool = True   # learning rate α_t satisfying convergence cond.


# ── Ising Model Application ───────────────────────────────────────────────────
# §4.2: paper reports "first result to solve the Ising model via model-free RL" (Abstract).
# Ising model: lattice of spins {+1, -1}; interactions between neighboring spins.
# Energy: E = -J Σ_{<i,j>} s_i s_j - h Σ_i s_i
# Each spin is an "agent"; MF-RL approximates pairwise coupling via mean neighbors.

@dataclass
class IsingAgent:
    """One spin in the Ising model, treated as an RL agent (§4.2)."""
    spin_id:    int
    spin:       int    # s_i ∈ {-1, +1}
    neighbors:  list[int]   # lattice neighbors (4-connected for 2D grid)

    def mean_neighbor_spin(self, all_spins: np.ndarray) -> float:
        """Mean field: average spin of neighbors (§4.2 context)."""
        return float(np.mean(all_spins[self.neighbors]))


# ── Battle Game Application ───────────────────────────────────────────────────
# §4.3: mixed cooperative-competitive game with many agents.
# Two armies; agents within same army cooperative, between armies competitive.
# MF-AC achieves high winning rates against prior many-agent baselines.
# Demonstrates scalability: hundreds of agents vs. prior MARL limited to <10.

@dataclass
class BattleGameSetup:
    """§4.3 MAgent battle game scenario."""
    n_agents_per_team:  int      # paper: up to hundreds of agents per side
    team_ids:           list[int]  # 0 or 1 for each agent


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_mean_action_computation() -> None:
    # §3: 5 neighboring agents with 2D actions; compute mean field
    neighbor_actions = np.array([
        [0.2, 0.8],
        [0.5, 0.3],
        [0.7, 0.1],
        [0.1, 0.9],
        [0.3, 0.5],
    ])
    mean_a = compute_mean_action(neighbor_actions)
    # mean_a ≈ [0.36, 0.52]
    assert mean_a.shape == (2,)

def test_example_mf_q_augmented_state() -> None:
    # §3.1: instead of tracking ALL agent actions, track mean action only
    own_action  = np.array([0.3, 0.7])
    mean_action = np.array([0.4, 0.6])   # aggregated from neighbors
    state       = np.zeros(16)
    augmented   = MFQState(env_state=state, own_action=own_action, mean_action=mean_action)
    # Q^j takes (s, a^j, ā^j) — O(|S|·|A|) instead of O(|S|·|A|^N)
    _ = augmented

def test_example_ising_mean_field() -> None:
    # §4.2: each Ising spin agent uses mean of neighbor spins
    spins = np.array([1, -1, 1, 1, -1, 1, -1, 1])
    agent = IsingAgent(spin_id=0, spin=1, neighbors=[1, 3, 7])
    mean_neighbor = agent.mean_neighbor_spin(spins)
    # mean of spins[1]=-1, spins[3]=1, spins[7]=1 → mean ≈ 0.333
    assert abs(mean_neighbor - 1/3) < 1e-6

def test_example_scalability_contrast() -> None:
    # §1: joint action space grows exponentially without mean field approximation
    n_agents   = 100
    action_dim = 5
    # Standard MARL: |A|^N possible joint actions — intractable
    # MF-MARL: O(|A| × |A|) — tractable (own action × mean action)
    joint_size     = action_dim ** n_agents    # astronomically large
    mf_size        = action_dim * action_dim   # tractable
    _ = joint_size, mf_size  # illustrates the scale difference


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal Nash convergence proof — requires fixed-point analysis of
#            the mean-field iteration; mathematical argument, not codeable concisely
# uncovered: Gaussian squeeze experiment (§4.1) — simple resource allocation
#            benchmark; results are tabular comparisons, no new structural concepts
# uncovered: full MF-Q update derivation from pairwise approximation (§3 Lemma 1)
#            — Taylor expansion argument; better read from paper than code
# uncovered: MAgent battle game simulation — domain-specific game engine; not a
#            conceptual contribution of the paper
