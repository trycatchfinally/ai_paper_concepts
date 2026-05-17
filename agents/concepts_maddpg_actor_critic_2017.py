"""
Lowe et al. (2017) — "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"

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


# ── Problem Setting: Partially Observable Markov Games ────────────────────────
# §3 Background: N-agent Markov game with private observations.
# Each agent i has policy π_θi : O_i × A_i → [0,1].
# Reward r_i depends on global state and agent i's action only.

@dataclass(frozen=True)
class MarkovGame:
    n_agents:    int          # N; paper uses N agents with separate rewards
    obs_dims:    list[int]    # |O_i| per agent; private observation size
    action_dims: list[int]    # |A_i| per agent; continuous action space
    state_dim:   int          # |S|; global state available to critics during training


# ── Why Standard RL Fails in Multi-Agent Settings ────────────────────────────
# §3: two key failure modes motivate MADDPG
#   (a) Q-learning: environment is non-stationary from each agent's perspective
#       because other agents' policies change during training.
#       Cannot use experience replay: P(s'|s,a,π1,...,πN) ≠ P(s'|s,a,π'1,...,π'N)
#   (b) Policy gradient: variance grows exponentially with agent count.
#       Proposition 1: P(correct gradient direction) ∝ (0.5)^N for N agents with
#       binary actions, when reward requires all agents to coordinate.

def policy_gradient_variance_growth(n_agents: int) -> float:
    """Probability of correct gradient direction decreases exponentially (§3 Prop 1)."""
    return 0.5 ** n_agents   # paper: uninformed init θ_i = 0.5; coordinate reward


# ── Centralized Training / Decentralized Execution (CTDE) ─────────────────────
# §4: MADDPG's core framework.
#   - Critics are centralized: Q_i(x, a_1,...,a_N) takes all agents' obs + actions
#   - Actors are decentralized: μ_i(o_i) uses only local observation at test time
#   - "it is natural to do this with actor-critic since critic need not be used at
#     test time" (§4)
# This solves the non-stationarity problem: if all actions are known, the
# environment IS stationary even as policies change.

@dataclass
class CentralizedCritic:
    """Centralized action-value function for agent i (§4 eq 3)."""
    agent_id:   int          # which agent this critic belongs to
    # input: joint observations x = (o_1,...,o_N) + joint actions (a_1,...,a_N)
    # output: Q_i^μ(x, a_1,...,a_N) — scalar expected return for agent i
    network:    Callable[[np.ndarray], np.ndarray] = field(default=lambda x: np.zeros(1))


@dataclass
class DecentralizedActor:
    """Local deterministic policy for agent i (§4)."""
    agent_id:   int
    # input: private observation o_i only
    # output: deterministic action μ_i(o_i) ∈ A_i
    network:    Callable[[np.ndarray], np.ndarray] = field(default=lambda x: np.zeros(1))


# ── MADDPG Gradient Update ────────────────────────────────────────────────────
# §4 eq 4: deterministic policy gradient for agent i.
# ∇_θi J(θi) = E[∇_θi μ_i(o_i) ∇_{a_i} Q_i^μ(x, a_1,...,a_N)|_{a_i=μ_i(o_i)}]
#
# Replay buffer stores (x, x', a_1,...,a_N, r_1,...,r_N) — joint experience.
# Crucially, ALL actions are stored, enabling the centralized critic update.

@dataclass
class JointReplayBuffer:
    """Experience replay buffer storing joint agent experiences (§4)."""
    capacity:     int
    n_agents:     int
    # each tuple: (joint_obs, joint_obs_next, actions_per_agent, rewards_per_agent)
    transitions:  list[tuple[np.ndarray, np.ndarray, list[np.ndarray], list[float]]] = \
                  field(default_factory=list)

    def add(
        self,
        obs:      np.ndarray,        # x = (o_1,...,o_N)
        obs_next: np.ndarray,        # x'
        actions:  list[np.ndarray],  # [a_1,...,a_N]
        rewards:  list[float],       # [r_1,...,r_N]
    ) -> None:
        if len(self.transitions) >= self.capacity:
            self.transitions.pop(0)
        self.transitions.append((obs, obs_next, actions, rewards))

    def sample(self, batch_size: int) -> list[tuple[np.ndarray, np.ndarray, list[np.ndarray], list[float]]]:
        """Random minibatch for critic/actor updates."""
        idxs = np.random.randint(0, len(self.transitions), size=batch_size)
        return [self.transitions[i] for i in idxs]


# ── Target Networks ───────────────────────────────────────────────────────────
# §4: MADDPG uses delayed target networks θ'_i, μ'_i for stable critic updates.
# Critic loss for agent i (§4 eq 5):
#   L(θ_i) = E[(Q_i^μ(x,a_1,...,a_N) − y)²]
#   y = r_i + γ Q_i^μ'(x', μ'_1(o'_1),...,μ'_N(o'_N))
#
# Key insight: target actions come from ALL agents' target policies.

@dataclass
class MADDPGAgent:
    agent_id:         int
    actor:            DecentralizedActor
    critic:           CentralizedCritic
    target_actor:     DecentralizedActor   # μ'_i with delayed params θ'_i
    target_critic:    CentralizedCritic    # Q_i^μ' with delayed params
    gamma:            float = 0.95         # discount factor
    tau:              float = 0.01         # soft target update rate

    def soft_update_targets(self) -> None:
        """Polyak averaging: θ' ← τθ + (1−τ)θ' (§4, following DDPG)."""
        # actual weight update omitted; conceptual stub
        ...


# ── Inferring Policies of Other Agents ────────────────────────────────────────
# §4.2: agents do NOT need to know other agents' policies at test time.
# During training, agent i maintains approximate policy φ̂_i^j for each other agent j.
# Trained by maximizing log P(a_j | o_j) + entropy bonus.
# This allows relaxing the assumption that other agents share their policies.

@dataclass
class PolicyApproximator:
    """Agent i's learned model of agent j's policy (§4.2)."""
    learner_id:  int     # i — the agent doing the approximating
    target_id:   int     # j — the agent being approximated
    entropy_reg: float = 1e-3   # H(π̂) regularizer to encourage exploration

    def update(self, obs_j: np.ndarray, action_j: np.ndarray) -> float:
        """Maximize log P(a_j | o_j) + H(π̂_i^j); returns negative loss."""
        ...
        return 0.0   # stub


# ── Ensemble Policies for Robustness ─────────────────────────────────────────
# §4.3: each agent maintains K sub-policies {μ_i^1,...,μ_i^K}.
# A random sub-policy is sampled each episode during training.
# Motivation: prevents agents from overfitting to specific collaborator/competitor
#             policies; leads to more robust final policies.

@dataclass
class EnsemblePolicy:
    """K policies for one agent; one sampled per episode (§4.3)."""
    agent_id:    int
    n_policies:  int      # K; paper uses K=3 in experiments
    policies:    list[DecentralizedActor] = field(default_factory=list)

    def sample_policy(self) -> DecentralizedActor:
        """Randomly select sub-policy for this episode."""
        idx = int(np.random.randint(0, self.n_policies))
        return self.policies[idx]


# ── Full MADDPG System ────────────────────────────────────────────────────────

@dataclass
class MADDPGSystem:
    """All N agents plus shared replay buffer (Algorithm 1 in Appendix)."""
    agents:       list[MADDPGAgent]
    replay:       JointReplayBuffer
    approx_models: list[list[PolicyApproximator]]  # [i][j] for each (i,j) pair

    @property
    def n_agents(self) -> int:
        return len(self.agents)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_non_stationarity_intuition() -> None:
    # §3: demonstrate why independent Q-learning breaks down.
    # With N=5 agents needing to coordinate binary actions,
    # probability of correct gradient direction ≈ 3%.
    for n in [1, 2, 5, 10]:
        p = policy_gradient_variance_growth(n)
        _ = p   # 1.0, 0.25, 0.031, 0.001

def test_example_joint_replay_buffer() -> None:
    # §4: joint replay stores all agents' data for centralized critic training.
    game = MarkovGame(n_agents=3, obs_dims=[8, 8, 8], action_dims=[2, 2, 2], state_dim=24)
    buf = JointReplayBuffer(capacity=1000, n_agents=game.n_agents)
    obs      = np.zeros(game.state_dim)
    obs_next = np.zeros(game.state_dim)
    actions  = [np.zeros(d) for d in game.action_dims]
    rewards  = [0.0] * game.n_agents
    buf.add(obs, obs_next, actions, rewards)
    batch = buf.sample(batch_size=1)
    _ = batch

def test_example_ctde_structure() -> None:
    # §4: centralized critic sees joint obs+actions; actor sees only local obs.
    critic = CentralizedCritic(agent_id=0)
    actor  = DecentralizedActor(agent_id=0)
    joint_input = np.zeros(24 + 6)   # joint obs (24) + joint actions (6) for 3 agents
    local_obs   = np.zeros(8)         # agent 0's private observation only
    q_val    = critic.network(joint_input)
    action   = actor.network(local_obs)
    _ = q_val, action

def test_example_ensemble_robustness() -> None:
    # §4.3: K=3 sub-policies; a random one is used per training episode.
    ensemble = EnsemblePolicy(
        agent_id=0,
        n_policies=3,
        policies=[DecentralizedActor(agent_id=0) for _ in range(3)],
    )
    chosen = ensemble.sample_policy()
    _ = chosen


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full DDPG gradient derivation (§3, eq 6) — standard DPG result;
#            code does not add insight beyond the centralized-critic extension
# uncovered: empirical multi-agent environment designs (cooperative navigation,
#            predator-prey, physical deception) — domain-specific simulation code
# uncovered: convergence or stability proofs — none given in paper; results are empirical
# uncovered: communication environment extension (§5.3) — minor variant using
#            continuous communication actions alongside physical actions
