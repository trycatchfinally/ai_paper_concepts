"""
Hafner et al. (2019) — "Dream to Control: Learning Behaviors by Latent Imagination"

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

# ── Problem formulation: visual control as POMDP ──────────────────────────────

class POMDP(NamedTuple):
    """
    Partially observable Markov decision process for visual control (§"Reinforcement learning").
    Continuous actions a_t, high-dimensional image observations o_t, scalar rewards r_t.
    """
    # discrete time horizon
    horizon:     int
    # action dimensionality (continuous)
    action_dim:  int
    # observation: H×W×C images
    obs_shape:   tuple[int, int, int]


# ── Latent dynamics model (world model) ───────────────────────────────────────

@dataclass
class LatentState:
    """
    Continuous vector-valued model state s_t with Markovian transitions (§"Latent dynamics").
    Dreamer uses RSSM (Recurrent State Space Model) from PlaNet as its latent dynamics.
    """
    # compact latent state vector
    value: np.ndarray   # shape (S,)

class DreamerDynamics:
    """
    Three-distribution latent dynamics model (§"Latent dynamics", Eq. in paper):

    Representation model:  p(s_t | s_{t-1}, a_{t-1}, o_t)
        — encodes observations + actions into compact states; used during training
    Transition model:      q(s_t | s_{t-1}, a_{t-1})
        — predicts ahead WITHOUT seeing observations; enables imagination
    Reward model:          q(r_t | s_t)
        — predicts scalar reward from model state; used inside imagination

    p = distributions over real environment; q = learned approximations.
    """
    state_dim:  int
    action_dim: int

    def __init__(self, state_dim: int = 200, action_dim: int = 6) -> None:
        self.state_dim  = state_dim
        self.action_dim = action_dim

    def represent(self, prev_state: LatentState, action: np.ndarray,
                  obs: np.ndarray) -> LatentState:
        """p(s_t | s_{t-1}, a_{t-1}, o_t) — representation model (uses real obs)."""
        return LatentState(value=np.zeros(self.state_dim, dtype=np.float32))

    def transition(self, prev_state: LatentState,
                   action: np.ndarray) -> LatentState:
        """q(s_t | s_{t-1}, a_{t-1}) — transition model (no obs; pure imagination)."""
        return LatentState(value=np.zeros(self.state_dim, dtype=np.float32))

    def reward(self, state: LatentState) -> float:
        """q(r_t | s_t) — reward model operating purely in latent space."""
        return 0.0


# ── Behavior learning: actor-critic in imagination ───────────────────────────

@dataclass
class ImaginedTrajectory:
    """
    A trajectory of length H imagined entirely in latent space (§"Learning Behaviors by Latent Imagination").
    States s_{τ}, rewards r_{τ}, and values V_{τ} are all latent — no images generated.
    """
    states:  list[LatentState] = field(default_factory=list)
    rewards: list[float]        = field(default_factory=list)
    values:  list[float]        = field(default_factory=list)
    actions: list[np.ndarray]   = field(default_factory=list)

class ActionModel:
    """
    paper: action model π_φ(a_τ | s_τ) — parametric policy trained by
    propagating analytic gradients of value estimates back through latent dynamics.
    This is the key departure from prior work (§Introduction):
    prior work uses derivative-free optimisation (CEM, CMA-ES);
    Dreamer backpropagates through the imagined trajectory.
    """
    def predict(self, state: LatentState) -> np.ndarray:
        """Return action distribution mean for state."""
        return np.zeros(1, dtype=np.float32)

class ValueModel:
    """
    paper: value model V_ψ(s_τ) — predicts expected future rewards from s_τ.
    Trained to satisfy Bellman consistency on imagined rewards:
        V_ψ(s_τ) ≈ E[Σ_{n=τ}^{τ+H} γ^(n-τ) r_n + γ^H V_ψ(s_{τ+H})]
    (§"Value estimation" in the paper)
    """
    discount: float = 0.99   # paper: γ = 0.99

    def predict(self, state: LatentState) -> float:
        return 0.0


# ── λ-return (value target) ───────────────────────────────────────────────────

def compute_lambda_return(
    rewards: list[float],
    values:  list[float],
    discount: float = 0.99,
    lambda_: float  = 0.95,
) -> list[float]:
    """
    Compute λ-returns V_λ^t for each step in an imagined trajectory (§"Value estimation").
    Blends H-step returns (low variance, potentially biased) with bootstrap values.
    V_λ^t = r_{t+1} + γ[(1-λ)V(s_{t+1}) + λ V_λ^{t+1}]
    paper uses λ=0.95 throughout experiments.
    """
    H = len(rewards)
    targets: list[float] = [0.0] * H
    # initialise from the last value bootstrap
    last = values[-1] if values else 0.0
    for t in reversed(range(H)):
        bootstrap  = (1.0 - lambda_) * values[t] if t < len(values) else 0.0
        targets[t] = rewards[t] + discount * (bootstrap + lambda_ * last)
        last = targets[t]
    return targets


# ── Policy gradient through imagined latent dynamics ──────────────────────────

class DreamerPolicyUpdate:
    """
    Conceptual model of Dreamer's actor update (§"Action model").
    Analytic gradients of V_ψ are propagated back through the latent transition
    model to update π_φ, unlike model-free or CEM-based methods.

    Actor loss:  L_φ = -E[Σ_τ V_ψ(s_τ)]  (maximise expected value)
    Critic loss: L_ψ = E[(V_ψ(s_τ) - V_λ^τ)²]  (Bellman consistency)
    """
    imagination_horizon: int = 15   # H in the paper (15 steps)


# ── Three-loop agent algorithm ─────────────────────────────────────────────────

@dataclass
class DreamerAgent:
    """
    Dreamer's outer training loop has three interleaved phases (§"Agent components",
    Algorithm 1 in paper):
    1. Dynamics learning — fit world model to dataset D of past experience.
    2. Behavior learning — train actor/critic purely from imagined trajectories.
    3. Environment interaction — execute learned policy; collect new experience.
    """
    dynamics:     DreamerDynamics
    actor:        ActionModel
    critic:       ValueModel
    # D: replay dataset of (o_t, a_t, r_t) tuples from real environment
    dataset:      list[tuple[np.ndarray, np.ndarray, float]] = field(default_factory=list)

    def imagine_trajectory(self, init_state: LatentState,
                           horizon: int = 15) -> ImaginedTrajectory:
        """Roll out H steps in latent space using transition + reward models."""
        traj = ImaginedTrajectory()
        state = init_state
        for _ in range(horizon):
            action = self.actor.predict(state)
            traj.actions.append(action)
            traj.states.append(state)
            traj.rewards.append(self.dynamics.reward(state))
            traj.values.append(self.critic.predict(state))
            state = self.dynamics.transition(state, action)
        return traj


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_latent_dynamics_models() -> None:
    # illustrates the three latent dynamics distributions
    dyn = DreamerDynamics(state_dim=200, action_dim=6)
    s0  = LatentState(value=np.zeros(200, dtype=np.float32))
    a   = np.zeros(6, dtype=np.float32)
    o   = np.zeros((64, 64, 3), dtype=np.float32)
    s1  = dyn.represent(s0, a, o)
    s2  = dyn.transition(s0, a)
    r   = dyn.reward(s0)
    assert s1.value.shape == (200,)
    assert s2.value.shape == (200,)
    assert isinstance(r, float)

def test_example_lambda_return() -> None:
    # illustrates λ-return blending rewards and value bootstrap
    rewards = [1.0, 1.0, 1.0]
    values  = [0.0, 0.0, 0.0]
    targets = compute_lambda_return(rewards, values)
    assert len(targets) == 3
    assert targets[0] > targets[2]   # earlier steps accumulate more

def test_example_imagine_trajectory() -> None:
    # illustrates full imagination rollout in latent space
    agent = DreamerAgent(
        dynamics = DreamerDynamics(),
        actor    = ActionModel(),
        critic   = ValueModel(),
    )
    s0   = LatentState(value=np.zeros(200, dtype=np.float32))
    traj = agent.imagine_trajectory(s0, horizon=15)
    assert len(traj.states)  == 15
    assert len(traj.rewards) == 15

def test_example_pomdp() -> None:
    # illustrates visual control POMDP setup
    env = POMDP(horizon=1000, action_dim=6, obs_shape=(64, 64, 3))
    assert env.obs_shape == (64, 64, 3)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: RSSM (Recurrent State Space Model) internals — shared with PlaNet (Hafner 2019); covered in that paper's concepts file
# uncovered: actor loss backpropagation through dynamics — requires autograd framework; pseudocode would add noise, not clarity
# uncovered: KL regularisation of world model (ELBO objective) — standard variational bound; not Dreamer's novel contribution
# uncovered: DeepMind Control Suite task suite — empirical evaluation details; not a conceptual contribution
# uncovered: comparison to SAC/D4PG baselines — benchmarking; no new concepts
