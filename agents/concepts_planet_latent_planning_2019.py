"""
Hafner et al. (2019) — "Learning Latent Dynamics for Planning from Pixels"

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

# ── Problem setup: POMDP with image observations ──────────────────────────────

# paper §"Problem setup": partially observable MDP with:
#   hidden states s_t, image observations o_t, continuous actions a_t, rewards r_t
# True dynamics (upright letters in paper):
#   s_t ~ p(s_t | s_{t-1}, a_{t-1})   — transition
#   o_t ~ p(o_t | s_t)                 — observation
#   r_t ~ p(r_t | s_t)                 — reward
# Learned model (italic letters):
#   s_t ~ p(s_t | s_{t-1}, a_{t-1})   — transition model
#   o_t ~ p(o_t | s_t)                 — observation model (training only)
#   r_t ~ p(r_t | s_t)                 — reward model
#   s_t ~ q(s_t | o_{≤t}, a_{<t})     — encoder (inference / filtering)


# ── Recurrent State Space Model (RSSM) ────────────────────────────────────────

@dataclass
class RSSMState:
    """
    Compound latent state used by the RSSM (§"Recurrent State Space Model").
    Both a deterministic and a stochastic component are crucial for performance.
    """
    # paper: deterministic component h_t (RNN hidden state)
    # — carries information across time deterministically
    deterministic: np.ndarray   # shape (D,)
    # paper: stochastic component s_t ~ N(μ, σ²I)
    # — captures multiple possible futures; sampled at each step
    stochastic:    np.ndarray   # shape (S,)

    @property
    def combined(self) -> np.ndarray:
        """Concatenated [h_t, s_t] — used as input to reward/observation models."""
        return np.concatenate([self.deterministic, self.stochastic])

class RSSM:
    """
    Recurrent State Space Model: latent dynamics with both deterministic and
    stochastic transition components (§"Recurrent State Space Model").
    Key insight: prior work was either purely deterministic (no multi-future
    capture) or purely stochastic (no long-range memory). RSSM has both.

    Transition (prior):   p(s_t | h_t) where h_t = f(h_{t-1}, s_{t-1}, a_{t-1})
    Encoder (posterior):  q(s_t | h_t, o_t)  — refines prior using observation
    """
    det_dim:  int   # deterministic RNN size
    sto_dim:  int   # stochastic latent size

    def __init__(self, det_dim: int = 200, sto_dim: int = 30) -> None:
        self.det_dim = det_dim
        self.sto_dim = sto_dim

    def deterministic_step(self, prev: RSSMState,
                           action: np.ndarray) -> np.ndarray:
        """h_t = GRU(h_{t-1}, [s_{t-1}, a_{t-1}]) — deterministic recurrence."""
        # stub: actual is a GRU forward pass
        return np.zeros(self.det_dim, dtype=np.float32)

    def prior(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """p(s_t | h_t): stochastic prior — used for prediction WITHOUT observations."""
        mu    = np.zeros(self.sto_dim, dtype=np.float32)
        sigma = np.ones(self.sto_dim, dtype=np.float32)
        return mu, sigma

    def posterior(self, h: np.ndarray,
                  obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """q(s_t | h_t, o_t): posterior — refines prior using current observation."""
        mu    = np.zeros(self.sto_dim, dtype=np.float32)
        sigma = np.ones(self.sto_dim, dtype=np.float32)
        return mu, sigma

    def sample(self, mu: np.ndarray, sigma: np.ndarray,
               rng: np.random.Generator) -> np.ndarray:
        """Reparameterisation sample s_t = μ + σ * ε, ε ~ N(0, I)."""
        eps: np.ndarray = np.array(rng.standard_normal(mu.shape), dtype=np.float32)
        result: np.ndarray = np.array(mu + sigma * eps, dtype=np.float32)
        return result


# ── Variational evidence lower bound (ELBO) ───────────────────────────────────

def rssm_elbo(
    log_obs_prob:   list[float],   # Σ_t log p(o_t | s_t)  — reconstruction
    log_rew_prob:   list[float],   # Σ_t log p(r_t | s_t)  — reward prediction
    kl_terms:       list[float],   # Σ_t KL[q(s_t|…) || p(s_t|…)]
    beta:           float = 1.0,
) -> float:
    """
    ELBO objective for training the RSSM (§"Learning objective", Eq. in paper).
    L = Σ_t [log p(o_t|s_t) + log p(r_t|s_t) - β KL[q||p]]
    Note: the observation model provides rich gradients but is NOT used at test time;
    planning operates purely in latent space.
    """
    recon = sum(log_obs_prob) + sum(log_rew_prob)
    kl    = beta * sum(kl_terms)
    return recon - kl


# ── Latent overshooting ────────────────────────────────────────────────────────

@dataclass
class LatentOvershooting:
    """
    Multi-step variational inference objective introduced in PlaNet (§"Latent overshooting").
    Standard ELBO only trains the one-step transition; latent overshooting
    adds KL terms for multi-step (d-step) predictions, encouraging the model
    to make accurate long-horizon predictions in latent space.

    Standard bound:     L_1 = Σ_t [reconstruction - KL_1]
    Overshooting bound: L_D = Σ_t Σ_{d=1}^D 1/D · [reconstruction - KL_d]
    where KL_d = KL[q(s_{t+d} | ...) || p(s_{t+d} | s_{t+d-1}, a_{t+d-1})]

    The d-step KLs live entirely in latent space — no image reconstruction for
    d>1 — making them a cheap but powerful regulariser.
    """
    max_overshooting_distance: int = 50   # D in the paper

    def overshooting_kl_terms(self, num_steps: int) -> list[tuple[int, float]]:
        """
        Returns (distance d, KL weight 1/d) pairs for all distances up to D.
        Stub: actual values computed from RSSM posteriors and priors.
        """
        D = min(self.max_overshooting_distance, num_steps)
        return [(d, 1.0 / d) for d in range(1, D + 1)]


# ── Cross-Entropy Method (CEM) planner ────────────────────────────────────────

@dataclass
class CEMPlanner:
    """
    Model-Predictive Control using the Cross-Entropy Method (§"Planning algorithm").
    Selects actions by optimising over imagined trajectories in latent space.
    No policy network or value function — purely model-based planning.

    CEM loop (§"Planning algorithm", Algorithm 2 in appendix):
    1. Initialise belief over action sequences: a_{t:t+H} ~ N(0, I)
    2. Sample J candidate sequences; evaluate each under the model (reward sum)
    3. Re-fit Gaussian belief to top K sequences (elite set)
    4. Repeat I iterations; return mean of final belief as action
    """
    horizon:         int   = 12   # H: planning horizon
    num_candidates:  int   = 1000 # J: population size
    num_elite:       int   = 100  # K: elite set size
    num_iterations:  int   = 10   # I: CEM refinement iterations
    action_dim:      int   = 6

    def plan(self, current_state: RSSMState, dynamics: RSSM,
             rng: np.random.Generator) -> np.ndarray:
        """
        Return first action of the best imagined sequence.
        Re-planning at every step = Model Predictive Control (MPC).
        """
        H, J, K = self.horizon, self.num_candidates, self.num_elite
        # initialise diagonal Gaussian belief over action sequences
        mu    = np.zeros((H, self.action_dim), dtype=np.float32)
        sigma = np.ones((H, self.action_dim), dtype=np.float32)

        for _ in range(self.num_iterations):
            # sample J candidate action sequences
            candidates = mu[None] + sigma[None] * rng.standard_normal(
                (J, H, self.action_dim)).astype(np.float32)
            # evaluate: sum predicted rewards for each candidate (stub)
            rewards = np.zeros(J, dtype=np.float32)
            # re-fit to top K elite sequences
            elite_idx = np.argsort(rewards)[-K:]
            mu    = candidates[elite_idx].mean(axis=0)
            sigma = candidates[elite_idx].std(axis=0) + 1e-6

        first: np.ndarray = mu[0]
        return first   # execute first action of best sequence

    def replan_required(self) -> bool:
        """paper: replan at every time step for MPC-style adaptation."""
        return True


# ── Data collection with action repeat ────────────────────────────────────────

class ActionRepeat:
    """
    Repeat each chosen action R times to reduce the effective planning horizon
    and provide a clearer learning signal (§"Experience collection").
    Standard in deep RL (Mnih 2015, Mnih 2016).
    """
    def __init__(self, repeat: int = 2) -> None:
        self.repeat = repeat   # R in the paper

    def execute(self, action: np.ndarray,
                env_rewards: list[float]) -> tuple[float, np.ndarray]:
        """
        Sum rewards over R repetitions; keep only the final observation.
        Returns (total_reward, final_obs_placeholder).
        """
        total = sum(env_rewards[:self.repeat])
        return total, np.zeros(1, dtype=np.float32)   # obs placeholder


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_rssm_state_combined() -> None:
    # illustrates combined [h_t, s_t] representation
    state = RSSMState(
        deterministic = np.ones(200, dtype=np.float32),
        stochastic    = np.ones(30,  dtype=np.float32),
    )
    assert state.combined.shape == (230,)

def test_example_rssm_prior_posterior() -> None:
    # illustrates prior vs posterior RSSM distributions
    rng  = np.random.default_rng(0)
    rssm = RSSM(det_dim=200, sto_dim=30)
    h    = np.zeros(200, dtype=np.float32)
    o    = np.zeros(1024, dtype=np.float32)  # flattened obs
    mu_p, sig_p = rssm.prior(h)
    mu_q, sig_q = rssm.posterior(h, o)
    s = rssm.sample(mu_p, sig_p, rng)
    assert s.shape == (30,)

def test_example_elbo() -> None:
    # illustrates ELBO combining reconstruction and KL
    loss = rssm_elbo(
        log_obs_prob = [-2.0, -1.5],
        log_rew_prob = [-0.5, -0.3],
        kl_terms     = [0.1, 0.2],
    )
    assert loss < 0   # dominated by negative log-probs

def test_example_latent_overshooting() -> None:
    # illustrates multi-step KL weight schedule
    lo    = LatentOvershooting(max_overshooting_distance=5)
    terms = lo.overshooting_kl_terms(num_steps=10)
    assert terms[0] == (1, 1.0)
    assert terms[1] == (2, 0.5)

def test_example_cem_planner() -> None:
    # illustrates CEM action selection structure
    rng    = np.random.default_rng(0)
    rssm   = RSSM()
    state  = RSSMState(
        deterministic = np.zeros(200, dtype=np.float32),
        stochastic    = np.zeros(30,  dtype=np.float32),
    )
    planner = CEMPlanner(horizon=12, num_candidates=100, num_elite=10,
                         num_iterations=3, action_dim=6)
    action  = planner.plan(state, rssm, rng)
    assert action.shape == (6,)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GRU cell internals — standard recurrent unit; not PlaNet's contribution
# uncovered: convolutional observation encoder/decoder architecture — standard deep learning; not novel
# uncovered: free nats trick for KL annealing — implementation detail; not the key idea
# uncovered: exploration noise schedule — small Gaussian added to CEM actions; not conceptually novel
# uncovered: DeepMind control suite domain details — empirical evaluation environment, not core concepts
