"""
Xing, Deng, Hou, Hu (2025) — "Critiques of World Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Agent-environment loop  (§2.1)
# ---------------------------------------------------------------------------

@dataclass
class Universe:
    """The real environment μ.  (§2.1, Figure 2)

    transition: (s_t, a_t) → p_μ(s_{t+1} | s_t, a_t)
    reward:     (g, s_t) → r_t

    In practice the true universe is inaccessible — a world model f stands in.
    """
    transition: Callable[[np.ndarray, np.ndarray], np.ndarray]
    reward: Callable[[np.ndarray, np.ndarray], float]   # (goal, state) → r


def optimal_policy_value(
    policy: Callable[[np.ndarray], np.ndarray],   # π: s_t → a_t
    universe: Universe,
    initial_state: np.ndarray,
    goal: np.ndarray,
    horizon: int,
    discount: float = 0.99,
) -> float:
    """Compute discounted cumulative reward of a policy.  (§2.1, Eq. 3)

    The optimal agent π* maximises E[Σ γ^k r(g, s_k)] over all policies.  The
    paper notes sparse rewards (e.g., curing a disease) make direct optimisation
    hard — motivating the world model surrogate.
    """
    state = initial_state.copy()
    total: float = 0.0
    for k in range(horizon):
        action = policy(state)
        reward = universe.reward(goal, state)
        total += (discount ** k) * reward
        state = universe.transition(state, action)
    return total


# ---------------------------------------------------------------------------
# World model and belief state  (§2.2)
# ---------------------------------------------------------------------------

@dataclass
class WorldModel:
    """f: (ŝ_t, a'_t) → p_f(ŝ_{t+1} | ŝ_t, a'_t).  (§2.2, Figure 3)

    The world model predicts the next belief state without direct access to the
    true world state s_t.  This enables simulative reasoning ('thought experiments').
    """
    encoder: Callable[[np.ndarray], np.ndarray]     # h: o_t → ŝ_t (observation → belief)
    transition: Callable[[np.ndarray, np.ndarray], np.ndarray]  # f: (ŝ, a') → ŝ'
    decoder: Callable[[np.ndarray], np.ndarray] | None = None   # g: ŝ' → ô' (optional)

    def simulate(
        self,
        observation: np.ndarray,
        action_sequence: np.ndarray,   # shape (T', action_dim)
    ) -> list[np.ndarray]:
        """Roll out T' belief states from a proposed action sequence.  (§2.2, Eq. 6)

        This is the core of simulative reasoning: the agent proposes actions,
        the WM simulates outcomes, a critic scores the final belief state.
        """
        belief = self.encoder(observation)
        trajectory: list[np.ndarray] = [belief]
        for action in action_sequence:
            belief = self.transition(belief, action)
            trajectory.append(belief)
        return trajectory


# ---------------------------------------------------------------------------
# JEPA latent reconstruction objective and its collapse  (§4.4, Proposition 1)
# ---------------------------------------------------------------------------

def latent_reconstruction_loss(
    h: Callable[[np.ndarray], np.ndarray],         # encoder
    f: Callable[[np.ndarray, np.ndarray], np.ndarray],  # world model
    batch: list[tuple[np.ndarray, np.ndarray, np.ndarray]],  # (o, a, o')
) -> float:
    """L_latent = E[||ŝ' - ŝ'*||^2].  (§4.4, Eq. defined in text)

    Proposition 1 (Collapse): the degenerate solution h*(o) = c (constant)
    and f*(c, a) = c achieves L_latent = 0 for any constant c.
    Without additional regularisers (e.g., maximising I(ŝ)), the model can
    trivially minimise this loss while learning nothing about dynamics.
    JEPA systems require complex regularisers to avoid this — making training brittle.
    """
    total: float = 0.0
    for o, a, o_prime in batch:
        s_hat       = h(o)
        s_hat_prime = f(s_hat, a)          # predicted next state
        s_hat_star  = h(o_prime)           # bootstrapped ground-truth next state
        diff: np.ndarray = s_hat_prime - s_hat_star
        total += float(np.dot(diff, diff))
    return total / max(len(batch), 1)


def constant_collapse_solution(
    constant_vec: np.ndarray,
) -> tuple[
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray, np.ndarray], np.ndarray],
]:
    """Construct the degenerate (h*, f*) that zeroes L_latent.  (Proposition 1 proof)

    h*(o) = c for all o,  f*(c, a) = c for all a  →  L_latent = 0.
    This demonstrates that latent-only supervision is insufficient.
    """
    def h_star(o: np.ndarray) -> np.ndarray:
        return constant_vec.copy()

    def f_star(s: np.ndarray, a: np.ndarray) -> np.ndarray:
        return constant_vec.copy()

    return h_star, f_star


# ---------------------------------------------------------------------------
# Generative reconstruction objective and non-collapse  (§4.4, Proposition 2)
# ---------------------------------------------------------------------------

def generative_reconstruction_loss(
    h: Callable[[np.ndarray], np.ndarray],
    f: Callable[[np.ndarray, np.ndarray], np.ndarray],
    g: Callable[[np.ndarray], np.ndarray],   # decoder: ŝ' → ô'
    batch: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """L_gen = E[||ô' - o'||^2].  (§4.4)

    Proposition 2 (Non-collapse): given diverse data (o2 ≠ o4 possible when
    a1 ≠ a3), the degenerate solution cannot globally minimise L_gen.  The
    decoder g anchors the representation to observable data, eliminating the
    collapse mode that plagues L_latent.
    """
    total: float = 0.0
    for o, a, o_prime in batch:
        s_hat        = h(o)
        s_hat_prime  = f(s_hat, a)
        o_hat_prime  = g(s_hat_prime)     # reconstruct next observation
        diff: np.ndarray = o_hat_prime - o_prime
        total += float(np.dot(diff, diff))
    return total / max(len(batch), 1)


# ---------------------------------------------------------------------------
# Theorem 2: latent loss is upper-bounded by generative loss  (§4.4)
# ---------------------------------------------------------------------------

def latent_upper_bounded_by_generative(
    l_latent: float,
    l_gen: float,
    roundtrip_error: float,   # ε: ||h∘g(ŝ) − ŝ|| ≤ ε
) -> bool:
    """Check the inequality L_latent ≤ L_gen + ε from Theorem 2.

    Implication: minimising L_latent does not guarantee consistency with
    observed data (required for minimising L_gen).  In practice ε is small
    (good autoencoders), so L_latent ≤ L_gen usually holds — meaning latent
    loss can miss semantically important mistakes that generative loss catches.
    """
    return l_latent <= l_gen + roundtrip_error + 1e-9


# ---------------------------------------------------------------------------
# MPC vs. RL usage of world models  (§4.5)
# ---------------------------------------------------------------------------

def mpc_action_selection(
    world_model: WorldModel,
    encoder: Callable[[np.ndarray], np.ndarray],
    observation: np.ndarray,
    goal: np.ndarray,
    critic: Callable[[np.ndarray, np.ndarray], float],  # V(goal, ŝ_T)
    num_samples: int,
    horizon: int,
    action_dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select action via random-sampling MPC (MPPI-like stub).  (§4.5, left of Figure 9)

    Limitations identified in the paper:
    - Repeated WM simulation at every timestep → high inference compute
    - Short planning horizons (10-20 steps) limit foresight
    - Simple Gaussian proposal distribution; hard to express structured priors
    - Works in simple settings (Go) but struggles with long-horizon real tasks
    """
    best_score = -math.inf
    best_action: np.ndarray = rng.standard_normal(action_dim).astype(np.float32)

    belief = encoder(observation)
    for _ in range(num_samples):
        actions: np.ndarray = rng.standard_normal((horizon, action_dim)).astype(np.float32)
        traj = world_model.simulate(observation, actions)
        score = critic(goal, traj[-1])
        if score > best_score:
            best_score = score
            best_action = actions[0]

    return best_action


# ---------------------------------------------------------------------------
# Discrete representation completeness theorem  (§4.2, Theorem 1)
# ---------------------------------------------------------------------------

def scale_out_token_length(
    input_dim: int,        # T * D  (length × feature dimension)
    vocab_size: int,       # M  (fixed vocabulary)
    target_precision: float,  # ε — minimum distinguishable distance
    max_value: float = 1.0,   # K  — bound on input norm
) -> int:
    """Compute N_ε: the minimum token sequence length for ε-complete representation.

    Theorem 1 (Case 2 — scale out): N_ε = TD * ⌈log_M(√TD · K̃ / ε̃)⌉
    where K̃ and ε̃ absorb constants from the proof.

    Key insight: N_ε grows as O(TD log TD) — polynomial in input size.
    Contrast with scale-up (larger vocabulary): requires M_ε ∝ O((TD)^D) —
    exponential growth.  Scale-out (longer sequences) is far more efficient
    and aligns with LLM design: extend context length, not vocabulary size.
    """
    if vocab_size < 2 or target_precision <= 0:
        raise ValueError("vocab_size >= 2 and target_precision > 0 required")
    k_tilde = math.sqrt(input_dim) * max_value
    inner = math.ceil(math.log(k_tilde / target_precision) / math.log(vocab_size))
    return input_dim * max(inner, 1)


# ---------------------------------------------------------------------------
# PAN architecture sketch  (§5)
# ---------------------------------------------------------------------------

@dataclass
class PanWorldModel:
    """Physical, Agentic, and Nested (PAN) world model — proposed architecture.  (§5)

    Design principles (§5):
    1. All modalities (video, audio, text, touch, …) as training data
    2. Mixed continuous (diffusion embeddings) + discrete (LLM tokens) representations
    3. Hierarchical generative model:
       - Lowest level: next-embedding predictor (latent diffusion) for perceptual dynamics
       - Middle level: next-token predictor (autoregressive Transformer) for symbolic structure
       - Highest level: LLM in 'thought space' for long-horizon planning and counterfactuals
    4. Generative loss grounded in observable data (not latent-only)
    5. RL (not MPC) to train agent from WM-simulated experience
    """
    modalities: list[str]     # e.g., ["video", "audio", "text", "touch"]
    belief_dim_continuous: int   # dimension of perceptual embedding (bottom level)
    vocab_size: int              # discrete token vocabulary (middle + top levels)
    max_context_length: int      # scale-out token budget for LLM backbone


# ---------------------------------------------------------------------------
# Examples / tests
# ---------------------------------------------------------------------------

def test_example_latent_collapse() -> None:
    """Degenerate (h*, f*) drives L_latent to zero regardless of data."""
    c = np.array([0.5, 0.5], dtype=np.float32)
    h_star, f_star = constant_collapse_solution(c)
    rng = np.random.default_rng(0)
    batch = [
        (rng.standard_normal(2).astype(np.float32),
         rng.standard_normal(2).astype(np.float32),
         rng.standard_normal(2).astype(np.float32))
        for _ in range(10)
    ]
    loss = latent_reconstruction_loss(h_star, f_star, batch)
    assert loss < 1e-10, f"Collapse solution should zero L_latent, got {loss}"


def test_example_generative_non_collapse() -> None:
    """Constant encoder gives non-zero L_gen when observations differ."""
    c = np.array([0.0, 0.0], dtype=np.float32)

    def h_star(o: np.ndarray) -> np.ndarray:
        return c.copy()

    def f_star(s: np.ndarray, a: np.ndarray) -> np.ndarray:
        return c.copy()

    def g_star(s: np.ndarray) -> np.ndarray:
        return c.copy()   # constant decoder → always predicts zeros

    o1 = np.array([1.0, 2.0], dtype=np.float32)
    o2 = np.array([3.0, 4.0], dtype=np.float32)   # different next observation
    batch = [(o1, np.zeros(2, dtype=np.float32), o2)]
    loss = generative_reconstruction_loss(h_star, f_star, g_star, batch)
    assert loss > 0, "Generative loss must be > 0 for diverse data"


def test_example_theorem2_bound() -> None:
    """L_latent ≤ L_gen + ε as asserted by Theorem 2."""
    assert latent_upper_bounded_by_generative(l_latent=0.05, l_gen=0.10, roundtrip_error=0.01)
    # Typical in practice: ε small, L_latent ≤ L_gen
    assert latent_upper_bounded_by_generative(l_latent=0.09, l_gen=0.10, roundtrip_error=0.01)


def test_example_scale_out_efficiency() -> None:
    """Scale-out token length grows polynomially, not exponentially."""
    n_eps = scale_out_token_length(input_dim=100, vocab_size=32, target_precision=0.01)
    assert n_eps > 0
    # For reasonable inputs the length should be manageable (< 10k tokens)
    assert n_eps < 10_000, f"Expected manageable length, got {n_eps}"


def test_example_world_model_simulate_shape() -> None:
    """Simulate returns a trajectory of length T'+1 (including initial belief)."""
    def enc(o: np.ndarray) -> np.ndarray:
        return o[:4]   # stub: take first 4 dims as belief

    def trans(s: np.ndarray, a: np.ndarray) -> np.ndarray:
        return s + 0.01 * a[:4]   # stub: small additive step

    wm = WorldModel(encoder=enc, transition=trans, decoder=None)
    rng = np.random.default_rng(42)
    obs: np.ndarray    = rng.standard_normal(8).astype(np.float32)
    actions: np.ndarray = rng.standard_normal((5, 8)).astype(np.float32)
    traj = wm.simulate(obs, actions)
    assert len(traj) == 6   # initial + 5 steps


# uncovered: JEPA architecture family (V-JEPA, DINO-WM, PLDM) — critiqued externally; not re-implemented
# uncovered: PAN full architecture details — referred to a forthcoming separate manuscript [19]
# uncovered: Theorem 1 formal proof — pure mathematics; code would not add insight
# uncovered: Proposition 1 / Proposition 2 formal proofs — KKT and construction proofs; captured in prose above
# uncovered: Theorem 2 formal proof (data processing inequality) — measure theory; not illuminated by code
# uncovered: MPC numerical optimisers (MPPI, CEM) — standard control algorithms, not the paper's contribution
# uncovered: gaming / 3D scene / physical world model survey (§3) — literature review, not algorithmic
