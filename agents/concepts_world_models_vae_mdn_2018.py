"""
Ha and Schmidhuber (2018) — "World Models"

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

# ── Agent architecture: V-M-C decomposition ───────────────────────────────────

# paper §"Agent Model": the agent has three components.
# V  = Vision — a VAE that compresses each observation frame to latent z
# M  = Memory — an MDN-RNN that predicts future z given past (z, a, h)
# C  = Controller — a tiny linear model mapping (z, h) → action a


# ── V model: Variational Autoencoder ──────────────────────────────────────────

@dataclass
class VAELatentCode:
    """
    Output of the VAE encoder: a stochastic latent vector z ∈ ℝ^Z (§"VAE (V) Model").
    The encoder outputs (μ, log σ²); z is sampled via the reparameterisation trick.
    """
    mean:     np.ndarray   # μ  — shape (Z,)
    log_var:  np.ndarray   # log σ²  — shape (Z,)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """z = μ + σ * ε, ε ~ N(0, I)  — reparameterisation trick."""
        std = np.exp(0.5 * self.log_var)
        eps = rng.standard_normal(self.mean.shape).astype(np.float32)
        return self.mean + std * eps


class VAE:
    """Stub for the Vision (V) model — a convolutional VAE (§"VAE (V) Model")."""
    latent_dim: int

    def __init__(self, latent_dim: int = 32) -> None:
        self.latent_dim = latent_dim   # paper uses Z=32 for CarRacing

    def encode(self, obs: np.ndarray) -> VAELatentCode:
        """Compress an H×W×C image observation to latent code (μ, log σ²)."""
        # paper: "compress what the agent sees at each time frame"
        Z = self.latent_dim
        return VAELatentCode(
            mean    = np.zeros(Z, dtype=np.float32),
            log_var = np.zeros(Z, dtype=np.float32),
        )

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Reconstruct observation from z — used to train V, not for control."""
        # paper: decoder reconstructs frame from z; loss = reconstruction + KL
        return np.zeros((64, 64, 3), dtype=np.float32)


# ── M model: MDN-RNN ──────────────────────────────────────────────────────────

class MDNOutput(NamedTuple):
    """
    Output of the Mixture Density Network head on top of the RNN (§"MDN-RNN (M) Model").
    Models p(z_{t+1} | a_t, z_t, h_t) as a mixture of Gaussians.
    Bishop (1994); applied here to sequence prediction (graves_rnn).
    """
    pi:    np.ndarray   # mixture weights  — shape (K,), sums to 1
    mu:    np.ndarray   # means            — shape (K, Z)
    sigma: np.ndarray   # standard devs    — shape (K, Z)

@dataclass
class MDNRNN:
    """
    Memory (M) model: LSTM + MDN output layer (§"MDN-RNN (M) Model").
    Predicts a distribution over the next latent code given current inputs.
    Temperature τ controls sampling stochasticity during dream generation.
    """
    hidden_dim:   int = 256
    latent_dim:   int = 32
    num_mixtures: int = 5    # K mixture components
    # paper: τ (temperature) adjusts model uncertainty during dream training
    temperature:  float = 1.0

    # RNN hidden state h_t — updated at each step
    _hidden: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.float32))

    def step(self, z: np.ndarray, action: np.ndarray) -> tuple[MDNOutput, np.ndarray]:
        """
        Advance M one step: consume (z_t, a_t), update h, output MDN params.
        Modelled as: P(z_{t+1} | a_t, z_t, h_t)
        """
        # In practice this is an LSTM forward pass + linear → MDN heads;
        # stubbed here — structure is the point.
        K, Z = self.num_mixtures, self.latent_dim
        mdn = MDNOutput(
            pi    = np.ones(K, dtype=np.float32) / K,
            mu    = np.zeros((K, Z), dtype=np.float32),
            sigma = np.ones((K, Z), dtype=np.float32),
        )
        new_hidden = self._hidden   # placeholder: LSTM would update this
        return mdn, new_hidden

    def sample_next_z(self, mdn: MDNOutput, rng: np.random.Generator) -> np.ndarray:
        """
        Draw z_{t+1} from the mixture.  Temperature τ scales σ before sampling.
        """
        k = rng.choice(len(mdn.pi), p=mdn.pi)
        sigma_scaled = mdn.sigma[k] * self.temperature
        eps: np.ndarray = np.array(rng.standard_normal(mdn.mu[k].shape), dtype=np.float32)
        result: np.ndarray = np.array(mdn.mu[k] + sigma_scaled * eps, dtype=np.float32)
        return result


# ── C model: Controller ───────────────────────────────────────────────────────

@dataclass
class Controller:
    """
    Controller (C): a single linear layer mapping [z_t, h_t] → a_t (§"Controller (C) Model").
    Kept intentionally tiny so that complexity resides in V and M.
    Optimised by CMA-ES (Covariance-Matrix Adaptation Evolution Strategy),
    not by backpropagation — avoids credit assignment through the RNN.
    """
    latent_dim: int = 32
    hidden_dim: int = 256
    action_dim: int = 3   # CarRacing: [steer, throttle, brake]

    # W_c and b_c — the only learned parameters of C (Eq. in §"Controller")
    W_c: np.ndarray = field(init=False)
    b_c: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        input_dim = self.latent_dim + self.hidden_dim
        self.W_c = np.zeros((self.action_dim, input_dim), dtype=np.float32)
        self.b_c = np.zeros(self.action_dim, dtype=np.float32)

    def action(self, z: np.ndarray, h: np.ndarray) -> np.ndarray:
        """a_t = W_c [z_t, h_t] + b_c  — Equation from §"Controller (C) Model"."""
        combined: np.ndarray = np.concatenate([z, h])
        result: np.ndarray = self.W_c @ combined + self.b_c
        return result


# ── Full agent rollout ─────────────────────────────────────────────────────────

@dataclass
class WorldModelAgent:
    """
    Puts V, M, and C together for an episode rollout (§"Putting V, M, and C Together").
    Pseudocode from the paper's verbatim rollout() function is captured here.
    """
    vision:     VAE
    memory:     MDNRNN
    controller: Controller

    def rollout(self, env_obs_sequence: list[np.ndarray],
                rng: np.random.Generator) -> float:
        """
        Returns cumulative reward (pseudocode from paper):
          z = vae.encode(obs)
          a = controller.action([z, h])
          h = rnn.forward([a, z, h])
        """
        h = np.zeros(self.memory.hidden_dim, dtype=np.float32)
        cumulative_reward = 0.0
        for obs in env_obs_sequence:
            code = self.vision.encode(obs)
            z    = code.sample(rng)
            a    = self.controller.action(z, h)
            # env step would happen here; reward returned by environment
            mdn, h = self.memory.step(z, a)
            cumulative_reward += 0.0   # placeholder — env provides reward
        return cumulative_reward


# ── Dream training (in-dream policy optimisation) ─────────────────────────────

class DreamTraining:
    """
    The paper's key insight: train C entirely inside the M-generated "hallucinated
    dream" (§"Training Inside of a Dream").
    The world model (V+M) replaces the real environment; the controller never
    observes real observations during dream training — only imagined z from M.
    Temperature τ > 1 is used during dream training for robustness.
    """
    temperature: float = 1.15   # paper uses τ=1.15 for DoomTakeCover dream training


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_vae_encode_sample() -> None:
    # illustrates VAE latent sampling via reparameterisation
    rng = np.random.default_rng(0)
    vae = VAE(latent_dim=32)
    code = vae.encode(np.zeros((64, 64, 3), dtype=np.float32))
    z = code.sample(rng)
    assert z.shape == (32,)

def test_example_mdn_rnn_step() -> None:
    # illustrates MDN-RNN producing mixture parameters
    rng = np.random.default_rng(1)
    m = MDNRNN(latent_dim=32, hidden_dim=256, num_mixtures=5)
    z = np.zeros(32, dtype=np.float32)
    a = np.zeros(3, dtype=np.float32)
    mdn, h = m.step(z, a)
    assert mdn.pi.shape == (5,)
    assert mdn.mu.shape  == (5, 32)

def test_example_sample_next_z() -> None:
    # illustrates stochastic z sampling with temperature
    rng = np.random.default_rng(2)
    m   = MDNRNN(latent_dim=4, num_mixtures=2, temperature=1.0)
    mdn = MDNOutput(
        pi    = np.array([0.5, 0.5], dtype=np.float32),
        mu    = np.zeros((2, 4), dtype=np.float32),
        sigma = np.ones((2, 4), dtype=np.float32),
    )
    z_next = m.sample_next_z(mdn, rng)
    assert z_next.shape == (4,)

def test_example_controller_action() -> None:
    # illustrates tiny linear controller mapping (z, h) → action
    c = Controller(latent_dim=32, hidden_dim=256, action_dim=3)
    z = np.zeros(32, dtype=np.float32)
    h = np.zeros(256, dtype=np.float32)
    a = c.action(z, h)
    assert a.shape == (3,)

def test_example_dream_temperature() -> None:
    # illustrates that dream training uses τ > 1 for exploration
    dream = DreamTraining()
    assert dream.temperature > 1.0

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: CMA-ES optimisation of controller weights — population-based ES; well-known algorithm, not the paper's contribution
# uncovered: VAE convolutional architecture — standard encoder/decoder design; not novel
# uncovered: LSTM internals — standard LSTM; MDN head is the paper's distinctive choice
# uncovered: KL divergence VAE loss — standard ELBO; not the paper's contribution
# uncovered: CarRacing and DoomTakeCover environment-specific experiment details — empirical evaluation, not conceptual
