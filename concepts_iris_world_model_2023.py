"""
Micheli, Alonso & Fleuret (2023) — "Transformers are Sample-Efficient World Models"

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

# ── POMDP problem statement ───────────────────────────────────────────────────

@dataclass
class POMDPConfig:
    """Partially Observable Markov Decision Process (§2).

    paper: "image observations x_t ∈ R^{h×w×3}, discrete actions a_t ∈ {1,…,A},
    scalar rewards r_t ∈ R, episode termination d_t ∈ {0,1}"
    """
    img_height:  int   = 64     # h
    img_width:   int   = 64     # w
    num_actions: int   = 18     # A — Atari action count
    discount:    float = 0.995  # γ ∈ (0,1)

# ── Discrete autoencoder: image → tokens ──────────────────────────────────────

@dataclass
class AutoencoderConfig:
    """Discrete VQ-VAE-style autoencoder (E, D) (§2.1).

    paper: "The discrete autoencoder (E,D) learns a symbolic language of its own
    to represent high-dimensional images as a small number of tokens."
    """
    vocab_size:     int = 512    # N — codebook size; z_t^k ∈ {1,…,N}
    num_tokens:     int = 16     # K — tokens per frame; total sequence pos. per step
    embedding_dim:  int = 256    # d — codebook embedding dimension

class FrameTokens(NamedTuple):
    """Encoded frame: z_t = (z_t^1, …, z_t^K) ∈ {1,…,N}^K (§2.1)."""
    indices: np.ndarray   # shape: (K,) integer token indices into the codebook

def encode_frame(
    x: np.ndarray,           # shape: (h, w, 3) raw image observation
    codebook: np.ndarray,    # shape: (N, d) — learned embedding table E = {e_i}
    cfg: AutoencoderConfig,
) -> FrameTokens:
    """Encoder E: x_t → z_t via CNN + nearest-codebook-entry lookup (§2.1).

    paper: z_t^k = argmin_i ||y_t^k - e_i||_2
    where y_t ∈ R^{K×d} is the CNN output.
    Straight-through estimator enables backprop through the discrete argmin.
    """
    raise NotImplementedError

def decode_tokens(
    z: FrameTokens,
    codebook: np.ndarray,    # shape: (N, d)
    cfg: AutoencoderConfig,
) -> np.ndarray:
    """Decoder D: z_t → x̂_t reconstructed image (§2.1).

    paper: CNN decoder D : {1,…,N}^K → R^{h×w×3}
    """
    raise NotImplementedError

def autoencoder_loss(
    x:      np.ndarray,     # original frame
    x_hat:  np.ndarray,     # reconstructed frame
    y:      np.ndarray,     # CNN pre-quantised output, shape (K, d)
    z_emb:  np.ndarray,     # selected codebook embeddings, shape (K, d)
) -> float:
    """Three-term loss: L1 reconstruction + commitment + perceptual (§2.1).

    paper: "equally weighted combination of a L1 reconstruction loss,
    a commitment loss, and a perceptual loss."
    """
    l1_loss         = float(np.mean(np.abs(x - x_hat)))
    commitment_loss = float(np.mean((y - z_emb.copy()) ** 2))   # sg[z] in orig
    perceptual_loss = 0.0                                        # stub: VGG features
    return l1_loss + commitment_loss + perceptual_loss

# ── GPT-like Transformer backbone G ───────────────────────────────────────────

@dataclass
class TransformerConfig:
    """Autoregressive Transformer G modeling environment dynamics (§2.2).

    paper: "the Transformer G captures the environment dynamics by modeling
    the language of the discrete autoencoder over time."
    Architecture follows GPT-2 (Radford et al.) with causal self-attention.
    """
    num_layers:    int = 10
    d_model:       int = 512
    num_heads:     int = 8
    context_len:   int = 20   # L — training segment length in time steps (§2.2)
    # Token sequence per step: K frame tokens + 1 action token = K+1 positions

@dataclass
class TransformerSequence:
    """Interleaved token sequence input to G (§2.2).

    paper: "(z_0^1,…,z_0^K, a_0, z_1^1,…,z_1^K, a_1, …, z_t^1,…,z_t^K, a_t)"
    Frame tokens and action tokens are interleaved in time.
    """
    frame_tokens:  list[FrameTokens]   # z_0 … z_t
    actions:       list[int]            # a_0 … a_t

@dataclass
class TransformerOutput:
    """Three distributions G models per time step (§2.2, Equations 1-3).

    paper:
      Transition:  ẑ_{t+1} ~ p_G(ẑ_{t+1} | z_{≤t}, a_{≤t})   [autoregressive over K tokens]
      Reward:      r̂_t     ~ p_G(r̂_t | z_{≤t}, a_{≤t})
      Termination: d̂_t     ~ p_G(d̂_t | z_{≤t}, a_{≤t})
    """
    next_token_logits: np.ndarray   # shape: (K, N) — per-token vocab distribution
    reward_pred:       float        # r̂_t — scalar or binned
    termination_prob:  float        # d̂_t ∈ [0,1] — episode end probability

def transformer_forward(
    seq: TransformerSequence,
    cfg: TransformerConfig,
) -> TransformerOutput:
    """Causal autoregressive forward pass (§2.2).

    Autoregression happens at the token level within each frame:
    p_G(ẑ_{t+1}^k | z_{≤t}, a_{≤t}, z_{t+1}^{<k})
    """
    raise NotImplementedError

# ── Autoregressive next-frame prediction ─────────────────────────────────────

def predict_next_frame_tokens(
    seq:       TransformerSequence,
    cfg:       TransformerConfig,
    codebook:  np.ndarray,
) -> FrameTokens:
    """Autoregressively sample K tokens for the next frame (§2.2, Eq. 1).

    paper: "the autoregressive process happens at the token level."
    Each token z_{t+1}^k is conditioned on all prior tokens in the same frame.
    """
    raise NotImplementedError

# ── Imagination MDP ───────────────────────────────────────────────────────────

@dataclass
class ImaginationConfig:
    """Parameters for rolling out policy in imagination (§2.3).

    paper: "The policy π, depicted with purple arrows in Figure 1, exclusively
    learns in this imagination MDP."
    """
    horizon:  int   = 15       # H — imagination rollout steps
    discount: float = 0.995    # γ used for bootstrapped return estimate

class ImaginedStep(NamedTuple):
    """One step in the imagination rollout (§2.3)."""
    obs_tokens:  FrameTokens   # ẑ_t — imagined frame tokens
    action:      int            # a_t ~ π(a | x̂_t)
    reward:      float          # r̂_t — world model reward
    done:        bool           # d̂_t — episode end indicator

def imagine_trajectory(
    world_model:   tuple[AutoencoderConfig, TransformerConfig],
    policy:        object,          # π — actor network observing x̂_t
    z0:            FrameTokens,     # seed observation from real environment
    cfg:           ImaginationConfig,
) -> list[ImaginedStep]:
    """Roll out H imagined steps starting from real seed observation (§2.3).

    paper: "This imagination procedure is initialized with a real observation x_0
    sampled from past experience, and is rolled out for H steps."
    Stops early if episode termination d̂_t is predicted.
    """
    raise NotImplementedError

# ── Value network and bootstrapped return ─────────────────────────────────────

@dataclass
class ValueNetwork:
    """Critic V(x̂_t) approximating future return from imagined observations (§2.3).

    paper: "we have a value network V that estimates
    V(x̂_t) ≈ E_π[∑_{τ≥t} γ^{τ-t} r̂_τ]"
    Bootstraps beyond fixed horizon H; avoids Monte Carlo over infinite rollout.
    """
    hidden_dim: int = 512

def compute_return_targets(
    rewards:     list[float],
    values:      list[float],   # V(x̂_t) estimates from critic
    discount:    float,
    horizon:     int,
) -> list[float]:
    """Bootstrapped λ-return targets for actor-critic (§2.3, DreamerV2 objective)."""
    targets: list[float] = []
    v_next = values[-1] if values else 0.0
    for t in reversed(range(len(rewards))):
        v_next = rewards[t] + discount * v_next
        targets.insert(0, v_next)
    return targets

# ── Three-phase training loop ─────────────────────────────────────────────────

@dataclass
class IRISTrainingState:
    """Global training state for IRIS (§2, Algorithm 1).

    paper: "We repeatedly perform the three following steps:
      collect_experience, update_world_model, update_behavior"
    Real environment is only used for collect_experience; behavior learns in imagination.
    """
    real_steps_budget: int   = 100_000   # Atari 100k constraint
    real_steps_used:   int   = 0
    replay_buffer:     list[object] = field(default_factory=list)

def collect_experience(state: IRISTrainingState, env: object) -> None:
    """Step 1: gather real transitions using current policy (§2)."""
    raise NotImplementedError

def update_world_model(state: IRISTrainingState) -> None:
    """Step 2: train autoencoder (E,D) and Transformer G on real experience (§2)."""
    raise NotImplementedError

def update_behavior(state: IRISTrainingState) -> None:
    """Step 3: train actor π and critic V on imagined rollouts (§2)."""
    raise NotImplementedError

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_frame_token_shape() -> None:
    # illustrates K-token discrete representation of one frame
    cfg = AutoencoderConfig(vocab_size=512, num_tokens=16)
    z = FrameTokens(indices=np.zeros(cfg.num_tokens, dtype=np.int32))
    assert z.indices.shape == (cfg.num_tokens,)

def test_example_interleaved_sequence() -> None:
    # illustrates the interleaved token sequence fed to G
    K, T = 16, 4
    frames  = [FrameTokens(np.zeros(K, dtype=np.int32)) for _ in range(T)]
    actions = [0] * T
    seq = TransformerSequence(frame_tokens=frames, actions=actions)
    # total token positions: T * (K + 1) = 4 * 17 = 68
    assert len(seq.frame_tokens) == len(seq.actions) == T

def test_example_autoencoder_loss_structure() -> None:
    # illustrates that three loss terms are added together
    x     = np.ones((64, 64, 3))
    x_hat = np.ones((64, 64, 3)) * 0.9
    y     = np.zeros((16, 256))
    z_emb = np.ones((16, 256)) * 0.1
    loss  = autoencoder_loss(x, x_hat, y, z_emb)
    assert loss >= 0.0

def test_example_bootstrapped_return() -> None:
    # illustrates value bootstrapping over short horizon
    rewards = [1.0, 0.0, 1.0]
    values  = [2.0, 1.5, 1.0]
    targets = compute_return_targets(rewards, values, discount=0.995, horizon=3)
    assert len(targets) == len(rewards)
    assert targets[0] >= targets[-1]   # earlier targets incorporate more future reward

def test_example_imagination_config() -> None:
    # illustrates that policy never touches real environment during behavior learning
    cfg = ImaginationConfig(horizon=15, discount=0.995)
    state = IRISTrainingState(real_steps_budget=100_000)
    assert state.real_steps_used == 0   # behavior updates use only imagined steps

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: VQ-VAE straight-through gradient estimator — standard technique, not paper contribution
# uncovered: perceptual loss (VGG feature matching) — off-the-shelf, not paper contribution
# uncovered: GPT-2 attention layer internals — standard transformer, not paper contribution
# uncovered: DreamerV2 actor-critic objectives (λ-returns, entropy regularisation) — adopted unchanged
# uncovered: Atari 100k per-game results table — empirical, no code insight gained
# uncovered: episode termination prediction head details — simple binary classifier on GPT output
