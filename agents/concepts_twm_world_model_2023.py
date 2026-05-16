"""
Robine et al. (2023) — "Transformer-based World Models Are Happy With 100k Interactions"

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

# ── POMDP / environment interface ─────────────────────────────────────────────

@dataclass
class POMDPConfig:
    """Partially observable MDP definition (§2)."""
    obs_channels:   int   = 3        # RGB image observations o_t
    obs_height:     int   = 64
    obs_width:      int   = 64
    num_actions:    int   = 18       # discrete action space |A| (Atari)
    latent_classes: int   = 32       # paper: categorical classes per z_t token  (§2)
    latent_tokens:  int   = 32       # paper: number of discrete latent tokens per step

# ── Discrete latent state ─────────────────────────────────────────────────────

class LatentState(NamedTuple):
    """Compact discrete representation z_t produced by CNN encoder (§2).

    paper: "stochastic, discrete latent states z_{t-ℓ:t}"
    Each token is a one-hot over `latent_classes` categories.
    """
    tokens:  np.ndarray   # shape: (latent_tokens, latent_classes) — one-hot integers
    step:    int          # time index t

def encode_observation(obs: np.ndarray, cfg: POMDPConfig) -> LatentState:
    """CNN encoder φ: o_t → z_t (stub; CNN internals are not the paper's focus)."""
    raise NotImplementedError

def decode_latent(z: LatentState, cfg: POMDPConfig) -> np.ndarray:
    """CNN decoder: z_t → reconstructed observation ô_t."""
    raise NotImplementedError

# ── Multimodal token sequence fed into the Transformer ────────────────────────

@dataclass
class TransformerInput:
    """The three modalities interleaved at each step (§2, Figure 1).

    paper: "not only the compact latent states and the taken actions but also
    the experienced or predicted rewards are fed into the transformer"
    Modalities: z_{t-ℓ:t}, a_{t-ℓ:t}, r_{t-ℓ:t}
    """
    latent_states: list[LatentState]   # z_{t-ℓ:t}  — stochastic discrete token
    actions:       list[int]            # a_{t-ℓ:t}  — discrete action index
    rewards:       list[float]          # r_{t-ℓ:t}  — scalar, feedback to transformer

    history_length: int = 16            # paper: ℓ (context window size)

# ── Transformer-XL world model (TWM) ─────────────────────────────────────────

@dataclass
class TWMConfig:
    """Hyperparameters for the transformer-based world model (§2, §A).

    paper: "By utilizing the Transformer-XL architecture, it is able to learn
    long-term dependencies while staying computationally efficient."
    """
    num_layers:     int   = 4     # transformer depth
    d_model:        int   = 512   # hidden dimension
    num_heads:      int   = 8     # multi-head self-attention heads
    history_length: int   = 16    # ℓ — context steps fed to transformer
    mem_length:     int   = 16    # Transformer-XL memory segment length (§2)

@dataclass
class TWMOutput:
    """Outputs predicted from the deterministic hidden state h_t (§2, Figure 1).

    paper: "Predictions of the reward r_t, discount factor γ_t, and next
    latent state z_{t+1} are computed based on h_t using MLPs."
    """
    next_latent_logits: np.ndarray   # shape: (latent_tokens, latent_classes) — z_{t+1}
    reward_logit:       float        # r̂_t — predicted scalar reward
    discount_logit:     float        # γ̂_t — predicted discount factor (episode end proxy)
    hidden_state:       np.ndarray   # h_t — deterministic hidden state from transformer

def twm_step(
    inputs: TransformerInput,
    memory: np.ndarray,              # Transformer-XL memory from previous segment
    cfg: TWMConfig,
) -> TWMOutput:
    """One step of the autoregressive world model (§2).

    Autoregressive: transformer attends to all three modalities at all prior steps.
    Memory: Transformer-XL recurrence makes long-horizon dependencies tractable.
    """
    raise NotImplementedError

# ── Reward feedback loop ───────────────────────────────────────────────────────

def build_reward_feedback_sequence(
    z_seq:    list[LatentState],
    a_seq:    list[int],
    r_seq:    list[float],            # contains real rewards during training,
                                      # predicted rewards r̂ during imagination
) -> TransformerInput:
    """Reward fed back so transformer can track cumulative emission (§2, contribution 2).

    paper: "our world model is provided with information on how much reward has
    already been emitted by feeding back predicted rewards into the world model."
    """
    return TransformerInput(
        latent_states=z_seq,
        actions=a_seq,
        rewards=r_seq,
        history_length=len(z_seq),
    )

# ── Balanced KL divergence loss ───────────────────────────────────────────────

@dataclass
class BalancedKLConfig:
    """Reparametrised balanced KL loss (§2, contribution 3).

    paper: "We rewrite the balanced KL divergence loss of DreamerV2 to allow
    us to fine-tune the relative weight of the involved entropy and cross-entropy terms."
    α₁ controls entropy weight; α₂ controls KL/consistency weight; α₃ latent weight.
    """
    entropy_coef:     float = 0.5    # α₁  — weight on H[z_t]
    consistency_coef: float = 0.5    # α₂  — weight on KL(z_t || z̄_t)
    latent_coef:      float = 1.0    # α₃  — overall latent loss scale

def balanced_kl_loss(
    logits_posterior:  np.ndarray,   # q(z_t | o_t)  — encoder posterior
    logits_prior:      np.ndarray,   # p(z_t | h_t)  — transformer prior
    cfg: BalancedKLConfig,
) -> float:
    """Balanced KL: decouple entropy and cross-entropy terms for easier tuning (§2)."""
    raise NotImplementedError

# ── Thresholded entropy loss ───────────────────────────────────────────────────

@dataclass
class EntropyThresholdConfig:
    """Policy entropy stabilisation (§2, contribution 4).

    paper: "We introduce a new thresholded entropy loss that stabilizes the
    policy's entropy during training and hereby simplifies hyperparameter selection."
    """
    actor_entropy_coef:      float = 1e-3   # η  — entropy loss weight
    actor_entropy_threshold: float = 0.5    # Γ  — minimum acceptable entropy

def thresholded_entropy_loss(
    policy_entropy: float,
    cfg: EntropyThresholdConfig,
) -> float:
    """Apply entropy penalty only when entropy drops below threshold Γ (§2).

    Avoids over-penalising a policy that is already sufficiently exploratory.
    """
    if policy_entropy >= cfg.actor_entropy_threshold:
        return 0.0
    return cfg.actor_entropy_coef * (cfg.actor_entropy_threshold - policy_entropy)

# ── Recency-weighted experience sampling ──────────────────────────────────────

@dataclass
class DatasetSampler:
    """Balanced sampling from a growing replay buffer (§2, contribution 5).

    paper: "We propose a new effective sampling procedure for the growing dataset
    of experience, which balances the training distribution to shift the focus
    towards the latest experience."
    dataset_size: T — total transitions collected so far.
    """
    dataset_size:  int    = 0
    batch_size:    int    = 16    # N  — world-model batch size
    ac_batch_size: int    = 32    # M  — actor-critic batch size

def recency_weighted_sample(
    replay_buffer: list[tuple[LatentState, int, float]],   # (z_t, a_t, r_t)
    sampler:       DatasetSampler,
    temperature:   float = 1.0,    # τ  — temperature for recency weight (§2)
) -> list[tuple[LatentState, int, float]]:
    """Sample recent transitions with higher probability (§2).

    Older transitions are still included but downweighted by temperature τ.
    """
    raise NotImplementedError

# ── Imagination rollout ────────────────────────────────────────────────────────

@dataclass
class ImaginationRollout:
    """Trajectory produced by the TWM in latent space (§2).

    paper: "TWM generates meaningful, new experience, which is used to train a policy"
    Policy is trained purely on imagined trajectories; no environment interaction.
    """
    horizon:          int           = 15      # H  — imagination rollout length
    latent_states:    list[LatentState] = field(default_factory=list)
    actions:          list[int]         = field(default_factory=list)
    rewards:          list[float]       = field(default_factory=list)
    discounts:        list[float]       = field(default_factory=list)

def imagine_trajectory(
    world_model: TWMConfig,
    policy:      object,              # π_θ — actor network
    z0:          LatentState,         # seed observation encoded to latent
    horizon:     int = 15,
) -> ImaginationRollout:
    """Roll out H steps in imagination; stop early if episode end predicted (§2)."""
    raise NotImplementedError

# ── Policy / actor-critic training ────────────────────────────────────────────

@dataclass
class ActorCriticConfig:
    """Actor-critic trained in imagination, not used at inference (§2, contribution 1).

    paper: "Running our policy is computationally efficient, as the transformer
    is not needed at inference time."
    The transformer world model is used only during training (imagination);
    inference uses the policy network alone.
    """
    ac_horizon:   int   = 15     # H  — rollout length for actor-critic
    discount:     float = 0.997  # γ  — discount factor for returns

# ── Full training loop ─────────────────────────────────────────────────────────

@dataclass
class TWMTrainingState:
    """Global training state for the TWM agent (§2, Algorithm 1 structure)."""
    real_interactions:   int   = 0          # capped at 100k for Atari 100k
    replay_buffer:       list[object] = field(default_factory=list)
    twm_config:          TWMConfig     = field(default_factory=TWMConfig)
    ac_config:           ActorCriticConfig = field(default_factory=ActorCriticConfig)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_latent_state_shape() -> None:
    # illustrates the discrete latent structure: T tokens × C classes
    cfg = POMDPConfig()
    tokens = np.zeros((cfg.latent_tokens, cfg.latent_classes), dtype=np.int32)
    z = LatentState(tokens=tokens, step=0)
    assert z.tokens.shape == (cfg.latent_tokens, cfg.latent_classes)

def test_example_transformer_input_three_modalities() -> None:
    # illustrates that all three modalities (z, a, r) are interleaved as input
    cfg = POMDPConfig()
    history = 4
    z_seq = [LatentState(np.zeros((cfg.latent_tokens, cfg.latent_classes)), t) for t in range(history)]
    a_seq = [0] * history
    r_seq = [0.0] * history
    inp = TransformerInput(z_seq, a_seq, r_seq, history_length=history)
    assert len(inp.latent_states) == len(inp.actions) == len(inp.rewards) == history

def test_example_thresholded_entropy() -> None:
    # illustrates zero loss when entropy is above threshold
    cfg = EntropyThresholdConfig(actor_entropy_coef=1e-3, actor_entropy_threshold=0.5)
    assert thresholded_entropy_loss(1.0, cfg) == 0.0  # entropy > threshold → no penalty
    loss_below = thresholded_entropy_loss(0.2, cfg)
    assert loss_below > 0.0                            # entropy < threshold → penalty

def test_example_reward_feedback() -> None:
    # illustrates that rewards are fed back into the transformer context
    cfg = POMDPConfig()
    z_seq = [LatentState(np.zeros((cfg.latent_tokens, cfg.latent_classes)), t) for t in range(3)]
    a_seq = [1, 2, 0]
    r_seq = [0.0, 1.0, 0.0]          # predicted rewards re-injected at each step
    inp = build_reward_feedback_sequence(z_seq, a_seq, r_seq)
    assert inp.rewards == [0.0, 1.0, 0.0]

def test_example_twm_output_fields() -> None:
    # illustrates the three prediction heads on h_t: next-z, reward, discount
    out = TWMOutput(
        next_latent_logits=np.zeros((32, 32)),
        reward_logit=0.5,
        discount_logit=0.99,
        hidden_state=np.zeros(512),
    )
    assert out.next_latent_logits.shape == (32, 32)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Transformer-XL memory recurrence internals — standard architecture, not paper contribution
# uncovered: CNN encoder/decoder architecture details — standard component, appendix only
# uncovered: MLP reward/discount/next-z prediction heads — straightforward MLPs applied to h_t
# uncovered: aggregate metric computation (mean HNS, IQM, optimality gap) — evaluation statistics
# uncovered: hyperparameter search and ablation tables — empirical, no code insight gained
