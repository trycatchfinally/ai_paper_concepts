"""
Reed et al. (2022) — "A Generalist Agent" (Gato)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
import numpy as np


# ── Core hypothesis ────────────────────────────────────────────────────────────
# §1: a single transformer sequence model trained on diverse data across modalities,
# embodiments, and tasks can achieve generalist behaviour across all of them.
# The key insight from large language models: generic models that can leverage more
# computation eventually overtake domain-specific models ("Bitter Lesson" — Sutton 2019).
# Gato = 1.2B parameter decoder-only transformer, same weights for all tasks.
# Trained purely supervised (offline behaviour cloning), not RL.

@dataclass
class GatoOverview:
    """§1 / §2: high-level design of Gato."""
    n_tasks:        int   = 604    # distinct tasks trained on
    n_parameters:   int   = 1_200_000_000  # 1.2B parameters
    architecture:   str   = "decoder-only transformer, 24 layers, embed_dim=2048"
    training:       str   = "supervised (offline BC from expert/near-expert trajectories)"
    real_time:      bool  = True   # constrained to 1.2B for real-time robot control
    key_principle:  str   = "serialize all modalities into flat token sequence; train like LM"


# ── Tokenization ──────────────────────────────────────────────────────────────
# §2.1: the core design choice — all modalities map into the same integer token space.

class ModalityTokenRange(str, Enum):
    TEXT       = "text"         # SentencePiece, 32000 subwords → int in [0, 32000)
    DISCRETE   = "discrete"     # Atari buttons, flattened integers in [0, 1024)
    CONTINUOUS = "continuous"   # proprioception / torques: mu-law encode → 1024 bins → [32000, 33024)
    IMAGE      = "image"        # 16×16 non-overlapping patches, pixel-normalized, not predicted


def discretize_continuous(
    value:    float,
    n_bins:   int = 1024,
    low:      float = -1.0,
    high:     float = 1.0,
    offset:   int   = 32000,   # shift into continuous token range [32000, 33024)
) -> int:
    """
    §2.1: discretize a mu-law encoded float to 1024 uniform bins, then shift.
    Continuous values land in [32000, 33024) to distinguish from text [0, 32000).
    """
    clipped = max(low, min(high, value))
    bin_idx = int((clipped - low) / (high - low) * n_bins)
    bin_idx = min(bin_idx, n_bins - 1)
    return offset + bin_idx


def mu_law_encode(
    value: float,
    mu:    float = 255.0,
) -> float:
    """
    §2.1 / Figure 14: mu-law companding maps values to [-1, 1].
    Compresses large values; preserves fine resolution near zero.
    Applied before discretization for continuous control values.
    """
    return float(np.sign(value) * np.log1p(mu * np.abs(value)) / np.log1p(mu))


# ── Canonical sequence ordering ───────────────────────────────────────────────
# §2.1: the order in which tokens are concatenated matters.
# Canonical order: text in natural order; image patches in raster order;
# tensors in row-major order; nested structures in lexicographic key order;
# agent timestep = observation tokens + separator + action tokens;
# agent episode = timesteps in time order.

@dataclass
class AgentTimestep:
    """
    §2.1: one timestep in an agent episode.
    Tokenized as: [obs_tokens..., SEPARATOR, action_tokens...]
    Observation tokens: image patches + proprioception tokens (in lexicographic key order).
    Action tokens: per-DoF continuous or discrete actions.
    """
    obs_tokens:    list[int]   # tokenized observations
    action_tokens: list[int]   # tokenized actions
    SEPARATOR:     int = -1    # placeholder — actual separator token from vocabulary


# ── Embedding and input representation ────────────────────────────────────────
# §2.2: each token is embedded differently by modality before entering the transformer.
# Text / discrete / continuous tokens → learned embedding table + local position encoding.
# Image patch tokens → single ResNet block → vector + within-image position encoding.
# The same transformer then processes all token types uniformly.
# Training target: only text tokens and action tokens are predicted (loss mask = 1).
# Observation tokens and image tokens are inputs but not targets (masked out of loss).

@dataclass
class EmbeddingConfig:
    """§2.2: per-modality embedding strategy."""
    text_discrete_continuous:  str = "lookup table + learnable local position encoding"
    image_patches:             str = "ResNet block per patch + within-image position encoding"
    predicted_targets:         str = "text tokens and action tokens only"
    masked_from_loss:          str = "image tokens, non-text observation tokens"


# ── Training loss ─────────────────────────────────────────────────────────────
# §2.3: standard autoregressive LM loss, but with masking.
# L = -Σ_{b,l} m(b,l) log P(s^b_l | s^b_{<l}; θ)
# m(b, l) = 1 iff token at position l is a text token or a logged agent action.
# This means image observations and proprioception tokens never contribute to the loss.
# Only the agent's chosen actions (what to do) and text responses are supervised.

def masked_token_loss(
    log_probs: np.ndarray,   # log P(s_l | s_{<l}) for each token position
    mask:      np.ndarray,   # m(b,l): 1 = action/text; 0 = observation/image
) -> float:
    """§2.3: negative log-likelihood only over masked (action/text) token positions."""
    return float(-np.sum(mask * log_probs) / (mask.sum() + 1e-12))


# ── Prompt conditioning ───────────────────────────────────────────────────────
# §2.3: instead of one-hot task IDs, Gato uses prompt conditioning.
# During training: 25% of sequences have a prompt sequence prepended from the same task.
# Half of prompts come from the END of an episode (goal conditioning).
# Half are uniformly sampled from the episode.
# During evaluation: a successful demonstration is prepended as the prompt by default.
# This lets a single network be steered toward different tasks at inference time.

@dataclass
class PromptConditioningConfig:
    """§2.3: prompt conditioning strategy replacing explicit task identifiers."""
    fraction_with_prompt:    float = 0.25   # fraction of training sequences with prepended prompt
    fraction_end_of_episode: float = 0.50   # of prompted seqs: half come from episode end
    fraction_uniform:        float = 0.50   # of prompted seqs: half uniformly sampled
    eval_prompt:             str   = "first 1024 tokens of a successful demonstration"
    rationale:               str   = "avoids one-hot task IDs; enables in-context task specification"


# ── Architecture details ───────────────────────────────────────────────────────
# §2.3 / Appendix C: decoder-only transformer.
# 24 layers, embedding size 2048, feedforward hidden size 8196.
# Trained with sequence length L=1024, batch size 512, 1M steps, 16×16 TPU v3 slice.
# Context window of 1024 tokens used during deployment; transformer-XL memory
# added for deployment (not used during training) to handle long episodes.

@dataclass
class GatoArchitecture:
    """§2.3 / Appendix C: Gato's transformer architecture."""
    n_layers:          int   = 24
    embedding_dim:     int   = 2048
    ff_hidden_dim:     int   = 8196
    context_length:    int   = 1024    # L tokens per training sequence
    n_parameters:      int   = 1_200_000_000
    training_steps:    int   = 1_000_000
    batch_size:        int   = 512
    deployment_memory: str   = "transformer-XL memory (not used during training)"


# ── Expert return filtering ────────────────────────────────────────────────────
# §3: training data is filtered to episodes with returns >= 80% of the expert return.
# Expert return = maximum windowed average return across all collected episodes.
# W = min(1000, 0.1 × N) where N = total episodes per task.
# Prevents the model from imitating poor behaviour and ensures quality demonstrations.

def expert_return_threshold(
    episode_returns: np.ndarray,   # total return for each collected episode
    quality_floor:   float = 0.80, # fraction of expert return required to include episode
    min_window:      int   = 1000,
) -> float:
    """
    §3: compute 80% of the expert return (windowed-max average) as the inclusion threshold.
    Only episodes above this threshold are included in training data.
    """
    N = len(episode_returns)
    W = max(min_window, int(0.1 * N))
    # expert return = max over windows of size W
    expert_return = max(
        float(np.mean(episode_returns[i:i + W]))
        for i in range(0, max(1, N - W + 1))
    )
    return quality_floor * expert_return


# ── Training task and dataset scale ───────────────────────────────────────────
# §3 Table 1: 604 control tasks across DM Lab, Atari, BabyAI, DM Control Suite,
# Meta-World, Procgen, RGB Stacking (real and sim), Modular RL, DM Manipulation.
# Vision and language: MassiveText, M3W, ALIGN, LTIP, COCO, Conceptual Captions,
# OKVQA, VQAV2. Total: ~1.5 trillion tokens for control alone.

@dataclass
class DatasetScale:
    """§3 Table 1: training data at a glance."""
    control_tasks:        int   = 604
    control_episodes:     int   = 63_000_000       # ~63M episodes
    control_tokens:       int   = 1_500_000_000_000  # 1.5T tokens
    control_sample_frac:  float = 0.853   # 85.3% of training token budget
    language_sample_frac: float = 0.147   # 14.7% (MassiveText, vision-language datasets)


# ── Scaling laws ──────────────────────────────────────────────────────────────
# §5.1: evaluated three model sizes: 79M, 364M, 1.18B.
# Consistent improvement with scale at fixed token budget.
# Gato capped at 1.2B for real-time robot control; larger models expected to do better.
# Fine-tuning experiments show larger pretrained models adapt to new tasks with fewer demos.

@dataclass
class ScalingResults:
    """§5.1 / §5.3: model size scaling analysis."""
    small_params:   int   = 79_000_000
    medium_params:  int   = 364_000_000
    large_params:   int   = 1_200_000_000   # full Gato
    monotone_improvement: bool = True   # consistent gain at all model sizes
    robotics_finding:     str  = (
        "larger models adapt to new tasks with fewer fine-tuning episodes; "
        "1.18B model recovers expert performance on RGB stacking with 10 episodes"
    )


# ── Out-of-distribution fine-tuning ──────────────────────────────────────────
# §5.2: four held-out tasks used to evaluate OOD adaptation via fine-tuning.
# Gato (all data) consistently better than single-domain or no-control pretraining.
# Exception: boxing (Atari) — visually distinct from other training data; no benefit.
# DM Lab vision tasks benefit from image-language pretraining (natural-looking images).
# Key result: broad pretraining > domain-specific pretraining for most tasks.

@dataclass
class OODFineTuningFindings:
    """§5.2: out-of-distribution fine-tuning results."""
    held_out_tasks: list[str] = field(default_factory=lambda: [
        "cartpole.swingup",
        "assembly-v2",
        "order_of_apples_forage_simple",
        "boxing",
    ])
    best_pretraining:    str = "all data (generalist pretrain wins in 3 of 4 tasks)"
    exception_task:      str = "boxing — visually very distinct; no pretraining benefit"
    vision_lang_benefit: str = "DM Lab tasks benefit from image-text pretraining (natural-looking sim)"


# ── Embedding visualization ───────────────────────────────────────────────────
# §5.7: PCA → t-SNE of layer-12 embeddings averaged over 128-token subsequences.
# Clear task clusters emerge: same-domain and same-modality tasks are nearby.
# Even held-out task (cartpole.swingup) clusters near its DM Control Suite peers.
# Text-image embeddings overlap with language cluster (M3W with MassiveText).

@dataclass
class EmbeddingVisualizationFindings:
    """§5.7: t-SNE of mid-layer embeddings across tasks."""
    cluster_property:   str = "same-task embeddings cluster together"
    domain_property:    str = "same-domain tasks cluster nearby"
    held_out_property:  str = "held-out task clusters correctly next to same-domain tasks"
    method:             str = "layer-12 embeddings → PCA to 50 dims → t-SNE to 2D"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_discretize_continuous() -> None:
    # §2.1: continuous values map to integer bins in [32000, 33024)
    token_zero = discretize_continuous(0.0, n_bins=1024, low=-1.0, high=1.0, offset=32000)
    assert 32000 <= token_zero < 33024
    # value -1.0 → first bin (32000); value 1.0 → last bin (33023)
    token_min = discretize_continuous(-1.0)
    token_max = discretize_continuous(0.9999)
    assert token_min == 32000
    assert token_min < token_zero < token_max


def test_example_mu_law_encode() -> None:
    # §2.1: mu-law compresses range; preserves sign; maps 0 → 0
    assert abs(mu_law_encode(0.0)) < 1e-9
    pos = mu_law_encode(1.0)
    neg = mu_law_encode(-1.0)
    assert pos > 0.0 and neg < 0.0
    assert abs(pos + neg) < 1e-9   # symmetric: mu_law(-x) = -mu_law(x)


def test_example_masked_token_loss() -> None:
    # §2.3: only action/text tokens contribute to the loss; obs tokens do not
    log_probs = np.array([-0.5, -1.0, -0.2, -0.8])
    mask_all  = np.ones(4)
    mask_half = np.array([1.0, 0.0, 1.0, 0.0])   # only tokens 0 and 2
    loss_all  = masked_token_loss(log_probs, mask_all)
    loss_half = masked_token_loss(log_probs, mask_half)
    assert loss_half != loss_all   # masking changes the effective loss


def test_example_expert_return_threshold() -> None:
    # §3: 80% of windowed max average used as quality floor for episode filtering
    returns = np.array([1.0, 5.0, 4.5, 5.2, 4.8, 5.1, 0.5, 4.9, 5.0, 5.3] * 200)
    threshold = expert_return_threshold(returns, quality_floor=0.80)
    # expert return ≈ max window average ≈ ~5.0; threshold ≈ 4.0
    assert 3.0 < threshold < 5.0


def test_example_prompt_conditioning() -> None:
    # §2.3: 25% of training sequences get a prepended demonstration prompt
    cfg = PromptConditioningConfig()
    assert abs(cfg.fraction_end_of_episode + cfg.fraction_uniform - 1.0) < 1e-9
    assert cfg.fraction_with_prompt == 0.25


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Appendix B — detailed tokenization for agent data (exactly how obs
#            and action spaces are serialized for each specific environment)
# uncovered: Appendix C — full network architecture tables for all three model sizes
#            (79M, 364M, 1.18B layer/head counts)
# uncovered: Appendix F — per-environment RL agent details used to generate training
#            data (MPO, D4PG, R2D2, etc. per domain)
# uncovered: Appendix H — earlier Gato variant used for Skill Mastery experiments
# uncovered: Appendix I — dataset ablation analysis for robotic fine-tuning
# uncovered: specialist Atari agent (51 tasks, 1.18B params, 44 games > human) — §5.5;
#            shows same architecture achieves strong single-domain performance
# uncovered: specialist Meta-World agent (50 tasks, 79M params, 96.6% avg success) — §5.5;
#            demonstrates near-perfect multi-task performance as an upper bound
# uncovered: attention map visualizations (§5.6 / Appendix J) — show attention
#            tracks task-relevant objects across embodiments
