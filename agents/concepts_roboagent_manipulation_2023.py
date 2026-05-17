"""
Bharadhwaj et al. (2023) — "RoboAgent: Generalization and Efficiency in Robot Manipulation
via Semantic Augmentations and Action Chunking"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum


# ── Two-Stage System ──────────────────────────────────────────────────────────
# §3: RoboAgent has two distinct training stages.
# Stage 1: semantic augmentations via text-guided image synthesis.
# Stage 2: MT-ACT policy trained on real + augmented data.

class TrainingStage(str, Enum):
    SEMANTIC_AUGMENTATION = "semantic_augmentation"  # §3.1: diffusion-based scene augmentation
    POLICY_TRAINING       = "policy_training"         # §3.2: MT-ACT with action chunking


# ── Semantic Augmentation ─────────────────────────────────────────────────────
# §3.1: augment training scenes by changing backgrounds and irrelevant objects
# using text-guided diffusion. No human labels or segmentation masks required.

@dataclass
class SemanticAugmentationConfig:
    """
    §3.1: configuration for scene augmentation via generative model.
    The key insight: change *background* and *irrelevant objects* without
    changing the task-relevant objects (e.g., the banana being grasped).

    Method:
      1. Inpaint background regions of a demonstration frame using a text-guided
         diffusion model (e.g., Stable Diffusion).
      2. Change scene description text prompt (e.g., "kitchen" → "office desk").
      3. Keep task-relevant foreground objects intact (approximate detection using
         saliency or prior on camera position, not explicit masks).

    Result: same trajectory, different-looking scene → policy generalizes better.
    """
    diffusion_model:        str    # paper: Stable Diffusion (or similar)
    augmentation_prompts:   list[str]  # scene descriptions used to vary backgrounds
    masks_required:         bool   # paper: False — no per-pixel segmentation labels needed
    augment_background_only: bool  # paper: True — task-relevant objects stay fixed


@dataclass
class AugmentedDemonstration:
    """
    §3.1: one real demonstration paired with N augmented variants.
    Each augmented frame shows the same robot/object trajectory in a different scene.
    """
    original_frames:   list[str]   # paths to original trajectory frames
    augmented_frames:  list[list[str]]  # [num_augments, num_frames] synthetic variants
    task_description:  str          # language instruction for this demonstration
    action_sequence:   list[list[float]]  # robot actions (shared across original + augmented)


# ── RoboSet Dataset ───────────────────────────────────────────────────────────
# §4: the curated teleoperation dataset.

@dataclass
class RoboSetDataset:
    """
    §4: RoboSet — 7,500 teleoperation demonstrations.
    Collected by human operators using VR teleoperation.
    """
    num_demonstrations: int   # paper: 7,500
    num_skills:         int   # paper: 12 primitive skills
    num_tasks:          int   # paper: 38 tasks (skill × object × context combinations)
    collection_method:  str   # paper: VR teleoperation
    language_conditioned: bool  # paper: True — each demo has a language instruction
    # Tasks span: pick-and-place, stacking, pushing, door/drawer manipulation, etc.


# ── MT-ACT Architecture ───────────────────────────────────────────────────────
# §3.2: Multi-Task Action Chunking Transformer — the policy architecture.
# MT = multi-task (language conditioned).
# ACT = Action Chunking Transformer (from Zhao et al. 2023).

@dataclass
class MTACTConfig:
    """
    §3.2: MT-ACT model configuration.
    Built on top of ACT (Zhao et al.), extended with:
      - Language conditioning (task instruction embedding)
      - CVAE for multi-modal action distribution
      - Action chunking for temporal consistency
    """
    obs_image_dim:      tuple[int, int, int]  # (H, W, C) observation image
    language_embed_dim: int   # dimension of task instruction embedding (from CLIP or similar)
    action_dim:         int   # paper: 7 — 6-DOF arm + gripper
    chunk_size:         int   # paper: H — number of future actions predicted at once
    latent_dim:         int   # paper: z_dim — CVAE latent space dimension
    num_transformer_layers: int


# ── CVAE for Action Distribution Modes ───────────────────────────────────────
# §3.2: Conditional VAE captures multi-modal action distributions.

@dataclass
class CVAEEncoder:
    """
    §3.2: CVAE encoder — maps (observation, action_sequence) → latent distribution.
    During training: encoder sees the full action sequence.
    During inference: encoder is NOT used; z is sampled from N(0, I) prior.

    The CVAE identifies distinct "modes" of behavior for the same task:
    e.g., grasp from left vs grasp from right → different z vectors.
    The transformer decoder is conditioned on z to commit to one mode.
    """
    input_obs:     str   # observation (image + language)
    input_actions: str   # ground-truth action sequence of length H
    output_mu:     str   # mean of q(z | obs, actions)
    output_logvar: str   # log-variance of q(z | obs, actions)


@dataclass
class CVAEDecoder:
    """
    §3.2: CVAE decoder — Transformer conditioned on (observation, z) → action chunk.
    At test time: sample z ~ N(0, I) → decode full action chunk of length H.
    The transformer autoregressively (or in parallel) produces H action vectors.
    """
    condition:     str  # observation + z + language
    output:        str  # predicted action sequence of length H (the "chunk")


def cvae_elbo(
    recon_loss: float,     # action reconstruction: ||a_pred - a_true||^2 summed over H steps
    kl_loss:    float,     # KL(q(z|o,a) || N(0,I))
    beta:       float,     # KL weight (typically β ≤ 1 to prioritize reconstruction)
) -> float:
    """
    §3.2: CVAE training objective.
    Maximize ELBO = -recon_loss - β · KL_loss.
    β < 1 encourages the model to focus on reconstruction quality.
    """
    return -recon_loss - beta * kl_loss


# ── Action Chunking ───────────────────────────────────────────────────────────
# §3.2: predict H future actions at once rather than one action per timestep.

@dataclass
class ActionChunking:
    """
    §3.2: instead of predicting one action a_t at time t, predict [a_t, ..., a_{t+H-1}].
    Benefits:
      1. Temporal consistency: the robot commits to a smooth trajectory.
      2. Reduces compounding errors: re-query the policy every H steps, not every step.
      3. Faster execution: fewer policy forward passes per episode.

    Execution: execute the chunk [a_t, ..., a_{t+H-1}], then re-query.
    In ACT (Zhao et al.): temporal ensemble — blend multiple overlapping chunks.
    """
    chunk_size:       int    # paper: H — number of actions in one chunk
    re_query_freq:    int    # re-query policy every H steps (or use temporal ensemble)
    temporal_ensemble: bool  # paper: True — blend overlapping chunks via exponential weighting


def temporal_ensemble(
    chunks:  list[list[list[float]]],  # [num_chunks, H, action_dim] overlapping predictions
    weights: list[float],              # exponential decay weights over chunk age
) -> list[float]:
    """
    §3.2 (ACT base): weighted average of overlapping action chunks.
    Most recent chunk gets highest weight; older chunks' remaining actions get lower weight.
    Blends: a_t = Σ_k w_k · chunks[k][t - t_k] / Σ_k w_k
    """
    assert len(chunks) == len(weights)
    action_dim = len(chunks[0][0])
    total_weight = sum(weights)
    result: list[float] = [0.0] * action_dim
    for k, (chunk, w) in enumerate(zip(chunks, weights)):
        for d in range(action_dim):
            result[d] += w * chunk[0][d]  # take action at current step from each chunk
    return [r / total_weight for r in result]


# ── Language Conditioning ─────────────────────────────────────────────────────
# §3.2: MT-ACT is multi-task via language instruction conditioning.

@dataclass
class LanguageConditioned:
    """
    §3.2: language instruction is encoded and concatenated with visual observation.
    Enables the same policy network to handle all 38 tasks.
    Language: task name or short description, embedded via pretrained encoder (CLIP text).
    At training: each demonstration includes a task instruction label.
    At inference: operator provides the language instruction.
    """
    instruction_encoder: str  # paper: CLIP text encoder (or similar)
    embedding_dim:       int  # dimension of language embedding fed to policy
    # The instruction embedding is a fixed-length vector added to the policy observation.


# ── Examples ──────────────────────────────────────────────────────────────────

def test_example_action_chunk_shape() -> None:
    # §3.2: verify chunk shape — H actions, each of action_dim=7
    H          = 20    # chunk size
    action_dim = 7     # 6-DOF arm + gripper
    config = MTACTConfig(
        obs_image_dim=(224, 224, 3),
        language_embed_dim=512,
        action_dim=action_dim,
        chunk_size=H,
        latent_dim=32,
        num_transformer_layers=4,
    )
    # One forward pass produces H actions
    chunk_output_shape = (config.chunk_size, config.action_dim)
    assert chunk_output_shape == (20, 7)


def test_example_cvae_elbo_beta_tradeoff() -> None:
    # §3.2: β < 1 puts more weight on reconstruction than KL regularization
    recon = 0.5
    kl    = 0.1
    elbo_high_beta = cvae_elbo(recon, kl, beta=1.0)
    elbo_low_beta  = cvae_elbo(recon, kl, beta=0.1)
    # Lower β makes ELBO higher (less KL penalty) — easier to reconstruct actions
    assert elbo_low_beta > elbo_high_beta


def test_example_temporal_ensemble_weights() -> None:
    # §3.2: older chunks should get lower weight
    weights = [0.9 ** k for k in range(3)]  # exponential decay: [1.0, 0.9, 0.81]
    assert weights[0] > weights[1] > weights[2]
    # Blend two overlapping 1-step chunks
    chunks = [[[1.0, 0.0]], [[0.5, 0.5]], [[0.0, 1.0]]]   # [3, 1, 2]
    result = temporal_ensemble(chunks, weights)
    assert len(result) == 2   # action_dim = 2


def test_example_dataset_size() -> None:
    # §4: verify RoboSet stats
    ds = RoboSetDataset(
        num_demonstrations=7500, num_skills=12, num_tasks=38,
        collection_method="VR teleoperation", language_conditioned=True,
    )
    assert ds.num_demonstrations == 7500
    assert ds.num_tasks == 38


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Stable Diffusion inpainting API details — augmentation uses the model
#            as a black box; the API call pattern is not RoboAgent's contribution
# uncovered: VR teleoperation hardware — VIVE controllers + ROS integration;
#            data collection infrastructure, not a learning concept
# uncovered: full ACT (Zhao et al. 2023) architecture — RoboAgent builds on ACT;
#            ACT-specific details (cross-attention between joint queries and obs tokens)
#            belong in a separate ACT concepts file
# uncovered: generalization evaluation protocol (§5) — test on held-out objects and
#            backgrounds; benchmark results are numerical, not conceptual
# uncovered: 40% generalization improvement claim — relative to baselines (BC-Z,
#            R3M); comparative table, not a mechanism
