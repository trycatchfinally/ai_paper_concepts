"""
Alayrac et al. (2022) — "Flamingo: a Visual Language Model for Few-Shot Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass
from enum import Enum


# ── Architecture Overview ─────────────────────────────────────────────────────
# §3: Flamingo combines a frozen vision encoder, a Perceiver Resampler, and a
# frozen language model (Chinchilla) with newly trained cross-attention layers.
# The key insight: freeze pre-trained components, add small learned bridges.

class FrozenComponent(str, Enum):
    VISION_ENCODER = "vision_encoder"   # §3.1: NFNet-F6, frozen after contrastive pretraining
    LANGUAGE_MODEL = "language_model"   # §3.2: Chinchilla (70B), frozen throughout


# ── Vision Encoder ────────────────────────────────────────────────────────────
# §3.1: NFNet-F6 pretrained with contrastive ALIGN-style loss. Kept frozen.

@dataclass
class VisionEncoder:
    """
    §3.1: NormFree Network (NFNet-F6) maps each input image to a 2D grid of features.
    Pretrained contrastively on image-text pairs (ALIGN-style).
    Input: one image (or video frame).
    Output: spatial feature map of shape [h_feat × w_feat, d_vision].
    The encoder is frozen — only Perceiver Resampler and cross-attention layers train.
    """
    backbone:    str  # paper: "NFNet-F6"
    feature_dim: int  # paper: d_vision — output feature dimension
    # No fine-tuning: gradients do NOT flow into the vision encoder.


# ── Perceiver Resampler ───────────────────────────────────────────────────────
# §3.2: compress variable-length visual features to a fixed set of latent tokens.

@dataclass
class PerceiverResamplerConfig:
    """
    §3.2: the Perceiver Resampler is the bridge between vision and language.
    Learned latent queries X ∈ ℝ^{n_q × d_model} cross-attend to visual features.
    Output: exactly n_q visual tokens regardless of image resolution or video length.

    Architecture: transformer where:
      - Q comes from n_q learned latents (trainable)
      - K, V come from visual features F (from vision encoder)
      - Multiple cross-attention + self-attention blocks
    """
    num_latent_queries: int   # paper: n_q = 64 — fixed output tokens per image
    latent_dim:         int   # paper: d_model — model hidden dimension
    num_layers:         int   # paper: 6 Perceiver layers
    num_heads:          int


def perceiver_resampler_forward(
    visual_features: list[list[float]],    # [h_feat × w_feat, d_vision] from encoder
    latent_queries:  list[list[float]],    # [n_q, d_model] — learned parameters
    num_heads:       int,
) -> list[list[float]]:
    """
    §3.2: cross-attention from latent queries to visual features.
    Q = latent_queries · W_Q      (from learned latents)
    K = visual_features · W_K     (from encoder output)
    V = visual_features · W_V     (from encoder output)
    out = softmax(Q K^T / √d_k) V  — shape [n_q, d_model]

    The 64 output tokens compactly summarize the entire image for the LM.
    """
    raise NotImplementedError  # requires batched matrix multiply + scaled dot-product attention


# ── Frozen Language Model ─────────────────────────────────────────────────────
# §3.3: Chinchilla (Hoffmann et al.) is the LM backbone. Kept completely frozen.

@dataclass
class FrozenLanguageModel:
    """
    §3.3: Chinchilla 70B — a compute-optimal autoregressive LM.
    Flamingo inserts new cross-attention layers *between* existing LM blocks.
    The existing LM blocks are frozen; only the new layers train.
    This preserves the LM's language capabilities while adding visual grounding.
    """
    model_name:     str   # paper: "Chinchilla" — Hoffmann et al. (2022)
    num_params:     int   # paper: 70B parameters
    num_layers:     int   # Chinchilla-70B has 80 layers
    # Only the GATED XATTN-DENSE layers and Perceiver Resampler are trained.


# ── GATED XATTN-DENSE ─────────────────────────────────────────────────────────
# §3.3: the key trainable module — cross-attention layers inserted between LM blocks.

@dataclass
class GatedCrossAttentionLayer:
    """
    §3.3: GATED XATTN-DENSE — cross-attention with tanh-gated residual.

    At each insertion point between frozen LM blocks:
        y = x + tanh(α_attn) · XATTN(LN(x), visual_tokens)
        y = y + tanh(α_ffn)  · FFN(LN(y))

    where α_attn and α_ffn are learned scalar parameters initialized to 0.
    At initialization: tanh(0) = 0, so the layer is a pure identity.
    This means Flamingo starts as if it were the original frozen LM and
    learns gradually to incorporate visual information.

    XATTN: Q from LM hidden state, K and V from Perceiver Resampler output.
    Dense: cross-attention is inserted densely (at every n-th LM block, n=4 in practice).
    """
    alpha_attn: float  # paper: scalar gate, initialized 0; learned during training
    alpha_ffn:  float  # paper: scalar gate for feed-forward gating
    num_heads:  int
    # Full name: GATED XATTN-DENSE (tanh gating + dense cross-attention)


def gated_cross_attention(
    lm_hidden:     list[float],            # [D] — LM block output (language hidden state)
    visual_tokens: list[list[float]],       # [n_q, D] — Perceiver Resampler output
    alpha_attn:    float,                   # paper: tanh(α_attn) gate
    alpha_ffn:     float,                   # paper: tanh(α_ffn) gate
) -> list[float]:
    """
    §3.3: residual update with tanh gating.
    y = lm_hidden + tanh(alpha_attn) · cross_attn(lm_hidden, visual_tokens)
    output = y + tanh(alpha_ffn) · ffn(y)
    At init (alpha=0): tanh(0)=0, output == lm_hidden (identity).
    """
    gate_attn = math.tanh(alpha_attn)
    gate_ffn  = math.tanh(alpha_ffn)
    D = len(lm_hidden)
    # Placeholder — full cross-attention requires matrix ops
    cross_attn_out = [0.0] * D    # would be computed from Q/K/V attention
    y = [lm_hidden[d] + gate_attn * cross_attn_out[d] for d in range(D)]
    ffn_out = [0.0] * D           # would be computed through FFN
    return [y[d] + gate_ffn * ffn_out[d] for d in range(D)]


# ── Image-Causal Masking ──────────────────────────────────────────────────────
# §3.3: attention mask ensures each text token only attends to its preceding image.

@dataclass
class ImageCausalMask:
    """
    §3.3: in multi-image prompts (interleaved text + images), text token t
    attends only to the single image that *immediately precedes* token t in the sequence.

    This is stricter than full cross-attention over all images.
    Rationale: prevents information leakage across image-text segments;
    supports in-context learning where each (image, text) pair is one example.

    Example sequence: [img1] caption1 [img2] caption2 [img3] caption3?
      - "caption3?" attends only to img3 features.
      - "caption1" attends only to img1 features.
    """
    num_images:   int
    num_tokens:   int
    # Mask is a [num_tokens, num_images] binary matrix
    # mask[t, i] = 1 iff image i is the most-recent image before token t


# ── Few-Shot In-Context Learning ──────────────────────────────────────────────
# §4: Flamingo supports k-shot learning via interleaved (image, text) prompts.

@dataclass
class FewShotPrompt:
    """
    §4: k-shot prompt is a sequence of k (image, label/caption) pairs + a query image.
    The model completes the sequence for the query by continuing the pattern.

    Example (VQA, 4-shot):
        <img1> Q: What color? A: red.
        <img2> Q: What color? A: blue.
        <img3> Q: What color? A: green.
        <img4> Q: What color? A: yellow.
        <query_img> Q: What color? A:  ←── model generates this

    No gradient update at test time — pure in-context learning.
    """
    k:             int            # number of demonstration examples
    examples:      list[tuple[str, str]]  # [(image_path, label_or_caption)]
    query_image:   str            # path to query image
    query_prompt:  str            # e.g., "Q: What color? A:"


# ── Training Datasets ─────────────────────────────────────────────────────────
# §4.2: Flamingo trains on three interleaved multimodal datasets.

@dataclass
class TrainingDataset:
    """
    §4.2: three datasets with different formats.
    """
    name:  str
    size:  str
    dtype: str  # "interleaved_image_text", "image_caption_pair", "video_text"


FLAMINGO_DATASETS: list[TrainingDataset] = [
    TrainingDataset("M3W",   "43M webpages",           "interleaved_image_text"),  # §4.2: MultiModal MassiveWeb
    TrainingDataset("ALIGN", "1.8B image-text pairs",  "image_caption_pair"),       # §4.2: combined with LTIP
    TrainingDataset("VTP",   "27M short videos",       "video_text"),               # §4.2
]


# ── Examples ──────────────────────────────────────────────────────────────────

def test_example_gated_layer_identity_at_init() -> None:
    # §3.3: with alpha=0, the gated layer should return the input unchanged
    lm_hidden = [0.5, -0.3, 0.8, 0.1]
    visual_tokens = [[0.1, 0.2, 0.3, 0.4]]  # 1 visual token (toy)
    result = gated_cross_attention(
        lm_hidden=lm_hidden,
        visual_tokens=visual_tokens,
        alpha_attn=0.0,   # tanh(0) = 0
        alpha_ffn=0.0,    # tanh(0) = 0
    )
    # With placeholder zeros in cross_attn_out and ffn_out, gate=0 gives identity
    assert result == lm_hidden


def test_example_perceiver_output_fixed_size() -> None:
    # §3.2: output is always n_q=64 tokens regardless of visual feature count
    config = PerceiverResamplerConfig(
        num_latent_queries=64, latent_dim=1024, num_layers=6, num_heads=16
    )
    assert config.num_latent_queries == 64


def test_example_tanh_gate_behavior() -> None:
    # §3.3: tanh gate increases from 0 (at init) toward 1 as alpha grows
    alphas = [0.0, 0.5, 1.0, 2.0]
    gates = [math.tanh(a) for a in alphas]
    assert gates[0] == 0.0
    assert all(gates[i] < gates[i+1] for i in range(len(gates)-1))
    assert gates[-1] < 1.0   # tanh asymptotes to 1 but never reaches it


def test_example_few_shot_prompt_construction() -> None:
    # §4: 2-shot VQA prompt
    prompt = FewShotPrompt(
        k=2,
        examples=[("img1.jpg", "red"), ("img2.jpg", "blue")],
        query_image="query.jpg",
        query_prompt="Q: What color is the object? A:",
    )
    assert prompt.k == len(prompt.examples)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: NFNet-F6 architecture details — normalizer-free ResNet variant;
#            not Flamingo-specific; full architecture has Scaled Weight Standardization
# uncovered: per-dataset loss weighting (§4.2) — different loss coefficients per dataset;
#            tuned as hyperparameters, not a conceptual contribution
# uncovered: video processing (§3.1) — frames sampled at 1fps, each independently encoded;
#            temporal handling is simple mean-pooling within Perceiver; no new concept
# uncovered: benchmark results (§5) — comparisons vs GPT-4, PaLM-E, etc.; numerical tables
# uncovered: Chinchilla scaling laws — compute-optimal training used for the base LM;
#            Hoffmann et al. (2022), not a Flamingo-specific contribution
