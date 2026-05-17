"""
Dosovitskiy et al. (2020) — "An Image is Worth 16x16 Words: Transformers for Image
Recognition at Scale"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass


# ── Patch Embedding ───────────────────────────────────────────────────────────
# §3.1: divide image into fixed-size patches; each patch is a "word" for the transformer.

@dataclass
class ViTConfig:
    """
    §3.1 / Table 1: ViT model configuration.
    Three sizes studied: ViT-B (Base), ViT-L (Large), ViT-H (Huge).
    """
    image_size:   int  # paper: 224 or 384 px (resolution used at fine-tuning)
    patch_size:   int  # paper: 16 or 32 px; smaller = more patches = more tokens
    hidden_dim:   int  # paper: D — 768 (B), 1024 (L), 1280 (H)
    mlp_dim:      int  # paper: D_mlp — 3072 (B), 4096 (L), 5120 (H)
    num_heads:    int  # paper: k — 12 (B), 16 (L), 16 (H)
    num_layers:   int  # paper: L — 12 (B), 24 (L), 32 (H)
    num_classes:  int  # e.g., 1000 for ImageNet


def num_patches(image_size: int, patch_size: int) -> int:
    """
    §3.1: number of patches N = (H·W) / P².
    N is the effective sequence length for the transformer (excluding [class] token).
    """
    grid_side = image_size // patch_size
    return grid_side * grid_side  # paper: N = (224/16)² = 196 for ViT-B/16


# ── Sequence Construction ─────────────────────────────────────────────────────
# §3.1: full sequence = [class] token + N patch embeddings, each of dim D.

@dataclass
class PatchEmbedding:
    """
    §3.1: one patch → one embedding vector.
    x_p^i ∈ ℝ^(P²·C)  (flattened patch pixels)
    z_0^i = E · x_p^i + e_pos_i
    where E ∈ ℝ^(D × P²C) is a learned linear projection.
    """
    patch_index: int          # 1-indexed; 0 is the [class] token position
    flat_pixels: list[float]  # paper: x_p^i — P²·C values (e.g., 16²·3 = 768)
    embedding:   list[float]  # paper: E · x_p^i before adding position embedding


@dataclass
class ClassToken:
    """
    §3.1: learnable embedding prepended to the patch sequence.
    Paper: z_0^0 = x_class — a 1D vector learned jointly with the rest of the model.
    The transformer output at position 0 (class token) is used for classification.
    Borrowed from BERT's [CLS] design.
    """
    value: list[float]  # paper: x_class — shape [D]; initialized randomly, then learned


@dataclass
class PositionalEmbedding:
    """
    §3.1: 1D learned positional embeddings added to all patch + class tokens.
    Paper compares: no position, 1D learned, 2D learned, relative.
    Finding: 1D learned vs 2D shows only marginal difference; 1D is used by default.
    Shape: [(N+1), D] — one row per token including class token.
    """
    num_tokens: int   # paper: N+1 (N patches + 1 class token)
    embed_dim:  int   # paper: D
    strategy:   str   # paper: "1d_learned" — default; others tested in ablations


def build_input_sequence(
    patch_pixels: list[list[float]],  # [N, P²·C] flattened patches
    class_token:  list[float],        # [D] learnable class token
    projection_E: list[list[float]],  # [D, P²C] linear projection
    pos_embeds:   list[list[float]],  # [N+1, D] positional embeddings
) -> list[list[float]]:
    """
    §3.1: z_0 = [x_class; E·x_p^1; ...; E·x_p^N] + E_pos
    Returns the full input sequence of shape [N+1, D].
    """
    D = len(class_token)
    embedded: list[list[float]] = [class_token[:]]  # position 0
    for xp in patch_pixels:
        # E · x_p: matrix-vector multiply (placeholder)
        ev = [sum(projection_E[d][c] * xp[c] for c in range(len(xp))) for d in range(D)]
        embedded.append(ev)
    # add positional embeddings
    result = [
        [embedded[i][d] + pos_embeds[i][d] for d in range(D)]
        for i in range(len(embedded))
    ]
    return result


# ── Standard Transformer Encoder ─────────────────────────────────────────────
# §3.1: ViT uses a plain transformer encoder — same as "Attention Is All You Need".
# Key: LayerNorm is applied BEFORE each sub-layer (pre-norm), unlike original.

@dataclass
class TransformerEncoderBlock:
    """
    §3.1: one transformer encoder block.
    z_ℓ' = MSA(LN(z_{ℓ-1})) + z_{ℓ-1}          # multi-head self-attention
    z_ℓ  = MLP(LN(z_ℓ')) + z_ℓ'                 # position-wise MLP
    Both sub-layers use pre-norm (LN before, not after).
    MLP: two linear layers with GELU activation; hidden dim = D_mlp.
    """
    hidden_dim:  int   # paper: D
    mlp_dim:     int   # paper: D_mlp (4× hidden_dim for Base and Large)
    num_heads:   int   # paper: k


# ── Classification Head ───────────────────────────────────────────────────────
# §3.1: classification uses the class token output only (position 0).

@dataclass
class ClassificationHead:
    """
    §3.1: a small MLP head applied to the class token output y = z_L^0.
    Pre-training: one hidden layer (tanh activation).
    Fine-tuning: single linear layer.
    """
    input_dim:   int   # paper: D
    num_classes: int
    # Output: logits over num_classes; trained with cross-entropy.


# ── Inductive Bias Analysis ───────────────────────────────────────────────────
# §3.2: core claim — ViT has much less image-specific inductive bias than CNNs.

@dataclass
class InductiveBiasComparison:
    """
    §3.2: ViT lacks locality and translation equivariance in self-attention.
    CNN builds in: local receptive fields, translation equivariance, pooling hierarchy.
    ViT builds in: only 2D structure used for patch cutting + position encoding.
    Self-attention is global from layer 1 — any token can attend to any token.

    Consequence: ViT needs large-scale data (JFT-300M) to learn what CNNs get for free.
    On small datasets (e.g., ImageNet 1.28M), CNN baselines like BiT outperform ViT.
    On JFT-300M pretraining: ViT-H/14 matches or exceeds CNN baselines at lower cost.
    """
    cnn_inductive_biases: list[str]  # e.g., ["locality", "translation_equivariance", "spatial_hierarchy"]
    vit_inductive_biases: list[str]  # paper: only ["2d_structure_for_patch_cutting", "position_embedding"]


# ── Model Variants ────────────────────────────────────────────────────────────
# Table 1: three model sizes and two patch sizes produce the ViT family.

VIT_CONFIGS: dict[str, ViTConfig] = {
    "ViT-B/16": ViTConfig(image_size=224, patch_size=16, hidden_dim=768,  mlp_dim=3072, num_heads=12, num_layers=12, num_classes=1000),
    "ViT-B/32": ViTConfig(image_size=224, patch_size=32, hidden_dim=768,  mlp_dim=3072, num_heads=12, num_layers=12, num_classes=1000),
    "ViT-L/16": ViTConfig(image_size=224, patch_size=16, hidden_dim=1024, mlp_dim=4096, num_heads=16, num_layers=24, num_classes=1000),
    "ViT-L/32": ViTConfig(image_size=224, patch_size=32, hidden_dim=1024, mlp_dim=4096, num_heads=16, num_layers=24, num_classes=1000),
    "ViT-H/14": ViTConfig(image_size=224, patch_size=14, hidden_dim=1280, mlp_dim=5120, num_heads=16, num_layers=32, num_classes=1000),
}


# ── Attention Distance Analysis ───────────────────────────────────────────────
# §4.5: paper probes which patches each attention head attends to.

def mean_attention_distance(
    attention_weights: list[list[float]],  # [N+1, N+1] attention matrix for one head
    patch_size:        int,                 # P — side length of one patch in pixels
) -> float:
    """
    §4.5: mean distance (in pixels) between query token and attended tokens.
    Computed as Σ_{i,j} α_{i,j} · dist(patch_i, patch_j).

    Finding: some heads in early layers attend globally (large distance),
    some attend locally. Later layers are more globally focused.
    This is unlike CNNs where early layers are always local.
    """
    n = len(attention_weights)
    grid = int(math.sqrt(n))
    total = 0.0
    total_weight = 0.0
    for i in range(n):
        row_i, col_i = divmod(i, grid)
        for j in range(n):
            row_j, col_j = divmod(j, grid)
            pixel_dist = math.sqrt(((row_i - row_j) * patch_size) ** 2 +
                                   ((col_i - col_j) * patch_size) ** 2)
            total += attention_weights[i][j] * pixel_dist
            total_weight += attention_weights[i][j]
    return total / total_weight if total_weight > 0 else 0.0


# ── Hybrid Architecture ───────────────────────────────────────────────────────
# §3.3: hybrid ViT — replace patch embedding with CNN feature map.

@dataclass
class HybridViT:
    """
    §3.3: use a CNN (e.g., ResNet-50) to extract feature maps, then treat
    spatial cells of the feature map as patches.
    patch_size can be 1×1 (each CNN cell = one token) or larger.
    Finding: hybrid outperforms pure ViT at small compute scales;
    gap closes with more data/compute.
    """
    cnn_backbone:    str   # paper: ResNet-50 (intermediate feature map used)
    feature_map_hw:  int   # e.g., 14 — spatial resolution of feature map
    # Tokens = feature_map_h × feature_map_w; no raw pixel flattening needed.


# ── Examples ──────────────────────────────────────────────────────────────────

def test_example_patch_count() -> None:
    # §3.1: verify patch count formula for ViT-B/16
    n = num_patches(image_size=224, patch_size=16)
    assert n == 196   # (224/16)² = 14² = 196


def test_example_sequence_length() -> None:
    # §3.1: total sequence length includes [class] token
    n = num_patches(224, 16)
    seq_len = n + 1   # +1 for class token
    assert seq_len == 197


def test_example_patch_pixel_count() -> None:
    # §3.1: number of values in one flattened patch for RGB image
    P = 16    # patch side
    C = 3     # RGB channels
    flat_size = P * P * C
    assert flat_size == 768   # paper: P²C; coincidentally equals BERT-Base D


def test_example_mean_attention_distance_uniform() -> None:
    # §4.5: uniform attention → positive mean distance
    n = 4   # 2×2 grid of patches (toy)
    uniform = 1.0 / n
    attn = [[uniform] * n for _ in range(n)]
    dist = mean_attention_distance(attn, patch_size=16)
    assert dist > 0.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: JFT-300M pretraining dataset — proprietary Google dataset;
#            cannot be accessed or described beyond the paper's summary statistics
# uncovered: fine-tuning at higher resolution (§3.4) — positional embedding
#            interpolation when resolution changes; 2D interpolation of learned embeddings
# uncovered: BiT (Big Transfer) CNN baseline comparisons — ViT vs ResNet benchmarks
#            are numerical results; not a computational concept worth stubbing
# uncovered: MLP-Mixer comparison — successor work; not in this paper
# uncovered: data augmentation details — Mixup, CutMix, dropout; standard tricks
#            not specific to ViT's contribution
