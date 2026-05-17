"""
Wang et al. (2018) — "High-Resolution Image Synthesis and Semantic Manipulation with Conditional GANs"
(pix2pixHD)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any, Literal
import numpy as np


# ── Problem setting ───────────────────────────────────────────────────────────
# §1: semantic label map (H×W integer image) → photorealistic RGB (H×W×3).
# pix2pix (Isola et al. 2017) worked at 256×256; pix2pixHD targets 2048×1024.
# Two obstacles at high resolution: (1) training instability, (2) loss of detail.
# Solution: coarse-to-fine generator + multi-scale discriminators.

@dataclass
class SemanticLabelMap:
    """Input representation: per-pixel class label + optional instance ID."""
    label_map:    np.ndarray   # (H, W) int — semantic class per pixel
    instance_map: np.ndarray   # (H, W) int — unique instance ID per pixel (0 = background)
    height: int
    width:  int


# ── Coarse-to-fine generator ──────────────────────────────────────────────────
# §3.1: two sub-networks trained sequentially then jointly.
#   G1 (global generator): operates at 1024×512 — 9 residual blocks, encoder-decoder.
#   G2 (local enhancer): operates at 2048×1024 — takes G1's feature maps as input.
# Key fusion: G2 adds its own feature maps to G1's last feature map (element-wise sum)
# before the G2 residual blocks.  This forces G2 to refine rather than regenerate.

@dataclass
class GlobalGenerator:
    """§3.1 G1: coarse generator at 1024×512; 9 ResNet blocks in the bottleneck."""
    n_downsample: int = 4    # downsampling layers (stride-2 conv)
    n_resblocks:  int = 9    # residual blocks in bottleneck
    ngf:          int = 64   # base number of generator filters

    def output_resolution(self, input_h: int, input_w: int) -> tuple[int, int]:
        """G1 operates at half the target resolution."""
        return input_h, input_w   # e.g. 1024×512

    def last_feature_map_channels(self) -> int:
        """Channels of G1's penultimate feature map (before final conv); used by G2."""
        return self.ngf   # after upsampling back to input size


@dataclass
class LocalEnhancer:
    """§3.1 G2: local enhancer at 2048×1024; adds detail to G1's output."""
    n_downsample: int = 1    # one downsampling layer
    n_resblocks:  int = 3    # residual blocks
    ngf:          int = 32   # fewer filters than G1

    def fuse_with_global(
        self,
        g1_feature_map: np.ndarray,   # last feature map from G1, upsampled 2×
        g2_feature_map: np.ndarray,   # G2's downsampled input features
    ) -> np.ndarray:
        """
        §3.1: element-wise addition of G1 and G2 feature maps before G2 residual blocks.
        Forces G2 to learn residual corrections rather than full image generation.
        """
        result: np.ndarray[Any, np.dtype[Any]] = g1_feature_map + g2_feature_map
        return result   # same spatial size after G1 upsampling


@dataclass
class Pix2PixHDGenerator:
    """§3.1 / Fig. 2: full coarse-to-fine generator G = (G1, G2)."""
    global_gen:  GlobalGenerator  = field(default_factory=GlobalGenerator)
    local_enh:   LocalEnhancer    = field(default_factory=LocalEnhancer)

    def target_resolution(self) -> tuple[int, int]:
        """Paper's target: 2048×1024 (2 megapixel)."""
        return 2048, 1024


# ── Multi-scale discriminators ────────────────────────────────────────────────
# §3.2: three discriminators D1, D2, D3, each a PatchGAN.
# D1 sees the full-resolution image; D2 sees a 2× downsampled image; D3 sees 4× down.
# Advantage: D1 captures fine detail; D2 and D3 capture global structure and
# penalise coarse artifacts that D1 might miss.
# All three share the same architecture; different scales = different effective receptive fields.

@dataclass
class MultiScaleDiscriminator:
    """§3.2: three PatchGAN discriminators operating at 3 image scales."""
    n_discriminators: int = 3   # paper: D1, D2, D3
    n_layers:         int = 3   # each discriminator has 3 convolutional layers

    def scale_factor(self, k: int) -> int:
        """Downsampling factor for discriminator D_k (1-indexed); D1=1, D2=2, D3=4."""
        return int(2 ** (k - 1))   # §3.2: "downsample the real and synthesized images by 2"

    def downsample(self, image: np.ndarray, k: int) -> np.ndarray:
        """Average-pool image to D_k's operating resolution."""
        factor = self.scale_factor(k)
        if factor == 1:
            return image
        # Average pool by factor (naive stride — paper uses avg pool with kernel=3)
        h: int = int(image.shape[-2]) // factor
        w: int = int(image.shape[-1]) // factor
        result: np.ndarray[Any, np.dtype[Any]] = image[..., :h * factor, :w * factor].reshape(
            *image.shape[:-2], h, factor, w, factor
        ).mean(axis=(-1, -3))
        return result


# ── Feature matching loss ─────────────────────────────────────────────────────
# §3.2 Eq. (2): L_FM(G, D_k) = (1/T) Σ_{i=1}^T (1/N_i) ||D_k^(i)(real) - D_k^(i)(fake)||_1
# T = number of discriminator layers; N_i = number of elements in layer i's feature map.
# Matches intermediate discriminator features of real vs. fake — stabilizes training
# and acts as a perceptual loss without requiring a separate pretrained network.

def feature_matching_loss(
    real_features: list[np.ndarray],   # D_k^(i)(real) for i=1..T
    fake_features: list[np.ndarray],   # D_k^(i)(G(s)) for i=1..T
) -> float:
    """§3.2 Eq. (2): mean L1 distance between discriminator feature activations."""
    total = 0.0
    for real_f, fake_f in zip(real_features, fake_features):
        n_i = float(real_f.size)
        total += np.sum(np.abs(real_f - fake_f)) / n_i
    return total / len(real_features)   # 1/T factor


def total_generator_loss(
    gan_losses:     list[float],   # L_GAN(G, D_k) for each k
    fm_losses:      list[float],   # L_FM(G, D_k) for each k
    lambda_feat:    float = 10.0,  # paper: λ = 10
) -> float:
    """§3.2: min_G [Σ_k L_GAN(G, D_k) + λ * Σ_k L_FM(G, D_k)]."""
    return sum(gan_losses) + lambda_feat * sum(fm_losses)


# ── Instance boundary map ─────────────────────────────────────────────────────
# §3.3: encode instance segmentation as a boundary (edge) image rather than
# the raw integer IDs (which are arbitrary and spatially uninformative).
# A pixel is a boundary pixel if its instance ID differs from any of its 4 neighbours.
# Concatenated with the semantic label map as an additional input channel to G.

def compute_instance_boundary_map(instance_map: np.ndarray) -> np.ndarray:
    """
    §3.3: binary boundary map from instance ID map.
    A pixel is 1 iff it has a neighbour with a different instance ID.
    """
    h, w = instance_map.shape
    mask = np.zeros((h, w), dtype=bool)
    # compare each pixel to its 4-connected neighbours
    mask[:-1, :] |= (instance_map[:-1, :] != instance_map[1:, :])   # down
    mask[1:,  :] |= (instance_map[1:, :]  != instance_map[:-1, :])  # up
    mask[:, :-1] |= (instance_map[:, :-1] != instance_map[:, 1:])   # right
    mask[:, 1:]  |= (instance_map[:, 1:]  != instance_map[:, :-1])  # left
    boundary: np.ndarray[Any, np.dtype[Any]] = mask.astype(np.float32)
    return boundary


# ── Instance feature encoder + K-means ───────────────────────────────────────
# §3.3: to enable multi-modal generation (same label map → different textures),
# encode the *real* image with a network E → per-instance feature vector.
# At inference: sample feature vectors by running K-means on a reference set
# and drawing cluster centres (discrete approximation of instance appearance space).
# Feature map concatenated with label map as additional input channels to G.

@dataclass
class InstanceFeatureEncoder:
    """§3.3: encoder E that maps (image × instance_map) → per-instance feature vector."""
    feature_dim: int = 3   # paper uses 3-dimensional instance features

    def encode_instance(
        self,
        image: np.ndarray,          # (3, H, W) — RGB
        instance_mask: np.ndarray,  # (H, W) bool — True for pixels of this instance
    ) -> np.ndarray:
        """
        §3.3: compute mean feature vector over all pixels belonging to the instance.
        In practice: E is a CNN; here we use mean pooling as a structural stub.
        """
        pixels = image[:, instance_mask]   # (3, N_pixels)
        result: np.ndarray[Any, np.dtype[Any]] = pixels.mean(axis=1)
        return result   # (3,) — instance feature vector


@dataclass
class InstanceKMeans:
    """§3.3: K-means on instance features for diverse inference-time sampling."""
    k:           int = 10     # number of clusters (paper: K=10)
    feature_dim: int = 3

    def fit(self, features: np.ndarray) -> np.ndarray:
        """
        Fit K-means on collected instance features; return cluster centers.
        features: (N, feature_dim) — one row per training instance.
        Returns: (k, feature_dim) cluster centres.
        """
        # Stub — actual K-means from sklearn / scipy in practice
        indices = np.random.choice(len(features), size=self.k, replace=False)
        return features[indices]   # (k, feature_dim)

    def sample_feature(self, centers: np.ndarray) -> np.ndarray:
        """§3.3: draw one cluster center as the instance feature at inference time."""
        result: np.ndarray[Any, np.dtype[Any]] = centers[np.random.randint(self.k)]
        return result   # (feature_dim,)


# ── Input representation summary ─────────────────────────────────────────────
# §3.3: full generator input = concatenate along channel axis:
#   - semantic label map (one-hot or integer-encoded)
#   - instance boundary map (1 channel, binary)
#   - instance feature map (feature_dim channels, spatially broadcast per-instance)
# This concatenation is the complete conditioning signal given to G1 and G2.

@dataclass
class GeneratorInput:
    """§3.3: composed input fed to the coarse-to-fine generator."""
    semantic_channels: int   # number of semantic classes (e.g. 35 for Cityscapes)
    boundary_channels: int = 1
    feature_channels:  int = 3   # feature_dim from InstanceFeatureEncoder

    def total_input_channels(self) -> int:
        return self.semantic_channels + self.boundary_channels + self.feature_channels


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_boundary_map() -> None:
    # §3.3: a 3×3 instance map with two regions; center pixel is a boundary
    inst = np.array([[1, 1, 2],
                     [1, 1, 2],
                     [1, 1, 2]])
    bmap = compute_instance_boundary_map(inst)
    # column 1 (rightmost pixels of region 1) must be boundary
    assert bmap[0, 1] == 1.0
    assert bmap[1, 1] == 1.0
    # interior of region 1 (column 0) must not be boundary
    assert bmap[0, 0] == 0.0


def test_example_feature_matching_loss() -> None:
    # §3.2: equal real and fake features → zero loss
    real_feats = [np.ones((4, 8, 8)), np.ones((8, 4, 4))]
    fake_feats = [np.ones((4, 8, 8)), np.ones((8, 4, 4))]
    loss = feature_matching_loss(real_feats, fake_feats)
    assert abs(loss) < 1e-9


def test_example_multiscale_discriminator_downsample() -> None:
    # §3.2: D2 downsamples by 2, D3 by 4
    disc = MultiScaleDiscriminator()
    assert disc.scale_factor(1) == 1
    assert disc.scale_factor(2) == 2
    assert disc.scale_factor(3) == 4


def test_example_instance_encoder() -> None:
    # §3.3: mean feature over instance pixels
    enc = InstanceFeatureEncoder(feature_dim=3)
    image = np.random.randn(3, 64, 64).astype(np.float32)
    mask  = np.zeros((64, 64), dtype=bool)
    mask[10:20, 10:20] = True   # 100-pixel instance
    feat = enc.encode_instance(image, mask)
    assert feat.shape == (3,)
    assert np.allclose(feat, image[:, mask].mean(axis=1))


def test_example_generator_input_channels() -> None:
    # §3.3: Cityscapes has 35 classes + 1 boundary + 3 instance features = 39 channels
    g_input = GeneratorInput(semantic_channels=35)
    assert g_input.total_input_channels() == 39


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: VGG feature loss / perceptual loss comparison (§3.2) — alternative to
#            feature matching; paper finds both useful but feature matching is the primary contribution
# uncovered: training schedule — G1 trained first at 1024×512, then G2 added and
#            both fine-tuned jointly (§3.1); curriculum detail, not a structural concept
# uncovered: Cityscapes / ADE20K / Helen / NYU quantitative results (§4, Tables 1-3)
#            — human preference study and FID numbers; empirical results, not architecture
# uncovered: interactive editing interface (§4.4) — label and instance map editing at
#            inference time; same model, different input manipulation
# uncovered: video synthesis extension (§4.5) — temporal consistency regularization;
#            brief mention, separate from the spatial architecture being modeled here
