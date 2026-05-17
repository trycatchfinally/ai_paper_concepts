"""
Krizhevsky, Sutskever, Hinton (2012) — "ImageNet Classification with Deep Convolutional Neural Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

# ── §3.1  ReLU Nonlinearity ───────────────────────────────────────────────────

def relu(x: float) -> float:
    """Non-saturating nonlinearity f(x) = max(0, x). (§3.1)

    Paper contrasts with saturating activations tanh and sigmoid, which slow
    gradient descent.  ReLUs allowed AlexNet to train "several times faster".
    """
    return max(0.0, x)                         # paper: Rectified Linear Unit


def tanh_activation(x: float) -> float:
    """Saturating baseline: f(x) = tanh(x).  Training is slower. (§3.1)"""
    return math.tanh(x)


def sigmoid_activation(x: float) -> float:
    """Saturating baseline: f(x) = 1/(1+e^{-x}).  Training is slower. (§3.1)"""
    return 1.0 / (1.0 + math.exp(-x))


# ── §3.3  Local Response Normalization (LRN) ─────────────────────────────────

@dataclass
class LRNParams:
    """Hyper-parameters for local response normalization. (§3.3)"""
    k:     float = 2.0       # additive constant; paper: k = 2
    n:     int   = 5         # number of adjacent kernel maps; paper: n = 5
    alpha: float = 1e-4      # scale factor;  paper: α = 10^{-4}
    beta:  float = 0.75      # exponent;      paper: β = 0.75


def local_response_normalize(
    activations: np.ndarray,    # shape (N, H, W) — N kernel maps, spatial H×W
    params: LRNParams,
) -> np.ndarray:
    """
    Lateral-inhibition normalization across adjacent kernel maps. (§3.3)

    b^i_{x,y} = a^i_{x,y} / (k + α · Σ_{j} (a^j_{x,y})^2 )^β

    where j runs over min(N-1, i+n/2) adjacent maps at the same spatial
    position.  Inspired by lateral inhibition in biological neurons.
    Reduces top-1/top-5 error by 1.4%/1.2% (§3.3).
    """
    N, H, W = activations.shape
    half_n   = params.n // 2
    result   = np.empty_like(activations)
    for i in range(N):
        lo = max(0, i - half_n)
        hi = min(N - 1, i + half_n)
        neighborhood = activations[lo : hi + 1]          # adjacent kernel maps
        norm_factor  = (
            params.k
            + params.alpha * np.sum(neighborhood ** 2, axis=0)
        ) ** params.beta
        result[i] = activations[i] / norm_factor
    return result


# ── §3.4  Overlapping Pooling ─────────────────────────────────────────────────

@dataclass
class PoolingConfig:
    """Grid-stride pooling parameters. (§3.4)

    Traditional (non-overlapping): s = z.
    AlexNet (overlapping):         s = 2, z = 3  — stride < window.
    Reduces top-1/top-5 by 0.4%/0.3% vs. non-overlapping s=z=2.
    """
    stride:      int = 2   # paper: s; distance between pooling unit centers
    window_size: int = 3   # paper: z; neighborhood side length

    @property
    def is_overlapping(self) -> bool:
        return self.stride < self.window_size


# ── §3.5  Overall Architecture ────────────────────────────────────────────────

class ConvLayerSpec(NamedTuple):
    """Specification for one convolutional layer. (§3.5, Figure 2)"""
    kernels:     int          # number of output feature maps
    kernel_size: int          # spatial size (square)
    kernel_depth: int         # input channels per GPU branch
    stride:      int   = 1
    has_lrn:     bool  = False
    has_pool:    bool  = False
    inter_gpu:   bool  = False  # True when this layer reads across both GPUs


# AlexNet layer stack — five conv, three FC (§3.5, Figure 2).
# GPU-split: each GPU holds half the kernels; layers 2,4,5 stay within GPU;
# layer 3 reads from both GPUs (inter_gpu=True).
CONV_LAYERS: list[ConvLayerSpec] = [
    #                       kernels  ksize  depth  stride  lrn    pool   inter_gpu
    ConvLayerSpec(kernels=96,  kernel_size=11, kernel_depth=3,   stride=4, has_lrn=True,  has_pool=True,  inter_gpu=False),  # C1: 224×224×3 → 55×55×96
    ConvLayerSpec(kernels=256, kernel_size=5,  kernel_depth=48,  stride=1, has_lrn=True,  has_pool=True,  inter_gpu=False),  # C2: within-GPU; depth=48 (half of 96)
    ConvLayerSpec(kernels=384, kernel_size=3,  kernel_depth=256, stride=1, has_lrn=False, has_pool=False, inter_gpu=True),   # C3: reads all 256 maps across both GPUs
    ConvLayerSpec(kernels=384, kernel_size=3,  kernel_depth=192, stride=1, has_lrn=False, has_pool=False, inter_gpu=False),  # C4: within-GPU
    ConvLayerSpec(kernels=256, kernel_size=3,  kernel_depth=192, stride=1, has_lrn=False, has_pool=True,  inter_gpu=False),  # C5: within-GPU; pooled before FC
]

FC_WIDTHS: list[int] = [4096, 4096, 1000]   # last layer is 1000-way softmax (§3.5)

# Neuron count per layer: 253440–186624–64896–64896–43264–4096–4096–1000 (Figure 2 caption)
LAYER_NEURON_COUNTS: list[int] = [253440, 186624, 64896, 64896, 43264, 4096, 4096, 1000]

TOTAL_PARAMETERS: int = 60_000_000   # paper: "60 million parameters" (Abstract)
TOTAL_NEURONS:    int = 650_000      # paper: "650,000 neurons" (Abstract)


# ── §3.2  Multi-GPU Parallelization ──────────────────────────────────────────

@dataclass
class GPUSplitScheme:
    """Data-parallel split across two GTX 580 GPUs. (§3.2)

    Each GPU holds half the kernels.  Inter-GPU communication happens only at
    layer 3.  Reduces top-1/top-5 by 1.7%/1.2% vs. single-GPU half-width net.
    """
    n_gpus:              int = 2
    kernels_per_gpu:     int = 48    # half of C1's 96; scales similarly in deeper layers
    communicate_at_layers: list[int] = field(default_factory=lambda: [3])  # only C3


# ── §4.1  Data Augmentation ───────────────────────────────────────────────────

@dataclass
class CropAugmentation:
    """Random crop + horizontal flip augmentation. (§4.1)

    At training time: random 224×224 patch from 256×256 image, ±horizontal flip.
    Dataset inflation factor: 2048 (patch positions × 2 orientations).

    At test time: average predictions over 10 patches (4 corners + center, each
    with and without horizontal flip).
    """
    input_size:  int = 256   # pre-processed square image side
    crop_size:   int = 224   # network input; paper: "224×224 patches"
    n_test_crops: int = 10   # 5 positions × 2 orientations (§4.1)
    augmentation_factor: int = 2048  # approximate training set inflation


@dataclass
class PCAColorAugmentation:
    """RGB channel intensity jitter via PCA on ImageNet pixel covariance. (§4.1)

    For each training image, add:
        [p1, p2, p3] · [α1λ1, α2λ2, α3λ3]^T
    where pi, λi are eigenvectors/eigenvalues of the 3×3 RGB covariance matrix
    and αi ~ N(0, 0.01) drawn once per image per epoch.

    Captures illumination invariance; reduces top-1 error by >1%.
    """
    noise_std:        float = 0.1          # paper: "standard deviation 0.1"
    covariance_shape: tuple[int, int] = (3, 3)  # 3×3 RGB pixel covariance

    def sample_noise(self, rng: np.random.Generator) -> np.ndarray:
        """Draw αi for one training image."""
        return rng.normal(0.0, self.noise_std, size=3).astype(np.float32)

    def apply(
        self,
        pixel: np.ndarray,          # shape (3,): [R, G, B] for one pixel
        eigenvectors: np.ndarray,   # shape (3, 3): columns are p1, p2, p3
        eigenvalues: np.ndarray,    # shape (3,):  λ1, λ2, λ3
        alpha: np.ndarray,          # shape (3,):  drawn once per image
    ) -> np.ndarray:
        perturbation: np.ndarray = eigenvectors @ (alpha * eigenvalues)  # (3,)
        result: np.ndarray = pixel + perturbation
        return result


# ── §4.2  Dropout ─────────────────────────────────────────────────────────────

@dataclass
class DropoutConfig:
    """Dropout regularization applied to FC layers 1 and 2. (§4.2)

    During training: zero each hidden unit's output with probability p=0.5.
    The sampled sub-network is different for every forward pass; weights are
    shared across all sub-networks.

    At test time: multiply all outputs by 0.5 (expectation approximation).
    Doubles convergence iterations but eliminates the overfitting that would
    otherwise force a smaller network.
    """
    drop_prob: float = 0.5           # paper: "probability 0.5"
    applied_to_fc_layers: list[int] = field(default_factory=lambda: [1, 2])  # first two FCs


def dropout_train(
    activations: np.ndarray,
    drop_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Zero out neurons with probability drop_prob. (§4.2)"""
    mask = rng.random(activations.shape) > drop_prob   # Bernoulli keep mask
    return activations * mask


def dropout_test(activations: np.ndarray, drop_prob: float) -> np.ndarray:
    """Scale outputs at test time by (1 - drop_prob). (§4.2)"""
    return activations * (1.0 - drop_prob)   # paper uses 0.5 specifically


# ── §5  SGD Training Details ──────────────────────────────────────────────────

@dataclass
class SGDConfig:
    """Stochastic gradient descent hyper-parameters. (§5)

    Update rule:
        v_{i+1} := 0.9·v_i − 0.0005·ε·w_i − ε·<∂L/∂w>_{D_i}
        w_{i+1} := w_i + v_{i+1}
    """
    batch_size:   int   = 128
    momentum:     float = 0.9       # paper: "momentum of 0.9"
    weight_decay: float = 5e-4      # paper: "weight decay of 0.0005"
    initial_lr:   float = 0.01      # paper: "initialized at 0.01"
    lr_divisor:   float = 10.0      # divide lr when val error plateaus
    epochs:       int   = 90        # paper: "roughly 90 cycles"


@dataclass
class WeightInitConfig:
    """Layer-specific weight and bias initialization. (§5)"""
    weight_std:         float = 0.01  # zero-mean Gaussian std for all weights
    bias_ones_layers:   list[int] = field(default_factory=lambda: [2, 4, 5, 6, 7])
    # C2, C4, C5, FC6, FC7 get bias=1 to give ReLUs positive inputs early
    bias_zero_layers:   list[int] = field(default_factory=lambda: [1, 3])
    # C1, C3 get bias=0


def sgd_update(
    w: np.ndarray,
    v: np.ndarray,
    grad: np.ndarray,
    cfg: SGDConfig,
    lr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One weight-update step with momentum and L2 weight decay. (§5)"""
    v_new = 0.9 * v - cfg.weight_decay * lr * w - lr * grad   # paper's update rule
    w_new = w + v_new
    return w_new, v_new


# ── §6  Results Summary ───────────────────────────────────────────────────────

class BenchmarkResult(NamedTuple):
    """Top-1 / top-5 error rates on ILSVRC test sets. (§6, Tables 1–2)"""
    model:    str
    top1_err: float
    top5_err: float


ILSVRC_2010_RESULTS: list[BenchmarkResult] = [
    BenchmarkResult("Sparse coding",   0.471, 0.282),   # prior SOTA
    BenchmarkResult("SIFT + FVs",      0.457, 0.257),   # prior SOTA
    BenchmarkResult("AlexNet (ours)",  0.375, 0.170),   # paper's CNN
]

ILSVRC_2012_RESULTS: list[BenchmarkResult] = [
    BenchmarkResult("SIFT + FVs",      float("nan"), float("nan"), ),  # 26.2% top-5 test
    BenchmarkResult("1 CNN",           0.407, 0.182),
    BenchmarkResult("5 CNNs",          0.381, 0.164),
    BenchmarkResult("1 CNN* (pretrained)", 0.390, 0.166),
    BenchmarkResult("7 CNNs*",         0.367, 0.154),   # winning submission: 15.3% test
]


# ── §6.1  Feature Embedding Similarity ───────────────────────────────────────

def embedding_similarity(
    feat_a: np.ndarray,   # 4096-dim last hidden layer activation
    feat_b: np.ndarray,
) -> float:
    """Euclidean distance in the 4096-dim feature space. (§6.1)

    Paper uses L2 distance between penultimate FC layer activations to
    retrieve visually/semantically similar training images for a test query.
    """
    return float(np.linalg.norm(feat_a - feat_b))


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_relu_vs_saturating() -> None:
    # ReLU does not saturate for large positive inputs; tanh and sigmoid do
    assert relu(10.0) == 10.0
    assert abs(tanh_activation(10.0) - 1.0) < 1e-4    # saturates near 1
    assert abs(sigmoid_activation(10.0) - 1.0) < 1e-4  # saturates near 1
    assert relu(-5.0) == 0.0                            # dead for negative inputs


def test_example_lrn_reduces_large_activations() -> None:
    # A single dominant kernel map is suppressed relative to its neighbors
    params = LRNParams()
    activations = np.zeros((6, 1, 1), dtype=np.float32)
    activations[2, 0, 0] = 10.0   # spike in map index 2
    normalized = local_response_normalize(activations, params)
    # Normalized value must be smaller than original
    assert float(normalized[2, 0, 0]) < 10.0


def test_example_overlapping_pooling_flag() -> None:
    # AlexNet uses s=2, z=3 (overlapping); traditional is s=z
    alexnet_pool = PoolingConfig(stride=2, window_size=3)
    traditional  = PoolingConfig(stride=2, window_size=2)
    assert alexnet_pool.is_overlapping
    assert not traditional.is_overlapping


def test_example_architecture_depth() -> None:
    # AlexNet has 5 conv + 3 FC = 8 learned layers (Abstract, §3.5)
    assert len(CONV_LAYERS) == 5
    assert len(FC_WIDTHS) == 3
    assert FC_WIDTHS[-1] == 1000   # 1000-way softmax


def test_example_gpu_split() -> None:
    # Layer 3 is the only one that communicates across GPUs (§3.2)
    scheme = GPUSplitScheme()
    assert scheme.communicate_at_layers == [3]
    assert scheme.n_gpus == 2
    assert scheme.kernels_per_gpu * scheme.n_gpus == CONV_LAYERS[0].kernels


def test_example_crop_augmentation_factor() -> None:
    aug = CropAugmentation()
    # 10 test crops: 5 positions (4 corners + center) × 2 orientations
    assert aug.n_test_crops == 10
    # Training set nominally enlarged by 2048×
    assert aug.augmentation_factor == 2048


def test_example_pca_color_noise() -> None:
    rng = np.random.default_rng(42)
    aug = PCAColorAugmentation()
    noise = aug.sample_noise(rng)
    assert noise.shape == (3,)
    # Noise is drawn from N(0, 0.1); values should be near zero
    assert all(abs(float(v)) < 1.0 for v in noise)


def test_example_dropout_zeroes_half() -> None:
    rng = np.random.default_rng(0)
    acts = np.ones(1000, dtype=np.float32)
    dropped = dropout_train(acts, drop_prob=0.5, rng=rng)
    kept_fraction = float(np.mean(dropped > 0))
    # With p=0.5 and 1000 units, roughly half should survive
    assert 0.40 < kept_fraction < 0.60


def test_example_dropout_test_scaling() -> None:
    acts = np.ones(10, dtype=np.float32)
    scaled = dropout_test(acts, drop_prob=0.5)
    assert all(abs(float(v) - 0.5) < 1e-6 for v in scaled)


def test_example_sgd_update_decreases_weight() -> None:
    cfg  = SGDConfig()
    w    = np.array([1.0])
    v    = np.array([0.0])
    grad = np.array([1.0])   # positive gradient → weight should decrease
    w_new, v_new = sgd_update(w, v, grad, cfg, lr=0.01)
    assert float(w_new[0]) < float(w[0])


def test_example_results_ordering() -> None:
    # AlexNet top-5 error (17%) is well below prior SOTA (28.2%) on ILSVRC-2010
    alexnet = next(r for r in ILSVRC_2010_RESULTS if "ours" in r.model)
    others  = [r for r in ILSVRC_2010_RESULTS if "ours" not in r.model]
    assert all(alexnet.top5_err < r.top5_err for r in others)


def test_example_embedding_similarity_self_zero() -> None:
    feat = np.array([1.0, 2.0, 3.0])
    assert embedding_similarity(feat, feat) == 0.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: CUDA kernel implementation — specific to C++/CUDA; not representable in Python
# uncovered: GPU memory layout across two GTX 580 3GB cards — hardware detail; pseudocode insufficient
# uncovered: softmax multinomial logistic regression objective — standard loss; no new concept
# uncovered: manual learning-rate schedule (divide by 10 on plateau) — described procedurally; no novel algorithm
# uncovered: full PCA computation on 1.2M×3 RGB pixel matrix — standard linear algebra; not the paper's contribution
# uncovered: weight decay as training-error reducer (§5 note) — empirical claim; not modeled separately from the update rule
