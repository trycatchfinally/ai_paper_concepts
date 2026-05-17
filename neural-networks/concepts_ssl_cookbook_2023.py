"""
Balestriero et al. (2023) — "A Cookbook of Self-Supervised Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple
import numpy as np


# ── Purpose of this survey ────────────────────────────────────────────────────
# Paper §1: three barriers to entry into SSL research:
#   1. Computational cost — large-scale SSL requires heavy GPU resources
#   2. Implementation opacity — published papers omit crucial implementation details
#   3. No unified vocabulary — different families use incompatible terminology
#
# The cookbook addresses all three: common vocabulary, theoretical connections,
# and practical recipes including hyperparameter guidance and common pitfalls.
# The culinary metaphor is explicit: techniques → methods, recipes → configurations.


# ── SSL origins taxonomy ───────────────────────────────────────────────────────
# Paper §2: six historical SSL paradigms before 2020:
#   1. Information restoration  — colorization, inpainting, masked patches
#   2. Temporal relationships   — video frames, ego-motion, audio-visual sync
#   3. Spatial context          — rotation prediction (RotNet), jigsaw puzzles
#   4. Clustering               — deep clustering, optimal transport assignment
#   5. Generative models        — greedy layer-wise AE, RBMs, GANs
#   6. Multi-view invariance    — pseudolabels, augmentation invariance, MI max
#
# Modern methods (post-2020) descended primarily from (1) and (6).

class SSLOrigin(Enum):
    """Paper §2: historical origin categories."""
    INFORMATION_RESTORATION = "information_restoration"   # MAE, BEiT
    TEMPORAL_RELATIONSHIPS  = "temporal_relationships"    # video pretext tasks
    SPATIAL_CONTEXT         = "spatial_context"           # RotNet, jigsaw
    CLUSTERING              = "clustering"                # DeepCluster, SwAV
    GENERATIVE_MODELS       = "generative_models"         # AE, GAN-based SSL
    MULTI_VIEW_INVARIANCE   = "multi_view_invariance"     # contrastive, BYOL


# ── Four SSL families ─────────────────────────────────────────────────────────
# Paper §2 (§2.3 – §2.6): modern SSL divides into four broad families.
# These are not mutually exclusive; iBOT and DINOv2 combine Self-Distillation + MIM.

class SSLFamily(Enum):
    """
    Paper §2: four contemporary SSL families and their exemplar methods.
    The taxonomy is by loss/mechanism, not by architecture.
    """
    DML  = "deep_metric_learning"           # SimCLR, MoCo, CPC — positive/negative pairs
    SD   = "self_distillation"             # BYOL, SimSiam, DINO — teacher/student without negatives
    CCA  = "canonical_correlation_analysis" # VICReg, BarlowTwins, SwAV — covariance objectives
    MIM  = "masked_image_modeling"         # MAE, BEiT, SimMIM — reconstruction from masked input


@dataclass
class SSLFamilyProfile:
    """Summary of a single SSL family's core mechanism and collapse-prevention strategy."""
    family:            SSLFamily
    exemplars:         list[str]
    requires_negatives: bool
    collapse_prevention: str   # mechanism that avoids degenerate constant-output solution


SSL_FAMILIES: list[SSLFamilyProfile] = [
    SSLFamilyProfile(
        family=SSLFamily.DML,
        exemplars=["SimCLR", "MoCo", "CPC", "NNCLR"],
        requires_negatives=True,
        collapse_prevention="negatives push embeddings apart; large batch or queue required",
    ),
    SSLFamilyProfile(
        family=SSLFamily.SD,
        exemplars=["BYOL", "SimSiam", "DINO", "DINOv2"],
        requires_negatives=False,
        collapse_prevention="EMA target + predictor asymmetry (BYOL); stop-gradient (SimSiam)",
    ),
    SSLFamilyProfile(
        family=SSLFamily.CCA,
        exemplars=["VICReg", "Barlow Twins", "SwAV", "W-MSE"],
        requires_negatives=False,
        collapse_prevention="variance/covariance regularization on embedding dimensions",
    ),
    SSLFamilyProfile(
        family=SSLFamily.MIM,
        exemplars=["MAE", "BEiT", "SimMIM", "iBOT"],
        requires_negatives=False,
        collapse_prevention="reconstruction task has a natural non-constant target (masked pixels)",
    ),
]


# ── Deep Metric Learning (DML) family: loss lineage ──────────────────────────
# Paper §2.3: DML evolved from early contrastive/triplet losses → InfoNCE → SimCLR.
#
# Historical progression (paper §2.3, Figures "History of infoNCE"):
#   Contrastive loss   (Hadsell 2006): pairs, margin; data requires class labels
#   Triplet loss       (Schroff 2015): anchor/positive/negative; margin m
#   N-pair loss        (Sohn 2016):    N+1 tuple; uses other batch positives as negatives
#   NCE / non-param softmax (Wu 2018): removes class labels, adds memory bank + temperature
#   InfoNCE            (Oord 2018/CPC): adds positive pairs; renames to InfoNCE
#   SimCLR             (Chen 2020):    augmentation positives, nonlinear projector, large batch
#
# Key paradigm shift (paper §2.3): DML→SSL via three changes:
#   1. Augmentation replaces class sampling for positives/negatives
#   2. Deeper networks (ViT/ResNet, not shallow CNN)
#   3. Projector network maps encoder output to loss space

@dataclass
class DMLLossConfig:
    """Paper §2.3: configuration capturing the InfoNCE loss family."""
    temperature:      float = 0.1    # τ: sharpness of softmax; crucial hyperparameter
    use_projector:    bool  = True   # introduced by SimCLR; ~20% accuracy gain
    projector_depth:  int   = 2      # MLP layers; 2–3 is typical
    projector_dim:    int   = 128    # SimCLR default; VICReg uses 8192
    # Note: hard negatives arise implicitly — contrastive loss with exp(sim/τ)
    # up-weights nearby negatives, acting like implicit hard-negative mining (§theory)


def infonce_loss(
    z1: np.ndarray,   # shape (N, D) — L2-normalized projections from view 1
    z2: np.ndarray,   # shape (N, D) — L2-normalized projections from view 2
    tau: float = 0.1,
) -> float:
    """
    Paper §2.3: InfoNCE / NT-Xent loss over N positive pairs.
    Diagonal entries (i, i) are positives; all other pairings are negatives.
    Symmetric: both row-wise and column-wise CE averaged together.
    Temperature τ controls sharpness — smaller τ → harder negatives.
    """
    sim   = (z1 @ z2.T) / tau   # shape (N, N); assumes L2-normalized inputs
    N     = sim.shape[0]
    # Row CE: for each image, predict which augmented version matches
    row_ce = float(np.mean([
        -sim[i, i] + np.log(np.sum(np.exp(sim[i] - sim[i].max()))) + sim[i].max()
        for i in range(N)
    ]))
    # Column CE: symmetric version
    col_ce = float(np.mean([
        -sim[i, i] + np.log(np.sum(np.exp(sim[:, i] - sim[:, i].max()))) + sim[:, i].max()
        for i in range(N)
    ]))
    return (row_ce + col_ce) / 2


# ── Self-Distillation family ──────────────────────────────────────────────────
# Paper §2.4: BYOL lineage — remove negatives, use teacher/student architecture.
#
# BYOL (Grill 2020): online (student) + target (teacher); predictor on student only;
#   teacher updated by EMA; loss = cosine similarity between student prediction and
#   teacher output. Predictor prevents collapse via implicit whitening (paper §2.4).
#
# SimSiam (Chen 2021): proves EMA is not necessary; stop-gradient on target branch
#   achieves similar performance. Confirms predictor asymmetry is the key.
#
# DINO (Caron 2021): adds softmax centering (running mean) and temperature τ≈0.1
#   on teacher outputs; online clustering interpretation of last linear layer.
#
# iBOT / DINOv2: add MIM objective on top of self-distillation; best of both families.

@dataclass
class SelfDistillationConfig:
    """Paper §2.4: teacher/student SSL configuration."""
    ema_momentum:    float = 0.996   # ξ: teacher update rate; cosine-annealed toward 1
    use_ema:         bool  = True    # BYOL: True; SimSiam: False (stop-gradient instead)
    use_predictor:   bool  = True    # necessary; removing it → collapse (21% → 68% acc)
    center_teacher:  bool  = False   # DINO: True; running mean subtracted from logits
    teacher_temp:    float = 0.04    # DINO softmax temperature for teacher output


def ema_update(
    teacher_params: np.ndarray,   # ξ (target network weights)
    student_params: np.ndarray,   # θ (online network weights)
    momentum:       float = 0.996,
) -> np.ndarray:
    """
    Paper §2.4 eq.: ξ ← ξ·m + θ·(1−m).
    Teacher is a Polyak average of student; does not receive gradients.
    """
    return momentum * teacher_params + (1 - momentum) * student_params


# ── CCA family: covariance-based SSL ─────────────────────────────────────────
# Paper §2.5: Canonical Correlation Analysis (CCA) objective —
#   maximize correlation between representations of two views subject to
#   zero-mean, identity-covariance constraints on each view's embeddings.
#
# SSL descendants:
#   VICReg   (Bardes 2022): variance + invariance + covariance regularization
#   Barlow Twins (Zbontar 2021): cross-correlation matrix → identity
#   SwAV    (Caron 2020): online k-means clusters as soft pseudo-labels; multi-crop
#   W-MSE   (Ernoult 2022): whitened MSE on embeddings
#
# Key insight (paper §2.5): CCA family avoids collapse through variance/covariance
# regularization, not through negatives. Dimensional collapse (rank-deficient
# embeddings) is the signature failure mode when regularization is too weak.

def vicreg_loss(
    z1: np.ndarray,   # shape (N, D) — projector output from view 1
    z2: np.ndarray,   # shape (N, D) — projector output from view 2
    lambda_: float = 25.0,   # invariance weight (similarity term)
    mu:      float = 25.0,   # variance weight
    nu:      float = 1.0,    # covariance weight
) -> float:
    """
    VICReg loss (paper §2.5): three terms on the embedding batch.
      Invariance: MSE between z1 and z2 (pull matching views together).
      Variance:   ReLU(1 - std_d) per dimension (prevent dimension collapse).
      Covariance: off-diagonal covariance penalty (decorrelate dimensions).
    """
    N, D = z1.shape

    # Invariance: match the two views
    inv_loss = float(np.mean((z1 - z2) ** 2))

    # Variance: each dimension's std should be ≥ 1
    def var_loss(z: np.ndarray) -> float:
        z_centered = z - z.mean(axis=0)
        std = np.sqrt(z_centered.var(axis=0) + 1e-4)
        return float(np.mean(np.maximum(0.0, 1.0 - std)))

    # Covariance: off-diagonal elements of the covariance matrix should be ~0
    def cov_loss(z: np.ndarray) -> float:
        z_centered = z - z.mean(axis=0)
        cov = (z_centered.T @ z_centered) / (N - 1)   # shape (D, D)
        off_diag = cov - np.diag(np.diag(cov))
        return float(np.sum(off_diag ** 2) / D)

    return (
        lambda_ * inv_loss
        + mu  * (var_loss(z1) + var_loss(z2)) / 2
        + nu  * (cov_loss(z1) + cov_loss(z2)) / 2
    )


# ── Dimensional collapse ───────────────────────────────────────────────────────
# Paper §3.2: "dimensional collapse" — embeddings are rank-deficient; many
# dimensions carry no information (zero or near-zero singular values).
# Not the same as "total collapse" (constant output); dimensional collapse can
# coexist with non-trivial inter-sample variation.
#
# Measures of dimensional collapse:
#   - entropy of singular value distribution
#   - rank estimate via threshold on singular values
#   - AUC of singular value spectrum
#   - power-law fit to singular value distribution
# All measure effective rank of the N×D embedding matrix.

def dimensional_collapse_ratio(
    z: np.ndarray,   # shape (N, D) — embedding batch
) -> float:
    """
    Fraction of variance explained by the top-1 singular value.
    High ratio → dimensional collapse (first dimension dominates).
    Ideal: energy spread uniformly → ratio ≈ 1/D.
    """
    z_centered = z - z.mean(axis=0)
    s = np.linalg.svd(z_centered, compute_uv=False)   # singular values, descending
    total = float(np.sum(s ** 2))
    if total < 1e-8:
        return 1.0   # fully collapsed: no variance anywhere
    return float(s[0] ** 2) / total


# ── Projector network: role and design ────────────────────────────────────────
# Paper §5.1 (Role of the Projector): projector is a 2–3 layer MLP after the encoder.
#   - Loss is applied to projector output, NOT to encoder output
#   - Projector is discarded at fine-tuning time
#   - Adds ~20% top-1 on ImageNet in SimCLR (from ~50% to ~68%)
#
# Why does projector help? (paper §5.1):
#   - Absorbs noise from data augmentations (prevents augmentation invariance
#     from leaking into encoder representations)
#   - Prevents dimensional collapse in encoder representation space
#   - Acts like a buffer: encoder can preserve task-relevant information that
#     would otherwise be discarded under the SSL invariance constraint
#
# Design rules from empirical study (paper §5.1):
#   - Projector output dimension: 128–8192 (method-dependent)
#   - DML methods: smaller is fine (128 for SimCLR)
#   - CCA methods (VICReg): benefit from larger dim (8192); robust at 1024+
#   - Backbone dim matters more for SSL than for supervised: wider → better

@dataclass
class ProjectorConfig:
    """Paper §5.1: projector MLP design guidelines."""
    n_layers:       int   = 2      # 2 for SimCLR; 3 common in VICReg/BYOL
    hidden_dim:     int   = 4096   # BYOL/VICReg hidden; 2048 for SimCLR
    output_dim:     int   = 256    # output fed to loss; 128 for SimCLR, 8192 for VICReg
    use_batch_norm: bool  = True   # BYOL/SimCLR: BN between layers; not at final output
    use_relu:       bool  = True


# ── Data augmentation: what invariances are learned ──────────────────────────
# Paper §5 (Role of Data Augmentation): augmentations define what the model
# learns to be invariant to. The representation captures invariances ≈ augment set.
#
# SimCLR augmentation study (Tian 2020 / paper §5.2):
#   - Random crop + color jitter → ImageNet classification SOTA
#   - Adding simple noise alone: not beneficial on ImageNet
#   - ColorJitter: helps classification; can hurt geometric downstream tasks
#   - Multi-crop (SwAV, DINO): 2 large crops (224×224) + N small crops (96×96)
#     → 2(N-1) positive comparisons; +4 top-1 points on ImageNet for +25% training cost
#
# Multi-crop (paper §5.3, SwAV):
#   - Large crop to large crop AND large crop to small crop
#   - Never small to small (too little context)
#   - N=6 crops typical in SwAV; N=10 in Mugs

@dataclass
class AugmentationConfig:
    """Paper §5.2: typical SSL augmentation pipeline for ImageNet."""
    random_crop_scale:      tuple[float, float] = (0.2, 1.0)
    color_jitter_prob:      float = 0.8    # probability of applying color jitter
    color_jitter_strength:  float = 1.0   # SimCLR default
    grayscale_prob:         float = 0.2
    gaussian_blur_prob:     float = 0.5   # important in SimCLR; less so in MoCo v2
    # Multi-crop configuration:
    n_large_crops:          int   = 2     # size 224×224
    n_small_crops:          int   = 0     # size 96×96; 0 = no multi-crop (disable)
    large_crop_size:        int   = 224
    small_crop_size:        int   = 96    # only used when n_small_crops > 0


# ── Temperature τ: sensitivity and tuning ────────────────────────────────────
# Paper §5.4 (practical tips): temperature τ is the most sensitive hyperparameter.
#   - Too low: overfocuses on hard negatives; unstable training
#   - Too high: uniform distribution; no useful gradient signal
#   - Typical range: τ ∈ [0.05, 0.2] for DML methods
#   - SimCLR default: τ = 0.1 (tuned; not transferable without tuning)
#   - CLIP: τ is learned as exp(log_τ); converges near τ ≈ 0.01
#
# Implicit hard-negative mining (paper §3.1):
#   The exp(sim/τ) denominator up-weights close-but-different samples.
#   This means contrastive losses automatically emphasize hard negatives at the
#   batch level — large batches contain more hard negatives naturally.

def effective_negatives(
    batch_size:      int,
    masking_ratio:   float = 0.0,   # fraction of batch items excluded as negatives (e.g. queues)
) -> int:
    """Number of negative pairs per sample in a standard symmetric contrastive batch."""
    return int(batch_size * (1 - masking_ratio)) - 1   # subtract the positive


# ── Training recipe summary ────────────────────────────────────────────────────
# Paper §5 (A Cook's Guide): practical decisions for training SSL:
#
# Optimizer: SGD/LARS with cosine decay (most methods); AdamW for ViT-based methods.
# Batch size: 4096 typical for DML; smaller works with queues (MoCo ~256).
# Epochs: 100-epoch baseline for ablations; 800–1000 for full training.
# Learning rate: warm-up 10 epochs; cosine decay thereafter.
# Weight decay: 1e-6 (BYOL/LARS) to 0.1 (AdamW/ViT-based).
#
# Projector: always use; tune output_dim per family (§5.1).
# EMA momentum: 0.996–0.999 for teacher/student; cosine-anneal toward 1.
# Multi-crop: use when possible; +4 top-1 for +25% training time.
#
# Evaluation protocols (paper §4):
#   Linear probe: freeze encoder; train a linear classifier on labeled data.
#   k-NN: compute k nearest neighbors in feature space; no training.
#   Fine-tuning: update all parameters on labeled data.
# Linear probe and k-NN are cheaper; fine-tuning is gold standard.

@dataclass
class TrainingRecipe:
    """Paper §5: canonical training configuration."""
    optimizer:       str   = "LARS"       # or AdamW for ViT
    batch_size:      int   = 4096
    base_lr:         float = 0.2          # scaled: base_lr × batch_size / 256
    warmup_epochs:   int   = 10
    total_epochs:    int   = 200          # 100 for ablations, 800–1000 for SOTA
    weight_decay:    float = 1e-6         # LARS default; 0.1 for AdamW
    use_multi_crop:  bool  = False        # +25% cost for +4 top-1 points
    eval_protocol:   str   = "linear"     # "linear", "knn", or "finetune"


# ── Method registry: linking families to papers ────────────────────────────────
# Paper Table (implicit throughout): summary of where each method fits.

class MethodSummary(NamedTuple):
    name:          str
    year:          int
    family:        SSLFamily
    origin:        SSLOrigin
    key_novelty:   str   # one-line contribution per paper §2 descriptions


METHOD_REGISTRY: list[MethodSummary] = [
    MethodSummary("CPC",         2018, SSLFamily.DML, SSLOrigin.MULTI_VIEW_INVARIANCE,
                  "InfoNCE loss; autoregressive latent prediction"),
    MethodSummary("MoCo",        2019, SSLFamily.DML, SSLOrigin.MULTI_VIEW_INVARIANCE,
                  "momentum encoder as dictionary key encoder; FIFO queue"),
    MethodSummary("SimCLR",      2020, SSLFamily.DML, SSLOrigin.MULTI_VIEW_INVARIANCE,
                  "projector head; strong augmentations; NT-Xent; large batch"),
    MethodSummary("BYOL",        2020, SSLFamily.SD,  SSLOrigin.MULTI_VIEW_INVARIANCE,
                  "no negatives; EMA teacher + predictor prevents collapse"),
    MethodSummary("SimSiam",     2021, SSLFamily.SD,  SSLOrigin.MULTI_VIEW_INVARIANCE,
                  "stop-gradient replaces EMA; EMA not necessary"),
    MethodSummary("DINO",        2021, SSLFamily.SD,  SSLOrigin.MULTI_VIEW_INVARIANCE,
                  "centering + sharpening on teacher; online clustering interpretation"),
    MethodSummary("Barlow Twins",2021, SSLFamily.CCA, SSLOrigin.MULTI_VIEW_INVARIANCE,
                  "cross-correlation matrix → identity; redundancy reduction"),
    MethodSummary("VICReg",      2022, SSLFamily.CCA, SSLOrigin.MULTI_VIEW_INVARIANCE,
                  "variance + invariance + covariance three-term loss"),
    MethodSummary("MAE",         2021, SSLFamily.MIM, SSLOrigin.INFORMATION_RESTORATION,
                  "asymmetric ViT encoder-decoder; 75% masking; pixel targets"),
    MethodSummary("BEiT",        2021, SSLFamily.MIM, SSLOrigin.INFORMATION_RESTORATION,
                  "BERT for vision; discrete dVAE token targets for masked patches"),
    MethodSummary("DINOv2",      2023, SSLFamily.SD,  SSLOrigin.MULTI_VIEW_INVARIANCE,
                  "SD + MIM (iBOT); curated 142M-image dataset; KoLeo regularizer"),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ssl_families_cover_all_methods() -> None:
    # All four families should be present in the registry
    families_found = {m.family for m in METHOD_REGISTRY}
    assert SSLFamily.DML in families_found
    assert SSLFamily.SD  in families_found
    assert SSLFamily.CCA in families_found
    assert SSLFamily.MIM in families_found


def test_example_infonce_loss_perfect_alignment() -> None:
    # When all positive pairs are perfectly aligned and negatives are orthonormal,
    # loss approaches 0 (high-temperature numerator dominates denominator).
    N, D = 4, 8
    rng  = np.random.default_rng(42)
    base = np.linalg.qr(rng.standard_normal((max(N, D), D)))[0][:N]
    z    = base / (np.linalg.norm(base, axis=1, keepdims=True) + 1e-8)
    loss = infonce_loss(z, z.copy(), tau=0.1)   # z1 == z2 → perfect alignment
    assert loss >= 0.0
    assert loss < 0.1   # perfect alignment + orthonormal negatives → near-zero loss


def test_example_vicreg_loss_identical_views() -> None:
    # Identical views: invariance term → 0; variance and covariance terms remain
    N, D = 16, 32
    rng  = np.random.default_rng(42)
    z    = rng.standard_normal((N, D))
    loss = vicreg_loss(z, z.copy(), lambda_=25.0, mu=25.0, nu=1.0)
    assert loss >= 0.0   # loss still > 0 due to variance/cov terms


def test_example_dimensional_collapse_detection() -> None:
    # Fully collapsed: all samples have the same embedding
    N, D = 32, 64
    z_collapsed = np.ones((N, D))
    ratio_collapsed = dimensional_collapse_ratio(z_collapsed)
    # With uniform embeddings, variance is 0 → singular values all 0 → ratio undefined
    # Practical check: detect near-zero total variance
    assert ratio_collapsed == 1.0   # fully collapsed returns 1.0

    # Healthy: random embeddings spread across all dimensions
    rng = np.random.default_rng(42)
    z_healthy = rng.standard_normal((N, D))
    ratio_healthy = dimensional_collapse_ratio(z_healthy)
    assert ratio_healthy < 0.2   # energy distributed; no single dominant dimension


def test_example_ema_update_converges_to_student() -> None:
    # With momentum=0.0 (no memory), teacher = student in one step
    student  = np.array([1.0, 2.0, 3.0])
    teacher  = np.zeros(3)
    updated  = ema_update(teacher, student, momentum=0.0)
    assert np.allclose(updated, student)

    # With momentum=0.996, teacher barely moves toward student
    updated_slow = ema_update(teacher, student, momentum=0.996)
    assert np.allclose(updated_slow, 0.004 * student)


def test_example_method_registry_completeness() -> None:
    # Registry should contain at least one method per SSL family
    families = {m.family for m in METHOD_REGISTRY}
    assert len(families) == 4   # all four families represented


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Barlow Twins loss — cross-correlation matrix penalty; distinct from
#            VICReg covariance penalty; both in §2.5; represented via VICReg above
# uncovered: SwAV / optimal transport assignment — Sinkhorn-Knopp for pseudo-label
#            balancing; extends k-means to differentiable cluster assignment
# uncovered: k-NN evaluation protocol details (§4) — standard; no SSL-specific concept
# uncovered: BEiT discrete token targets — dVAE encoder used only for targets;
#            complex pipeline; MAE (concepts file in 2111-mae/) simplifies this
# uncovered: semi-supervised / weakly curated data section (§3) — dataset curation
#            strategies (LVD-142M in DINOv2); empirical results, not design concepts
# uncovered: FFCV / training acceleration tips (§5.6) — I/O optimization; engineering,
#            not SSL-specific
# uncovered: fairness / robustness analysis — empirical observations noted in §1;
#            not a design concept introduced by this paper
