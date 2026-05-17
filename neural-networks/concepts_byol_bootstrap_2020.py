"""
Grill et al. (2020) — "Bootstrap your own latent: A new approach to self-supervised Learning"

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


# ── Core insight: no negative pairs ──────────────────────────────────────────
# Paper §1: BYOL achieves state-of-the-art SSL without negative pairs.
# Prior contrastive methods (SimCLR, MoCo) required careful treatment of negatives:
#   - large batch sizes (SimCLR)
#   - memory banks or queues (MoCo)
#   - careful mining strategies
#
# BYOL instead trains one network (online) to predict the output of another
# (target), where the target is a slowly-moving EMA of the online network.
# The predictor and EMA update together prevent representation collapse.


# ── Asymmetric dual-network architecture ─────────────────────────────────────
# Paper §3.1 Figure 2: two networks — online (θ) and target (ξ).
#
# Online network:  encoder f_θ → projector g_θ → predictor q_θ
# Target network:  encoder f_ξ → projector g_ξ          (no predictor)
#
# The asymmetry (predictor on online branch only) is crucial.
# Without it, an optimal constant representation satisfies the loss — collapse.
# The predictor + EMA dynamics together avoid collapsed equilibria (§3.2).

@dataclass
class OnlineNetwork:
    """
    Online network θ = (f_θ, g_θ, q_θ): encoder + projector + predictor.
    Trained by gradient descent (back-prop flows through all three modules).
    After training: only f_θ is kept; g_θ and q_θ are discarded.
    """
    # Architecture (§3.3): ResNet-50 encoder, two-layer MLP projector,
    # predictor matches projector architecture.
    encoder_dim:   int = 2048   # ResNet-50 final pool output
    projector_dim: int = 256    # MLP: encoder_dim → 4096 → BN → ReLU → 256
    projector_hidden_dim: int = 4096

    def forward(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (y, z, q_z):
          y   = f_θ(v)           — representation (kept after training)
          z   = g_θ(y)           — projection
          q_z = q_θ(z)           — prediction (used for loss, then discarded)
        """
        y   = v[:self.encoder_dim]   # stub for f_θ(v)
        z   = y[:self.projector_dim] # stub for g_θ(y)
        q_z = z.copy()              # stub for q_θ(z) — predictor applies here
        return y, z, q_z


@dataclass
class TargetNetwork:
    """
    Target network ξ = (f_ξ, g_ξ): encoder + projector only (no predictor).
    Parameters ξ are NOT updated by gradient; updated by EMA of θ only.
    Provides stable regression targets for the online network.
    """
    encoder_dim:   int = 2048
    projector_dim: int = 256

    def forward(self, v_prime: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (y_prime, z_prime):
          y_prime = f_ξ(v')   — target representation
          z_prime = g_ξ(y')   — target projection (used as regression target)
        stop_gradient is applied: no gradients flow through target network.
        """
        y_prime = v_prime[:self.encoder_dim]
        z_prime = y_prime[:self.projector_dim]
        return y_prime, z_prime


# ── EMA target update ─────────────────────────────────────────────────────────
# Paper §3.1 eq. (1): ξ ← τ·ξ + (1-τ)·θ  after each training step.
# τ ∈ [0, 1]; higher τ → slower update → more stable targets.
# Paper §3.3: τ_base = 0.996, annealed toward 1 during training:
#   τ = 1 - (1 - τ_base) · (cos(πk/K) + 1) / 2
# where k is the current step and K is the total number of steps.
#
# Inspired by target networks in deep RL (DQN, DDPG) — stabilize bootstrapping.
# BYOL uses a moving average (like Polyak averaging) rather than periodic hard copy.

@dataclass
class EMASchedule:
    """Paper §3.3: exponential moving average with cosine annealing of τ."""
    tau_base:   float = 0.996   # base EMA decay rate
    total_steps: int  = 0        # K = total training steps

    def tau(self, step: int) -> float:
        """
        τ(k) = 1 - (1 - τ_base) · (cos(πk/K) + 1) / 2   (paper §3.3).
        Annealed from τ_base toward 1 during training.
        """
        if self.total_steps == 0:
            return self.tau_base
        cos_val = float(np.cos(np.pi * step / self.total_steps))
        return 1.0 - (1.0 - self.tau_base) * (cos_val + 1.0) / 2.0

    def update(
        self,
        theta: np.ndarray,   # online parameters
        xi:    np.ndarray,   # target parameters
        step:  int,
    ) -> np.ndarray:
        """ξ ← τ·ξ + (1-τ)·θ  (paper §3.1 eq. 1)."""
        tau = self.tau(step)
        return tau * xi + (1 - tau) * theta


# ── BYOL loss ─────────────────────────────────────────────────────────────────
# Paper §3.1 eq. (2): mean squared error between L2-normalized predictions and targets.
#
# L_θ,ξ = ‖q̄_θ(z_θ) - z̄'_ξ‖²  where overbar denotes L2 normalization.
#
# Loss is symmetrized: compute L_θ,ξ with (v → online, v' → target),
# then compute L̃_θ,ξ with (v' → online, v → target), and sum:
# L_BYOL = L_θ,ξ + L̃_θ,ξ
#
# Only θ is updated; ξ is updated by EMA (stop-gradient on target path, Fig. 2).
# Equivalently: MSE on the unit sphere = 2 - 2 · cosine_similarity.

def byol_loss_one_direction(
    q_z: np.ndarray,       # online prediction q_θ(z_θ), shape (D,)
    z_prime: np.ndarray,   # target projection z'_ξ, shape (D,)
) -> float:
    """
    L_θ,ξ = ‖q̄ - z̄'‖² = 2 - 2·(q̄ · z̄')   (unit sphere MSE, paper §3.1 eq. 2).
    Both inputs are L2-normalized before the dot product.
    """
    q_norm     = q_z     / (np.linalg.norm(q_z)     + 1e-8)
    z_prime_n  = z_prime / (np.linalg.norm(z_prime) + 1e-8)
    cosine_sim = float(np.dot(q_norm, z_prime_n))
    return 2.0 - 2.0 * cosine_sim   # = ‖q̄ - z̄'‖² when both are unit-normalized


def byol_loss(
    q_z_fwd:      np.ndarray,   # q_θ(z_θ) from forward direction (v → online, v' → target)
    z_prime_fwd:  np.ndarray,   # z'_ξ from forward direction
    q_z_rev:      np.ndarray,   # q_θ(z_θ) from reverse direction (v' → online, v → target)
    z_prime_rev:  np.ndarray,   # z'_ξ from reverse direction
) -> float:
    """L_BYOL = L_θ,ξ + L̃_θ,ξ  (paper §3.1, symmetrized loss)."""
    return (
        byol_loss_one_direction(q_z_fwd,  z_prime_fwd) +
        byol_loss_one_direction(q_z_rev,  z_prime_rev)
    )


# ── Why doesn't BYOL collapse? (§3.2) ────────────────────────────────────────
# Naive concern: if q_θ outputs a constant, the loss is 0 → collapsed solution.
# But BYOL's dynamics are NOT gradient descent on L_BYOL w.r.t. (θ, ξ) jointly:
#   - θ is updated by ∇_θ L_BYOL
#   - ξ is updated by EMA, NOT by ∇_ξ L_BYOL
# This is similar to GANs (no joint loss for generator + discriminator).
#
# Paper §3.2 hypothesis: with optimal predictor q* the update on θ follows
# the gradient of the expected conditional variance:
#   E[Σ_i Var(z'_{ξ,i} | z_θ)]
# Constant z_θ cannot decrease the conditional variance → collapse is unstable.
# Empirically: predictor prevents collapse; EMA makes predictor near-optimal.

@dataclass
class CollapseAnalysis:
    """
    Illustrative types of equilibria in BYOL dynamics (§3.2).
    Desirable: informative representations that predict the target.
    Undesirable: constant (collapsed) representation.
    """
    has_predictor:        bool = True    # paper: predictor is necessary to prevent collapse
    uses_ema:             bool = True    # paper: EMA of online params; not periodic hard copy
    uses_batch_norm:      bool = True    # paper §5: BN in encoder/projector helps stability
    # Paper Table 5 ablation results (300 epochs on ImageNet):
    no_predictor_acc:     float = 0.9    # collapsed solution — essentially random
    random_init_target:   float = 18.8   # fixed random target: trains, but poor quality
    full_byol_acc:        float = 72.5   # §5, 300 epochs, baseline


# ── Augmentation robustness ───────────────────────────────────────────────────
# Paper §5 Figure 3: BYOL is more robust to smaller batch sizes than SimCLR.
# SimCLR accuracy drops rapidly below batch=512 (fewer negatives).
# BYOL remains stable from batch=256 to 4096 — no negatives to lose.
#
# Paper §5 Figure 3b: BYOL is also more robust to removing individual augmentations.
# E.g. random crops only (no color jitter): SimCLR drops by ~25 points;
# BYOL drops by ~7 points. Not relying on negatives → less dependence on
# augmentations that create hard enough negatives.


# ── Architecture and training (§3.3) ──────────────────────────────────────────
# Encoder: ResNet-50 (or larger), output after global average pooling (2048-d).
# Projector MLP: Linear(2048, 4096) → BN → ReLU → Linear(4096, 256).
#   Note: output of projector is NOT batch-normalized (unlike SimCLR).
# Predictor MLP: same architecture as projector.
# Optimizer: LARS, cosine decay, 1000 epochs, batch 4096 on 512 TPU v3 cores.
# Base LR: 0.2, scaled linearly with batch size.

@dataclass
class BYOLConfig:
    """Paper §3.3: default training configuration."""
    batch_size:          int   = 4096
    base_lr:             float = 0.2        # scaled: 0.2 × batch_size / 256
    weight_decay:        float = 1.5e-6
    tau_base:            float = 0.996      # EMA decay base
    epochs:              int   = 1000
    optimizer:           str   = "LARS"
    encoder_dim:         int   = 2048       # ResNet-50 pooling output
    projector_dim:       int   = 256        # final projector output
    projector_hidden:    int   = 4096       # projector hidden layer
    # Top-1 accuracy on ImageNet (linear eval, ResNet-50): 74.3% (Table 1a)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_ema_annealing() -> None:
    # τ should increase from τ_base toward 1 during training
    schedule = EMASchedule(tau_base=0.996, total_steps=1000)
    tau_start = schedule.tau(0)
    tau_mid   = schedule.tau(500)
    tau_end   = schedule.tau(1000)
    # τ(0) ≈ τ_base; τ(K) = 1.0 (no update at final step)
    assert abs(tau_start - 0.996) < 0.01
    assert tau_mid > tau_start
    assert abs(tau_end - 1.0) < 1e-6


def test_example_byol_loss_perfect_alignment() -> None:
    # When prediction perfectly aligns with target (unit vectors), loss = 0
    v = np.array([1.0, 0.0, 0.0])
    assert abs(byol_loss_one_direction(v, v)) < 1e-6


def test_example_byol_loss_orthogonal() -> None:
    # Orthogonal prediction and target: max loss for unit vectors = 2
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 1.0, 0.0])
    loss = byol_loss_one_direction(u, v)
    assert abs(loss - 2.0) < 1e-6   # 2 - 2·cos(90°) = 2


def test_example_ema_update_slow_evolution() -> None:
    # With τ=0.999, target evolves very slowly toward online params
    theta = np.ones(10)
    xi    = np.zeros(10)
    schedule = EMASchedule(tau_base=0.999, total_steps=1000)
    new_xi = schedule.update(theta, xi, step=0)
    # Expected: 0.999 * 0 + 0.001 * 1 ≈ 0.001 per element
    assert abs(new_xi[0] - 0.001) < 1e-5


def test_example_symmetrized_loss() -> None:
    # Symmetrized loss: both augmented views used as online and target
    q1     = np.array([1.0, 0.0])
    z1     = np.array([0.9, 0.1])    # similar to q1 — low loss direction 1
    q2     = np.array([0.8, 0.2])
    z2     = np.array([0.7, 0.3])    # similar to q2 — low loss direction 2
    total  = byol_loss(q1, z1, q2, z2)
    assert total >= 0.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal collapse avoidance proof (§3.2 appendix H) — the conditional
#            variance argument requires measure-theoretic setup; better as prose
# uncovered: Places365 generalization experiments (Appendix E) — same framework,
#            different pretraining dataset; no new concepts
# uncovered: depth estimation / segmentation / detection evaluations (§4) —
#            downstream task evaluation protocols, not BYOL-specific designs
# uncovered: semi-supervised fine-tuning (§4) — standard fine-tuning on 1%/10%
#            ImageNet labels; method described in SimCLR concepts file
# uncovered: smaller batch size ablation (§5, Figure 3a) — empirical robustness
#            demonstration; represented conceptually in CollapseAnalysis above
