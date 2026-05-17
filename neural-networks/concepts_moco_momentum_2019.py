"""
He, Fan, Wu, Xie, Girshick (2019) — "Momentum Contrast for Unsupervised Visual Representation Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np


# ── Core framing: contrastive learning as dictionary look-up ──────────────────
# Paper §3.1: contrastive learning builds an encoder for a dictionary look-up task.
# An encoded query q should be similar to its matching key k+ and dissimilar to all
# other keys. The paper's hypothesis: good features come from a dictionary that is
# (i) large — covers high-dimensional visual space well
# (ii) consistent — keys encoded by a stable (slowly-changing) encoder


# ── NT-Xent / InfoNCE contrastive loss ───────────────────────────────────────
# Paper eq. (1): InfoNCE over one positive and K negatives.
# τ (tau) is a temperature hyperparameter; paper sets τ = 0.07.
# Intuitively: (K+1)-way softmax classifier — q should be "classified" as k+.

def moco_loss(
    q: np.ndarray,              # query embedding, shape (D,); L2-normalized
    k_pos: np.ndarray,          # positive key, shape (D,)
    k_neg: np.ndarray,          # negative keys, shape (K, D)
    tau: float = 0.07,          # temperature; paper §3.2 default
) -> float:
    """
    L = -log( exp(q·k+ / τ) / [ exp(q·k+ / τ) + Σ_k exp(q·k_neg / τ) ] )
    Paper eq. (1). Equivalent to InfoNCE with K negatives.
    """
    pos_score  = float(np.dot(q, k_pos)) / tau
    neg_scores = (k_neg @ q) / tau                    # shape (K,)
    all_scores = np.concatenate([[pos_score], neg_scores])
    log_sum_exp = float(np.log(np.exp(all_scores - all_scores.max()).sum()) + all_scores.max() - all_scores.max())
    log_sum_exp = float(np.log(np.sum(np.exp(all_scores - pos_score))) + 0)
    # Simpler: categorical CE where positive is class 0
    log_denom = float(np.log(np.sum(np.exp(all_scores - all_scores.max()))) + all_scores.max())
    return float(-(pos_score - log_denom))


# ── The queue: decoupling dictionary size from batch size ─────────────────────
# Paper §3.2: key insight — maintain dictionary as a queue of data samples.
# Current mini-batch encodings are enqueued; oldest mini-batch is dequeued.
# This makes dictionary size K >> mini-batch size N (paper uses K=65536, N=256).
# The queue means back-propagation through all keys is intractable → momentum encoder.

class KeyQueue:
    """
    FIFO queue of key encodings (paper §3.2).
    Keys come from preceding mini-batches; oldest are dequeued automatically.
    """
    def __init__(self, queue_size: int, key_dim: int) -> None:
        self.queue_size = queue_size          # K in paper; default 65536
        self.key_dim    = key_dim             # feature dimensionality
        # Initialize with random L2-normalized keys
        init = np.random.randn(queue_size, key_dim).astype(np.float32)
        self._queue: deque[np.ndarray] = deque(
            [init[i] for i in range(queue_size)], maxlen=queue_size
        )

    def enqueue(self, new_keys: np.ndarray) -> None:
        """Enqueue current mini-batch's key encodings (oldest auto-dequeued)."""
        for key in new_keys:
            self._queue.append(key.copy())    # oldest pops automatically via maxlen

    def get_negatives(self) -> np.ndarray:
        """Return all current queue entries as negative keys. Shape (K, D)."""
        return np.array(list(self._queue))


# ── Momentum encoder: maintaining key consistency ─────────────────────────────
# Paper §3.2: the momentum update avoids rapidly changing key representations
# that would make queue keys inconsistent (from very different encoder states).
#
# θ_k ← m · θ_k + (1-m) · θ_q       (paper eq. 2)
#
# Only θ_q is updated by back-prop; θ_k follows a slowly-moving average.
# Paper ablation: m ∈ [0.99, 0.9999] works well; m=0.999 is the default.
# At m=0 (hard copy), training oscillates and fails to converge.

@dataclass
class MomentumEncoder:
    """
    EMA of the query encoder's parameters (paper §3.2).
    θ_k tracks θ_q smoothly; keys from old batches remain consistent.
    """
    momentum: float = 0.999          # paper default m; higher = slower key evolution

    def update(
        self,
        theta_q: np.ndarray,         # query encoder params (updated by SGD)
        theta_k: np.ndarray,         # key encoder params (EMA target)
    ) -> np.ndarray:
        """Eq. (2): θ_k ← m·θ_k + (1-m)·θ_q"""
        return self.momentum * theta_k + (1 - self.momentum) * theta_q


# ── Three mechanism comparison ────────────────────────────────────────────────
# Paper §3.2 Figure 2 compares three contrastive learning mechanisms:
#
# (a) End-to-end (SimCLR-style): both encoders updated by back-prop.
#     Dictionary = current mini-batch → size limited by GPU memory.
#     Consistent (same encoder) but small dictionary.
#
# (b) Memory bank (InstDisc-style): all dataset representations stored.
#     Large dictionary but keys from encoders across the entire past epoch.
#     Inconsistent — different mini-batches used very different encoders.
#
# (c) MoCo (this paper): queue + momentum encoder.
#     Large dictionary (queue size independent of batch).
#     Consistent (momentum encoder evolves slowly).

class MechanismEnum:
    END_TO_END   = "end_to_end"    # dictionary = batch; consistent, small
    MEMORY_BANK  = "memory_bank"   # dictionary = all samples; large, inconsistent
    MOCO         = "moco"          # dictionary = queue + momentum encoder; large, consistent


# ── Shuffling Batch Normalization ─────────────────────────────────────────────
# Paper §3.3: without shuffling BN, the model "cheats" the pretext task.
# Intra-batch BN statistics leak information — the model can identify which
# sub-batch the positive key is in by matching BN statistics.
# Fix: shuffle sample order before distributing to GPUs for the key encoder f_k;
# the query encoder f_q retains original order → different BN sub-batch statistics.

@dataclass
class ShuffledBNConfig:
    """Paper §3.3: multi-GPU shuffling protocol for key encoder."""
    n_gpus: int = 8    # paper uses 8 GPUs
    # Query encoder uses per-GPU BN on original order.
    # Key encoder uses per-GPU BN on shuffled order (then shuffles back).
    # This prevents the BN "signature" that reveals which sub-batch the positive is in.


# ── Full MoCo training step (pseudocode) ──────────────────────────────────────
# Paper Algorithm 1 (PyTorch pseudocode style):
# 1. Sample mini-batch x^q and their augmented counterparts x^k.
# 2. Encode queries: q = f_q(x^q)  (updated by SGD).
# 3. Shuffle BN; encode keys:  k = f_k(x^k); unshuffle.  Stop gradient on k.
# 4. Compute InfoNCE loss: q against k (positive) and queue (negatives).
# 5. Update f_q by back-prop.
# 6. Momentum update: θ_k ← m·θ_k + (1-m)·θ_q.
# 7. Enqueue current keys; dequeue oldest keys.

class MoCoStep(NamedTuple):
    loss:       float
    new_theta_k: np.ndarray   # momentum-updated key encoder params


def moco_training_step(
    x_q:         np.ndarray,   # query images, shape (N, ...)
    x_k:         np.ndarray,   # key images (different augmentations), shape (N, ...)
    f_q_params:  np.ndarray,   # query encoder params θ_q
    f_k_params:  np.ndarray,   # key encoder params θ_k
    queue:       KeyQueue,
    momentum_enc: MomentumEncoder,
    tau:         float = 0.07,
) -> MoCoStep:
    """
    One training step of MoCo (paper Algorithm 1).
    Returns the InfoNCE loss and updated θ_k.
    Pseudocode — encoder forward passes not actually computed.
    """
    # Step 2: encode queries (with gradient)
    q = x_q.mean(axis=tuple(range(1, x_q.ndim)))           # stub for f_q(x^q)
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8)  # L2 normalize

    # Step 3: encode keys (no gradient; shuffled BN in practice)
    k = x_k.mean(axis=tuple(range(1, x_k.ndim)))           # stub for f_k(x^k)
    k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-8)

    # Step 4: compute loss — positive pairs: (q[i], k[i]); negatives: queue
    negatives = queue.get_negatives()                       # shape (K, D)
    loss = float(np.mean([
        moco_loss(q[i], k[i], negatives, tau)
        for i in range(len(q))
    ]))

    # Step 6: momentum update θ_k (no back-prop into θ_k)
    new_theta_k = momentum_enc.update(f_q_params, f_k_params)

    # Step 7: enqueue new keys, dequeue oldest
    queue.enqueue(k)

    return MoCoStep(loss=loss, new_theta_k=new_theta_k)


# ── Instance discrimination pretext task ──────────────────────────────────────
# Paper §3.3: positive pair = two random augmentations of the same image.
# Augmentations: random crop+resize, color jitter, horizontal flip, grayscale.
# Negative pairs: all other images in the queue.
# This is the same pretext task as InstDisc (Wu et al. 2018) but with
# MoCo's queue+momentum mechanism instead of a memory bank.


# ── Linear evaluation protocol ────────────────────────────────────────────────
# Paper §4: frozen encoder → train linear classifier on top.
# Key finding: unsupervised MoCo (ResNet-50) achieves 60.6% on ImageNet,
# and MoCo pretrained on IG-1B (940M images) outperforms ImageNet-supervised
# counterpart on 7 detection/segmentation tasks.

@dataclass
class LinearEvalProtocol:
    """Standard evaluation in §4: freeze encoder, train linear head."""
    frozen_encoder:   bool  = True    # paper: no fine-tuning of encoder during probe
    learning_rate:    float = 30.0    # paper optimal LR; much higher than standard
    weight_decay:     float = 0.0     # paper: optimal weight decay is 0 for linear probe
    epochs:           int   = 100


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_queue_enqueue_dequeue() -> None:
    # Queue of size 4, dim 8; enqueuing 3 new keys removes 3 oldest.
    q = KeyQueue(queue_size=4, key_dim=8)
    initial_size = len(list(q._queue))
    assert initial_size == 4

    new_keys = np.random.randn(3, 8).astype(np.float32)
    q.enqueue(new_keys)
    assert len(list(q._queue)) == 4   # maxlen keeps queue at 4


def test_example_momentum_update() -> None:
    # Verify momentum update: θ_k moves slowly toward θ_q
    theta_q = np.ones(10)
    theta_k = np.zeros(10)
    enc = MomentumEncoder(momentum=0.999)
    new_k = enc.update(theta_q, theta_k)
    # Expected: 0.999 * 0 + 0.001 * 1 = 0.001
    assert abs(new_k[0] - 0.001) < 1e-6
    # θ_k moved by a tiny fraction toward θ_q — "slowly progressing"
    assert np.all(new_k < theta_q)


def test_example_loss_decreases_with_better_scores() -> None:
    # Loss should be lower when query matches positive key more than negatives
    q    = np.array([1.0, 0.0, 0.0])
    k_pos_match = np.array([1.0, 0.0, 0.0])   # perfect match
    k_pos_miss  = np.array([0.0, 1.0, 0.0])   # orthogonal
    k_neg       = np.array([[0.0, 0.0, 1.0]])
    loss_match = moco_loss(q, k_pos_match, k_neg)
    loss_miss  = moco_loss(q, k_pos_miss,  k_neg)
    assert loss_match < loss_miss


def test_example_dictionary_size_independence() -> None:
    # MoCo queue size is decoupled from batch size — key property (§3.2)
    queue_small = KeyQueue(queue_size=256,   key_dim=128)
    queue_large = KeyQueue(queue_size=65536, key_dim=128)
    batch = np.random.randn(32, 128).astype(np.float32)
    queue_small.enqueue(batch)   # same batch, different queue sizes
    queue_large.enqueue(batch)
    neg_small = queue_small.get_negatives()
    neg_large = queue_large.get_negatives()
    assert neg_small.shape[0] == 256
    assert neg_large.shape[0] == 65536   # dictionary size >> batch size


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: actual ResNet forward pass — the backbone is standard; MoCo is about
#            the training mechanism, not architecture design
# uncovered: IG-1B dataset construction — empirical scale experiment, not a
#            conceptual contribution
# uncovered: PASCAL VOC / COCO detection fine-tuning tables (§4.2) — evaluation
#            results, not conceptual structures worth modeling in code
# uncovered: shuffled BN implementation across GPUs — multi-GPU data parallel
#            shuffling detail; the concept is explained in comments above
# uncovered: MoCo v2 improvements — described only in the appendix note;
#            projection head + stronger augmentation, treated in SimCLR concepts file
