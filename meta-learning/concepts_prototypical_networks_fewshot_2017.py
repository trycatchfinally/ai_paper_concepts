"""
Snell, Swersky, Zemel (2017) — "Prototypical Networks for Few-shot Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ── Episode / Task structure ───────────────────────────────────────────────────

@dataclass
class Episode:
    # paper: "N-way K-shot" episode sampled from training set (§2, Alg. 1)
    support: dict[int, list[np.ndarray]]  # class_id → list of K embedded vectors
    query:   dict[int, list[np.ndarray]]  # class_id → list of Q query vectors
    n_way:   int = 5   # N_C: number of classes per episode
    k_shot:  int = 1   # N_S: support examples per class
    n_query: int = 15  # N_Q: query examples per class


# ── Prototype computation ──────────────────────────────────────────────────────

def compute_prototype(support_embeddings: list[np.ndarray]) -> np.ndarray:
    """
    c_k = (1/|S_k|) * sum_{(x_i, y_i) in S_k} f_phi(x_i)   — Eq. (1)

    The prototype is the mean of embedded support points for class k.
    When K=1 (one-shot), the prototype equals the single support embedding.
    """
    result: np.ndarray = np.mean(np.stack(support_embeddings, axis=0), axis=0)
    return result


def compute_all_prototypes(
    support: dict[int, list[np.ndarray]],
) -> dict[int, np.ndarray]:
    # one prototype per class; paper: c_k in R^M (§2.2)
    return {cls: compute_prototype(embeddings) for cls, embeddings in support.items()}


# ── Distance functions ─────────────────────────────────────────────────────────

def squared_euclidean(z: np.ndarray, z_prime: np.ndarray) -> float:
    # paper: preferred distance; a Bregman divergence → valid for prototype theory (§2.3, §3)
    diff = z - z_prime
    return float(np.dot(diff, diff))


def cosine_distance(z: np.ndarray, z_prime: np.ndarray) -> float:
    # paper: used by matching networks, but NOT a Bregman divergence;
    # experimentally worse than squared Euclidean (§3)
    dot   = float(np.dot(z, z_prime))
    norms = float(np.linalg.norm(z) * np.linalg.norm(z_prime))
    return 1.0 - dot / (norms + 1e-8)


DistanceFn = Callable[[np.ndarray, np.ndarray], float]


# ── Classification: softmax over distances ─────────────────────────────────────

def query_class_distribution(
    query_embedding: np.ndarray,
    prototypes: dict[int, np.ndarray],
    dist_fn: DistanceFn = squared_euclidean,
) -> dict[int, float]:
    """
    p_phi(y=k | x) ∝ exp(-d(f_phi(x), c_k))   — Eq. (2)

    Softmax over negative distances to prototypes.
    When dist_fn is squared Euclidean, this is equivalent to a linear model
    with w_k = 2*c_k and b_k = -||c_k||^2  (§2.4 "Reinterpretation as Linear Model").
    """
    log_unnorm: dict[int, float] = {
        cls: -dist_fn(query_embedding, proto)
        for cls, proto in prototypes.items()
    }
    max_log = max(log_unnorm.values())                          # numerical stability
    unnorm  = {cls: math.exp(v - max_log) for cls, v in log_unnorm.items()}
    Z       = sum(unnorm.values())
    return {cls: v / Z for cls, v in unnorm.items()}


def predict_class(
    query_embedding: np.ndarray,
    prototypes: dict[int, np.ndarray],
    dist_fn: DistanceFn = squared_euclidean,
) -> int:
    # argmax over softmax distribution
    dist_map = query_class_distribution(query_embedding, prototypes, dist_fn)
    return max(dist_map, key=lambda k: dist_map[k])


# ── Episode loss (training objective) ─────────────────────────────────────────

def episode_loss(
    episode: Episode,
    embed_fn: Callable[[np.ndarray], np.ndarray],  # f_phi: R^D → R^M (learnable)
    dist_fn:  DistanceFn = squared_euclidean,
) -> float:
    """
    J(phi) = -(1/(N_C * N_Q)) * sum_{k,q} log p_phi(y=k | x_q)   — Alg. 1

    Negative log-probability of true class averaged over all query points.
    """
    # embed support and compute prototypes
    embedded_support: dict[int, list[np.ndarray]] = {
        cls: [embed_fn(x) for x in xs]
        for cls, xs in episode.support.items()
    }
    prototypes = compute_all_prototypes(embedded_support)

    total_loss = 0.0
    n_queries  = 0
    for cls, queries in episode.query.items():
        for x in queries:
            z    = embed_fn(x)
            dist = query_class_distribution(z, prototypes, dist_fn)
            total_loss += -math.log(dist[cls] + 1e-9)
            n_queries  += 1

    return total_loss / max(n_queries, 1)


# ── Linear model equivalence (Euclidean distance case) ────────────────────────

@dataclass
class LinearClassifierFromPrototypes:
    """
    With d(z,z') = ||z - z'||^2:
      -||f(x) - c_k||^2 = 2*c_k^T f(x) - ||c_k||^2
      ⟹ w_k = 2*c_k,  b_k = -||c_k||^2           — §2.4
    """
    prototypes: dict[int, np.ndarray]

    def weight_bias(self, cls: int) -> tuple[np.ndarray, float]:
        c   = self.prototypes[cls]
        w   = 2.0 * c
        b   = -float(np.dot(c, c))
        return w, b

    def logit(self, cls: int, z: np.ndarray) -> float:
        w, b = self.weight_bias(cls)
        return float(np.dot(w, z)) + b


# ── Bregman divergence / mixture density connection ───────────────────────────

def bregman_squared_euclidean(z: np.ndarray, z_prime: np.ndarray) -> float:
    """
    d_phi(z, z') = phi(z) - phi(z') - (z-z')^T grad_phi(z')
    For phi(z) = ||z||^2:  d_phi(z,z') = ||z - z'||^2              — §2.3

    Squared Euclidean is a Bregman divergence; using it makes prototype
    computation equivalent to mixture density estimation with a spherical
    Gaussian (exponential family with Bregman divergence = squared Euclidean).
    """
    return squared_euclidean(z, z_prime)


# ── Zero-shot extension ────────────────────────────────────────────────────────

@dataclass
class ZeroShotPrototype:
    """
    Zero-shot: class prototype c_k = g_vartheta(v_k)  — §2.5
    where v_k is a class meta-data vector (e.g., text attributes) and
    g_vartheta is a separate embedding for meta-data.
    The query embedding f and meta-data embedding g map into the same space.
    """
    class_metadata: np.ndarray   # v_k: attribute/description vector

    def embed(
        self,
        meta_embed_fn: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        # paper: prototype is unit-normalized for zero-shot (§2.5)
        z = meta_embed_fn(self.class_metadata)
        norm = float(np.linalg.norm(z))
        return z / (norm + 1e-8)


# ── Episodic training design choices ──────────────────────────────────────────

@dataclass
class TrainingConfig:
    # paper key finding: train with HIGHER n_way than test-time for best results (§3)
    train_n_way:  int = 60    # much higher than test (5 or 20)
    test_n_way:   int = 5
    train_k_shot: int = 5
    test_k_shot:  int = 5     # match train shot to test shot (§3)
    n_query:      int = 5     # N_Q: query points per class per episode
    distance:     str = "euclidean"  # "euclidean" beats "cosine" empirically


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_prototype_is_mean() -> None:
    # Prototype of a class is the mean of its embedded support points
    rng   = np.random.default_rng(0)
    vecs  = [rng.standard_normal(64) for _ in range(5)]
    proto = compute_prototype(vecs)
    expected = np.mean(np.stack(vecs), axis=0)
    assert proto.shape == (64,)
    assert np.allclose(proto, expected)


def test_example_oneshot_prototype_equals_support() -> None:
    # One-shot: prototype == single support example embedding (§3.3)
    rng  = np.random.default_rng(1)
    vec  = rng.standard_normal(64)
    proto = compute_prototype([vec])
    assert np.allclose(proto, vec)


def test_example_softmax_over_distances() -> None:
    # Query is assigned higher probability to the nearest prototype
    proto_a = np.array([1.0, 0.0])
    proto_b = np.array([0.0, 1.0])
    query   = np.array([0.9, 0.1])   # closer to a
    dist    = query_class_distribution(query, {0: proto_a, 1: proto_b})
    assert dist[0] > dist[1]


def test_example_linear_equivalence() -> None:
    # Euclidean softmax equivalent to w_k = 2*c_k, b_k = -||c_k||^2  (§2.4)
    proto  = np.array([1.0, 2.0])
    lc     = LinearClassifierFromPrototypes({0: proto})
    w, b   = lc.weight_bias(0)
    assert np.allclose(w, 2.0 * proto)
    assert math.isclose(b, -float(np.dot(proto, proto)))


def test_example_bregman_equals_euclidean() -> None:
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal(8), rng.standard_normal(8)
    assert math.isclose(bregman_squared_euclidean(a, b), squared_euclidean(a, b))


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: embedding network architecture (4-conv blocks) — implementation detail, not conceptual
# uncovered: SGD/Adam training loop — standard ML machinery, not paper's contribution
# uncovered: Omniglot/miniImageNet data preprocessing — dataset-specific, not conceptual
# uncovered: CUB-200 zero-shot experiments — same mechanism as few-shot, just different data
# uncovered: confidence interval computation over 1000 test episodes — evaluation detail
