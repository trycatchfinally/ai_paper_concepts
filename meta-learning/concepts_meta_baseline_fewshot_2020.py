"""
Chen, Liu, Xu, Darrell, Wang (2020) — "Meta-Baseline: Exploring Simple Meta-Learning for Few-Shot Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

# ── Two-stage training pipeline ───────────────────────────────────────────────

# Stage 1: Classifier-Baseline — whole-classification on all base classes.
# Stage 2: Meta-Baseline       — meta-learning over the converged Stage 1 encoder.
# Key insight: Stage 1 gives better class transferability than meta-learning alone. (§1, §3)

@dataclass
class ClassifierBaseline:
    """
    Whole-classification model: train on all base classes with cross-entropy,
    then discard the final FC layer to get the encoder f_theta.   (§3.2)
    """
    encoder: Callable[[np.ndarray], np.ndarray]  # f_theta: input → embedding

    def centroid(self, support_embeddings: list[np.ndarray]) -> np.ndarray:
        # w_c = (1/|S_c|) * sum_{x in S_c} f_theta(x)   — Eq. (1)
        result: np.ndarray = np.mean(np.stack(support_embeddings, axis=0), axis=0)
        return result

    def predict(
        self,
        query: np.ndarray,
        centroids: dict[int, np.ndarray],
    ) -> dict[int, float]:
        """
        p(y=c | x) ∝ exp(<f_theta(x), w_c>)   — Eq. (2)
        where <·,·> denotes cosine similarity.
        Classifier-Baseline uses cosine distance at test time despite
        training with a standard (dot-product) linear classifier.   (§3.2)
        """
        z    = self.encoder(query)
        z_n  = z / (np.linalg.norm(z) + 1e-8)              # normalize for cosine
        logits: dict[int, float] = {}
        for cls, wc in centroids.items():
            wc_n      = wc / (np.linalg.norm(wc) + 1e-8)
            logits[cls] = float(np.dot(z_n, wc_n))
        return _softmax(logits)


@dataclass
class MetaBaseline:
    """
    Meta-Baseline = Classifier-Baseline encoder + meta-learning on cosine nearest-centroid.
    Introduces a learnable temperature tau to scale cosine similarities.   (§3.3)
    """
    encoder: Callable[[np.ndarray], np.ndarray]  # f_theta initialized from Classifier-Baseline
    tau: float = 10.0  # learnable scalar; initialized to 10 (§3.4 implementation)

    def predict(
        self,
        query: np.ndarray,
        centroids: dict[int, np.ndarray],
    ) -> dict[int, float]:
        """
        p(y=c | x) ∝ exp(tau * <f_theta(x), w_c>)   — Eq. (3)
        tau scales cosine similarity before Softmax; learned during meta-training.
        """
        z   = self.encoder(query)
        z_n = z / (np.linalg.norm(z) + 1e-8)
        logits: dict[int, float] = {}
        for cls, wc in centroids.items():
            wc_n        = wc / (np.linalg.norm(wc) + 1e-8)
            logits[cls] = self.tau * float(np.dot(z_n, wc_n))
        return _softmax(logits)

    def compute_centroid(self, support_embeddings: list[np.ndarray]) -> np.ndarray:
        # same centroid formula as Classifier-Baseline — Eq. (1)
        result: np.ndarray = np.mean(np.stack(support_embeddings, axis=0), axis=0)
        return result


# ── N-way K-shot task ──────────────────────────────────────────────────────────

@dataclass
class FewShotTask:
    # paper: N-way K-shot task with Q query samples per class (§3.1)
    support: dict[int, list[np.ndarray]]  # N classes × K samples
    query:   dict[int, list[np.ndarray]]  # N classes × Q samples


def task_loss(
    task:    FewShotTask,
    model:   MetaBaseline,
) -> float:
    """
    Cross-entropy loss for one few-shot task.
    During meta-training, each batch contains 4 tasks; average loss is optimized.  (§3.4)
    """
    centroids = {
        cls: model.compute_centroid([model.encoder(x) for x in xs])
        for cls, xs in task.support.items()
    }
    total = 0.0
    count = 0
    for cls, queries in task.query.items():
        for x in queries:
            probs = model.predict(x, centroids)
            total += -math.log(probs[cls] + 1e-9)
            count += 1
    return total / max(count, 1)


# ── Generalization split: base vs. novel ──────────────────────────────────────

@dataclass
class GeneralizationAnalysis:
    """
    Paper distinguishes two generalization types   (§1, §4):
    - base_gen:  few-shot accuracy on *held-out data* from base classes (same distribution)
    - novel_gen: few-shot accuracy on novel classes (cross-distribution)

    Key finding: during meta-learning, improving base_gen can *hurt* novel_gen.
    Training Meta-Baseline without Stage 1 (cls pretraining) gives higher base_gen
    but much lower novel_gen — showing Stage 1 improves class transferability.
    """
    base_gen:  float   # accuracy on base-class few-shot tasks
    novel_gen: float   # accuracy on novel-class few-shot tasks (the real goal)


# ── Dataset taxonomy ──────────────────────────────────────────────────────────

@dataclass
class DatasetSplit:
    # paper evaluates on miniImageNet, tieredImageNet, ImageNet-800  (§4.1)
    base_classes:  int   # C_base: classes with abundant labeled data
    val_classes:   int   # used for hyperparameter selection
    novel_classes: int   # C_novel: target classes with K shots


MINI_IMAGENET   = DatasetSplit(base_classes=64,  val_classes=16, novel_classes=20)
TIERED_IMAGENET = DatasetSplit(base_classes=351, val_classes=97, novel_classes=160)
IMAGENET_800    = DatasetSplit(base_classes=800, val_classes=0,  novel_classes=200)


# ── Consistent sampling for evaluation ────────────────────────────────────────

@dataclass
class ConsistentSampler:
    """
    Fixed deterministic test-task sampling for fair model comparison.   (§3.4)
    800 tasks are sampled once; all models evaluated on the same tasks.
    """
    n_tasks: int = 800
    seed:    int = 0

    def task_indices(self) -> list[int]:
        rng = np.random.default_rng(self.seed)
        return list(rng.permutation(self.n_tasks))


# ── Helper ────────────────────────────────────────────────────────────────────

def _softmax(logits: dict[int, float]) -> dict[int, float]:
    max_v = max(logits.values())
    unnorm = {cls: math.exp(v - max_v) for cls, v in logits.items()}
    Z = sum(unnorm.values())
    return {cls: v / Z for cls, v in unnorm.items()}


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_centroid_computation() -> None:
    # Centroid is mean of support embeddings
    rng    = np.random.default_rng(0)
    embeds = [rng.standard_normal(64) for _ in range(5)]
    cb     = ClassifierBaseline(encoder=lambda x: x)
    c      = cb.centroid(embeds)
    assert np.allclose(c, np.mean(np.stack(embeds), axis=0))


def test_example_cosine_nearest_centroid() -> None:
    # Query closer (cosine) to class 0 should have higher probability
    enc      = lambda x: x  # identity encoder for test
    cb       = ClassifierBaseline(encoder=enc)
    centroid_0 = np.array([1.0, 0.0, 0.0])
    centroid_1 = np.array([0.0, 1.0, 0.0])
    query      = np.array([0.9, 0.1, 0.0])
    probs      = cb.predict(query, {0: centroid_0, 1: centroid_1})
    assert probs[0] > probs[1]


def test_example_tau_sharpens_distribution() -> None:
    # Higher tau → more peaked distribution (less uncertainty)
    enc      = lambda x: x
    mb_low   = MetaBaseline(encoder=enc, tau=1.0)
    mb_high  = MetaBaseline(encoder=enc, tau=20.0)
    centroids = {0: np.array([1.0, 0.0]), 1: np.array([0.0, 1.0])}
    query     = np.array([0.8, 0.2])
    p_low     = mb_low.predict(query, centroids)
    p_high    = mb_high.predict(query, centroids)
    # larger tau makes max probability higher
    assert max(p_high.values()) > max(p_low.values())


def test_example_generalization_tradeoff() -> None:
    # Illustrates the base vs novel gen tradeoff structure
    with_cls_pretraining    = GeneralizationAnalysis(base_gen=86.42, novel_gen=63.33)
    without_cls_pretraining = GeneralizationAnalysis(base_gen=86.74, novel_gen=58.54)
    # Without pretraining: slightly better base_gen, much worse novel_gen
    assert without_cls_pretraining.base_gen > with_cls_pretraining.base_gen
    assert without_cls_pretraining.novel_gen < with_cls_pretraining.novel_gen


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: ResNet-12/18/50 backbone architecture — standard CNN, not paper's contribution
# uncovered: SGD training loop with momentum/lr decay — standard optimization
# uncovered: data augmentation (random crop, horizontal flip) — implementation detail
# uncovered: tieredImageNet super-category split design — dataset property
# uncovered: ablation of batch size (4 tasks per batch) — hyperparameter choice
