"""
Chao, Ye, Zhan, Campbell, Weinberger (2020) — "Revisiting Meta-Learning as Supervised Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, TypeVar

import numpy as np

# ── The core analogy: meta-learning ≅ supervised learning ─────────────────────

# Supervised learning:  (feature x,  label y)          → learn model h: X → Y
# Meta-learning:        (training set D_tr, target h*)  → learn meta-model g: D_tr → h
# Key insight: treat (D_tr, h*) as a "meta labeled example" and g as a standard
# supervised learner over these pairs.  (§2, Fig. 1)

X = TypeVar("X")
Y = TypeVar("Y")

@dataclass
class SupervisedExample:
    # paper: standard supervised learning building block (§2.1)
    feature: np.ndarray   # x ∈ X: an input
    label:   int          # y ∈ Y: an output


@dataclass
class MetaLabeledExample:
    """
    Paper's core construct: (D_tr, h*) as a meta labeled example.  (§2.2, Fig. 1)
    D_tr  = small training set for a task (e.g., 5 labeled images for one-shot learning)
    h_star = target model that performs well on the task
    g      = meta-model that maps D_tr → h_star (what meta-learning optimizes)
    """
    train_set:    list[SupervisedExample]  # D_tr: task training data
    target_model: Callable[[np.ndarray], int]  # h*: oracle model for this task


# ── Meta-learning as supervised learning ──────────────────────────────────────

@dataclass
class MetaLearner:
    """
    g: D_tr → h_hat
    Takes a training set for a novel task and returns a classifier for that task.
    In practice: embedding + nearest-centroid, MAML gradient step, etc.
    The meta-learner is itself trained by minimizing L_{meta-val} over meta-training tasks. (§2.2)
    """
    def predict_model(
        self,
        train_set:   list[SupervisedExample],
        val_example: SupervisedExample,
    ) -> int:
        # stub — actual implementation varies by meta-learner architecture
        ...
        return 0


@dataclass
class MetaDataset:
    """
    Collection of (D_tr, D_val) pairs used to train the meta-learner g.
    D_val is a proxy for h* when the target model cannot be directly observed.  (§2.2)
    """
    tasks: list[tuple[list[SupervisedExample], list[SupervisedExample]]]
    # each tuple: (D_tr, D_val) — D_val provides the "supervised signal" for g


# ── Generalization error in the meta-learning framework ───────────────────────

@dataclass
class MetaGeneralizationBound:
    """
    Extension of classical SL generalization error bounds to meta-learning.  (§2.3)
    L_D(h) = E_{(x,y)~D}[l(h(x), y)]   — test error of model h on distribution D

    For meta-learning g, the analog is:
    L_meta(g) = E_{(D_tr, h*)~meta-dist}[loss(g(D_tr), h*)]

    Pitfalls analogous to SL: overfitting (too few meta-training tasks),
    distribution drift (meta-train and meta-test tasks from different distributions).
    """
    n_meta_train_tasks: int     # number of (D_tr, D_val) training pairs
    n_meta_test_tasks:  int     # held-out tasks for evaluation


# ── Techniques transferred from SL to meta-learning ──────────────────────────

@dataclass
class MetaEnsemble:
    """
    Bagging at the task level: train multiple meta-learners g_1, ..., g_B on
    bootstrap samples of meta-training tasks; average their predictions.  (§3.1)
    Analogous to standard ensemble learning in supervised learning.
    """
    learners: list[MetaLearner]

    def predict(
        self,
        train_set:   list[SupervisedExample],
        val_example: SupervisedExample,
    ) -> int:
        # majority vote over ensemble members
        votes = [m.predict_model(train_set, val_example) for m in self.learners]
        return max(set(votes), key=votes.count)


@dataclass
class MetaPretraining:
    """
    Pre-training at the task level: first train g on a large dataset of easy/standard
    tasks, then fine-tune on the target meta-training tasks.  (§3.1)
    Analogous to ImageNet pre-training then fine-tuning in supervised learning.
    """
    pretrained_learner: MetaLearner
    # fine-tune pretrained_learner on target meta-training tasks


@dataclass
class JointTraining:
    """
    Multi-task learning: train g jointly on the target task pool and auxiliary tasks.
    Analogous to joint/multi-task supervised training.  (§3.1)
    """
    primary_tasks:   list[MetaLabeledExample]
    auxiliary_tasks: list[MetaLabeledExample]


@dataclass
class TaskLevelDataAugmentation:
    """
    Augment meta-training tasks (e.g., mirror a 5-class task to get 5! permuted tasks).
    Analogous to image augmentation in SL.  (§3.1)
    """
    original_tasks: list[MetaLabeledExample]

    def augment(self) -> list[MetaLabeledExample]:
        # paper: task augmentation by label permutation, class subsampling, etc.
        return list(self.original_tasks)   # stub


@dataclass
class NearestNeighborMeta:
    """
    Non-parametric meta-learning: given a new D_tr, retrieve the most similar
    meta-training task and use its target model h* as the prediction.  (§3.1)
    Analogous to k-NN in supervised learning.
    """
    meta_train: list[MetaLabeledExample]

    def retrieve(self, query_train_set: list[SupervisedExample]) -> MetaLabeledExample:
        # stub — task similarity measure varies by application
        return self.meta_train[0]


# ── One-shot learning framing ──────────────────────────────────────────────────

@dataclass
class OneShotTask:
    """
    In one-shot learning:
    - D_tr contains one labeled example per class  (e.g., 5 examples for 5-way)
    - h* is a C-way classifier trained with many images from those classes
    - g(D_tr) should approximate h* from one example per class  (§2.2, Fig. 1)
    """
    n_classes:      int            # C
    support_set:    list[SupervisedExample]   # |support_set| == n_classes (1-shot)
    target_classes: list[int]      # class ids for the C classes


# ── Meta-learning generalization scenarios ────────────────────────────────────

@dataclass
class GeneralizationScenario:
    """
    Standard meta-learning: test tasks sampled from same distribution as train tasks.
    Domain generalization: test tasks from a DIFFERENT distribution — theoretical
    bounds of Baxter/Maurer no longer directly apply, but SL intuitions about
    distribution drift still hold.  (§2.3)
    """
    train_distribution: str   # e.g., "miniImageNet-base"
    test_distribution:  str   # e.g., "miniImageNet-novel" or "new-domain"
    same_distribution:  bool  # True iff meta-train and meta-test are i.i.d.


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_meta_labeled_example_structure() -> None:
    # (D_tr, h*) mirrors (x, y) in supervised learning
    dummy_encoder: Callable[[np.ndarray], int] = lambda _: 0
    ex = MetaLabeledExample(
        train_set=[SupervisedExample(np.zeros(64), 0)],
        target_model=dummy_encoder,
    )
    assert len(ex.train_set) == 1
    assert ex.target_model(np.zeros(64)) == 0


def test_example_ensemble_majority_vote() -> None:
    # ensemble prediction is majority vote over base learners
    class ConstantLearner(MetaLearner):
        def __init__(self, label: int) -> None:
            self._label = label
        def predict_model(self, ts: list[SupervisedExample], ve: SupervisedExample) -> int:
            return self._label
    ens  = MetaEnsemble([ConstantLearner(0), ConstantLearner(0), ConstantLearner(1)])
    pred = ens.predict([], SupervisedExample(np.zeros(4), 0))
    assert pred == 0   # 2 votes for 0, 1 vote for 1


def test_example_generalization_scenario_iid() -> None:
    # Same-distribution scenario is the standard meta-learning setting
    sc = GeneralizationScenario("mini-base", "mini-novel", same_distribution=False)
    assert sc.same_distribution is False  # novel classes ≠ base classes


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: domain generalization experiments (§5) — requires running DG meta-learning models
# uncovered: MAML / ProtoNet specific implementations — covered by those papers
# uncovered: formal generalization bound derivations (Baxter, Maurer) — math proofs, not code-illustrable
# uncovered: few-shot benchmark results tables — empirical outcomes, not conceptual
