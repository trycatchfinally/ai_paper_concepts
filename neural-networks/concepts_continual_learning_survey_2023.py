"""
Wang et al. (2023) — "A Comprehensive Survey of Continual Learning: Theory, Method and Application"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, Protocol, Sequence
import numpy as np


# ---------------------------------------------------------------------------
# Section 2: Setup — scenarios and evaluation metrics
# ---------------------------------------------------------------------------

class Scenario(Enum):
    """Eight canonical continual learning scenarios (Table 1)."""
    IIL   = "instance_incremental"       # same task, batched instances
    DIL   = "domain_incremental"         # shared label space, shifted inputs
    TIL   = "task_incremental"           # disjoint label spaces, task ID given at test time
    CIL   = "class_incremental"          # disjoint label spaces, NO task ID at test time
    TFCL  = "task_free"                  # disjoint labels, task ID never provided
    OCL   = "online"                     # one-pass data stream, |batch| = 1
    BBCL  = "blurred_boundary"           # overlapping label spaces across tasks
    CPT   = "continual_pretraining"      # sequential pre-training corpora


@dataclass
class TaskBatch:
    """A single incremental batch D_{t,b} = {X_{t,b}, Y_{t,b}} (Sec. 2.1)."""
    task_id: int
    batch_id: int
    X: np.ndarray   # inputs
    Y: np.ndarray   # labels (may be empty in unsupervised settings)


# ---------------------------------------------------------------------------
# Evaluation metrics (Sec. 2.3)
# ---------------------------------------------------------------------------

def average_accuracy(a: np.ndarray, k: int) -> float:
    """AA_k = (1/k) * sum_{j=1}^{k} a_{k,j}  (Eq. 1).

    a[i, j] = accuracy on task j after learning through task i (0-indexed).
    """
    return float(np.mean(a[k, : k + 1]))


def forgetting_measure(a: np.ndarray, k: int) -> float:
    """FM_k = average forgetting of all old tasks after k tasks (Eq. 4).

    f_{j,k} = max_{i < k} a_{i,j} - a_{k,j}  (Eq. 3).
    """
    if k == 0:
        return 0.0
    total: float = 0.0
    for j in range(k):                        # old tasks 0 … k-1
        past_max = float(np.max(a[: k, j]))   # best accuracy ever on task j
        current  = float(a[k, j])             # accuracy on task j after task k
        total   += past_max - current         # positive = forgetting
    return total / k


def backward_transfer(a: np.ndarray, k: int) -> float:
    """BWT_k = average change to old tasks caused by learning task k (Eq. 5).

    Negative BWT indicates catastrophic forgetting.
    """
    if k == 0:
        return 0.0
    total: float = 0.0
    for j in range(k):
        total += float(a[k, j]) - float(a[j, j])   # current - when first learned
    return total / k


def intransience_measure(a: np.ndarray, a_star: np.ndarray, k: int) -> float:
    """IM_k = a*_k - a_{k,k}: inability to learn new task k (Eq. 6).

    a_star[k] = joint-training reference accuracy for task k.
    """
    return float(a_star[k]) - float(a[k, k])


def forward_transfer(a: np.ndarray, a_tilde: np.ndarray, k: int) -> float:
    """FWT_k = average influence of old tasks on new tasks (Eq. 7).

    a_tilde[j] = performance of a random-init model on task j before any training.
    """
    if k == 0:
        return 0.0
    total: float = 0.0
    for j in range(1, k + 1):
        total += float(a[j, j]) - float(a_tilde[j])
    return total / k


# ---------------------------------------------------------------------------
# Section 3: Stability-plasticity objective
# ---------------------------------------------------------------------------

@dataclass
class CLObjective:
    """The dual objective of continual learning (Sec. 3, Fig. 1b).

    Paper frames the goal as simultaneously achieving:
      - stability:   low forgetting (FM ≈ 0, BWT ≈ 0)
      - plasticity:  low intransience (IM ≈ 0, FWT > 0)
    """
    stability_weight: float   # λ in regularization-based methods
    plasticity_weight: float  # 1 - λ; governs how fast new tasks are absorbed


# ---------------------------------------------------------------------------
# Section 4: Method taxonomy — five families
# ---------------------------------------------------------------------------

class CLApproach(Enum):
    """Five high-level families of continual learning methods (Sec. 4, Fig. 1c)."""
    REGULARIZATION   = "regularization"    # e.g. EWC, SI, LwF
    REPLAY           = "replay"            # e.g. ER, DGR, GDumb
    OPTIMIZATION     = "optimization"     # e.g. OWM, MEGA, AGEM
    REPRESENTATION   = "representation"   # e.g. DualPrompt, CLIP-based
    ARCHITECTURE     = "architecture"     # e.g. PNN, HAT, DEN


# ---- Regularization-based (representative: EWC-style weight importance) ----

def ewc_penalty(
    theta: np.ndarray,
    theta_old: np.ndarray,
    fisher: np.ndarray,
    lam: float,
) -> float:
    """EWC regularization term: λ/2 * (θ - θ*)^T F (θ - θ*)  (Kirkpatrick 2017).

    fisher: diagonal Fisher information matrix approximation (importance weights).
    Conceptually represents Eq. in Sec. 4.1 of survey.
    """
    diff = theta - theta_old
    return float(lam / 2.0 * np.dot(diff, fisher * diff))


# ---- Replay-based (experience replay buffer) --------------------------------

@dataclass
class ExperienceReplayBuffer:
    """Ring buffer of old exemplars used to mitigate forgetting (Sec. 4.2).

    Paper surveys reservoir sampling and herding selection strategies.
    """
    capacity: int
    _storage: list[tuple[np.ndarray, int]] = field(default_factory=list)
    _seen: int = 0

    def reservoir_update(self, x: np.ndarray, y: int) -> None:
        """Reservoir sampling: each incoming sample has capacity/seen probability."""
        import random
        self._seen += 1
        if len(self._storage) < self.capacity:
            self._storage.append((x, y))
        else:
            j = random.randint(0, self._seen - 1)
            if j < self.capacity:
                self._storage[j] = (x, y)

    def sample(self, n: int) -> list[tuple[np.ndarray, int]]:
        import random
        return random.sample(self._storage, min(n, len(self._storage)))


# ---- Architecture-based (task-adaptive parameters) -------------------------

@dataclass
class ProgressiveNetworkColumn:
    """One column in a Progressive Neural Network (PNN, Rusu 2016).

    PNN prevents forgetting by freezing old columns and adding lateral connections
    to a fresh column for each new task (Sec. 4.5).
    """
    task_id: int
    layer_widths: list[int]
    frozen: bool = False  # becomes True after task is learned

    def freeze(self) -> None:
        self.frozen = True


@dataclass
class ProgressiveNetwork:
    """Collection of per-task columns; lateral connections flow right-to-left."""
    columns: list[ProgressiveNetworkColumn] = field(default_factory=list)

    def add_task(self, task_id: int, layer_widths: list[int]) -> None:
        if self.columns:
            self.columns[-1].freeze()   # lock the previous task's column
        self.columns.append(ProgressiveNetworkColumn(task_id, layer_widths))


# ---------------------------------------------------------------------------
# Section 2.2: Scenario discrimination helper
# ---------------------------------------------------------------------------

def scenario_from_flags(
    shared_label_space: bool,
    task_id_at_train: bool,
    task_id_at_test: bool,
    one_pass_stream: bool,
    overlapping_labels: bool,
) -> Scenario:
    """Map scenario flags to the canonical taxonomy (Table 1)."""
    if one_pass_stream:
        return Scenario.OCL
    if overlapping_labels:
        return Scenario.BBCL
    if shared_label_space:
        return Scenario.DIL
    if task_id_at_train and task_id_at_test:
        return Scenario.TIL
    if task_id_at_train and not task_id_at_test:
        return Scenario.CIL
    return Scenario.TFCL


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_forgetting_metrics() -> None:
    # 3 tasks; a[i, j] = accuracy on task j after learning i tasks (0-indexed)
    a = np.array([
        [0.90, 0.0,  0.0 ],   # after task 0
        [0.70, 0.85, 0.0 ],   # after task 1 (task 0 degraded: forgetting)
        [0.55, 0.80, 0.88],   # after task 2 (further forgetting)
    ])
    fm = forgetting_measure(a, k=2)
    assert fm > 0.0, "positive FM indicates forgetting"

    bwt = backward_transfer(a, k=2)
    assert bwt < 0.0, "negative BWT indicates forgetting"


def test_example_replay_buffer() -> None:
    buf = ExperienceReplayBuffer(capacity=5)
    for i in range(20):
        buf.reservoir_update(np.array([float(i)]), i % 3)
    assert len(buf._storage) == 5


def test_example_progressive_network() -> None:
    net = ProgressiveNetwork()
    net.add_task(0, [64, 64, 10])
    net.add_task(1, [64, 64, 10])
    assert net.columns[0].frozen
    assert not net.columns[1].frozen


def test_example_scenario_flags() -> None:
    s = scenario_from_flags(
        shared_label_space=False,
        task_id_at_train=True,
        task_id_at_test=False,
        one_pass_stream=False,
        overlapping_labels=False,
    )
    assert s == Scenario.CIL


def test_example_ewc_penalty() -> None:
    theta     = np.array([1.1, 2.0, 0.9])
    theta_old = np.array([1.0, 2.0, 1.0])
    fisher    = np.array([10.0, 5.0, 8.0])   # high importance for param 0
    penalty = ewc_penalty(theta, theta_old, fisher, lam=1.0)
    assert penalty > 0.0


# uncovered: knowledge distillation variants (LwF, iCaRL) — implementation detail, not new concept
# uncovered: gradient-based replay (AGEM, OGD) — optimization internals, formula-heavy
# uncovered: generative replay (DGR, ACGAN) — requires GAN/VAE, out of scope
# uncovered: prompt-based methods (DualPrompt, L2P) — requires transformer internals
# uncovered: theoretical PAC-Bayes bounds — mathematical proofs, no code insight
# uncovered: application sections (Sec. 5-6) — taxonomy of deployments, not algorithmic
