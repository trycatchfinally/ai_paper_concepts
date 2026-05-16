"""
Kirsch et al. (2022) — "General-Purpose In-Context Learning by Meta-Learning Transformers"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Sequence
import numpy as np

# ── Algorithm Taxonomy (Table 1) ──────────────────────────────────────────────

class AlgorithmBehavior(Enum):
    """Paper §3: classification of meta-learned algorithms along two axes.

    Axis 1: does it *learn* (improve with more in-context examples)?
    Axis 2: does it *generalize* (work on unseen datasets)?
    """
    TASK_MEMORIZATION      = auto()  # learns=no,  generalizes=no
    TASK_IDENTIFICATION    = auto()  # learns=yes, generalizes=no  (seen tasks only)
    ZERO_SHOT_GENERALIZATION = auto()  # learns=no,  generalizes=yes
    GENERAL_PURPOSE        = auto()  # learns=yes, generalizes=yes — the target behavior


# ── Core Supervised-Learning-Algorithm Abstraction (§2) ──────────────────────

@dataclass
class InContextExample:
    """A single (input, label) pair in the support set D."""
    x: np.ndarray   # paper: x_i ∈ R^{N_x}
    y: np.ndarray   # paper: y_i ∈ R^{N_y}


@dataclass
class SupportSet:
    """D = {x_i, y_i}_{i=1}^{N_D}  — training data handed to the learner at inference time."""
    examples: list[InContextExample]

    def __len__(self) -> int:
        return len(self.examples)


@dataclass
class InContextLearner:
    """Black-box sequence model acting as a learning algorithm (§2).

    Paper maps D ∪ {x'} → y'.  No gradient is computed at meta-test time;
    all learning is implicit in θ (the model weights).
    """
    model: Callable[[SupportSet, np.ndarray], np.ndarray]  # paper: neural network fθ

    def predict(self, support: SupportSet, query_x: np.ndarray) -> np.ndarray:
        """paper: {x_i, y_i}^N_D , x' ↦ y'   (Equation 1)"""
        return self.model(support, query_x)


# ── Task Distribution and Augmentation (§3.1, Algorithm 1) ───────────────────

@dataclass
class TaskAugmentationConfig:
    """Parameters for generating synthetic tasks via input projection + label permutation.

    Algorithm 1 in paper.  Key idea: a *single* base dataset D̄ is expanded into
    K tasks by sampling random linear projections A^(k) and output permutations ρ^(k).
    """
    num_tasks: int             # paper: K  — number of augmented tasks
    input_dim: int             # paper: N_x
    output_dim: int            # paper: N_y


def augment_to_task_distribution(
    base_x: np.ndarray,          # paper: x̄_i  shape (N, N_x)
    base_y: np.ndarray,          # paper: ȳ_i  shape (N, N_y)
    cfg: TaskAugmentationConfig,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Algorithm 1: produce K tasks from (x̄, ȳ) by random projection + permutation.

    Each task k:
        A^(k) ~ N(0, 1/N_x)    input projection   (paper: Equation below Alg 1)
        ρ^(k) ~ p(ρ)            output permutation
        D^(k) = {A^(k) x̄_i, ρ^(k)(ȳ_i)}
    """
    tasks: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(cfg.num_tasks):
        A = rng.normal(0, 1.0 / cfg.input_dim, (cfg.input_dim, cfg.input_dim))
        perm = rng.permutation(base_y.shape[-1])    # paper: ρ^(k) — permutes label dimensions
        x_proj = base_x @ A.T                        # paper: A^(k) x̄_i
        y_perm  = base_y[:, perm]                    # paper: ρ^(k)(ȳ_i)
        tasks.append((x_proj, y_perm))
    return tasks


# ── Meta-Training Objective (§3, Equation 2) ─────────────────────────────────

@dataclass
class MetaTrainingConfig:
    """Hyper-parameters that govern meta-training (GPICL, §3)."""
    meta_batch_size: int   # number of tasks per gradient step
    inner_shots:     int   # N_D — examples shown at inference time
    learning_rate:   float


def meta_loss(
    model: InContextLearner,
    tasks: Sequence[tuple[SupportSet, np.ndarray, np.ndarray]],
    loss_fn: Callable[[np.ndarray, np.ndarray], float],
) -> float:
    """Equation 2: J(θ) = E_{D,x',y'}[ ℓ(fθ(D, x'), y') ]

    Minimised during meta-training so the model learns *to learn* across tasks.
    """
    total = 0.0
    for support, query_x, query_y in tasks:
        pred = model.predict(support, query_x)
        total += loss_fn(pred, query_y)
    return total / max(len(tasks), 1)


# ── State-Size Bottleneck (§4.2) ──────────────────────────────────────────────

@dataclass
class StateBottleneckAnalysis:
    """Paper §4.2: meta-trained ICL algorithms are bottlenecked by *accessible state*
    (the context window / hidden-state size) — not by parameter count.

    This is in contrast to standard supervised models, which are parameter-bottlenecked.
    """
    state_size:      int   # paper: "accessible state size" — e.g. context window tokens
    parameter_count: int   # θ size; *not* the binding bottleneck for ICL
    bottleneck:      str   # "state" for meta-learners, "parameters" for standard models


# ── Algorithmic Phase Transitions (§4.1) ──────────────────────────────────────

@dataclass
class PhaseTransitionAxes:
    """Variables that induce transitions among AlgorithmBehavior categories (§4.1).

    Increasing num_tasks or model_size can push a model from TASK_MEMORIZATION
    toward GENERAL_PURPOSE.
    """
    num_tasks:     int    # paper: number of tasks K in meta-training distribution
    model_size:    int    # total parameter count of the Transformer meta-learner
    meta_opt_steps: int   # number of outer-loop gradient steps


def classify_algorithm(
    learns_on_seen:   bool,
    learns_on_unseen: bool,
) -> AlgorithmBehavior:
    """Map the two binary properties to the paper's taxonomy (Table 1)."""
    if learns_on_seen and learns_on_unseen:
        return AlgorithmBehavior.GENERAL_PURPOSE
    if learns_on_seen:
        return AlgorithmBehavior.TASK_IDENTIFICATION
    if learns_on_unseen:
        return AlgorithmBehavior.ZERO_SHOT_GENERALIZATION
    return AlgorithmBehavior.TASK_MEMORIZATION


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_algorithm_taxonomy() -> None:
    # verifies the four cells of Table 1 map correctly
    assert classify_algorithm(True, True) == AlgorithmBehavior.GENERAL_PURPOSE
    assert classify_algorithm(True, False) == AlgorithmBehavior.TASK_IDENTIFICATION
    assert classify_algorithm(False, True) == AlgorithmBehavior.ZERO_SHOT_GENERALIZATION
    assert classify_algorithm(False, False) == AlgorithmBehavior.TASK_MEMORIZATION


def test_example_task_augmentation() -> None:
    # illustrates Algorithm 1: augmenting one dataset into multiple tasks
    rng = np.random.default_rng(0)
    N, Nx, Ny = 10, 4, 3
    x = rng.normal(size=(N, Nx))
    y = rng.normal(size=(N, Ny))
    cfg = TaskAugmentationConfig(num_tasks=5, input_dim=Nx, output_dim=Ny)
    tasks = augment_to_task_distribution(x, y, cfg, rng)
    assert len(tasks) == 5
    for tx, ty in tasks:
        assert tx.shape == (N, Nx)
        assert ty.shape == (N, Ny)


def test_example_state_bottleneck() -> None:
    # §4.2: a meta-learner with large parameter count but small context window
    # is still bottlenecked by state, not parameters
    analysis = StateBottleneckAnalysis(
        state_size=128,
        parameter_count=10_000_000,
        bottleneck="state",
    )
    assert analysis.bottleneck == "state"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GPICL Transformer architecture details — standard GPT-2 style Transformer; no new arch concepts to model
# uncovered: meta-optimization inner loop — gradient-based outer loop follows standard Adam; not novel
# uncovered: MNIST/FashionMNIST/CIFAR10 cross-dataset experiments — empirical evaluation, no structural concepts to model
# uncovered: meta-training curriculum details — task difficulty scheduling; handwave-worthy for this level
