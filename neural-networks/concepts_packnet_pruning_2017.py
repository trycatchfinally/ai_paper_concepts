"""
Mallya & Lazebnik (2017) — "PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# ── Core data structures ───────────────────────────────────────────────────────

TaskId = int  # integer index; Task I = 0, Task II = 1, etc. (§3)

@dataclass
class LayerWeights:
    """A single layer's weight tensor plus the per-task ownership masks."""
    weights:       np.ndarray          # shape: (out, in, h, w) for conv; (out, in) for fc
    # paper §3: "binary parameter selection mask indicating which parameters are active for a particular task"
    task_masks:    dict[TaskId, np.ndarray]  # True = weight is owned by that task
    frozen_mask:   np.ndarray                 # True = weight is frozen (owned by any prior task)

    def active_weights(self, task: TaskId) -> np.ndarray:
        """Return weights visible during inference for `task` (§3 Inference)."""
        mask = self.task_masks[task] | self.frozen_mask_up_to(task)
        return self.weights * mask  # type: ignore[no-any-return]

    def frozen_mask_up_to(self, task: TaskId) -> np.ndarray:
        """Union of masks for all tasks prior to `task`."""
        combined = np.zeros_like(self.weights, dtype=bool)
        for t, m in self.task_masks.items():
            if t < task:
                combined |= m
        return combined

    def free_weights(self) -> np.ndarray:
        """Weights not yet claimed by any task — eligible for the next task."""
        return ~self.frozen_mask


@dataclass
class PackNet:
    """
    A single network that stores multiple tasks via iterative pruning.

    The key invariant: weights once frozen for task K are NEVER modified again.
    New tasks only update the "free" (pruned-to-zero) weight slots.
    (§3, Figure 1)
    """
    layers:       list[LayerWeights]
    num_tasks:    int = 0                    # how many tasks have been packed so far
    # paper §3: biases frozen after first prune+retrain; not task-specific
    biases_frozen: bool = False

    def free_parameter_fraction(self) -> float:
        """Fraction of parameters still available for future tasks (§5.1)."""
        total = sum(w.weights.size for w in self.layers)
        frozen = sum(w.frozen_mask.sum() for w in self.layers)
        return 1.0 - float(frozen) / float(total)


# ── Pruning procedure ──────────────────────────────────────────────────────────

def magnitude_prune(
    layer: LayerWeights,
    prune_ratio: float,          # fraction of the *current task's* weights to prune
    current_task: TaskId,
) -> np.ndarray:
    """
    Weight-magnitude-based pruning (§3 Pruning Procedure, citing Han et al. 2015 [8]).

    Only weights belonging to `current_task` are eligible; prior-task weights are
    immutable. The lowest-magnitude `prune_ratio` fraction is zeroed.

    Returns the boolean mask of weights to be freed (set to zero).
    """
    current_mask = layer.task_masks.get(current_task, np.ones_like(layer.weights, dtype=bool))
    eligible = current_mask & ~layer.frozen_mask_up_to(current_task)

    eligible_weights = np.abs(layer.weights[eligible])
    if eligible_weights.size == 0:
        return np.zeros_like(layer.weights, dtype=bool)

    threshold_idx = int(prune_ratio * eligible_weights.size)
    if threshold_idx == 0:
        return np.zeros_like(layer.weights, dtype=bool)

    # paper: "weights in a layer are sorted by their absolute magnitude, and the
    # lowest 50% or 75% are selected for removal" (§3)
    threshold = np.sort(eligible_weights)[threshold_idx - 1]

    prune_mask = np.zeros_like(layer.weights, dtype=bool)
    prune_mask[eligible] = np.abs(layer.weights[eligible]) <= threshold
    return prune_mask


def apply_prune(layer: LayerWeights, prune_mask: np.ndarray, current_task: TaskId) -> None:
    """Zero out pruned weights and remove them from the current task's mask."""
    layer.weights[prune_mask] = 0.0
    if current_task in layer.task_masks:
        layer.task_masks[current_task][prune_mask] = False


# ── Iterative pack loop ────────────────────────────────────────────────────────

@dataclass
class PruningSchedule:
    """Per-task pruning ratios used in Table 2 experiments."""
    # e.g. [0.50, 0.75, 0.75] means: prune ImageNet by 50%, then each new task by 75%
    ratios: list[float]

    def ratio_for(self, task_index: int) -> float:
        """Return the pruning ratio to apply after training task `task_index`."""
        if task_index < len(self.ratios):
            return self.ratios[task_index]
        return self.ratios[-1]  # repeat last ratio


def pack_task(
    net: PackNet,
    task: TaskId,
    schedule: PruningSchedule,
) -> None:
    """
    One iteration of the PackNet training loop for a new task (§3 Training):
      1. Fine-tune free weights for `task`.
      2. Prune `prune_ratio` of current-task weights by magnitude.
      3. Re-train to recover accuracy.
      4. Freeze surviving weights.

    Fine-tuning and re-training are stubbed; the mask mechanics are the focus.
    """
    prune_ratio = schedule.ratio_for(task)

    for layer in net.layers:
        # step 1: mark all currently free weights as belonging to this task
        free = layer.free_weights()
        layer.task_masks[task] = free.copy()

        # step 2: prune lowest-magnitude fraction of task's weights
        prune_mask = magnitude_prune(layer, prune_ratio, task)
        apply_prune(layer, prune_mask, task)

        # step 3: (re-training happens here — stubbed)

        # step 4: freeze surviving task weights so they can't be modified by future tasks
        layer.frozen_mask |= layer.task_masks.get(task, np.zeros_like(layer.weights, dtype=bool))

    net.num_tasks += 1
    if net.num_tasks == 1:
        # paper §3: "biases of all layers fixed after the network is pruned and
        # re-trained for the first time"
        net.biases_frozen = True


# ── Mask encoding overhead ─────────────────────────────────────────────────────

def mask_bits_per_parameter(num_tasks: int) -> float:
    """
    Compute the log2(N) encoding overhead per parameter (§3 storage analysis).

    "We need at most log2(N) bits to encode the mask per parameter, instead of
    1 bit per task, per parameter."
    """
    if num_tasks <= 1:
        return 1.0
    return float(np.ceil(np.log2(num_tasks)))


def overhead_fraction(num_tasks: int, bytes_per_param: int = 4) -> float:
    """
    Ratio of mask storage to original model size for N tasks.

    Paper §3: "for a network with four tasks total, a 1/16 increase with respect
    to the initial size" (4 bytes/param weights, log2(4)=2 bits/param mask).
    """
    bits_for_mask = mask_bits_per_parameter(num_tasks)
    bits_per_param = bytes_per_param * 8
    return bits_for_mask / bits_per_param


# ── Parameter budget across tasks ─────────────────────────────────────────────

@dataclass
class ParameterBudget:
    """
    Tracks how many parameters remain free as tasks are packed (§5.1).

    With the 0.50, 0.75, 0.75 schedule on VGG-16 (~134M conv+fc params):
      After Task I prune 50%: ~67M free
      After Task II (uses 16.75M, prune 75%): ~50.25M free
      After Task III (uses ~13M, prune 75%): ~37M free
    """
    total_params:  int
    free_params:   int = field(init=False)

    def __post_init__(self) -> None:
        self.free_params = self.total_params

    def consume(self, prune_ratio: float) -> int:
        """
        After training a task and pruning `prune_ratio` of its free parameters,
        compute how many parameters the task retains vs. frees back.

        Returns the number of parameters now owned (frozen) by this task.
        """
        # task uses all free params temporarily, then prunes prune_ratio back to free
        task_params = self.free_params
        pruned_back = int(task_params * prune_ratio)
        retained = task_params - pruned_back
        self.free_params = pruned_back   # pruned weights become free for next task
        return retained


# ── Task ordering sensitivity ──────────────────────────────────────────────────

def expected_error_vs_order(
    base_errors: list[float],    # per-task error when added first
    order_penalties: list[float],  # additional error per position delay (§5.1)
    task_order: list[int],       # which task is added at each position
) -> list[float]:
    """
    Model of §5.1 finding: "error increases by ~3% on average when order of
    addition is changed from first to third."

    Returns expected top-1 error for each task given its position in `task_order`.
    """
    result = []
    for position, task_idx in enumerate(task_order):
        error = base_errors[task_idx] + position * order_penalties[task_idx]
        result.append(error)
    return result


# ── Filter-based vs. weight-based pruning ─────────────────────────────────────

@dataclass
class FilterPruneResult:
    """
    Outcome of filter-level pruning (§5.5), which eliminates entire filters
    rather than individual weights.

    Advantage: enables simultaneous multi-task inference (filter output is either
    on or off; no per-weight masking needed).
    Disadvantage: cannot prune aggressively — >30% eliminated most pruned filters
    from fully-connected layers, leaving too few free parameters in conv layers.
    (Table 6 comparison)
    """
    pruning_style:    str           # "filter" or "weight"
    prune_ratio:      float
    fc_pruned_frac:   float         # fraction of pruned units that came from FC layers
    allows_parallel:  bool          # simultaneous inference across tasks?
    max_tasks_packed: int           # empirical limit before accuracy collapse


FILTER_PRUNE = FilterPruneResult(
    pruning_style   = "filter",
    prune_ratio     = 0.30,          # §5.5: ~30% pruning max without substantial accuracy loss
    fc_pruned_frac  = 3730 / 4000,   # 93.25% of pruned units came from FC layers
    allows_parallel = True,
    max_tasks_packed = 1,            # only one extra task could be added
)

WEIGHT_PRUNE = FilterPruneResult(
    pruning_style   = "weight",
    prune_ratio     = 0.50,          # initial 50% pruning; 75% per subsequent task
    fc_pruned_frac  = 0.0,           # weight pruning distributes across all layers
    allows_parallel = False,         # per-weight masking not separable after nonlinearity
    max_tasks_packed = 3,            # three fine-grained tasks + ImageNet demonstrated
)


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_pack_two_tasks() -> None:
    # Illustrates the core PackNet loop: pack Task 0 then Task 1 into a tiny layer.
    rng = np.random.default_rng(0)
    weights = rng.standard_normal((4, 4))
    layer = LayerWeights(
        weights     = weights.copy(),
        task_masks  = {},
        frozen_mask = np.zeros((4, 4), dtype=bool),
    )
    net = PackNet(layers=[layer])
    schedule = PruningSchedule(ratios=[0.50, 0.75])

    pack_task(net, task=0, schedule=schedule)
    assert net.biases_frozen
    # after packing task 0, some weights are frozen
    assert layer.frozen_mask.any()
    frozen_after_0 = layer.frozen_mask.sum()

    pack_task(net, task=1, schedule=schedule)
    # packing task 1 can only increase (or hold) frozen count
    assert layer.frozen_mask.sum() >= frozen_after_0
    assert net.num_tasks == 2


def test_example_magnitude_prune_respects_frozen() -> None:
    # Frozen weights must never be selected for pruning.
    weights = np.array([[1.0, 2.0], [0.1, 0.5]])
    frozen  = np.array([[True, False], [False, False]])
    layer = LayerWeights(
        weights     = weights.copy(),
        task_masks  = {0: np.array([[False, True], [True, True]])},
        frozen_mask = frozen.copy(),
    )
    prune_mask = magnitude_prune(layer, prune_ratio=0.5, current_task=0)
    # frozen weight at [0,0] must not be pruned
    assert not prune_mask[0, 0]


def test_example_parameter_budget_vgg16() -> None:
    # Reproduces the §5.1 budget arithmetic for VGG-16 with 0.50, 0.75, 0.75 schedule.
    budget = ParameterBudget(total_params=134_000_000)
    schedule = PruningSchedule(ratios=[0.50, 0.75, 0.75])

    # Task I: ImageNet — prune 50% after training
    task0_retained = budget.consume(schedule.ratio_for(0))
    assert abs(task0_retained - 67_000_000) < 1_000_000   # ~67M owned by Task I
    assert abs(budget.free_params - 67_000_000) < 1_000_000

    # Task II: first fine-grained dataset
    task1_retained = budget.consume(schedule.ratio_for(1))
    # task II uses 67M, prunes 75% back -> retains ~16.75M, frees ~50.25M
    assert abs(task1_retained - 16_750_000) < 500_000
    assert abs(budget.free_params - 50_250_000) < 500_000


def test_example_mask_overhead() -> None:
    # Confirms §3 storage claim: 4 tasks -> 1/16 overhead at 4 bytes/param.
    overhead = overhead_fraction(num_tasks=4, bytes_per_param=4)
    assert abs(overhead - 1 / 16) < 1e-9


def test_example_ordering_penalty() -> None:
    # Models §5.1 finding: adding Stanford Cars last (position 2) raises error ~3%.
    # Base top-1 errors when each dataset is added first (approximated from Table 2).
    base_errors    = [16.0, 24.0, 9.0]   # Cars, CUBS, Flowers
    order_penalties = [1.95, 1.5, 0.5]   # empirical per-position penalty
    # order: Cars last (position 2)
    result = expected_error_vs_order(base_errors, order_penalties, task_order=[1, 2, 0])
    # Cars at position 2 should have higher error than at position 0
    cars_error_at_pos2 = result[2]
    assert cars_error_at_pos2 > base_errors[0]


def test_example_filter_vs_weight_pruning() -> None:
    # Confirms §5.5 qualitative conclusions about the two pruning strategies.
    assert FILTER_PRUNE.allows_parallel
    assert not WEIGHT_PRUNE.allows_parallel
    assert FILTER_PRUNE.max_tasks_packed < WEIGHT_PRUNE.max_tasks_packed
    # filter pruning concentrates overwhelmingly in FC layers
    assert FILTER_PRUNE.fc_pruned_frac > 0.90


def test_example_free_parameter_fraction() -> None:
    # After packing one task into a tiny network, free fraction should decrease.
    rng = np.random.default_rng(1)
    weights = rng.standard_normal((8, 8))
    layer = LayerWeights(
        weights     = weights.copy(),
        task_masks  = {},
        frozen_mask = np.zeros((8, 8), dtype=bool),
    )
    net = PackNet(layers=[layer])
    before = net.free_parameter_fraction()
    pack_task(net, task=0, schedule=PruningSchedule(ratios=[0.50]))
    after = net.free_parameter_fraction()
    assert after < before


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: actual fine-tuning / SGD training loop — not the paper's contribution; stubbed in pack_task
# uncovered: batch normalization parameter freezing (gain, bias, running mean/variance) — §3 design choice; straightforward bookkeeping
# uncovered: per-task output head management — standard classifier-layer addition; no novel mechanics
# uncovered: LwF distillation loss baseline — covered by Li & Hoiem (2016); not PackNet's contribution
# uncovered: EWC Fisher-information quadratic penalty — covered by Kirkpatrick et al. (2017); not PackNet's contribution
# uncovered: progressive neural networks lateral connections — Rusu et al. (2016); contrasted in §2 but not implemented
# uncovered: filter-based pruning Taylor-expansion importance metric — Molchanov et al. (2017); compared in §5.5 but external
# uncovered: multi-step incremental pruning — Han et al. (2015) variant; paper uses one-shot for simplicity (§3)
