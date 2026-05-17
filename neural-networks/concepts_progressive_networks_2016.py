"""
Rusu, Rabinowitz et al. (2016) — "Progressive Neural Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable
import numpy as np


# ── Core Idea ─────────────────────────────────────────────────────────────────
# §Progressive Networks: immunity to forgetting by construction.
# Key decisions:
#   (1) Allocate a new neural network "column" for each task.
#   (2) Freeze all previous columns when training a new task.
#   (3) Connect new column to all previous columns via lateral connections.
# No forgetting: previous columns are frozen → their outputs are invariant.
# Transfer: lateral connections allow new column to reuse old features.


# ── Column Architecture ───────────────────────────────────────────────────────
# §Progressive Networks eq 1:
# h_i^k = f(W_i^k h_{i-1}^k + Σ_{j<k} U_i^{k:j} h_{i-1}^j)
#
# h_i^k: hidden activations at layer i of column k
# W_i^k: weight matrix of layer i in column k (standard forward weights)
# U_i^{k:j}: lateral connections from layer (i-1) of column j to layer i of column k
# f: element-wise non-linearity (paper uses ReLU for intermediate layers)
# Key: lateral connections only flow from j < k (earlier columns) to k (current column).
# Previous columns receive NO gradient from new column → true freeze.

@dataclass
class ColumnLayer:
    """One layer in one progressive network column (§Progressive Networks)."""
    layer_idx:    int          # i; 1-indexed in paper
    col_idx:      int          # k; which task this column belongs to
    n_units:      int          # n_i; units at this layer
    # W_i^k: weight matrix for forward connections within column k
    # U_i^{k:j}: lateral weight matrices from columns j < k
    # Both stored as numpy arrays for illustration; actual training requires autograd.
    weight:       np.ndarray   # W_i^k; shape (n_i, n_{i-1})
    laterals:     list[np.ndarray] = field(default_factory=list)
    # laterals[j] = U_i^{k:j}; shape (n_i, n_j^{i-1})

    def activate(
        self,
        prev_layer_same_col: np.ndarray,    # h_{i-1}^k
        prev_layer_other_cols: list[np.ndarray],  # [h_{i-1}^j for j < k]
    ) -> np.ndarray:
        """
        §Progressive Networks eq 1: compute h_i^k.
        Combines forward path from column k and lateral paths from columns j < k.
        """
        z = self.weight @ prev_layer_same_col
        for j, h_prev_j in enumerate(prev_layer_other_cols):
            z = z + self.laterals[j] @ h_prev_j
        result: np.ndarray = np.maximum(0.0, z)
        return result   # ReLU; paper: f(x) = max(0, x)


@dataclass
class ProgressiveColumn:
    """
    A single neural network column for one task (§Progressive Networks).
    Columns accumulate as tasks are added; earlier columns are frozen.
    """
    task_id:   int                # k; 0-indexed
    layers:    list[ColumnLayer]  # L layers; indices 0..L-1
    frozen:    bool = False       # set to True when next task column is added

    def forward(
        self,
        x: np.ndarray,
        prev_col_activations: list[list[np.ndarray]],  # [col_j][layer_i]
    ) -> list[np.ndarray]:
        """Compute activations for all layers of this column."""
        activations: list[np.ndarray] = []
        current = x
        for i, layer in enumerate(self.layers):
            prev_others = [prev_col_activations[j][i] for j in range(self.task_id)]
            current = layer.activate(current, prev_others)
            activations.append(current)
        return activations


# ── Progressive Network (K Columns) ──────────────────────────────────────────
# §Progressive Networks: K-column network after K tasks.
# Each new task:
#   (a) Freeze Θ^j for all j < k (no gradient flows back).
#   (b) Instantiate new column k with random initialization.
#   (c) Train only Θ^k + {U_i^{k:j}} via backpropagation.
# At test time for task k: run all columns, take output of column k.

@dataclass
class ProgressiveNetwork:
    """Full progressive network with K columns (§Progressive Networks)."""
    columns:  list[ProgressiveColumn]

    def add_task_column(self, n_units_per_layer: list[int]) -> ProgressiveColumn:
        """
        §Progressive Networks: add one column for a new task.
        Previous columns are frozen; new column initialized randomly.
        """
        if self.columns:
            self.columns[-1].frozen = True   # freeze previous column

        k   = len(self.columns)
        new_col_layers: list[ColumnLayer] = []
        for i, n_i in enumerate(n_units_per_layer):
            n_prev = n_units_per_layer[i - 1] if i > 0 else 0   # 0 at input
            # W_i^k: standard forward weights for column k
            w = np.random.randn(n_i, n_prev) * 0.1 if i > 0 else np.zeros((n_i, 0))
            # U_i^{k:j}: lateral weights from each prior column j < k
            laterals = [
                np.random.randn(n_i, n_units_per_layer[i - 1]) * 0.01 if i > 0
                else np.zeros((n_i, 0))
                for _ in range(k)
            ]
            new_col_layers.append(ColumnLayer(
                layer_idx=i, col_idx=k, n_units=n_i,
                weight=w, laterals=laterals,
            ))
        col = ProgressiveColumn(task_id=k, layers=new_col_layers)
        self.columns.append(col)
        return col

    @property
    def n_tasks(self) -> int:
        return len(self.columns)


# ── Contrast with Finetuning ──────────────────────────────────────────────────
# §Introduction: finetuning vs. progressive networks.
# Finetuning: overwrites θ*_A with θ*_B → forgets task A.
# Progressive: keeps θ*_A frozen; adds new capacity (column) for task B.
# Progressive avoids the "which model to initialize from" problem for K > 2 tasks.
# Tradeoff: model size grows linearly with K (scalability concern addressed in §).

@dataclass
class FinetuneBaseline:
    """Finetuning: destructive transfer (§Introduction baseline)."""
    # Single model with shared parameters; finetuned sequentially.
    # After task B: performance on A degraded (catastrophic forgetting).
    params:      np.ndarray   # shared θ
    n_tasks_seen: int = 0

    def finetune(self, new_task_data: object) -> None:
        """Overwrite params with gradient from new task data."""
        self.n_tasks_seen += 1
        # ... gradient update ... (stub)


# ── Sensitivity Analysis: Where Transfer Occurs ───────────────────────────────
# §: novel analysis using Fisher Information and perturbation.
# Measure: for column k, how sensitive is task-k performance to each layer
#          of each previous column j?
# High sensitivity at layer i of column j → transfer occurs there.
# Result: transfer at BOTH low-level (sensory) and high-level (control) layers.

@dataclass
class SensitivityMeasure:
    """
    §: Fisher-perturbation sensitivity measure.
    Quantifies how much perturbation to column j's layer i hurts task k's performance.
    High value → strong transfer from column j layer i to column k.
    """
    source_col:   int      # j; column being perturbed
    source_layer: int      # i; layer being perturbed
    target_task:  int      # k; task performance being measured
    sensitivity:  float    # scalar; higher = more transfer from (j, i) to k


# ── Scalability Concern ───────────────────────────────────────────────────────
# §Progressive Networks (end of section): model size grows with K tasks.
# Potential mitigation (noted but not the paper's focus):
#   - Distillation: compress K columns into one after learning
#   - Pruning: remove unused lateral connections

@dataclass
class ScalabilityNote:
    """§: acknowledged limitation of progressive networks."""
    issue:       str = "model size grows linearly with number of tasks K"
    mitigation1: str = "distillation of K columns into one (not implemented here)"
    mitigation2: str = "lateral connection pruning to remove dead paths"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_column_forward_pass() -> None:
    # §eq 1: two-column network; column 1 uses lateral from column 0
    layer0_col0 = ColumnLayer(
        layer_idx=1, col_idx=0, n_units=32,
        weight=np.random.randn(32, 16) * 0.1,
        laterals=[],
    )
    layer0_col1 = ColumnLayer(
        layer_idx=1, col_idx=1, n_units=32,
        weight=np.random.randn(32, 16) * 0.1,
        laterals=[np.random.randn(32, 32) * 0.01],  # U_1^{1:0}
    )
    h_prev_col0 = np.random.randn(32)   # h_{i-1}^0; previous layer col 0
    h_prev_input = np.random.randn(16)  # input to both columns
    h0 = layer0_col0.activate(h_prev_input, [])
    h1 = layer0_col1.activate(h_prev_input, [h0])  # lateral from col 0
    assert h0.shape == (32,)
    assert h1.shape == (32,)

def test_example_add_task_columns() -> None:
    # §: adding columns one by one; earlier columns frozen
    pnet = ProgressiveNetwork(columns=[])
    col0 = pnet.add_task_column(n_units_per_layer=[64, 64, 64])
    assert not col0.frozen
    col1 = pnet.add_task_column(n_units_per_layer=[64, 64, 64])
    assert col0.frozen      # col0 frozen when col1 added
    assert not col1.frozen
    assert pnet.n_tasks == 2

def test_example_forgetting_immunity() -> None:
    # §: frozen previous columns → their outputs cannot change
    pnet = ProgressiveNetwork(columns=[])
    pnet.add_task_column(n_units_per_layer=[16, 16])
    pnet.add_task_column(n_units_per_layer=[16, 16])
    # After column 1 is added and col 0 is frozen:
    assert pnet.columns[0].frozen is True   # col 0 frozen; task A is safe
    assert pnet.columns[1].frozen is False  # col 1 still being trained


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Atari/3D-maze RL training loop — domain-specific reinforcement learning
#            setup; not the paper's architectural contribution
# uncovered: exact Fisher perturbation sensitivity formula — extends standard
#            Fisher analysis to inter-column lateral connections; compute-intensive
# uncovered: distillation/compression of K columns — discussed as future work;
#            not implemented in the paper
# uncovered: adapter layers / dimensionality reduction on lateral connections —
#            §scalability note mentions this as an option but does not evaluate it
