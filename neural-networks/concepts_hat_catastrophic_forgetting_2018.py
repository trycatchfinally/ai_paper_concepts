"""
Serrà et al. (2018) — "Overcoming Catastrophic Forgetting with Hard Attention to the Task"
ICML 2018.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
import numpy as np
from typing import NamedTuple

# ---------------------------------------------------------------------------
# Section 2.2  Architecture — task embeddings and gated attention
# ---------------------------------------------------------------------------

class TaskEmbeddings(NamedTuple):
    """
    Per-task, per-layer embedding vectors e^t_l ∈ R^{N_l}.
    One vector per layer per task; lightweight structure added on top of the base network.
    """
    embeddings: list[np.ndarray]   # length L-1; embeddings[l] has shape (N_l,)


def hard_attention_mask(
    task_embedding: np.ndarray,  # e^t_l ∈ R^{N_l}
    s: float,                    # scaling parameter (controls 'hardness')
) -> np.ndarray:
    """
    a^t_l = σ(s · e^t_l)   (Eq. 1)

    σ is the sigmoid gate. During training s is annealed from ~0 to s_max.
    At test time s = s_max >> 1, so σ(s·e) ≈ {0, 1} — nearly binary.

    s → ∞: step function → truly binary mask (no forgetting).
    s → 0: all values → 0.5 → all units equally active.
    """
    return 1.0 / (1.0 + np.exp(-s * task_embedding))   # sigmoid, elementwise


def apply_attention_mask(
    layer_output: np.ndarray,   # h_l ∈ R^{N_l}
    mask: np.ndarray,           # a^t_l ∈ [0,1]^{N_l}
) -> np.ndarray:
    """
    h'_l = a^t_l ⊙ h_l   (Section 2.2)
    Element-wise multiplication gates each unit's output.
    Acts as 'inhibitory synapses' (McCulloch & Pitts, 1943) — HAT note Section E.
    """
    return mask * layer_output  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Section 2.3  Cumulative attention and gradient masking
# ---------------------------------------------------------------------------

def cumulative_attention(
    prev_cumulative: np.ndarray,   # a^{≤t-1}_l — cumulative mask so far
    current_mask: np.ndarray,      # a^t_l — mask for current task
) -> np.ndarray:
    """
    a^{≤t}_l = max(a^{≤t-1}_l, a^t_l)   (Section 2.3, recursive formula)

    Preserves attention values for units important to any previous task.
    Initialized to a^{≤0}_l = 0 (all-zero vector).
    """
    return np.maximum(prev_cumulative, current_mask)  # type: ignore[no-any-return]


def gradient_mask(
    cumulative_l: np.ndarray,       # a^{≤t}_l   — cumulative at layer l
    cumulative_l_minus_1: np.ndarray,  # a^{≤t}_{l-1} — cumulative at layer l-1
    gradient_tensor: np.ndarray,    # g_{l,ij} — weight gradient at layer l, shape (N_l, N_{l-1})
) -> np.ndarray:
    """
    g'_{l,ij} = (1 - min(a^{≤t}_{l,i}, a^{≤t}_{l-1,j})) · g_{l,ij}   (Eq. 2)

    Zeros out gradients for weights connecting units that were highly attended
    in any previous task. These weights are 'frozen' for the new task.

    Indices: i = output unit (layer l), j = input unit (layer l-1).
    """
    # Broadcast: outer product of the two cumulative vectors → (N_l, N_{l-1})
    joint_min = np.minimum(
        cumulative_l[:, None],          # (N_l, 1)
        cumulative_l_minus_1[None, :],  # (1, N_{l-1})
    )   # (N_l, N_{l-1})
    freeze_mask = 1.0 - joint_min   # 0 where previously important → no gradient
    return freeze_mask * gradient_tensor  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Section 2.4  Annealing schedule for s
# ---------------------------------------------------------------------------

def anneal_s(
    batch_index: int,    # b ∈ {1, ..., B}
    total_batches: int,  # B — batches per epoch
    s_max: float,        # stability hyperparameter (Section 2.4)
) -> float:
    """
    Linear annealing of s within one epoch (Eq. 3):
        s = 1/s_max + (s_max - 1/s_max) · (b-1)/(B-1)

    Starts near 0 (all units active, soft sigmoid) and ends near s_max
    (near-binary masks, frozen important weights).

    s_max controls the stability/plasticity trade-off:
    - Low s_max: plastic, can forget previous tasks.
    - High s_max: stable, hard to learn new tasks (units locked).
    """
    if total_batches == 1:
        return s_max
    low = 1.0 / s_max
    return low + (s_max - low) * (batch_index - 1) / (total_batches - 1)


# ---------------------------------------------------------------------------
# Section 2.5  Embedding gradient compensation
# ---------------------------------------------------------------------------

def compensate_embedding_gradient(
    raw_gradient: float,      # q_{l,i} — gradient of e^t_{l,i}
    embedding_val: float,     # e^t_{l,i}
    s_annealed: float,        # current annealed s value
    s_max: float,
) -> float:
    """
    Compensated gradient q'_{l,i} (Section 2.5):

        q'_{l,i} = [s_max · σ(e)(1-σ(e))] / [s · σ(se)(1-σ(se))] · q_{l,i}
                 = [s_max · (cosh(se)+1)] / [s · (cosh(e)+1)] · q_{l,i}   (simplified form)

    Motivation: annealing s toward 0 early in training drastically shrinks
    the sigmoid gradient at e^t_l, causing embeddings to barely move.
    Compensation rescales the gradient to behave as if s = s_max throughout.
    """
    # Clamp |s*e| ≤ 50 for numerical stability (Section 2.5)
    se = max(-50.0, min(50.0, s_annealed * embedding_val))
    e  = max(-50.0, min(50.0, embedding_val))

    numerator   = s_max * (math.cosh(se) + 1.0)
    denominator = s_annealed * (math.cosh(e) + 1.0) + 1e-8
    return (numerator / denominator) * raw_gradient


# ---------------------------------------------------------------------------
# Section 2.6  Capacity regularization
# ---------------------------------------------------------------------------

def attention_regularization(
    current_masks: list[np.ndarray],       # A^t = {a^t_1, ..., a^t_{L-1}}
    cumulative_masks: list[np.ndarray],    # A^{<t} = {a^{<t}_1, ..., a^{<t}_{L-1}}
) -> float:
    """
    R(A^t, A^{<t}) — weighted normalized L1 over current attention values (Eq. 5):

        R = Σ_l Σ_i a^t_{l,i} · (1 - a^{<t}_{l,i})
            ─────────────────────────────────────────
            Σ_l Σ_i (1 - a^{<t}_{l,i})

    Units already attended in previous tasks (a^{<t}_{l,i} → 1) receive weight ≈ 0,
    so they are excluded from the compactness pressure.
    Units free for the current task (a^{<t}_{l,i} ≈ 0) are penalized for being active.

    The hyperparameter c ≥ 0 (Section 2.6) scales this term in the loss:
        L' = L(y, ŷ) + c · R(A^t, A^{<t})
    Higher c → more sparse current-task attention → more capacity for future tasks.
    """
    numerator: float = 0.0
    denominator: float = 0.0
    for a_current, a_cumul in zip(current_masks, cumulative_masks):
        weight = 1.0 - a_cumul          # (N_l,) — free units
        numerator   += float(np.sum(a_current * weight))
        denominator += float(np.sum(weight))
    return numerator / (denominator + 1e-8)


# ---------------------------------------------------------------------------
# Section 4  Evaluation metric — forgetting ratio
# ---------------------------------------------------------------------------

def forgetting_ratio(
    accuracy_sequential: float,   # A^{τ≤t} — accuracy on task τ after learning t tasks
    accuracy_random: float,        # A^τ_R   — random stratified classifier accuracy
    accuracy_joint: float,         # A^{τJ≤t} — accuracy after joint (multitask) training
) -> float:
    """
    ρ^{τ≤t} = (A^{τ≤t} - A^τ_R) / (A^{τJ≤t} - A^τ_R) - 1   (Eq. 6)

    ρ ≈ 0:  performance matches multitask training → no forgetting.
    ρ ≈ -1: performance at random chance → total forgetting.

    HAT achieves ρ ≤ -0.06 after 8 tasks vs SGD baseline ρ ≈ -0.66 (Table 1).
    """
    denom = accuracy_joint - accuracy_random
    if abs(denom) < 1e-8:
        return 0.0
    return (accuracy_sequential - accuracy_random) / denom - 1.0


def average_forgetting_ratio(
    per_task_ratios: list[float],
) -> float:
    """ρ^{≤t} = (1/t) Σ_{τ=1}^{t} ρ^{τ≤t}   (Section 4)"""
    return sum(per_task_ratios) / len(per_task_ratios) if per_task_ratios else 0.0


# ---------------------------------------------------------------------------
# Examples / tests
# ---------------------------------------------------------------------------

def test_example_hard_attention_approaches_binary_at_large_s() -> None:
    """At large s, sigmoid output should be near 0 or 1."""
    s_max = 800.0
    e_pos = np.array([2.0, -2.0, 0.1])
    mask = hard_attention_mask(e_pos, s=s_max)
    assert mask[0] > 0.99, "positive embedding → nearly 1"
    assert mask[1] < 0.01, "negative embedding → nearly 0"


def test_example_gradient_mask_zeros_important_weights() -> None:
    """Weights connecting previously-attended units should get zero gradient."""
    rng = np.random.default_rng(0)
    cumul_l   = np.array([1.0, 0.0, 1.0])   # units 0 and 2 were important
    cumul_lm1 = np.array([1.0, 0.0])         # unit 0 was important in prev layer
    grad = rng.standard_normal((3, 2))
    masked_grad = gradient_mask(cumul_l, cumul_lm1, grad)
    # Weight (unit 0 → unit 0): min(1, 1) = 1 → freeze factor = 0
    assert abs(float(masked_grad[0, 0])) < 1e-10, "previously-important weight frozen"
    # Weight (unit 1 → unit 1): min(0, 0) = 0 → freeze factor = 1 → gradient unchanged
    assert abs(float(masked_grad[1, 1]) - float(grad[1, 1])) < 1e-10


def test_example_cumulative_attention_takes_max() -> None:
    prev = np.array([0.2, 0.8, 0.1])
    curr = np.array([0.9, 0.3, 0.5])
    result = cumulative_attention(prev, curr)
    expected = np.array([0.9, 0.8, 0.5])
    np.testing.assert_allclose(result, expected)


def test_example_anneal_s_boundaries() -> None:
    """s should start near 1/s_max and end at s_max."""
    s_max, B = 400.0, 100
    s_start = anneal_s(batch_index=1, total_batches=B, s_max=s_max)
    s_end   = anneal_s(batch_index=B, total_batches=B, s_max=s_max)
    assert abs(s_start - 1.0 / s_max) < 1e-9
    assert abs(s_end - s_max) < 1e-9


def test_example_forgetting_ratio_no_forgetting() -> None:
    """ρ = 0 when sequential accuracy matches joint accuracy."""
    ratio = forgetting_ratio(
        accuracy_sequential=0.80,
        accuracy_random=0.20,
        accuracy_joint=0.80,
    )
    assert abs(ratio) < 1e-9


def test_example_forgetting_ratio_total_forgetting() -> None:
    """ρ ≈ -1 when sequential accuracy drops to random chance."""
    ratio = forgetting_ratio(
        accuracy_sequential=0.20,
        accuracy_random=0.20,
        accuracy_joint=0.80,
    )
    assert abs(ratio - (-1.0)) < 1e-9


def test_example_regularization_excludes_prior_units() -> None:
    """Units fully claimed by previous tasks should not increase R."""
    # All units in previous tasks fully attended
    a_current  = [np.array([1.0, 1.0])]
    a_cumul    = [np.array([1.0, 1.0])]   # everything already taken
    R = attention_regularization(a_current, a_cumul)
    assert abs(R) < 1e-8, "no free units → R = 0 regardless of current attention"


# uncovered: network pruning / compression via HAT (Section 4.4) — same mask mechanism applied post-training; no new structure
# uncovered: gradient compensation derivation via cosh identity — mathematical manipulation of sigmoid derivatives
# uncovered: PathNet, PNN, EWC, PackNet comparison (Section 3) — qualitative; well-described in prose
# uncovered: alternativeAnnealing schedules (Appendix D.2) — empirical exploration; no new concepts
# uncovered: input-level hard attention for feature selection (Appendix D.7) — same mask applied at layer 0
# uncovered: 8-dataset sequential evaluation protocol (Section 4) — experimental setup; no new algorithmic content
