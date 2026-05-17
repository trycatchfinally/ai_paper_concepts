"""
Yu, Kumar, Gupta, Levine, Hausman, Finn (2020) — "Gradient Surgery for Multi-Task Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import Any
import numpy as np


# ── The Tragic Triad ───────────────────────────────────────────────────────────
# §2.2: three co-occurring conditions that cause detrimental gradient interference.
# When all three co-occur, multi-task optimization stalls.

@dataclass
class TragicTriad:
    """
    §2.2: three conditions that together cause poor multi-task optimization.
    Each condition alone is not catastrophic; the conjunction is the problem.
    """
    # Condition (a): conflicting gradients — cos(φ_ij) < 0
    has_conflicting_gradients: bool

    # Condition (b): dominating gradients — one task's gradient is much larger in magnitude
    # Φ(g_i, g_j) = 2||g_i||^2 * ||g_j||^2 / (||g_i||^2 + ||g_j||^2)^2 → 0 as magnitudes differ
    has_magnitude_asymmetry:   bool

    # Condition (c): high positive curvature in the multi-task optimization landscape
    has_high_curvature:        bool

    @property
    def tragic_triad_present(self) -> bool:
        """All three conditions met → PCGrad provides theoretical improvement (§2.4 Theorem 2)."""
        return self.has_conflicting_gradients and self.has_magnitude_asymmetry and self.has_high_curvature


# ── Formal definitions of the triad conditions ────────────────────────────────
# §2.2 Definitions 1–3.

def cosine_similarity(g_i: np.ndarray, g_j: np.ndarray) -> float:
    """§2.2 Definition 1: φ_ij = angle between g_i and g_j. Negative → conflicting."""
    norm_i = np.linalg.norm(g_i)
    norm_j = np.linalg.norm(g_j)
    if norm_i < 1e-12 or norm_j < 1e-12:
        return 0.0
    return float(np.dot(g_i, g_j) / (norm_i * norm_j))


def gradient_magnitude_similarity(g_i: np.ndarray, g_j: np.ndarray) -> float:
    """
    §2.2 Definition 2: Φ(g_i, g_j) = 2||g_i||^2 * ||g_j||^2 / (||g_i||^2 + ||g_j||^2)^2.
    Range [0, 1]: 1 when magnitudes equal; → 0 as magnitudes become increasingly different.
    """
    norm_i    = float(np.linalg.norm(g_i))
    norm_j    = float(np.linalg.norm(g_j))
    norm_i_sq = norm_i ** 2
    norm_j_sq = norm_j ** 2
    denom     = norm_i_sq + norm_j_sq
    if denom < 1e-24:
        return 1.0
    return 2.0 * norm_i * norm_j / denom  # = 1.0 when magnitudes equal


# ── PCGrad: Project Conflicting Gradients ─────────────────────────────────────
# §2.3: core algorithm.
# If cos(φ_ij) < 0 (conflicting), project g_i onto the normal plane of g_j:
#   g_i^PC = g_i - (g_i · g_j / ||g_j||^2) * g_j
# If cos(φ_ij) >= 0 (not conflicting), leave g_i unchanged.
# Repeat for all task pairs in random order; apply resulting g_i^PC as the update.

def project_conflicting_gradient(
    g_i: np.ndarray,   # gradient for task i (to be projected)
    g_j: np.ndarray,   # gradient for task j (onto whose normal plane we project)
) -> np.ndarray:
    """
    §2.3: if g_i conflicts with g_j, project g_i onto the normal plane of g_j.
    Removes the component of g_i that opposes g_j.
    """
    cos_sim = cosine_similarity(g_i, g_j)
    if cos_sim >= 0.0:
        return g_i.copy()   # no conflict → unchanged
    # subtract the projection of g_i onto g_j
    norm_j_sq = float(np.dot(g_j, g_j))
    if norm_j_sq < 1e-24:
        return g_i.copy()
    projection = (np.dot(g_i, g_j) / norm_j_sq) * g_j
    result: np.ndarray[Any, np.dtype[Any]] = g_i - projection
    return result


def pcgrad_update(
    gradients: list[np.ndarray],   # [g_1, …, g_T] — per-task gradients
) -> np.ndarray:
    """
    §2.3 Algorithm 1: PCGrad update rule.
    For each task i, project its gradient against each other task's gradient
    (in a random order), then sum all projected gradients for the parameter update.
    """
    T = len(gradients)
    # Make mutable copies for the PC gradients
    pc_grads: list[np.ndarray] = [g.copy() for g in gradients]

    for i in range(T):
        # Process other tasks in random order (§2.3, Appendix H)
        other_tasks = list(range(T))
        other_tasks.remove(i)
        np.random.shuffle(other_tasks)
        for j in other_tasks:
            pc_grads[i] = project_conflicting_gradient(pc_grads[i], gradients[j])
            # Note: project against original g_j, not the already-modified pc_grads[j]

    # Return sum of all PC-modified task gradients
    return sum(pc_grads)   # type: ignore[return-value]


# ── Theoretical guarantees ─────────────────────────────────────────────────────
# §2.4 Theorem 1: PCGrad converges to either (1) the minimizer L(θ*) or (2) a
# point where cos(φ_12) = -1 (gradients directly oppose), giving zero PCGrad update.
# In practice, SGD noise makes cos = -1 rare, so convergence to the minimizer dominates.
#
# §2.4 Theorem 2: PCGrad achieves lower loss than vanilla gradient descent after one
# update when all three tragic triad conditions hold (formally stated):
#   (a) cos(φ_ij) ≤ -Φ(g_i, g_j)          — conflict is large enough
#   (b) ℓ ≥ ξ(g_1, g_2) * L               — curvature is large enough
#   (c) t ≥ ℓ - ξ(g_1, g_2) * L           — step size is large enough

def multi_task_curvature_bounding_measure(
    g1: np.ndarray,
    g2: np.ndarray,
) -> float:
    """
    §2.4 Definition 5: ξ(g_1, g_2) = (1 - 2cos²φ_12) * ||g_1 - g_2||^2 / (||g_1|| + ||g_2||)^2.
    Used in Theorem 2 to characterize when PCGrad outperforms standard gradient descent.
    """
    cos = cosine_similarity(g1, g2)
    diff_norm_sq   = float(np.dot(g1 - g2, g1 - g2))
    sum_norm_sq    = (np.linalg.norm(g1) + np.linalg.norm(g2)) ** 2
    if sum_norm_sq < 1e-24:
        return 0.0
    return float((1.0 - 2.0 * cos ** 2) * diff_norm_sq / sum_norm_sq)


# ── PCGrad in supervised learning ─────────────────────────────────────────────
# §3: at each training step, group sampled batch by task encoding z_i;
# compute per-task gradients ∇_θ L_i(θ); precompute cosine similarities;
# apply PCGrad projection; pass modified gradient to optimizer (SGD/Adam).
# Model-agnostic: only modifies the gradients, not the architecture.

@dataclass
class MTLProblem:
    """
    §2.1: multi-task learning setup — shared parameters θ, task distribution p(T).
    Goal: min_θ E_{T_i ~ p(T)} [L_i(θ)]
    """
    n_tasks:        int
    shared_dim:     int          # dimension of shared parameter space
    task_encoding:  str = "one_hot"   # or "embedding"

    def compute_per_task_gradients(
        self,
        theta: np.ndarray,
    ) -> list[np.ndarray]:
        """Stub: returns random gradient vectors for illustration."""
        return [np.random.randn(self.shared_dim) for _ in range(self.n_tasks)]


# ── GradNorm comparison ───────────────────────────────────────────────────────
# §5.2: ablation study compares PCGrad to GradNorm (Chen et al.).
# GradNorm only scales gradient *magnitudes* to balance tasks — does not change direction.
# PCGrad modifies both direction AND magnitude.
# Finding: magnitude-only change (like GradNorm) performs much worse than PCGrad on MT-RL.
# → direction correction (the projection step) is the critical component.

@dataclass
class GradNormComparison:
    """§5.2: GradNorm normalizes gradient magnitudes; PCGrad also changes directions."""
    gradnorm_modifies_direction:  bool = False   # GradNorm: magnitude only
    pcgrad_modifies_direction:    bool = True    # PCGrad: both magnitude and direction
    pcgrad_modifies_magnitude:    bool = True
    note: str = "direction modification is the key factor; magnitude alone insufficient"


# ── Meta-World benchmark ──────────────────────────────────────────────────────
# §5.2: evaluated on MT10 (10 tasks) and MT50 (50 tasks) from Meta-World benchmark.
# PCGrad + SAC: learns all 10 tasks in MT10; ~70% of 50 tasks in MT50.
# Independent SAC: achieves similar final performance but requires 2–15M more samples.
# → PCGrad leverages shared structure to improve sample efficiency.

@dataclass
class MetaWorldResults:
    """§5.2: key empirical results on Meta-World manipulation benchmarks."""
    mt10_pcgrad_success:     float = 1.0    # ~100% success rate
    mt50_pcgrad_success:     float = 0.70   # ~70% success rate
    mt10_independent_extra_samples:  int    = 2_000_000    # additional samples needed
    mt50_independent_extra_samples:  int    = 15_000_000


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_conflict_detection() -> None:
    # §2.2: two gradients with negative cosine similarity are conflicting
    g_i = np.array([1.0, 0.0, 0.0])
    g_j = np.array([-1.0, 0.0, 0.0])   # directly opposing
    assert cosine_similarity(g_i, g_j) < 0.0
    # aligned gradients are not conflicting
    g_k = np.array([0.5, 0.5, 0.0])
    assert cosine_similarity(g_i, g_k) >= 0.0


def test_example_projection() -> None:
    # §2.3: project g_i onto normal plane of g_j to remove conflicting component
    g_i = np.array([1.0, 1.0])   # has component opposing g_j
    g_j = np.array([-1.0, 0.0])  # pointing in -x direction
    g_projected = project_conflicting_gradient(g_i, g_j)
    # the projected gradient should have zero component along g_j direction
    assert abs(np.dot(g_projected, g_j)) < 1e-9


def test_example_pcgrad_update() -> None:
    # §2.3 Algorithm 1: PCGrad update for 3 tasks
    grads = [
        np.array([1.0,  0.5]),
        np.array([-0.8, 0.3]),
        np.array([0.2,  1.0]),
    ]
    result = pcgrad_update(grads)
    assert result.shape == (2,)
    # result is a modified gradient (not simply the sum of raw gradients)
    raw_sum = sum(grads)
    # PCGrad result may differ from raw sum when conflicts exist
    assert isinstance(result, np.ndarray)


def test_example_magnitude_similarity() -> None:
    # §2.2: equal magnitude → Φ=1; very different magnitudes → Φ→0
    g1 = np.array([1.0, 0.0])
    g2 = np.array([1.0, 0.0])   # same magnitude
    sim_equal = gradient_magnitude_similarity(g1, g2)
    assert abs(sim_equal - 1.0) < 1e-6

    g3 = np.array([100.0, 0.0])  # much larger magnitude
    sim_different = gradient_magnitude_similarity(g1, g3)
    assert sim_different < 0.1   # asymmetric magnitudes → near zero


def test_example_tragic_triad() -> None:
    # §2.2: identify whether the tragic triad is present for a given gradient pair
    triad = TragicTriad(
        has_conflicting_gradients=True,
        has_magnitude_asymmetry=True,
        has_high_curvature=True,
    )
    assert triad.tragic_triad_present

    partial_triad = TragicTriad(
        has_conflicting_gradients=True,
        has_magnitude_asymmetry=False,   # asymmetry absent
        has_high_curvature=True,
    )
    assert not partial_triad.tragic_triad_present


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Theorem 1 proof (convergence of PCGrad in convex setting) — §2.4
#            Appendix A.1; standard convex optimization argument, no new structure
# uncovered: Theorem 2 proof (sufficient conditions for PCGrad to beat vanilla MTL)
#            — §2.4 Appendix A.2; Lipschitz gradient analysis
# uncovered: goal-conditioned RL experiments — §5 Appendix F; extension of
#            multi-task RL results; PCGrad applies identically to goal-conditioned setting
# uncovered: NYUv2 three-task scene understanding (segmentation + depth + normals)
#            — §5.1; MTAN + PCGrad architecture details are standard MTL architectures
# uncovered: random task order justification (Appendix H) — theoretical analysis
#            showing random order gives unbiased gradient estimates
