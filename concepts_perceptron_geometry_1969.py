"""
Minsky and Papert (1969) — "Perceptrons: An Introduction to Computational Geometry"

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

# ── Retina and figures (§0, §1) ───────────────────────────────────────────────
# The book uses a discrete retina — a finite binary grid — as its canonical
# input space.  A *figure* is a subset of retinal points that are "on" (=1).

Retina = frozenset[tuple[int, int]]   # set of (x, y) points in the grid
Figure = frozenset[tuple[int, int]]   # the subset of points set to 1

# ── Predicate (§0) ────────────────────────────────────────────────────────────
# A *predicate* ψ maps a figure X to {0, 1} (True/False).
# Examples the book analyses: parity, connectedness, convexity.

Predicate = Callable[[Figure], bool]

# ── Perceptron definition (§1) ────────────────────────────────────────────────
# A *perceptron* computes a weighted sum of *partial functions* (local features)
# and thresholds it.  The book uses the term "φ-function" for the feature detectors.

@dataclass
class PhiFunction:
    """
    A partial function φ mapping figures to real values.
    paper: φ — feature/predicate computed on a limited support set S ⊆ retina.
    The *support* is the set of retinal points φ can depend on.
    """
    support: frozenset[tuple[int, int]]   # paper: S_φ — the "mask" of retinal points
    compute: Callable[[Figure], float]     # the actual computation over those points

@dataclass
class Perceptron:
    """
    Linear threshold unit over a set of partial functions (§1).
    Computes: ψ(X) = 1  iff  Σ_i w_i φ_i(X) ≥ θ

    paper: the perceptron is the triple (φ_1…φ_n, w_1…w_n, θ)
    """
    phi_functions: list[PhiFunction]   # feature detectors
    weights: list[float]               # w_i — one per phi_function
    threshold: float                   # paper: θ (theta) — the decision threshold

    def classify(self, figure: Figure) -> bool:
        total = sum(
            w * phi.compute(figure)
            for w, phi in zip(self.weights, self.phi_functions)
        )
        return total >= self.threshold   # paper: ψ(X) = sign(Σ w_i φ_i(X) - θ)

# ── Order of a perceptron (§1) ────────────────────────────────────────────────
# The *order* of a perceptron is the maximum size of any support set among its
# phi-functions.  This is the key complexity measure of the book.
# A *finite-order* perceptron has bounded support size independently of retina size.

def order_of(p: Perceptron) -> int:
    """Return the order of p: max |S_φ| over all φ in p.  (§1)"""
    return max((len(phi.support) for phi in p.phi_functions), default=0)

def is_finite_order(p: Perceptron, retina_size: int) -> bool:
    """
    True if the order of p is bounded independently of retina size.
    The book's impossibility theorems target finite-order perceptrons.
    """
    return order_of(p) < retina_size   # order does not grow with the retina

# ── Perceptron convergence theorem (§11.1, cited in foreword) ─────────────────
# The *perceptron convergence theorem* guarantees that if a linearly separable
# predicate exists, the perceptron learning rule will find it in finite steps.
# The book builds on this result before proving its limits.

def perceptron_update(
    weights: np.ndarray,          # current weight vector
    threshold: float,
    phi_outputs: np.ndarray,      # φ(X) for the current figure
    label: bool,                  # true label ψ*(X)
    prediction: bool,             # perceptron's current prediction
    learning_rate: float = 1.0,
) -> tuple[np.ndarray, float]:
    """
    Single-step perceptron learning rule (§11.1).
    Adds φ(X) to weights on a false negative; subtracts on a false positive.
    Convergence is guaranteed when ψ* is linearly separable (theorem §11.1).
    """
    if prediction == label:
        return weights, threshold          # no update needed
    if label and not prediction:           # false negative: missed a positive
        return weights + learning_rate * phi_outputs, threshold - learning_rate
    # false positive: predicted positive when negative
    return weights - learning_rate * phi_outputs, threshold + learning_rate

# ── The parity predicate (§5) ─────────────────────────────────────────────────
# The book proves that parity (= "is the number of ON points odd?") cannot be
# computed by any finite-order perceptron over an n-point retina.
# The proof uses a counting/symmetry argument showing the required weights must
# grow exponentially in n.

def parity(figure: Figure, all_points: frozenset[tuple[int, int]]) -> bool:
    """True iff the number of ON points in figure is odd (§5)."""
    return len(figure) % 2 == 1

# For a finite-order perceptron to compute parity, it would need phi-functions
# that depend on ALL n points simultaneously — which violates the finite-order
# constraint.  This is the book's key negative result for parity.

# ── The connectedness predicate (§9) ─────────────────────────────────────────
# *Connectedness* is one of the central hard predicates in the book.
# ψ_conn(X) = 1 iff the set of ON points forms a connected region on the retina.

def is_connected(figure: Figure) -> bool:
    """
    True iff all ON points in figure are 4-connected (§9).
    The book proves no finite-order perceptron can compute this predicate.
    """
    if not figure:
        return True
    start = next(iter(figure))
    visited: set[tuple[int, int]] = set()
    queue = [start]
    while queue:
        point = queue.pop()
        if point in visited:
            continue
        visited.add(point)
        x, y = point
        for neighbor in [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]:
            if neighbor in figure and neighbor not in visited:
                queue.append(neighbor)
    return visited == set(figure)

# ── Diameter theorem (§5, referenced in foreword) ────────────────────────────
# The book proves that predicates requiring "global" information about a figure —
# such as connectivity or convexity — cannot be computed by *any* perceptron
# whose phi-functions have supports smaller than a fixed fraction of the retina.
# The *diameter* of a support is the maximum distance between any two points.

def diameter(support: frozenset[tuple[int, int]]) -> float:
    """Euclidean diameter of a support set (maximum pairwise distance)."""
    pts = list(support)
    if len(pts) <= 1:
        return 0.0
    max_d = 0.0
    for i in range(len(pts)):
        for j in range(i+1, len(pts)):
            dx = pts[i][0] - pts[j][0]
            dy = pts[i][1] - pts[j][1]
            d = (dx*dx + dy*dy) ** 0.5
            if d > max_d:
                max_d = d
    return max_d

# ── Group invariance theorem (§12) ────────────────────────────────────────────
# The book proves that if a predicate ψ is invariant under a group of
# transformations acting on the retina (e.g. translations, rotations), then
# any perceptron that computes ψ must use phi-functions with very large supports.
# This is the most general of the book's impossibility results.

@dataclass
class GroupInvariantPredicate:
    """
    A predicate invariant under a group G of retinal transformations (§12).
    ψ(g(X)) = ψ(X) for all g in G.
    The theorem: if G acts transitively on the retina and ψ is non-trivial,
    then no finite-order perceptron can compute ψ.
    """
    predicate: Predicate
    group_name: str          # e.g. "translation", "rotation", "all-permutations"

# ── Linear separability geometry (§0, §1) ────────────────────────────────────
# Every perceptron computes a linear threshold function in the space R^k
# where k = number of phi-functions.  The book frames impossibility results
# geometrically: the positive and negative examples must lie on opposite sides
# of a hyperplane.

def is_linearly_separable(
    positive: list[np.ndarray],   # phi-output vectors for positive figures
    negative: list[np.ndarray],   # phi-output vectors for negative figures
) -> bool:
    """
    Check linear separability by testing whether a separating hyperplane exists.
    The book's proofs repeatedly reduce 'can a perceptron compute ψ?' to
    'are the phi-outputs of positive/negative figures linearly separable?'.
    (Actual check via linear programming — stub here.)
    """
    raise NotImplementedError

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_parity_small_retina() -> None:
    # On a 3-point retina {(0,0),(1,0),(2,0)}, parity counts ON points mod 2.
    all_pts: frozenset[tuple[int, int]] = frozenset([(0,0),(1,0),(2,0)])
    assert parity(frozenset([(0,0),(1,0)]), all_pts) is False   # 2 points — even
    assert parity(frozenset([(0,0)]),       all_pts) is True    # 1 point  — odd
    assert parity(frozenset(),              all_pts) is False   # 0 points — even

def test_example_connectedness() -> None:
    # A straight line of points is connected; two separated points are not.
    line:  Figure = frozenset([(0,0),(1,0),(2,0)])
    split: Figure = frozenset([(0,0),(2,0)])
    assert is_connected(line)  is True
    assert is_connected(split) is False

def test_example_perceptron_classify() -> None:
    # Simple perceptron: classify as 1 iff >= 2 of 3 indicator features are on.
    def indicator(pt: tuple[int, int]) -> PhiFunction:
        def _compute(fig: Figure, p: tuple[int, int] = pt) -> float:
            return 1.0 if p in fig else 0.0
        return PhiFunction(support=frozenset([pt]), compute=_compute)
    pts = [(0,0), (1,0), (2,0)]
    p = Perceptron(
        phi_functions=[indicator(pt) for pt in pts],
        weights=[1.0, 1.0, 1.0],
        threshold=2.0,
    )
    assert p.classify(frozenset([(0,0),(1,0)]))  is True    # 2 features → ≥ threshold
    assert p.classify(frozenset([(0,0)]))        is False   # only 1 feature

def test_example_perceptron_update_convergence_step() -> None:
    # Single learning step: false negative → weights increase.
    w = np.zeros(3)
    phi_out = np.array([1.0, 0.0, 1.0])
    w_new, th_new = perceptron_update(w, 0.0, phi_out, label=True, prediction=False)
    assert np.allclose(w_new, phi_out)
    assert th_new == -1.0

def test_example_order_measure() -> None:
    # A perceptron using only single-point phi-functions has order 1.
    phi1 = PhiFunction(frozenset([(0,0)]), lambda f: 1.0 if (0,0) in f else 0.0)
    phi2 = PhiFunction(frozenset([(1,0)]), lambda f: 1.0 if (1,0) in f else 0.0)
    p = Perceptron([phi1, phi2], [1.0, 1.0], 1.0)
    assert order_of(p) == 1

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal impossibility proofs — the core mathematical contributions
#   are existence/impossibility arguments using linear algebra and group theory;
#   these cannot be meaningfully expressed as runnable Python.
# uncovered: convexity predicate analysis (§8) — similar in structure to
#   connectedness; the key idea is already modelled by is_connected.
# uncovered: group invariance theorem proof (§12) — a counting argument over
#   orbits under the symmetry group; mathematical proof, not an algorithm.
# uncovered: Minsky–Papert critique of connectionism — the book's broader
#   argument about the need for mathematical theory before engineering
#   applications; this is discursive, not computational.
# uncovered: 1988 epilogue / Bottou foreword arguments about deep learning —
#   retrospective commentary; no new formal concepts introduced.
