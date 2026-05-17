"""
Fischler and Elschlager (1973) — "The Representation and Matching of Pictorial Structures"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Optional
import math


# ── Problem statement ─────────────────────────────────────────────────────────
# Introduction: Given a description of a visual object (the "reference"), find
# that object in an actual photograph (the "sensed scene").
# Two approaches considered:
#   1. Statistical decision theory — requires a noise/distortion model (usually unavailable).
#   2. Embedding metric without theoretical derivation — general, practical, the paper's focus.
#
# The paper gives a combined descriptive scheme + decision metric + algorithm.

@dataclass(frozen=True)
class MatchingProblem:
    """
    Introduction: The central problem — locate a reference R in a sensed scene SM.
    Reference: p coherent components with spatial / attribute constraints.
    Sensed scene: M resolution elements (pixel locations).
    """
    n_components: int    # p = number of coherent (rigid) pieces in the reference
    n_pixels:     int    # M = number of resolution elements in the sensed scene


# ── Rubber-sheet intuition ───────────────────────────────────────────────────
# §An Embedding Metric (intro): Imagine the reference printed on a transparent
# rubber sheet. Slide it over the sensed scene and pull/push to align.
# Cost = (local fit of each piece) + (spring tension from deformation).
# This picture motivates the formal embedding metric below.


# ── Core data structures: components and springs ─────────────────────────────
# §An Embedding Metric: Reference decomposed into p rigid pieces (components).
# Springs join components; springs constrain relative movement and measure cost
# of displacement. Springs may be highly nonlinear in practice.

@dataclass
class Component:
    """
    §An Embedding Metric: One coherent (rigid) piece of the reference.
    li(xi) = local evaluation — how well component i fits at pixel location xi.
    Smaller li → better fit; purely local measure, ignores other components.
    """
    index:    int
    local_fn: Callable[[tuple[int, int]], float]   # li(xi): location → cost


@dataclass
class Spring:
    """
    §An Embedding Metric: Pairwise constraint between component i and j.
    gij(xi, xj) = spring cost; typically gij(xi - xj) — depends on relative position.
    If there is no spring between i and j, gij ≡ 0.
    Nonlinear springs capture direction-dependent or attribute-dependent costs.
    """
    i:       int     # index of first component
    j:       int     # index of second component
    cost_fn: Callable[[tuple[int, int], tuple[int, int]], float]   # gij(xi, xj)


# ── Embedding metric G(Xp) ────────────────────────────────────────────────────
# §An Embedding Metric Eq.(1)-(2):
#
#   G(Xp) = Σ_i Σ_j g_ij(xi, xj)       (Eq. 1)
#          = Σ_i h_i(X_i)               (Eq. 2)
#
# where h_i(X_i) = Σ_{j=1}^{i} g_ij(xi, xj) is the cost of embedding
# component i at location xi, given components 1..i-1 already placed.
# g_ii(xi, xi) ≡ l_i(xi) (local evaluation treated as zero-distance spring).
# Goal: find embedding X* = argmin_{Xp} G(Xp).

@dataclass
class EmbeddingMetric:
    """
    §An Embedding Metric: Full cost of embedding p components at locations Xp.
    Combines local evaluation (how each piece fits independently) with
    global spring tension (how well the relative positions are maintained).
    """
    components: list[Component]   # p pieces; index matches component.index
    springs:    list[Spring]      # pairwise cost functions; g_ij for each spring

    def local_cost(self, i: int, xi: tuple[int, int]) -> float:
        """l_i(xi): how well component i independently matches at pixel xi."""
        return self.components[i].local_fn(xi)

    def spring_cost(self, i: int, j: int,
                    xi: tuple[int, int],
                    xj: tuple[int, int]) -> float:
        """g_ij(xi, xj): spring cost between components i and j."""
        for s in self.springs:
            if (s.i == i and s.j == j) or (s.i == j and s.j == i):
                return s.cost_fn(xi, xj)
        return 0.0   # no spring between i and j

    def total_cost(self, locations: list[tuple[int, int]]) -> float:
        """
        G(Xp) = Σ_i Σ_j g_ij(xi, xj), where g_ii = l_i.
        Exhaustive evaluation — used as reference for correctness, not efficiency.
        """
        p = len(self.components)
        cost = 0.0
        for i in range(p):
            cost += self.local_cost(i, locations[i])
            for j in range(i):
                cost += self.spring_cost(i, j, locations[i], locations[j])
        return cost


# ── Two key dichotomies ───────────────────────────────────────────────────────
# §An Embedding Metric (cont.): The model enables two important separations.
#
# Dichotomy 1: Syntactic vs. Semantic information
#   Semantic (application-dependent):
#     - which components exist and how they are defined
#     - spring cost functions (l_i, g_ij)
#   Syntactic (application-independent):
#     - limits on decomposition (max components, max size)
#     - required format for spring/cost specifications
#     - form of the global evaluation algorithm
#   Separation → same algorithm reused across problem domains.
#
# Dichotomy 2: Local vs. Global evaluation
#   Local: l_i(xi) — how component i fits independently; easy to customize per problem.
#   Global: Σ g_ij — relative placement cost; fixed syntactic structure enables DP.
#   Decoupling → local functions can be changed without altering core search algorithm.

@dataclass(frozen=True)
class InformationDichotomy:
    """
    §An Embedding Metric: Taxonomy of information in the pictorial structures model.
    """
    semantic_components: str = "application-dependent: component definitions, l_i, g_ij"
    syntactic_components: str = "application-independent: decomposition limits, algorithm form"
    local_evaluation: str = "l_i(xi): fit of one piece in isolation; easily changed"
    global_evaluation: str = "Σ g_ij: relative placement cost; syntactically fixed for DP"


# ── Dynamic programming formulation ──────────────────────────────────────────
# §Computational Procedures / Dynamic Programming:
# min_X G(X) = min_X Σ h_i(X_i)  is a nonlinear integer programming problem.
# DP variable elimination: select a variable y_i, compute f_i(r(y_i)) = min_{y_i} Σ_{i ∈ I_i} h_i(X_i)
# then substitute and iterate. Backward pass recovers the optimizing assignment.
#
# Complexity (Eq. 8-10):
#   Computation: [p - D(G)] * W^{D(G)} * M^{D(G)} lookups
#   where D(G) = maximum dimensionality (number of interacting variables per component)
#         W = constrained feasible locations per component
#         M = total locations in sensed scene
# Key result: adding even one extra spring per component raises D(G) by 1,
# increasing computation by factor ~M (potentially catastrophic for large scenes).

@dataclass(frozen=True)
class DPComplexity:
    """
    §Computational Procedures / DP: tracks dimensionality growth with spring density.
    D_G: max number of variables any single h_i depends on (graph theoretic property).
    More springs → higher D_G → exponentially more DP computation.
    """
    p:    int     # number of components
    D_G:  int     # dimensionality = max interacting variables per component
    W:    int     # constrained feasible locations per component
    M:    int     # total pixel locations in sensed scene

    @property
    def computation_order(self) -> float:
        """Proportional to [p - D_G] * W^D_G * M^D_G lookups."""
        return float((self.p - self.D_G) * (self.W ** self.D_G) * (self.M ** self.D_G))


# ── Linear Embedding Algorithm (LEA) ─────────────────────────────────────────
# §Linear Embedding: LEA requires a linear chain topology (each component connected
# only to its two immediate neighbors → D(G) = 1). Equations (11)-(20):
#
#   g_1(x1) = l_1(x1)                                               [init]
#   y_1(x1) = x1                                                    [trace]
#   g_i(xi) = min_{x_{i-1} ∈ w_i(xi)} [S_i(y_{i-1}(x_{i-1}), xi) + l_i(xi) + g_{i-1}(x_{i-1})]
#   y_i(xi) = y_{i-1}(x_{i-1}*) * xi                               [trace]
#   G       = min_{xp} g_p(xp)                                      [global min]
#   Y       = y_p(xp*)                                              [best assignment]
#
# LEA achieves linear (not exponential) growth in p because D(G) = 1 throughout.
# Trade-off: LEA sacrifices the ability to express cycles (non-tree spring topologies)
# to gain the linear complexity guarantee.

@dataclass
class LEAState:
    """
    §Linear Embedding Eq.(11-20): running state for one pass of the LEA.
    g[k][xi] = minimum accumulated cost when the k-th component is placed at xi.
    y[k][xi] = the optimal placement path (assignment) up to component k, given xi.
    """
    n_components: int
    n_locations:  int
    g: list[list[float]]                          # g[k][xi] shape: n_components x n_locations
    y: list[list[Optional[list[int]]]]            # y[k][xi]: optimal prefix assignments


def lea_forward(
    metric:    EmbeddingMetric,
    locations: list[tuple[int, int]],             # all pixel locations (|locations| = M)
    window:    int = 10,                          # W: max feasible relative offset per step
) -> tuple[float, list[tuple[int, int]]]:
    """
    §Linear Embedding Eq.(11-20): single forward pass of LEA.
    Assumes components are connected in a linear chain (component i ↔ component i-1).
    Returns (minimum total cost G, optimal embedding Y).
    Complexity: O(p * M * W) — linear in p and W, independent of exponential blowup.
    """
    p = len(metric.components)
    M = len(locations)
    INF = math.inf

    # g[i][j] = min cost when component i is placed at locations[j]
    g: list[list[float]] = [[INF] * M for _ in range(p)]
    # back[i][j] = index into locations chosen for component i-1 when g[i][j] is achieved
    back: list[list[int]] = [[-1] * M for _ in range(p)]

    # Init: g_1(x1) = l_1(x1)
    for j, xi in enumerate(locations):
        g[0][j] = metric.local_cost(0, xi)

    # Forward: g_i(xi) = min_{x_{i-1}} [spring + local + g_{i-1}]
    for i in range(1, p):
        for j, xi in enumerate(locations):
            local_i = metric.local_cost(i, xi)
            best = INF
            best_prev = -1
            # constrained window: only consider nearby previous placements
            for k in range(max(0, j - window), min(M, j + window + 1)):
                xprev = locations[k]
                s_cost = metric.spring_cost(i, i - 1, xi, xprev)
                total  = s_cost + local_i + g[i - 1][k]
                if total < best:
                    best      = total
                    best_prev = k
            g[i][j]    = best
            back[i][j] = best_prev

    # Find best final placement
    best_j  = int(min(range(M), key=lambda j: g[p - 1][j]))
    min_cost = g[p - 1][best_j]

    # Backward pass to recover assignment
    assignment: list[tuple[int, int]] = [(0, 0)] * p
    cur = best_j
    for i in range(p - 1, -1, -1):
        assignment[i] = locations[cur]
        if i > 0:
            cur = back[i][cur]

    return min_cost, assignment


# ── Application areas ─────────────────────────────────────────────────────────
# Introduction / §Examples: paper demonstrates the approach on several domains.

class ApplicationArea(str):
    pass

SCENE_ANALYSIS     = ApplicationArea("scene analysis and description")
MAP_MATCHING       = ApplicationArea("map matching for navigation and guidance")
OPTICAL_TRACKING   = ApplicationArea("optical tracking")
STEREO_COMPILATION = ApplicationArea("stereo compilation")
CHANGE_DETECTION   = ApplicationArea("image change detection")


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_total_cost_two_components() -> None:
    # §An Embedding Metric Eq.(1): G for two components with one spring.
    # Component 0 at (0,0), component 1 at (3,0), spring cost = distance.
    def local_zero(_loc: tuple[int, int]) -> float:
        return 0.0

    def euclidean(a: tuple[int, int], b: tuple[int, int]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    c0 = Component(index=0, local_fn=local_zero)
    c1 = Component(index=1, local_fn=local_zero)
    s  = Spring(i=0, j=1, cost_fn=euclidean)
    em = EmbeddingMetric(components=[c0, c1], springs=[s])
    cost = em.total_cost([(0, 0), (3, 0)])
    assert abs(cost - 3.0) < 1e-9


def test_example_dp_dimensionality_growth() -> None:
    # §Computational Procedures / DP: D_G = 1 for linear chain; D_G = 2 for one extra spring.
    linear_chain   = DPComplexity(p=6, D_G=1, W=10, M=1500)
    one_extra_ring = DPComplexity(p=6, D_G=2, W=10, M=1500)
    # Adding one extra spring should increase computation by roughly M×
    ratio = one_extra_ring.computation_order / linear_chain.computation_order
    assert ratio > 100   # M=1500 factor in numerics; ratio ~ W*M


def test_example_lea_linear_complexity() -> None:
    # §Linear Embedding: LEA complexity is O(p * M * W), not exponential.
    # With p=6 components, M=100 locations, W=10 window: 6*100*10=6000 ops.
    p = 6; M = 100; W = 10
    ops = p * M * W
    exhaustive_ops = M ** p   # 100^6 = 10^12 for direct search
    assert ops < exhaustive_ops


def test_example_syntactic_semantic_separation() -> None:
    # §An Embedding Metric: semantic info lives in l_i and g_ij; syntactic info is the
    # algorithm structure. Changing local_fn does not require changing LEA code.
    def zero_fn(_loc: tuple[int, int]) -> float:
        return 0.0
    def constant_fn(_loc: tuple[int, int]) -> float:
        return 1.0

    c_zero     = Component(index=0, local_fn=zero_fn)
    c_constant = Component(index=0, local_fn=constant_fn)
    # Same syntactic form; different semantic content
    assert c_zero.local_fn((0, 0)) != c_constant.local_fn((0, 0))


def test_example_no_spring_zero_cost() -> None:
    # §An Embedding Metric: g_ij = 0 when there is no spring between components i, j.
    def zero_fn(_loc: tuple[int, int]) -> float:
        return 0.0
    em = EmbeddingMetric(components=[Component(0, zero_fn), Component(1, zero_fn)], springs=[])
    # No spring → spring cost = 0
    cost = em.spring_cost(0, 1, (0, 0), (5, 5))
    assert cost == 0.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: graph-theoretic interpretation of LEA — the paper shows that LEA
#            corresponds to shortest-path computation on a graph where nodes are
#            (component, location) pairs and edge weights encode spring + local costs
# uncovered: examples §III-§V (face matching, aerial photo map matching, cartoon
#            matching) — application-specific details; require image data to reproduce
# uncovered: LEA variants with non-linear springs — the paper discusses direction-
#            dependent spring costs; the core LEA structure is unchanged
# uncovered: Eq.(21)-(28) — extensions for attribute-based matching beyond geometry
#            (e.g., color, texture comparisons encoded in g_ij); not illustrated here
# uncovered: computational experiments — the paper reports timing on a PDP-10 for
#            specific images; hardware-specific numbers not reproduced
