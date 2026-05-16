"""
Plantec, Hamon, Etcheverry, Oudeyer, Moulin-Frier & Chan (2022) —
"Flow-Lenia: Towards open-ended evolution in cellular automata through
mass conservation and parameter localization"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

# ── Lenia: continuous cellular automaton (§Model / Lenia subsection) ──────────

@dataclass
class LeniaKernel:
    """
    Radially symmetric kernel K_i defined as sum of concentric Gaussian rings.
    K_i(x) = Σ_j b_{i,j} · exp(-(x/r_i R - a_{i,j})² / 2w_{i,j}²)
    Integrates to 1 over the support (normalized neighborhood).
    """
    ring_peaks:   list[float]   # a_{i,j}: ring positions in [0,1]
    ring_heights: list[float]   # b_{i,j}: ring magnitudes
    ring_widths:  list[float]   # w_{i,j}: ring widths (spread)
    radius_scale: float         # r_i: per-kernel radius scale factor
    max_radius:   int           # R: global maximum neighborhood radius

    @property
    def num_rings(self) -> int:
        return len(self.ring_peaks)  # paper sets k=3 rings per kernel

@dataclass
class GrowthFunction:
    """
    G_i(x) = 2·exp(-(μ_i - x)² / 2σ_i²) - 1
    Maps neighborhood activation sum → growth signal in [-1, 1].
    """
    mu:    float   # μ_i: center of Gaussian peak (desired neighborhood density)
    sigma: float   # σ_i: width of response window

    def __call__(self, x: float) -> float:
        return 2.0 * math.exp(-((self.mu - x) ** 2) / (2 * self.sigma ** 2)) - 1.0

class KernelPair(NamedTuple):
    kernel:          LeniaKernel
    growth:          GrowthFunction
    source_channel:  int   # c^i_0: channel this pair reads from
    target_channel:  int   # c^i_1: channel this pair writes to
    weight:          float # h_i: relative influence on total growth U^t_j

@dataclass
class LeniaState:
    """
    A^t : L → [0,1]^C
    C channels, each cell in [0,1] (activation / concentration).
    dt is the integration time step.
    """
    grid:     list[list[list[float]]]  # [channel][row][col] ∈ [0,1]
    channels: int
    dt:       float = 0.1

    @property
    def height(self) -> int:
        return len(self.grid[0])

    @property
    def width(self) -> int:
        return len(self.grid[0][0])

def lenia_step(
    state:   LeniaState,
    pairs:   list[KernelPair],
) -> LeniaState:
    """
    Lenia update (eq. 1–2 in paper):
      1. U^t_j = Σ_i h_i · G_i(K_i * A^t_{c^i_0}) · 1[c^i_1 = j]
      2. A^{t+dt}_i = clip(A^t_i + dt·U^t_i, 0, 1)
    Activations can grow or shrink but are always clipped to [0,1].
    NOT mass-conservative — total activation can increase or decrease.
    """
    ...
    return state

# ── Flow Lenia: mass-conservative extension (§Flow Lenia subsection) ─────────

@dataclass
class FlowLeniaState:
    """
    A^t : L → R_{≥0}^C
    Mass-conservative: Σ_x A^t_c(x) = const for each channel c at all t.
    States are unbounded above (not clipped to [0,1]).
    """
    grid:     list[list[list[float]]]  # [channel][row][col] ∈ R_{≥0}
    channels: int
    dt:       float = 0.2

    def total_mass(self, channel: int) -> float:
        return sum(self.grid[channel][r][c]
                   for r in range(len(self.grid[channel]))
                   for c in range(len(self.grid[channel][r])))

@dataclass
class FlowParams:
    """
    Hyperparameters for the flow computation (Table 1 in paper).
    s is the temperature parameter controlling reintegration distribution spread.
    """
    s:    float = 0.65  # temperature: spread of reintegration distribution D(m,s)
    n:    float = 2.0   # exponent for α weighting (typically n>1)
    beta: float = 1.0   # β_A: critical mass threshold for diffusion dominance
    dt:   float = 0.2

def compute_flow(
    affinity: list[list[float]],   # U^t_i: affinity map for one channel
    total_mass: list[list[float]], # A^t_Σ: summed mass across channels
    params: FlowParams,
) -> list[list[tuple[float, float]]]:
    """
    Flow F^t_i (eq. FlowEquation in paper):
      F^t_i = (1 - α^t)·∇U^t_i  −  α^t·∇A^t_Σ
      α^t(x) = clip((A^t_Σ(x) / β_A)^n, 0, 1)

    - α→0 (low mass): matter follows affinity gradient ∇U (seek favorable regions)
    - α→1 (high mass): matter driven by −∇A_Σ (diffusion / repulsion prevents clumping)
    Gradients estimated via Sobel filtering in practice.
    """
    ...
    return []  # [row][col] = (flow_x, flow_y) for this channel

def reintegration_tracking(
    state:  FlowLeniaState,
    flow:   list[list[list[tuple[float, float]]]],  # [channel][row][col]
    params: FlowParams,
) -> FlowLeniaState:
    """
    Semi-Lagrangian mass transport (Moroz 2020 method).

    A^{t+dt}_i(x) = Σ_{x'} A^t_i(x') · I_i(x', x)
    I_i(x', x) = ∫_{Ω(x)} D(x_i'', s)

    where x_i'' = x' + dt·F^t_i(x')  (target location of flow from x').
    D(m,s) is a uniform square distribution of side 2s centered at m.
    Since ∫D = 1, total mass is exactly conserved.
    """
    ...
    return state

# ── Parameter embedding: multi-species simulations (§Flow Lenia / param embedding) ──

@dataclass
class ParameterMap:
    """
    P : L → Θ   where Θ = R^{|K|} (kernel weighting vectors).
    Each cell carries its own set of kernel weights h(x), making update rules local.
    Moved along with matter during reintegration tracking → parameters advect with creatures.
    Enables multi-species simulations: different regions have different rules.
    """
    grid: list[list[list[float]]]  # [row][col][kernel_index] = h value

def mix_parameters_stochastic(
    incoming_params: list[tuple[list[float], float]],  # (param_vector, incoming_mass)
) -> list[float]:
    """
    When matter from multiple source cells arrives at one cell, select one param
    set stochastically (eq. mix in paper):
      P[P^{t+dt}(x) = P^t(x')] = softmax(A^t(x') · I(x', x))
    Competitive dynamics: heavy-matter sources are more likely to "win" the cell.
    Alternative: argmax (deterministic version) — used for comparison in paper.
    """
    ...
    return []

def localized_affinity(
    kernel_pairs: list[KernelPair],
    param_map:    ParameterMap,
    state:        FlowLeniaState,
    x: int, y: int,
) -> float:
    """
    U^t_j(x) = Σ_i P^t_i(x) · G_i(K_i * A^t_{c^i_0})(x) · [c^i_1 = j]
    h_i replaced by spatially varying P^t_i(x) from ParameterMap.
    """
    ...
    return 0.0

# ── Fitness functions for directed search (§Results / Optimizing) ────────────

def fitness_directed_motion(
    trajectory: list[tuple[float, float]],  # center-of-mass positions over time
) -> float:
    """
    f(θ) = dist(φ(A^0), φ(A^400))
    Maximize Euclidean distance between start and end center-of-mass.
    """
    if len(trajectory) < 2:
        return 0.0
    dx = trajectory[-1][0] - trajectory[0][0]
    dy = trajectory[-1][1] - trajectory[0][1]
    return math.sqrt(dx*dx + dy*dy)

def fitness_angular_motion(
    traj: list[tuple[float, float]],  # center-of-mass positions
) -> float:
    """
    f(θ) = dist(t=0→200) + dist(t=200→400) + angle(leg1, leg2)
    Reward travel AND turning; optimal creature makes a 180° U-turn.
    Angle term set to 0 when either leg is very short (avoids degenerate solutions).
    """
    if len(traj) < 3:
        return 0.0
    mid = len(traj) // 2
    ...
    return 0.0

def center_of_mass(grid: list[list[float]]) -> tuple[float, float]:
    """φ(A^t): mass-weighted centroid of activation grid (used in all fitness fns)."""
    total = mass_x = mass_y = 0.0
    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            total  += val
            mass_x += val * c
            mass_y += val * r
    if total == 0.0:
        return (0.0, 0.0)
    return (mass_x / total, mass_y / total)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_growth_function_range() -> None:
    # G_i maps to [-1, 1]; peak at mu gives G=1, far from mu gives G≈-1
    g = GrowthFunction(mu=0.5, sigma=0.1)
    assert abs(g(0.5) - 1.0) < 1e-6   # at peak: 2·exp(0) - 1 = 1
    assert g(0.0) < 0.0                 # far from peak: value < 0

def test_example_mass_conservation() -> None:
    # FlowLeniaState tracks total mass per channel
    grid = [[[0.5, 0.3], [0.2, 0.0]]]  # 1 channel, 2x2 grid
    state = FlowLeniaState(grid=grid, channels=1)
    total = state.total_mass(0)
    assert abs(total - 1.0) < 1e-9

def test_example_center_of_mass() -> None:
    # uniform 2×2 grid → center of mass at col=0.5, row=0.5
    uniform = [[1.0, 1.0], [1.0, 1.0]]
    cx, cy = center_of_mass(uniform)
    assert abs(cx - 0.5) < 1e-6   # col indices 0,1 equally weighted → mean = 0.5
    assert abs(cy - 0.5) < 1e-6   # row indices 0,1 equally weighted → mean = 0.5

def test_example_kernel_pair_structure() -> None:
    k = LeniaKernel(
        ring_peaks=[0.3, 0.6, 0.9],
        ring_heights=[0.5, 1.0, 0.3],
        ring_widths=[0.05, 0.05, 0.05],
        radius_scale=1.0,
        max_radius=13,
    )
    g = GrowthFunction(mu=0.15, sigma=0.015)
    pair = KernelPair(kernel=k, growth=g, source_channel=0, target_channel=0, weight=1.0)
    assert pair.kernel.num_rings == 3

def test_example_directed_motion_fitness() -> None:
    # creature moves from (0,0) to (10,0) → fitness = 10
    traj = [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]
    assert abs(fitness_directed_motion(traj) - 10.0) < 1e-6

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Sobel filtering for gradient estimation — implementation detail, not contribution
# uncovered: JAX GPU implementation details — platform concern, not conceptual
# uncovered: evolutionary strategy (OpenES / evosax) internals — standard optimizer, not paper's idea
# uncovered: chemotaxis fitness and wall-obstacle channel details — variation on directed-motion pattern
# uncovered: reintegration tracking numerical integration — semi-Lagrangian bookkeeping, not core idea
