"""
Chan (2018) — "Lenia - Biology of Artificial Life"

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

# ── CA 5-Tuple Formalism (§Methods/Definitions) ───────────────────────────────

# paper: "a CA is defined by a 5-tuple A = (L, T, S, N, φ)" where:
#   L = lattice (grid)
#   T = timeline
#   S = state set
#   N ⊂ L = neighborhood of the origin
#   φ: S^N → S = local rule

@dataclass
class CADefinition:
    """
    Generic CA 5-tuple.  Lenia and GoL are both instances with different parameters.
    paper §Methods/Definitions: "Mathematically, a CA is defined by a 5-tuple A = (L, T, S, N, φ)"
    """
    dimensions: int          # d in L = R^d (or Z^d for discrete)
    state_min: float         # lower bound of S
    state_max: float         # upper bound of S; for GoL: 1, for Lenia: 1.0
    continuous_space: bool   # True for continuous Lenia (CL), False for discrete (DL)
    continuous_time:  bool   # True for CL
    continuous_state: bool   # True for CL; allows fractional activation levels


# ── Discrete vs. Continuous Lenia (§Methods/Definitions) ──────────────────────

@dataclass
class LeniaResolutions:
    """
    Normalisation parameters for Discrete Lenia (DL).
    paper: "define R, T, P ∈ Z as the space, time and state resolutions,
    and their reciprocals Δx=1/R, Δt=1/T, Δp=1/P as the site distance,
    time step, and state precision"
    """
    R: int   # space resolution; neighborhood radius in grid cells
    T: int   # time resolution; number of sub-steps per unit time
    P: int   # state resolution; number of discrete state levels

    @property
    def dx(self) -> float:
        return 1.0 / self.R   # site distance

    @property
    def dt(self) -> float:
        return 1.0 / self.T   # time step

    @property
    def dp(self) -> float:
        return 1.0 / self.P   # state precision

    @property
    def continuous_limit(self) -> str:
        """paper: "Continuous Lenia (CL) is hypothesized to exist as R,T,P→∞" """
        return "R,T,P → ∞; dx,dt,dp → 0; space=R², time=R, state=[0,1]"


# ── Grid / Configuration (§Methods/Definitions) ───────────────────────────────

# paper: "A^t: L → S is a configuration or pattern … A^t(x) is the state of site x"
# In practice: a 2D numpy array of floats in [0,1].

Grid = np.ndarray   # shape (H, W), dtype float64, values in [0, 1]


def time_evolution(grid: Grid, global_rule: Callable[[Grid], Grid],
                   n_steps: int) -> list[Grid]:
    """
    paper: "Φ^N(A^t) = A^{t+N·Δt}" — N repeated applications of the global rule.
    """
    history = [grid.copy()]
    current = grid
    for _ in range(n_steps):
        current = global_rule(current)
        history.append(current.copy())
    return history


# ── Kernel Construction (§Methods/Definitions/Kernel) ─────────────────────────

@dataclass
class KernelParams:
    """
    Lenia kernel parameters.
    paper §Methods/Kernel: "the kernel K is constructed by kernel core K_C …
    and kernel shell K_S … which determines its overall 'skeleton'"
    """
    beta: list[float]   # kernel peaks β = (β₁,…,β_B), B = rank; shape of radial profile
    alpha: float = 4.0  # sharpness parameter for exponential/polynomial core


def kernel_core_exponential(r: float, alpha: float = 4.0) -> float:
    """
    paper eq. (6a): K_C(r) = exp(α - α/(4r(1-r)))
    Unimodal function with K_C(0) = K_C(1) = 0, K_C(1/2) = 1.
    """
    if r <= 0.0 or r >= 1.0:
        return 0.0
    return float(np.exp(alpha - alpha / (4 * r * (1 - r))))


def kernel_shell(r: float, beta: list[float], alpha: float = 4.0) -> float:
    """
    paper eq. (7): K_S(r; β) = β_{floor(Br)} · K_C(Br mod 1)
    Copies kernel core into B equidistant concentric rings with peak heights β_i.
    """
    B = len(beta)
    ring = int(B * r)
    if ring >= B:
        return 0.0
    fractional = B * r - ring
    return beta[ring] * kernel_core_exponential(fractional, alpha)


def build_kernel_matrix(R: int, beta: list[float], alpha: float = 4.0) -> Grid:
    """
    Build a (2R+1)×(2R+1) kernel matrix K and normalize so K*A ∈ [0,1].
    paper eq. (8): K(n) = K_S(‖n‖₂) / |K_S|
    """
    size = 2 * R + 1
    K = np.zeros((size, size), dtype=float)
    for i in range(size):
        for j in range(size):
            dist = np.sqrt((i - R)**2 + (j - R)**2) / R   # normalized distance
            if dist <= 1.0:
                K[i, j] = kernel_shell(dist, beta, alpha)
    total = K.sum()
    if total > 0:
        K /= total
    return K


# ── Growth Mapping (§Methods/Definitions/Growth Mapping) ──────────────────────

def growth_mapping_exponential(u: float, mu: float, sigma: float) -> float:
    """
    paper eq. (9a): G(u; μ, σ) = 2·exp(-(u-μ)²/(2σ²)) - 1
    Maps potential u ∈ [0,1] to growth ∈ [-1,1].
    G(μ) = 1 (maximum growth at target density μ).
    paper: "μ = growth center, σ = growth width"
    """
    return float(2.0 * np.exp(-(u - mu)**2 / (2 * sigma**2)) - 1.0)


def growth_map_array(U: Grid, mu: float, sigma: float) -> Grid:
    """Vectorized growth mapping applied element-wise to a potential grid."""
    result: Grid = 2.0 * np.exp(-(U - mu)**2 / (2 * sigma**2)) - 1.0
    return result


# ── Lenia Update Rule (§Methods/Definitions/Local Rule) ───────────────────────

def lenia_step(A: Grid, K: Grid, mu: float, sigma: float, dt: float) -> Grid:
    """
    One Lenia time step.

    paper eqs. (4)–(6):
    1. Convolve: U^t = K * A^t  (potential distribution)
    2. Grow:     G^t = G(U^t)   (growth distribution)
    3. Update:   A^{t+Δt} = clip(A^t + Δt · G^t, 0, 1)

    "Convolution theorem" allows FFT-based acceleration (paper §Methods/Computer Implementation).
    """
    # Step 1: potential via FFT convolution (periodic boundary)
    from numpy.fft import fft2, ifft2
    U: Grid = np.real(ifft2(fft2(K, s=A.shape) * fft2(A)))

    # Step 2: growth (element-wise)
    G: Grid = growth_map_array(U, mu, sigma)

    # Step 3: update with clipping
    A_new: Grid = np.clip(A + dt * G, 0.0, 1.0)
    return A_new


# ── GoL as a Special Case of Lenia (§Methods/GoL inside Lenia) ────────────────

@dataclass
class GoLAsLenia:
    """
    paper §Methods/GoL inside Lenia: "GoL can be considered a special case of
    discrete Lenia with R=T=P=1"
    Uses a variant rectangular kernel core and rectangular growth mapping with
    μ=0.35, σ=0.07.
    """
    R: int = 1          # space resolution
    T: int = 1          # time resolution
    P: int = 1          # state resolution
    mu: float = 0.35    # growth center matching GoL birth/survival intervals
    sigma: float = 0.07 # growth width matching GoL intervals


# ── Lenia Parameters and Taxonomy (§Results) ──────────────────────────────────

@dataclass
class LeniaSpecies:
    """
    Lenia supports >400 identified species in 18 families, discovered via
    interactive evolutionary computation.
    paper §Results: species are characterized by (μ, σ, β, R) parameter tuples.
    """
    name: str                  # binomial nomenclature borrowed from biology
    family: str                # taxonomic family (18 families identified)
    mu: float                  # growth center
    sigma: float               # growth width
    beta: list[float]          # kernel peaks
    R: int                     # kernel radius (space resolution)

    @property
    def rule_params(self) -> tuple[float, float, list[float], int]:
        """The 4 mutable rule parameters that define a species."""
        return (self.mu, self.sigma, self.beta, self.R)


# ── Life Properties (§Introduction) ───────────────────────────────────────────

class LifeProperty:
    """
    Properties of life that Lenia reproduces.
    paper §Introduction: "life can be defined as the capabilities of …"
    """
    SELF_ORGANIZING  = "morphogenesis"    # self-organizing (morphogenesis)
    SELF_REGULATING  = "homeostasis"      # self-regulating (homeostasis)
    SELF_DIRECTING   = "motility"         # self-directing (motility)
    SELF_REPLICATING = "reproduction"     # self-replicating (reproduction) — not yet in Lenia
    METABOLISM       = "entropy_reduction"
    DEVELOPMENT      = "growth"
    SENSITIVITY      = "response_to_stimuli"
    ADAPTABILITY     = "response_to_environment"
    EVOLVABILITY     = "mutation_and_selection"

    # paper: "Lenia is able to achieve many of them, except self-replication
    # that is yet to be discovered" (§Introduction)
    ACHIEVED_IN_LENIA = {
        SELF_ORGANIZING, SELF_REGULATING, SELF_DIRECTING,
        METABOLISM, DEVELOPMENT, SENSITIVITY, ADAPTABILITY,
    }


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_kernel_core_shape() -> None:
    # kernel core is 0 at boundaries, peaks near 0.5
    assert kernel_core_exponential(0.0) == 0.0
    assert kernel_core_exponential(1.0) == 0.0
    assert kernel_core_exponential(0.5) > 0.99   # peak ≈ 1

def test_example_kernel_matrix_normalised() -> None:
    # kernel matrix sums to ~1.0 after normalisation
    K = build_kernel_matrix(R=5, beta=[1.0])
    assert abs(K.sum() - 1.0) < 1e-9

def test_example_growth_mapping_peak() -> None:
    # G(μ) = 1 by construction
    mu, sigma = 0.3, 0.05
    assert abs(growth_mapping_exponential(mu, mu, sigma) - 1.0) < 1e-9

def test_example_growth_mapping_range() -> None:
    # growth maps [0,1] into [-1,1]
    for u in [0.0, 0.1, 0.5, 0.9, 1.0]:
        g = growth_mapping_exponential(u, 0.3, 0.05)
        assert -1.0 <= g <= 1.0

def test_example_lenia_step_bounds() -> None:
    # after a step, all values remain in [0, 1]
    K = build_kernel_matrix(R=3, beta=[1.0])
    A = np.random.rand(32, 32)
    A_new = lenia_step(A, K, mu=0.3, sigma=0.05, dt=0.1)
    assert float(A_new.min()) >= 0.0
    assert float(A_new.max()) <= 1.0

def test_example_gol_as_lenia_params() -> None:
    # GoL is R=T=P=1 special case
    gol = GoLAsLenia()
    assert gol.R == gol.T == gol.P == 1

def test_example_resolutions_reciprocals() -> None:
    # dx, dt, dp are reciprocals of R, T, P
    res = LeniaResolutions(R=10, T=5, P=100)
    assert abs(res.dx - 0.1) < 1e-9
    assert abs(res.dt - 0.2) < 1e-9
    assert abs(res.dp - 0.01) < 1e-9

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: species catalogue (400+ named forms) — descriptive taxonomy, not algorithmic
# uncovered: interactive evolutionary computation loop — UI/search procedure, not the CA formalism
# uncovered: mathematical proof of continuum limit for space — cites Pivato (2007); proof is external
# uncovered: multi-channel / multi-kernel extensions — mentioned as future work in paper
# uncovered: morphological structure analysis (allometry, statistics) — observational, not structural
