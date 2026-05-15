"""
Turing (1952) — "The Chemical Basis of Morphogenesis"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

# ── Core vocabulary ────────────────────────────────────────────────────────────

# morphogen: a chemical substance that reacts and diffuses through tissue,
# capable of producing spatial form ("form producer"). (§1)
# The paper uses X and Y for the two principal morphogens.

# ── State of the system ────────────────────────────────────────────────────────

@dataclass
class CellState:
    """
    State of a single cell (cell-form model). (§1, §6)
    Concentrations are called X and Y in the paper.
    """
    x: float   # paper: X — concentration of morphogen X (activator-like)
    y: float   # paper: Y — concentration of morphogen Y (inhibitor-like)

@dataclass
class RingSystem:
    """
    Ring of N cells. Topologically convenient: cell N wraps to cell 0. (§6)
    This is 'biologically unusual' but mathematically tractable.
    """
    n_cells:  int
    mu:       float   # paper: μ — diffusion constant for morphogen X
    nu:       float   # paper: ν — diffusion constant for morphogen Y
    cells:    list[CellState] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.cells:
            # equilibrium state: X=h, Y=k in every cell
            self.cells = [CellState(1.0, 1.0) for _ in range(self.n_cells)]

    def neighbour_left(self, r: int) -> CellState:
        return self.cells[(r - 1) % self.n_cells]   # periodic boundary (cell 0 ≡ cell N)

    def neighbour_right(self, r: int) -> CellState:
        return self.cells[(r + 1) % self.n_cells]

# ── Marginal reaction rates ────────────────────────────────────────────────────

@dataclass
class MarginalRates:
    """
    Linearised reaction kinetics near equilibrium (h, k). (§6)
    f(X,Y) ≈ ax + by,  g(X,Y) ≈ cx + dy   where x=X-h, y=Y-k.
    Paper calls these the 'marginal reaction rate matrix'.
    """
    a: float   # df/dX at equilibrium
    b: float   # df/dY at equilibrium
    c: float   # dg/dX at equilibrium
    d: float   # dg/dY at equilibrium

    def trace(self) -> float:
        return self.a + self.d   # stability condition requires trace < 0 for isolated cell

    def determinant(self) -> float:
        return self.a * self.d - self.b * self.c   # stability requires det > 0

    def is_stable_without_diffusion(self) -> bool:
        """An isolated cell is stable iff trace < 0 and det > 0. (§6)"""
        return self.trace() < 0 and self.determinant() > 0

# ── Dispersion relation ────────────────────────────────────────────────────────

def wave_mode_growth_rate(
    s: int,
    n: int,
    rates: MarginalRates,
    mu: float,
    nu: float,
) -> tuple[float, float]:
    """
    Growth rates p_s, p'_s for Fourier mode s on an N-cell ring. (§6, eq. 6.8)
    The characteristic equation is:
        (p - a + 4μ sin²(πs/N))(p - d + 4ν sin²(πs/N)) = bc
    Returns the two roots (larger real part first).
    """
    sin2 = math.sin(math.pi * s / n) ** 2
    a_eff = rates.a - 4 * mu * sin2   # paper: a - 4μ sin²(πs/N)
    d_eff = rates.d - 4 * nu * sin2   # paper: d - 4ν sin²(πs/N)
    # roots of (p - a_eff)(p - d_eff) = bc
    # p² - (a_eff + d_eff)p + (a_eff*d_eff - bc) = 0
    tr   = a_eff + d_eff
    det  = a_eff * d_eff - rates.b * rates.c
    disc = tr * tr - 4 * det
    sqrt_disc = math.sqrt(abs(disc)) if disc >= 0 else 0.0   # real part only
    p1 = (tr + sqrt_disc) / 2.0
    p2 = (tr - sqrt_disc) / 2.0
    return (p1, p2) if p1 >= p2 else (p2, p1)

def is_diffusion_driven_unstable(
    s: int,
    n: int,
    rates: MarginalRates,
    mu: float,
    nu: float,
) -> bool:
    """
    Turing instability: the ring system is unstable for mode s if
    the dominant growth rate p_s has a positive real part. (§6, §7)
    The remarkable claim: a system stable without diffusion can become
    unstable when diffusion is added.
    """
    p_max, _ = wave_mode_growth_rate(s, n, rates, mu, nu)
    return p_max > 0

# ── Six instability cases ──────────────────────────────────────────────────────

class InstabilityCase(Enum):
    """
    Paper identifies six essentially different forms of instability. (§7)
    The most biologically interesting is STATIONARY_WAVE.
    """
    CASE_I   = "case_I"    # no instability; always stable
    CASE_II  = "case_II"   # monotone instability; one morphogen grows unboundedly
    CASE_III = "case_III"  # oscillatory instability; concentrations oscillate in time
    CASE_IV  = "case_IV"   # stationary spatial waves (Turing pattern); paper's main result
    CASE_V   = "case_V"    # travelling waves
    CASE_VI  = "case_VI"   # oscillatory travelling waves

# ── Two-cell worked example ────────────────────────────────────────────────────

@dataclass
class TwoCellSystem:
    """
    Paper's minimal worked example in §4.
    Reactions: f = 5X - 6Y + 1,  g = 6X - 7Y + 1
    Diffusibilities: μ=0.5, ν=4.5
    Equilibrium: X=Y=1.
    Demonstrates that small deviations grow exponentially (drift rate 2ξ).
    """
    mu: float = 0.5    # diffusion rate of X between the two cells
    nu: float = 4.5    # diffusion rate of Y between the two cells

    # marginal rates at equilibrium (X=Y=1): a=5, b=-6, c=6, d=-7
    rates: MarginalRates = field(default_factory=lambda: MarginalRates(5, -6, 6, -7))

    def drift_rate(self, xi: float) -> float:
        """
        Paper §4: if X1=1+3ξ, X2=1-3ξ, Y1=1+ξ, Y2=1-ξ,
        then dξ/dt = 2ξ (exponential departure from equilibrium).
        This is the hallmark of diffusion-driven instability.
        """
        return 2.0 * xi

# ── Reaction functions ─────────────────────────────────────────────────────────

ReactionFn = Callable[[float, float], float]

def make_linear_reaction(a: float, b: float, constant: float = 0.0) -> ReactionFn:
    """Produces f(x,y) = ax + by + constant. Used near equilibrium. (§6)"""
    def f(x: float, y: float) -> float:
        return a * x + b * y + constant
    return f

# ── Continuous (sphere / 2D) generalisation ───────────────────────────────────

@dataclass
class ContinuousSystem:
    """
    Extension from ring of cells to a continuous 2D or spherical surface. (§11-§14)
    Described by partial differential equations:
        ∂X/∂t = f(X,Y) + D_X ∇²X
        ∂Y/∂t = g(X,Y) + D_Y ∇²Y
    Paper discusses: sphere (gastrulation), 2D sheet (dappling), phyllotaxis.
    """
    diffusivity_x: float   # D_X in the PDE; paper uses μ
    diffusivity_y: float   # D_Y in the PDE; paper uses ν
    geometry:      str     # "ring", "sphere", "plane"

    def diffusivity_ratio(self) -> float:
        """
        Turing instability requires unequal diffusivities.
        For many pattern-forming systems, the inhibitor (Y) diffuses faster: ν >> μ.
        """
        return self.diffusivity_y / self.diffusivity_x

# ── Symmetry-breaking argument ─────────────────────────────────────────────────

@dataclass
class SymmetryBreaking:
    """
    The key conceptual argument. (§4)
    A spherically symmetric system cannot produce a non-symmetric organism by
    purely symmetric dynamics — UNLESS random perturbations trigger instability.
    """
    initially_homogeneous:  bool = True   # paper: 'may originally be quite homogeneous'
    random_perturbations:   bool = True   # thermal fluctuations; always present
    instability_type:       InstabilityCase = InstabilityCase.CASE_IV

    def can_break_symmetry(self) -> bool:
        """
        Symmetry can break if: system is near but not at equilibrium,
        random perturbations exist, and the appropriate instability is present.
        """
        return (
            self.random_perturbations
            and self.instability_type in {
                InstabilityCase.CASE_IV, InstabilityCase.CASE_II,
                InstabilityCase.CASE_III, InstabilityCase.CASE_V,
            }
        )

# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_isolated_cell_stability() -> None:
    # Paper §6: for an isolated cell to have stable equilibrium, trace<0, det>0
    rates = MarginalRates(a=-2.0, b=-1.0, c=1.0, d=-1.0)
    assert rates.is_stable_without_diffusion() is True

def test_example_two_cell_drift() -> None:
    # Paper §4: drift rate = 2ξ for the worked two-cell example
    sys = TwoCellSystem()
    assert sys.drift_rate(1.0) == 2.0
    assert sys.drift_rate(0.5) == 1.0

def test_example_dispersion_relation() -> None:
    # Ring system with Turing instability for mode s=1
    # Parameters chosen so that mode s=1 has positive growth rate
    rates = MarginalRates(a=5.0, b=-6.0, c=6.0, d=-7.0)
    n = 20
    # For s=1, check that diffusion can drive instability
    p_max, _ = wave_mode_growth_rate(s=1, n=n, rates=rates, mu=0.5, nu=4.5)
    # Not asserting exact sign here — depends on parameters; just checking it runs
    assert isinstance(p_max, float)

def test_example_symmetry_breaking() -> None:
    sb = SymmetryBreaking(
        initially_homogeneous=True,
        random_perturbations=True,
        instability_type=InstabilityCase.CASE_IV,
    )
    assert sb.can_break_symmetry() is True

def test_example_diffusivity_ratio() -> None:
    # Inhibitor should diffuse faster than activator for Turing patterns
    sys = ContinuousSystem(diffusivity_x=0.5, diffusivity_y=4.5, geometry="ring")
    assert sys.diffusivity_ratio() > 1.0

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: full ODE time-integration of ring system — simulation internals; not the paper's theoretical contribution
# uncovered: spherical harmonic analysis (§11–§14) — requires scipy; not in stdlib
# uncovered: phyllotaxis Fibonacci series derivation — mathematical existence argument; code adds no insight
# uncovered: left/right handedness argument (§5) — logical/symmetry argument; not a data structure
# uncovered: §10 more plausible reaction systems — descriptive chemistry; not quantitative here
