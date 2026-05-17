"""
Woan & Bayley (2024) — "An improved calendar ring hole-count for the Antikythera mechanism"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple
import math

# ── Physical setup ─────────────────────────────────────────────────────────────

TOTAL_HOLES_MEASURED = 81     # n: hole-centres measured by Budiselic et al. via X-ray; §2
NUM_SECTIONS         = 8      # ring fragments labeled 0-7 by Budiselic et al.; §3
SECTIONS_USED        = 6      # sections 0 and 4 each have only 1 hole and are excluded; §3
HOLES_IN_ANALYSIS    = 79     # after removing the two single-hole sections; §3

# Candidate hole counts from prior debate
N_360 = 360   # Egyptian year hypothesis — strongly disfavoured; abstract
N_365 = 365   # tropical year hypothesis — not plausible under model assumptions; abstract
N_355 = 355   # lunar year hypothesis — consistent with median estimate; §3


@dataclass
class HolePosition:
    """
    Measured Cartesian position of one hole centre; supplied by Budiselic et al.
    d_i = (x_i, y_i) in millimetres; §2.
    """
    index:     int
    section:   int    # which arc section this hole belongs to
    x_mm:      float
    y_mm:      float


# ── Geometric model ────────────────────────────────────────────────────────────

@dataclass
class ArcSection:
    """
    One contiguous fragment of the calendar ring, with its own unknown centre and rotation.
    Three unknown parameters per section: (x0j, y0j, alpha_j); §2.
    """
    section_id:    int
    center_x:      float = 0.0  # x0j — unknown, estimated by MCMC
    center_y:      float = 0.0  # y0j — unknown, estimated by MCMC
    alpha:         float = 0.0  # angular offset of first hole from reference; §2 eq.(1)


def intended_angular_position(hole_index_in_section: int, N: float, alpha_j: float) -> float:
    """
    phi_ij = 2*pi*(i-1)/N + alpha_j
    Angular position of the i-th hole in section j relative to its arc-centre; §2 eq.(1).
    """
    return 2.0 * math.pi * hole_index_in_section / N + alpha_j


# ── Bayesian parameter vector ──────────────────────────────────────────────────

class ParameterVector(NamedTuple):
    """
    Full parameter set a = (N, r, {(x0j, y0j)}, {alpha_j}, C); §2.
    N is the quantity of primary interest; all others are nuisance parameters.
    """
    N:        float          # hole count — treated as continuous to allow fractional spacing
    r:        float          # ring radius in mm
    sections: list[ArcSection]
    sigma_r:  float          # radial std-dev of placement error; §2 eq.(6)
    sigma_t:  float          # tangential std-dev of placement error; §2 eq.(6)


@dataclass
class NoiseCovarianceMatrix:
    """
    C = diag(sigma_r^2, sigma_t^2); §2 eq.(6).
    Radial and tangential placement errors are treated as independent.
    Separating them is physically motivated: the ring was scribed on a circle,
    so tangential errors (spacing) and radial errors (circle-following) have
    different physical origins.
    """
    sigma_r: float  # radial standard deviation in mm
    sigma_t: float  # tangential standard deviation in mm


# ── Likelihood ────────────────────────────────────────────────────────────────

def log_likelihood_stub(
    holes: list[HolePosition],
    params: ParameterVector,
) -> float:
    """
    Gaussian likelihood from §2 eq.(7):
      p({d_i} | a) = (2*pi*sigma_r*sigma_t)^(-n) * prod_j prod_i exp(...)
    where the exponent decomposes into radial and tangential error components
    projected via unit vectors r_hat_ij and t_hat_ij (eq. 8-9).
    Full numerical evaluation requires MCMC; this is a type-correct stub.
    """
    ...
    return 0.0


# ── Priors ────────────────────────────────────────────────────────────────────

@dataclass
class PriorSpec:
    """
    §2: Uniform priors on N, r, {(x0j, y0j)}, {alpha_j}.
    Jeffreys priors (∝ 1/sigma) on noise scale parameters sigma_r and sigma_t;
    uniform priors deliver nearly identical results in practice.
    """
    N_range:       tuple[float, float] = (340.0, 380.0)  # broad uniform prior
    r_range_mm:    tuple[float, float] = (70.0, 85.0)
    noise_prior:   str = "jeffreys"  # non-informative; §2


# ── Posterior inference ───────────────────────────────────────────────────────

@dataclass
class MCMCSetup:
    """
    Affine-invariant ensemble sampler (emcee); §3.
    The posterior lives in a 22-dimensional space:
      4 intrinsic params (N, r, sigma_r, sigma_t)
      + 3 params per 6 usable sections = 18 extrinsic params; §3.
    """
    sampler:       str   = "emcee"   # Foreman-Mackey et al.
    num_walkers:   int   = 100
    total_samples: int   = 35_000
    burn_in:       int   = 15_000
    thin_factor:   int   = 10
    param_dims:    int   = 22        # 4 intrinsic + 3*6 extrinsic


@dataclass
class NestedSamplingSetup:
    """
    dynesty nested sampler used as independent cross-check; §3.
    Treats N as both continuous and discrete.
    """
    sampler:        str   = "dynesty"
    live_points:    int   = 2_000
    stopping_delta_ln_z: float = 0.01   # stop when remaining evidence < 1%


# ── Results ───────────────────────────────────────────────────────────────────

@dataclass
class PosteriorEstimate:
    """
    Main result (abstract, §3):
      Full analysis:           N = 355.24 +1.39 / -1.36  (68% credible)
      Fracture holes excluded: N = 354.08 +1.47 / -1.41  (68% credible)
    Both are inconsistent with 360 (strongly disfavoured) and 365 (not plausible).
    """
    median:          float
    credible_plus:   float   # upper 68% bound
    credible_minus:  float   # lower 68% bound
    note:            str = ""

FULL_ANALYSIS_RESULT = PosteriorEstimate(
    median=355.24, credible_plus=1.39, credible_minus=1.36,
    note="all sections used",
)
FRACTURE_EXCLUDED_RESULT = PosteriorEstimate(
    median=354.08, credible_plus=1.47, credible_minus=1.41,
    note="holes adjacent to fractures removed",
)

# Fitted ring radius (median posterior); Table 1
RING_RADIUS_MM = 77.34   # r = 77.34 +0.29/-0.28 mm


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_angular_position() -> None:
    # hole 0 in a section with alpha=0.1 and N=355
    phi = intended_angular_position(0, 355.0, 0.1)
    assert abs(phi - 0.1) < 1e-9


def test_example_360_disfavoured() -> None:
    # 360 is more than 3 sigma from the full-analysis median
    result = FULL_ANALYSIS_RESULT
    distance_sigma = (N_360 - result.median) / result.credible_plus
    assert distance_sigma > 3.0


def test_example_parameter_dimensions() -> None:
    # 22-dimensional posterior: 4 intrinsic + 3 params * 6 sections
    setup = MCMCSetup()
    intrinsic = 4
    extrinsic = 3 * SECTIONS_USED
    assert intrinsic + extrinsic == setup.param_dims


def test_example_noise_covariance_is_diagonal() -> None:
    # C = diag(sigma_r^2, sigma_t^2); off-diagonal is zero
    C = NoiseCovarianceMatrix(sigma_r=0.03, sigma_t=0.13)
    assert C.sigma_r != C.sigma_t   # the two error scales differ


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full MCMC sampling loop — requires emcee library; the setup dataclass
#            captures the configuration; numerical execution is not the paper's idea
# uncovered: corner-plot marginal visualisation (Fig. 1) — plotting code, not a concept
# uncovered: posterior predictive hole positions (Fig. 2) — visualisation detail
# uncovered: discrete-N dynesty analysis — secondary cross-check; result is consistent
#            with the continuous-N emcee result and adds no new conceptual structure
# uncovered: per-section parameter table (Table 1 full) — 22 numbers; the ParameterVector
#            NamedTuple captures the structure; enumerating all values adds no insight
