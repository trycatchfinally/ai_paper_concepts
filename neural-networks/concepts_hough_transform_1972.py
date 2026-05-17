"""
Duda and Hart (1972) — "Use of the Hough Transformation to Detect Lines and Curves in Pictures"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
import math
import numpy as np
from typing import NamedTuple


# ── Core insight: dual point-line duality ─────────────────────────────────────
# §2 Fundamentals: The paper's main contribution is the *normal parameterization*
# of lines, which avoids the unbounded slope-intercept form used by Hough (1962).
#
# Original Hough used slope-intercept (m, b): slope is unbounded for vertical lines.
# Duda & Hart use (θ, ρ): ρ = x*cos(θ) + y*sin(θ), where θ ∈ [0, π) is the
# angle of the line's *normal* from the origin, and ρ is the signed distance from
# the origin. Both θ and ρ are bounded, enabling a finite accumulator array.

@dataclass(frozen=True)
class NormalLine:
    """
    A line in the picture plane described by normal parameterization (§2).
    Equation: x*cos(theta) + y*sin(theta) = rho.
    theta ∈ [0, π), rho ∈ [-R, R] where R = retina size.
    Unique representation for every line in the plane (§2 Property 2).
    """
    theta: float   # angle of the line's normal; paper restricts to [0, π)
    rho:   float   # algebraic distance from origin to the line


@dataclass(frozen=True)
class PicturePoint:
    """A figure point (x_i, y_i) in the picture plane."""
    x: float
    y: float


# ── Point-to-curve transformation ────────────────────────────────────────────
# §2: A picture point (x_i, y_i) maps to a *sinusoidal curve* in (θ, ρ) space:
#     ρ = x_i * cos(θ) + y_i * sin(θ)
# This is the dual of the original line equation.
#
# Properties (§2):
#   Property 1: A point in the picture plane → a sinusoidal curve in parameter plane.
#   Property 2: A point in the parameter plane → a straight line in the picture plane.
#   Property 3: Colinear picture points → curves through a common point in parameter plane.
#   Property 4: Points on the same curve in parameter plane → lines through same picture point.

def picture_point_to_curve(pt: PicturePoint, theta_values: np.ndarray) -> np.ndarray:
    """
    §2 Eq.(1): Map picture point to its sinusoidal curve in the (θ, ρ) parameter plane.
    rho(theta) = x_i * cos(theta) + y_i * sin(theta)
    Colinear points share a common intersection in this plane (Property 3).
    """
    result: np.ndarray = pt.x * np.cos(theta_values) + pt.y * np.sin(theta_values)
    return result


def find_colinear_point_in_parameter_plane(
    pt1: PicturePoint,
    pt2: PicturePoint,
    theta_values: np.ndarray,
) -> tuple[float, float]:
    """
    Two colinear picture points define curves that intersect at (theta0, rho0)
    in the parameter plane, revealing the line through them (§2 Property 3).
    Stub: returns the theta value of minimum |rho1 - rho2| difference.
    """
    rho1 = picture_point_to_curve(pt1, theta_values)
    rho2 = picture_point_to_curve(pt2, theta_values)
    idx  = int(np.argmin(np.abs(rho1 - rho2)))
    return float(theta_values[idx]), float((rho1[idx] + rho2[idx]) / 2.0)


# ── Projection / histogram interpretation ────────────────────────────────────
# §3 Alternative Interpretation: The ρ value for a given θ is the *projection*
# of point (x_i, y_i) onto the line through the origin with slope angle θ.
# A column in the accumulator is a histogram of these projections; a high count
# in a cell means many points project close together → nearly colinear (Fig. 2).

def projection_of_point(pt: PicturePoint, theta: float) -> float:
    """
    §3: Projection of (x_i, y_i) onto the line through origin at angle theta.
    High coincidence of projections across many points → colinear subset.
    """
    return pt.x * math.cos(theta) + pt.y * math.sin(theta)


# ── Accumulator array ─────────────────────────────────────────────────────────
# §3 Applications: Quantize (θ, ρ) plane into a grid with d1 θ-values and d2 ρ-cells.
# For each picture point, compute d1 ρ values, increment corresponding accumulator cells.
# High accumulator counts reveal colinear subsets; computation grows linearly with n (§3).
#
# Complexity comparison (§3):
#   Exhaustive (all pairs): O(n^2)
#   Hough accumulator:      O(n * d1)  — linear in n, independent of pairs

@dataclass
class AccumulatorArray:
    """
    §3: 2-D array for the quantized Hough transform.
    theta_bins: d1 uniformly spaced θ values in [0, π)
    rho_bins:   d2 ρ cells in [-R, R]
    counts[i][j]: number of figure-point curves passing through (θ_i, ρ_j)
    """
    theta_bins:  np.ndarray   # shape (d1,)
    rho_bins:    np.ndarray   # shape (d2,)
    counts:      np.ndarray   # shape (d1, d2)

    @classmethod
    def create(cls, d1: int, d2: int, R: float) -> "AccumulatorArray":
        """Allocate a fresh accumulator with d1 theta bins and d2 rho bins."""
        return cls(
            theta_bins = np.linspace(0, math.pi, d1, endpoint=False),
            rho_bins   = np.linspace(-R, R, d2),
            counts     = np.zeros((d1, d2), dtype=np.int32),
        )

    def vote(self, pt: PicturePoint) -> None:
        """
        §3: For each θ_i, compute ρ = pt.x*cos(θ_i) + pt.y*sin(θ_i),
        find the nearest ρ bin, and increment that cell.
        After all points vote, cells with count k mean exactly k points are
        colinear (within quantization error) on the line (θ_i, ρ_j).
        """
        for i, theta in enumerate(self.theta_bins):
            rho = projection_of_point(pt, theta)
            j   = int(np.argmin(np.abs(self.rho_bins - rho)))
            self.counts[i, j] += 1

    def peak_lines(self, threshold: int) -> list[NormalLine]:
        """
        §3 Example: find locally maximum cells exceeding threshold.
        Each such cell (θ_i, ρ_j) with count k means k figure points are
        nearly colinear on line NormalLine(theta=θ_i, rho=ρ_j).
        """
        peaks: list[NormalLine] = []
        for i in range(len(self.theta_bins)):
            for j in range(len(self.rho_bins)):
                if self.counts[i, j] >= threshold:
                    peaks.append(NormalLine(theta=self.theta_bins[i],
                                            rho=self.rho_bins[j]))
        return peaks


# ── Computational complexity analysis ────────────────────────────────────────
# §3: Key efficiency argument.

@dataclass(frozen=True)
class ComplexityComparison:
    """
    Exhaustive: n*(n-1)/2 pairs → O(n^2) comparisons.
    Hough (quantized): n * d1 increments → O(n*d1) — linear in n.
    When n >> d1, accumulator approach is clearly preferable.
    Trade-off: finer quantization (larger d1, d2) improves resolution but increases
    compute time and introduces clustering issues (§4).
    """
    n_points:           int     # number of picture points
    d1_theta_bins:      int     # number of θ quantization steps
    d2_rho_bins:        int     # number of ρ quantization cells
    exhaustive_ops:     int     # = n*(n-1)//2
    hough_ops:          int     # = n * d1

    @classmethod
    def compare(cls, n: int, d1: int, d2: int) -> "ComplexityComparison":
        return cls(
            n_points=n,
            d1_theta_bins=d1,
            d2_rho_bins=d2,
            exhaustive_ops=n * (n - 1) // 2,
            hough_ops=n * d1,
        )


# ── Limitations (§4) ──────────────────────────────────────────────────────────
# §4: Paper honestly documents three limitations.
# 1. Results are sensitive to quantization of both θ and ρ.
#    Finer quantization → better resolution but more compute and clustering.
# 2. Method finds colinear points regardless of contiguity; may detect
#    spurious global lines from unrelated scattered points.
# 3. Missing lines: a line may fall between two θ-bins (§4 box example: 2 top edges missed).

@dataclass
class HoughLimitations:
    quantization_sensitivity: str  = "finer bins → better resolution; more computation; clustering"
    contiguity_blind:         str  = "detects global alignment; unrelated scattered points may form false lines"
    missing_lines:            str  = "lines near bin boundaries may be missed; decrease Δθ/Δρ in practice"


# ── Extension to general curves ──────────────────────────────────────────────
# §5: The transform generalises to any parametric family of curves.
# For circles: (x-a)^2 + (y-b)^2 = c^2 → each picture point maps to a cone
# in (a, b, c) 3-D parameter space. d cones intersecting at a point → circle.
# Computation grows exponentially with number of parameters; prefer small parameter count.

@dataclass
class GeneralCurveFamily:
    """
    §5: Abstract description of a parametric curve family for generalised Hough.
    For straight lines: 2 parameters (θ, ρ).
    For circles: 3 parameters (a, b, c) → each point maps to a surface (cone) in R^3.
    Key constraint (§5): small number of parameters is more important than bounded parameters,
    because accumulator size grows exponentially with dimensionality.
    """
    name:          str
    n_params:      int    # number of parameters; drives accumulator dimensionality
    param_bounded: bool   # True if all parameters are naturally bounded (like θ, ρ)
    note:          str


LINE_FAMILY = GeneralCurveFamily(
    name="straight lines", n_params=2, param_bounded=True,
    note="normal parameterization (θ, ρ); avoids unbounded slope of slope-intercept form",
)

CIRCLE_FAMILY = GeneralCurveFamily(
    name="circles", n_params=3, param_bounded=False,
    note="(a, b, c) space; each point maps to right circular cone; 3-D accumulator required",
)


# ── Slope-intercept vs. normal parameterization ───────────────────────────────
# §2 / §5: Hough's original formulation used (m, b) slope-intercept form.
# Problem: slope m is unbounded for vertical lines; entire plane must be used.
# Normal parameterization (θ, ρ) places an invariant measure on the set of all lines —
# the same reason it is useful in integral geometry.

@dataclass(frozen=True)
class ParameterizationComparison:
    name:        str
    formula:     str
    bounded:     bool
    problem:     str


SLOPE_INTERCEPT = ParameterizationComparison(
    name="slope-intercept (Hough 1962)",
    formula="y = m*x + b",
    bounded=False,
    problem="m unbounded for vertical lines; both axes of parameter space must be infinite",
)

NORMAL_PARAM = ParameterizationComparison(
    name="normal parameterization (Duda & Hart 1972)",
    formula="x*cos(theta) + y*sin(theta) = rho",
    bounded=True,
    problem="none; theta ∈ [0,π), rho ∈ [-R, R]; allows finite accumulator array",
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_colinear_points_intersect_in_parameter_plane() -> None:
    # §2 Property 3: Three colinear points on y=2 map to curves that intersect at
    # (theta=π/2, rho=2) in the parameter plane (normal to a horizontal line).
    thetas  = np.linspace(0, math.pi, 360, endpoint=False)
    pts     = [PicturePoint(x=float(x), y=2.0) for x in [0, 1, 2]]
    curves  = [picture_point_to_curve(p, thetas) for p in pts]
    # At theta=π/2 (normal points up), rho = 0*0 + 2*1 = 2 for all three points
    idx_90  = np.argmin(np.abs(thetas - math.pi / 2))
    for c in curves:
        assert abs(c[idx_90] - 2.0) < 0.1


def test_example_accumulator_vote_finds_line() -> None:
    # §3: Five colinear points on the horizontal line y=3 should all vote for theta≈π/2, rho≈3.
    acc = AccumulatorArray.create(d1=18, d2=20, R=10.0)
    colinear_pts = [PicturePoint(x=float(i), y=3.0) for i in range(5)]
    for pt in colinear_pts:
        acc.vote(pt)
    peaks = acc.peak_lines(threshold=4)
    assert len(peaks) >= 1
    # The peak should be near theta=π/2 (≈1.571), rho≈3
    peak_rhos = [abs(p.rho - 3.0) for p in peaks]
    assert min(peak_rhos) < 2.0   # within quantization error


def test_example_complexity_linear_vs_quadratic() -> None:
    # §3: For 100 points with d1=18 theta bins, Hough needs 1800 ops vs. 4950 exhaustive.
    comp = ComplexityComparison.compare(n=100, d1=18, d2=40)
    assert comp.hough_ops < comp.exhaustive_ops


def test_example_projection_interpretation() -> None:
    # §3 Alternative interpretation: ρ = projection of point onto normal direction.
    # For point (3, 4) at theta=0 (normal points right): projection = 3*1 + 4*0 = 3.
    pt = PicturePoint(x=3.0, y=4.0)
    proj = projection_of_point(pt, theta=0.0)
    assert abs(proj - 3.0) < 1e-9


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: integral geometry / invariant measure interpretation — the paper
#            mentions that normal parameterization enables an invariant measure
#            on all straight lines (§5); full integral geometry is mathematical
#            theory not illustrated by Python code
# uncovered: Griffith (1970) projection variant — cited as a related approach
#            (column histograms for long line detection); separate paper
# uncovered: full accumulator table from §4 example — 120×120 TV image;
#            exact 86-cell × 20-bin table reproduced in paper; not reproduced here
#            (numerical data only)
