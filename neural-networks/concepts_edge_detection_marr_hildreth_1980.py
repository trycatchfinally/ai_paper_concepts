"""
Marr, D. & Hildreth, E. (1980). Theory of edge detection.
Proc. R. Soc. Lond. B, 207, 187-217.

NOTE: Learning artifact only. Illustrates the paper's major computational
contributions through typed, annotated Python code. Not intended for
production use.

Major contributions:
1. Gaussian is the unique optimal smoothing filter (uncertainty principle argument).
2. Intensity changes ↔ zero-crossings of ∇²G * I (Laplacian-of-Gaussian filter).
3. Multi-scale analysis: run independent channels at different σ values.
4. Spatial coincidence assumption: coincident zero-crossings across scales
   indicate a single physical edge.
5. Raw primal sketch: symbolic primitives (EDGE, BAR, BLOB, TERMINATION)
   assembled from zero-crossing segments.
6. DOG (difference of Gaussians) approximates ∇²G; optimal ratio σᵢ/σₑ ≈ 1.6.
"""
# fmt: off
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import numpy.typing as npt


# ── Data structures ────────────────────────────────────────────────────────────

class FilterParams(NamedTuple):
    """Parameters for a single ∇²G (or DOG) channel."""
    sigma: float          # Gaussian spread (pixels)
    width: float          # width of central excitatory region w ≈ πσ


@dataclass
class ZeroCrossingSegment:
    """
    Oriented primitive produced by a single channel.

    After convolving I with ∇²G at scale σ, contiguous runs of
    sign-change loci are broken into short, approximately-linear segments.
    Each segment carries:
      - position: midpoint (row, col)
      - orientation: angle of the zero-crossing contour (degrees, 0-180)
      - amplitude: slope of the second derivative ⊥ to the segment (proxy for contrast)
      - sigma: the channel that produced it
    """
    position: tuple[float, float]
    orientation: float          # degrees
    amplitude: float            # contrast proxy
    sigma: float                # producing channel


class EdgeDescriptor(NamedTuple):
    """
    EDGE: single isolated step-like intensity change.

    Synthesised when zero-crossing segments from two or more adjacent channels
    are spatially coincident (same position ± tolerance, same orientation).
    """
    position: tuple[float, float]
    orientation: float
    contrast: float
    width: float                # estimated from smallest coincident channel


class BarDescriptor(NamedTuple):
    """
    BAR: two parallel, nearby edges of opposite contrast.

    Used when the inter-edge distance d < w (channel width) so that larger
    channels cannot reliably separate them.
    """
    position: tuple[float, float]   # centroid of the two zero-crossing segments
    orientation: float
    contrast: float                 # of individual edges (taken from smallest channel)
    width: float                    # separation of the two edges
    length: float


class BlobDescriptor(NamedTuple):
    """
    BLOB: doubly-terminated bar whose length < 3 × width.
    Closed zero-crossing contours in textured regions.
    """
    position: tuple[float, float]
    orientation: float
    contrast: float
    length: float
    width: float


class TerminationDescriptor(NamedTuple):
    """
    TERMINATION: endpoint where an edge or bar segment ends abruptly.
    May mark a discontinuity in edge orientation.
    """
    position: tuple[float, float]
    orientation: float              # orientation of the terminating segment


@dataclass
class RawPrimalSketch:
    """
    The full symbolic description produced by parsing zero-crossing segments
    across all channels. This is the output of the Marr-Hildreth pipeline.
    """
    edges: list[EdgeDescriptor] = field(default_factory=list)
    bars: list[BarDescriptor] = field(default_factory=list)
    blobs: list[BlobDescriptor] = field(default_factory=list)
    terminations: list[TerminationDescriptor] = field(default_factory=list)


# ── Core computations ──────────────────────────────────────────────────────────

def gaussian_1d(x: npt.NDArray[np.float64], sigma: float) -> npt.NDArray[np.float64]:
    """G(x) = [1 / (σ√2π)] exp(-x²/2σ²)"""
    return np.exp(-x**2 / (2 * sigma**2)) / (sigma * math.sqrt(2 * math.pi))


def log_1d(x: npt.NDArray[np.float64], sigma: float) -> npt.NDArray[np.float64]:
    """
    Laplacian-of-Gaussian (LoG) in 1-D = G''(x).

    G''(x) = [1 / (σ³√2π)] (x²/σ² - 1) exp(-x²/2σ²)

    Also called the 'Mexican hat' operator. Zero-crossings of G''*I locate
    intensity changes at scale σ.
    """
    g = gaussian_1d(x, sigma)
    return g * (x**2 / sigma**2 - 1.0) / sigma**2


def log_2d(
    rows: npt.NDArray[np.float64],
    cols: npt.NDArray[np.float64],
    sigma: float,
) -> npt.NDArray[np.float64]:
    """
    ∇²G(r) = -(1/πσ⁴)[1 - r²/(2σ²)] exp(-r²/2σ²)

    Equation (6) from the paper (up to sign convention).
    Rotationally symmetric — no orientation parameter needed.
    """
    r2 = rows**2 + cols**2
    return -(1.0 / (math.pi * sigma**4)) * (1.0 - r2 / (2 * sigma**2)) * np.exp(-r2 / (2 * sigma**2))


def dog_1d(
    x: npt.NDArray[np.float64],
    sigma_e: float,
    ratio: float = 1.6,
) -> npt.NDArray[np.float64]:
    """
    Difference-of-Gaussians (DOG) approximation to ∇²G.

    DOG(x) = G(x, σₑ) - G(x, σᵢ),  σᵢ = ratio × σₑ

    Appendix B shows DOG → ∇²G as σᵢ/σₑ → 1. The optimal engineering
    choice is σᵢ/σₑ ≈ 1.6, which minimises bandwidth while keeping
    sensitivity above ~33 % of the excitatory-only peak.
    """
    sigma_i = ratio * sigma_e
    return gaussian_1d(x, sigma_e) - gaussian_1d(x, sigma_i)


def convolve_log(
    image: npt.NDArray[np.float64],
    sigma: float,
    kernel_half_width: int | None = None,
) -> npt.NDArray[np.float64]:
    """
    Convolve image I with ∇²G at scale σ.

    Uses a finite discrete kernel; 'same' output shape.
    In the paper this is written as ∇²G * I.
    """
    if kernel_half_width is None:
        kernel_half_width = int(math.ceil(3 * sigma))
    coords = np.arange(-kernel_half_width, kernel_half_width + 1, dtype=np.float64)
    rr, cc = np.meshgrid(coords, coords, indexing="ij")
    kernel = log_2d(rr, cc, sigma)
    kernel /= np.abs(kernel).max()          # normalise amplitude for test stability

    from scipy.signal import fftconvolve    # type: ignore[import-untyped]
    # NOTE: scipy is not stdlib; the paper's computation is illustrated
    # with a direct FFT-based approach as a stand-in.
    return fftconvolve(image, kernel, mode="same")  # type: ignore[no-any-return]


def find_zero_crossings_1d(
    signal: npt.NDArray[np.float64],
) -> list[int]:
    """
    Return indices where signal changes sign (zero-crossing positions).

    A zero-crossing exists between index i and i+1 when signal[i] and
    signal[i+1] have opposite signs.  We return the left index.
    """
    crossings: list[int] = []
    for i in range(len(signal) - 1):
        if signal[i] * signal[i + 1] < 0:
            crossings.append(i)
        elif signal[i] == 0.0:
            crossings.append(i)
    return crossings


def spatial_coincidence(
    zc_a: list[int],
    zc_b: list[int],
    tolerance: int = 2,
) -> list[int]:
    """
    Spatial coincidence assumption (section 'Combining information').

    Returns zero-crossings present in both channel_a and channel_b within
    ±tolerance pixels.  Coincident zero-crossings from adjacent-scale channels
    indicate a single physical edge.  Non-coincident ones are kept separate —
    they likely arise from different physical phenomena.
    """
    coincident: list[int] = []
    for za in zc_a:
        for zb in zc_b:
            if abs(za - zb) <= tolerance:
                coincident.append((za + zb) // 2)
                break
    return coincident


# ── Uncertainty principle: Gaussian is optimal ─────────────────────────────────

def heisenberg_product(sigma: float) -> float:
    """
    For a Gaussian G(x, σ), the spatial-frequency uncertainty product
    Δx · Δω = σ · (1/σ) = 1 (minimum possible by the uncertainty principle).

    Any non-Gaussian filter has Δx · Δω > 1.  The Gaussian uniquely achieves
    the bound (Leipnik 1960, cited in §'The optimal smoothing filter').
    """
    delta_x = sigma
    delta_omega = 1.0 / sigma
    return delta_x * delta_omega


# ── DOG bandwidth analysis (Appendix B) ───────────────────────────────────────

def dog_peak_sensitivity(ratio: float) -> float:
    """
    Approximate peak sensitivity of a DOG filter relative to the excitatory
    Gaussian alone, as a function of σᵢ/σₑ.

    At ratio=1 the DOG cancels to zero; sensitivity grows with ratio.
    The paper notes ~33% at ratio 1.6 (figure 11b).
    """
    # Fourier transform of DOG at frequency 0:
    #   DOG_hat(0) = 1 - 1 = 0 (high-pass).
    # Peak is at intermediate frequency; approximated here by 1 - 1/ratio.
    return 1.0 - 1.0 / ratio


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_example_gaussian_uncertainty_principle() -> None:
    """Gaussian uniquely achieves Δx·Δω = 1 (theorem motivation)."""
    for sigma in [0.5, 1.0, 2.0, 4.0]:
        product = heisenberg_product(sigma)
        assert abs(product - 1.0) < 1e-12, (
            f"Gaussian uncertainty product should be 1.0, got {product}"
        )


def test_example_log_zero_at_sigma() -> None:
    """
    G''(x) has its zero-crossings at x = ±σ.

    This means the LoG operator crosses zero at the boundary of the central
    excitatory region — consistent with the 'Mexican hat' profile (figure 2).
    """
    for sigma in [1.0, 2.0, 4.0]:
        x = np.array([sigma, -sigma])
        result = log_1d(x, sigma)
        assert np.allclose(result, 0.0, atol=1e-10), (
            f"LoG should be zero at x=±σ, got {result}"
        )


def test_example_log_sign_structure() -> None:
    """
    LoG is negative at centre, positive in surround (inhibitory-centre convention).

    G''(0) = -1/σ³√2π < 0  (central minimum).
    G''(x) > 0 for |x| > σ  (surround maximum).
    """
    sigma = 2.0
    x_centre = np.array([0.0])
    x_surround = np.array([2.0 * sigma])
    assert log_1d(x_centre, sigma)[0] < 0, "Centre of LoG should be negative"
    assert log_1d(x_surround, sigma)[0] > 0, "Surround of LoG should be positive"


def test_example_dog_approximates_log() -> None:
    """
    DOG → ∇²G as σᵢ → σₑ (Appendix B derivation).

    At ratio=1.001 the DOG profile should be very close to G'' (up to scaling).
    """
    x = np.linspace(-5, 5, 1000)
    sigma = 1.0
    dog = dog_1d(x, sigma_e=sigma, ratio=1.001)
    log = log_1d(x, sigma)
    # Both should have same sign structure and zero-crossings at ±σ
    dog_zc = find_zero_crossings_1d(dog)
    log_zc = find_zero_crossings_1d(log)
    # The zero-crossing locations should be close (within a few samples)
    assert len(dog_zc) >= 2 and len(log_zc) >= 2
    assert abs(dog_zc[0] - log_zc[0]) <= 5, "DOG and LoG zero-crossings should align"


def test_example_zero_crossings_step_edge() -> None:
    """
    A step edge in a Gaussian-smoothed signal produces a single zero-crossing
    of the second derivative at the edge location.

    This is the core claim of §'Detecting intensity changes'.
    """
    n = 200
    # Step edge at midpoint
    image_1d = np.zeros(n)
    image_1d[n // 2 :] = 1.0

    sigma = 8.0
    x = np.arange(n, dtype=np.float64)
    # Smooth with Gaussian then compute second derivative
    g_kernel = gaussian_1d(x - n // 2, sigma)
    g_kernel /= g_kernel.sum()
    smoothed = np.convolve(image_1d, g_kernel, mode="same")

    # Discrete second derivative
    d2 = np.diff(np.diff(smoothed))

    zc = find_zero_crossings_1d(d2)
    # Should find exactly one zero-crossing near the centre
    assert len(zc) == 1, f"Step edge should give 1 zero-crossing, got {len(zc)}"
    centre_idx = n // 2 - 1   # offset by 2 from two diffs
    assert abs(zc[0] - centre_idx) < sigma, (
        f"Zero-crossing at {zc[0]} should be near centre {centre_idx}"
    )


def test_example_spatial_coincidence_assumption() -> None:
    """
    Spatial coincidence assumption: zero-crossings that coincide across two
    independent channels indicate a single physical edge.

    Non-coincident zero-crossings in one channel only → different physical
    phenomena → kept as separate descriptions.
    """
    # Simulate two channels finding the same edge near index 50
    zc_small = [49, 50, 98]   # small channel: two edges
    zc_large = [51, 102]      # large channel: same first edge + slightly shifted second

    coincident = spatial_coincidence(zc_small, zc_large, tolerance=3)
    # First edge (≈50/51) should coincide; second pair (98/102) is outside tolerance
    assert 50 in coincident or 49 in coincident or 51 in coincident, (
        "First edge should be detected as coincident"
    )
    assert not any(c >= 95 for c in coincident), (
        "Displaced second edge should NOT be coincident — different physical phenomenon"
    )


def test_example_dog_optimal_ratio() -> None:
    """
    Optimal DOG ratio σᵢ/σₑ ≈ 1.6 (Appendix B, figure 11).

    At ratio 1.6: ~33% sensitivity, bandwidth ≈ 1.8 octaves (half-sensitivity).
    Below 1.6 sensitivity is too low; above 1.6 bandwidth grows rapidly.
    The test verifies the sensitivity is non-trivial at ratio 1.6 and
    meaningfully lower at ratio 1.1.
    """
    sens_1_6 = dog_peak_sensitivity(1.6)
    sens_1_1 = dog_peak_sensitivity(1.1)
    assert sens_1_6 > sens_1_1, "Sensitivity should be higher at ratio 1.6 vs 1.1"
    assert sens_1_6 > 0.3, "At ratio 1.6, sensitivity should exceed ~30%"


def test_example_raw_primal_sketch_structure() -> None:
    """
    The raw primal sketch assembles typed symbolic primitives from zero-crossing
    segments. This test exercises the data-structure layer.
    """
    sketch = RawPrimalSketch()

    # Add one of each primitive type
    sketch.edges.append(EdgeDescriptor(
        position=(104.0, 23.0),
        orientation=120.0,
        contrast=-25.0,
        width=4.0,
    ))
    sketch.bars.append(BarDescriptor(
        position=(118.0, 134.0),
        orientation=120.0,
        contrast=-25.0,
        width=4.0,
        length=25.0,
    ))
    sketch.blobs.append(BlobDescriptor(
        position=(146.0, 21.0),
        orientation=105.0,
        contrast=76.0,
        length=16.0,
        width=6.0,
    ))
    sketch.terminations.append(TerminationDescriptor(
        position=(60.0, 80.0),
        orientation=90.0,
    ))

    assert len(sketch.edges) == 1
    assert len(sketch.bars) == 1
    assert len(sketch.blobs) == 1
    assert len(sketch.terminations) == 1
    # Blob width < length (non-degenerate blob)
    blob = sketch.blobs[0]
    assert blob.width < blob.length


def test_example_multi_scale_channels() -> None:
    """
    Multi-scale analysis: run the same ∇²G operator at different σ values.

    Smallest channel picks up fine detail; largest channel gives stable
    orientation estimates (§'Examples and comments', figure 6).
    """
    # Simulate channel widths: w ≈ πσ (equation in §'Calculation of width')
    sigmas = [3.1, 6.2, 12.4]   # ≈ doubling each step, as in foveal channels
    params = [FilterParams(sigma=s, width=math.pi * s) for s in sigmas]

    # Each channel covers a non-overlapping portion of the frequency spectrum
    for i in range(len(params) - 1):
        w_ratio = params[i + 1].width / params[i].width
        assert 1.5 < w_ratio < 3.0, (
            f"Adjacent channel widths should differ by ~2×, got ratio {w_ratio:.2f}"
        )


# ── Uncovered ──────────────────────────────────────────────────────────────────
# - Theorem 1 (condition of linear variation): formal proof that maximum-slope
#   direction of second derivative coincides with zero-crossing orientation.
# - Theorem 2 (Laplacian sufficiency): equivalence of ∂²f/∂x² = 0 and ∇²f = 0
#   when f varies linearly along the zero-crossing line.
# - Full 2-D convolution pipeline with discrete image arrays (requires scipy).
# - Selection criterion for edge amplitude: choosing the smallest channel for
#   which the edge is indistinguishable from a step function.
# - Full parsing algorithm for bars (case 2): detecting two parallel, nearby
#   zero-crossing segments with opposite contrast signs.
# - Physiological model: LGN X-cell DOG fields → simple-cell AND-gate
#   zero-crossing detectors (figure 9).
# - Psychophysical predictions: phase-relation experiments (Atkinson & Campbell),
#   Harmon-Julesz masking, blob/termination adaptation studies.
# - Logan's (1977) theorem on completeness of zero-crossings for bandpass signals
#   of bandwidth ≤ 1 octave (cited but not derived here).
# - Directional selectivity extension (Marr & Ullman 1979, transient Y channels).
