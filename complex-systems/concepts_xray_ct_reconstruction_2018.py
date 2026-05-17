"""
Pakzad et al. (2018) — "Improved X-ray computed tomography reconstruction of
the largest fragment of the Antikythera Mechanism, an ancient Greek astronomical
calculator"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
import numpy as np

# ── Scan geometry ──────────────────────────────────────────────────────────────
# Fragment A was scanned 6 times; Scan 6 aimed at 54 µm resolution but suffered
# missing projections in the segment Proj0936–Proj0947.

@dataclass
class ScanGeometry:
    """
    Describes one CT scan of a fragment.
    All distance units in micrometres (µm); angles in degrees.
    """
    scan_id:       int
    fragment:      str         # "A", "E", "F", etc.
    voltage_kv:    int         # X-ray tube voltage; higher → more penetration
    voxel_size_um: float       # intended pixel size at centre of rotation
    total_projections: int     # full 360° pass; paper: Scan 6 = 3052 → 2957 usable

    # BladeRunner: source and detector stationary; object rotates (paper §Methods).
    source_fixed: bool = True


SCAN_6 = ScanGeometry(
    scan_id=6, fragment="A",
    voltage_kv=225,             # lower energy → smaller source distance → more magnification
    voxel_size_um=54.2,
    total_projections=3052,     # includes oversampling beyond 360°
)

# 2957 projections span exactly one 360° rotation (paper §"Scan 6").
USABLE_PROJECTIONS = 2957
MISSING_COUNT      = 25        # 25 missing (paper corrects the earlier estimate of 27)
MISSING_LOCATIONS  = 10        # spread across 10 indices between Proj0936 and Proj0947


# ── Projection and sinogram ────────────────────────────────────────────────────

@dataclass
class Projection:
    """
    A single 2-D X-ray image taken at one rotation angle.
    Stored as a TIFF; corrected with dark- and bright-field references (paper §Methods).
    """
    index:   int          # projection number (0-based after renumbering)
    angle:   float        # degrees; evenly spaced ideally
    is_blank: bool = False  # True for interpolated/zero-fill replacements

    def corrected_image(self) -> np.ndarray:
        """Dark/bright-field correction → normalised attenuation values."""
        raise NotImplementedError  # (I - dark) / (bright - dark); stub


def build_sinogram(
    projections: list[Projection], row: int
) -> np.ndarray:
    """
    Stack one horizontal row from every projection into a 2-D sinogram.
    Discontinuities in the sinogram reveal missing projections (paper Fig. 1B, Fig. 2).
    """
    # Shape: (n_projections, detector_width)
    return np.zeros((len(projections), 1))   # stub; real data is huge


# ── Missing-projection detection ───────────────────────────────────────────────

class DetectionMethod(Enum):
    SINOGRAM_STEPS  = "sinogram_discontinuity"   # primary method (paper Fig. 2)
    TIMESTAMP       = "file_timestamp"            # secondary check
    OBJECT_TRACKING = "known_object_tracking"     # Allen key used as fiducial


@dataclass
class MissingProjectionReport:
    """
    Result of the two-step detection process (paper §"Missing projections").

    Step 1: locate step positions from sinogram discontinuities.
    Step 2: count how many projections are absent at each step (visual inspection).
    """
    step_indices:    list[int]   = field(default_factory=list)  # projection indices with gaps
    counts_per_step: list[int]   = field(default_factory=list)  # missing count at each index
    total_missing:   int         = 0

    def total_from_counts(self) -> int:
        return sum(self.counts_per_step)


# Statistical threshold for identifying outlier difference-images (paper §"Missing projections").
BONFERRONI_THRESHOLD_SIGMA = 5.3   # Bonferroni-corrected; significant if pixel fraction > ~3%


def detect_missing_projections(
    projections: list[Projection],
) -> MissingProjectionReport:
    """
    For each adjacent pair, compute pixel-wise difference; flag steps where
    outlier fraction exceeds the Bonferroni threshold (paper Fig. 3).
    """
    report = MissingProjectionReport()
    for i in range(1, len(projections)):
        diff = np.zeros((1,))   # stub: would be actual image difference
        outlier_fraction = float(np.mean(np.abs(diff) > BONFERRONI_THRESHOLD_SIGMA))
        if outlier_fraction > 0.03:   # paper: "most difference images show <3%"
            report.step_indices.append(i)
    return report


# ── Reconstruction: missing-projection correction strategies ───────────────────

class CorrectionStrategy(Enum):
    ZERO_FILL    = "uniform_blank_64000"   # grey value = 64000 (zero-attenuation background)
    INTERPOLATED = "weighted_mean"          # mean of neighbours, weighted by distance


def interpolate_projection(
    before: np.ndarray, after: np.ndarray, weight: float
) -> np.ndarray:
    """
    Weighted mean of neighbouring projections to fill a gap (paper §"Correcting
    image reconstruction").  weight=0 → use 'before'; weight=1 → use 'after'.
    """
    return (1 - weight) * before + weight * after


# ── FDK filtered backprojection ────────────────────────────────────────────────

@dataclass
class FDKReconstruction:
    """
    Feldkamp-Davis-Kress (FDK) cone-beam filtered backprojection algorithm.
    Implemented in Nikon CTPro3D XT5.1.3.1 (paper §Methods).

    Key constraint: assumes evenly-spaced projection angles. When projections
    are missing the angles shift — causing the blurring visible in Fig. 4A.
    """
    projections:    list[Projection]
    voxel_size_um:  float

    def reconstruct(self) -> np.ndarray:
        """
        1. Apply ramp filter in frequency space (removes DC → suppresses brightness drift).
        2. Backproject filtered values through volume for each voxel.
        Output: 3-D float32 volume, up to 32 GB at full resolution (paper §Results).
        """
        raise NotImplementedError  # stub; real implementation is in Nikon's proprietary software


# ── Quality characterisation ───────────────────────────────────────────────────

@dataclass
class ReconstructionQuality:
    """Qualitative assessment of spatial resolution and contrast (paper §Results)."""
    spatial_resolution: str   # "improved" / "degraded" / "baseline"
    contrast:           str
    legibility_gain:    str   # e.g. "character in row 3 now reads as B"
    # paper: "modest improvements in the legibility of the text"


CORRECTED_QUALITY = ReconstructionQuality(
    spatial_resolution="improved",
    contrast="improved",
    legibility_gain="some characters previously ambiguous now legible",
)


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_missing_count() -> None:
    # Paper corrects from 27 (previously published) to 25 missing projections.
    assert MISSING_COUNT == 25
    assert MISSING_COUNT < 27


def test_example_scan6_resolution() -> None:
    # Scan 6 aimed for ~2× finer voxels than other scans.
    other_scans_um = 101.0
    assert SCAN_6.voxel_size_um < other_scans_um / 1.5


def test_example_interpolation_midpoint() -> None:
    # A weight of 0.5 should produce a simple average.
    before = np.array([0.0, 2.0])
    after  = np.array([2.0, 4.0])
    result = interpolate_projection(before, after, weight=0.5)
    expected = np.array([1.0, 3.0])
    assert np.allclose(result, expected)


def test_example_detection_report_total() -> None:
    report = MissingProjectionReport(
        step_indices=[936, 938, 940],
        counts_per_step=[9, 7, 9],
        total_missing=25,
    )
    assert report.total_from_counts() == 25


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: FDK ramp filter mathematics — signal-processing detail; no new domain structure
# uncovered: Avizo / Matlab slice visualisation workflow — software-specific UI; not modeled
# uncovered: quantitative resolution metrics — paper notes they were "unsatisfactory"; skipped
# uncovered: accretion-layer text decipherment examples — epigraphical; no code structure
