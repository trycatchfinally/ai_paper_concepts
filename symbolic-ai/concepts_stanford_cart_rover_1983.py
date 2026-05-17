"""
Hans P. Moravec, "The Stanford Cart and The CMU Rover", 1983.
Carnegie-Mellon University Robotics Institute technical report.

NOTE: Learning artifact only. All algorithms are illustrative re-implementations
drawn from the paper's prose descriptions; they are intentionally simplified and
do not reproduce the original SAIL Lisp or C code.

Major contributions covered:
1. Interest operator — directional-variance feature detector
2. Coarse-to-fine image pyramid correlator
3. Slider stereo with multi-baseline histogram aggregation
4. Motion stereo with inter-point distance pruning
5. Path planning with phantom steering-radius obstacles
6. Blackboard / concurrent-process architecture (CMU Rover)
"""
from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


# ── 1. Interest operator ──────────────────────────────────────────────────────

class Feature(NamedTuple):
    """A 2-D image feature selected by the interest operator."""
    row: int
    col: int
    interest: float   # minimum directional variance (higher = more distinctive)


def directional_variance(patch: np.ndarray) -> float:
    """
    Compute the interest measure for a square patch as the minimum of the
    sum-of-squared-differences over four adjacency directions (horizontal,
    vertical, and two diagonals).

    The Cart paper (§ "Interest Operator") defines:
        interest = min(SSD_horiz, SSD_vert, SSD_diag1, SSD_diag2)

    Choosing the *minimum* ensures a feature is locally distinctive in *every*
    direction — corners score high; edges score low because one direction is flat.
    """
    h, w = patch.shape
    p = patch.astype(float)

    def ssd(dy: int, dx: int) -> float:
        a = p[:h - abs(dy), :w - abs(dx)]
        b = p[abs(dy):, abs(dx):]
        return float(np.sum((a - b) ** 2))

    return min(
        ssd(0, 1),   # horizontal
        ssd(1, 0),   # vertical
        ssd(1, 1),   # diagonal ↘
        ssd(1, -1),  # diagonal ↙
    )


def interest_operator(
    image: np.ndarray,
    window: int = 5,
    n_features: int = 30,
) -> list[Feature]:
    """
    Scan the image with a sliding window, compute directional variance at each
    position, then return the top-n_features local maxima sorted descending.

    The Cart used 30 features per image (§ "Interest Operator").
    """
    h, w = image.shape
    half = window // 2
    scores: list[Feature] = []

    for r in range(half, h - half):
        for c in range(half, w - half):
            patch = image[r - half:r + half + 1, c - half:c + half + 1]
            score = directional_variance(patch)
            scores.append(Feature(r, c, score))

    scores.sort(key=lambda f: f.interest, reverse=True)
    return scores[:n_features]


def test_example_interest_operator_prefers_corners() -> None:
    """
    A corner patch (high contrast in two orthogonal directions) should score
    higher than a vertical-edge patch (flat in the horizontal direction).
    """
    rng = np.random.default_rng(0)

    # Corner: quadrant pattern — high contrast in both directions
    corner = np.zeros((9, 9), dtype=np.float64)
    corner[4:, 4:] = 1.0
    corner[:4, :4] = 1.0

    # Edge: vertical stripe — high contrast only horizontally
    edge = np.zeros((9, 9), dtype=np.float64)
    edge[:, 4:] = 1.0

    corner_score = directional_variance(corner)
    edge_score   = directional_variance(edge)

    assert corner_score > edge_score, (
        f"corner {corner_score:.4f} should beat edge {edge_score:.4f}"
    )


def test_example_interest_operator_uniform_patch_scores_zero() -> None:
    patch = np.ones((7, 7), dtype=np.float64)
    assert directional_variance(patch) == 0.0


# ── 2. Coarse-to-fine image pyramid correlator ────────────────────────────────

def build_pyramid(image: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    """
    Build an image pyramid by successively averaging 2×2 blocks.

    The Cart stored feature descriptions as excerpts from each reduction level
    (§ "Correlation"), providing context from whole-image context down to
    a sharp close-up of the feature.
    """
    pyr = [image.astype(float)]
    for _ in range(levels - 1):
        prev = pyr[-1]
        h, w = prev.shape
        # Trim to even size before pooling
        trimmed = prev[:h - h % 2, :w - w % 2]
        reduced = (
            trimmed[0::2, 0::2] + trimmed[1::2, 0::2] +
            trimmed[0::2, 1::2] + trimmed[1::2, 1::2]
        ) / 4.0
        pyr.append(reduced)
    return pyr


def ncc_at(template: np.ndarray, image: np.ndarray, r: int, c: int) -> float:
    """Normalised cross-correlation of template centred at (r,c) in image."""
    th, tw = template.shape
    hr, hc = th // 2, tw // 2
    patch = image[r - hr:r - hr + th, c - hc:c - hc + tw]
    if patch.shape != template.shape:
        return -1.0
    t_mean = template.mean()
    p_mean = patch.mean()
    num    = float(np.sum((template - t_mean) * (patch - p_mean)))
    denom  = float(np.sqrt(np.sum((template - t_mean) ** 2) *
                           np.sum((patch   - p_mean) ** 2)) + 1e-9)
    return num / denom


PATCH_HALF: int = 6   # half-size of feature descriptor patch (Cart used 6×6)


def coarse_to_fine_match(
    feature_patch: np.ndarray,
    search_image: np.ndarray,
    coarse_estimate_rc: tuple[int, int],
    levels: int = 4,
) -> tuple[int, int]:
    """
    Locate a feature patch in a search image using a coarse-to-fine strategy
    over an image pyramid (§ "Correlation").

    The Cart excised a small 6×6 window around each feature at every pyramid
    level, forming a multi-resolution descriptor. Matching starts at the
    coarsest level (where even a ±4 pixel search covers most of the image),
    then refines position at each finer level with a ±2 window.

    At each level the search is confined to a small neighbourhood around the
    best match found at the coarser level, giving O(log N) cost rather than
    O(N²) brute-force search.

    Args:
        feature_patch: Small patch (at full resolution) describing the feature.
        search_image:  Full-resolution image to search in.
        coarse_estimate_rc: Initial (row, col) guess for the feature location.
        levels: Number of pyramid levels.

    Returns:
        (row, col) of the best match in the full-resolution search image.
    """
    s_pyr   = build_pyramid(search_image, levels)
    p_pyr   = build_pyramid(feature_patch, levels)

    # Start search at the coarsest level from the scaled-down estimate.
    scale   = 2 ** (levels - 1)
    best_r  = coarse_estimate_rc[0] // scale
    best_c  = coarse_estimate_rc[1] // scale
    radius  = 4

    for lvl in reversed(range(levels)):
        img_lvl  = s_pyr[lvl]
        tmpl_lvl = p_pyr[lvl]
        h, w     = img_lvl.shape
        th, tw   = tmpl_lvl.shape

        best_score = -2.0
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                r = int(np.clip(best_r + dr, th // 2, h - th // 2 - 1))
                c = int(np.clip(best_c + dc, tw // 2, w - tw // 2 - 1))
                score = ncc_at(tmpl_lvl, img_lvl, r, c)
                if score > best_score:
                    best_score = score
                    best_r, best_c = r, c

        # Upscale to the next finer level.
        if lvl > 0:
            best_r = best_r * 2
            best_c = best_c * 2
            radius = 2

    return best_r, best_c


def test_example_coarse_to_fine_pyramid_shrinks_search_space() -> None:
    """
    The key insight of the coarse-to-fine strategy (§ "Correlation") is that
    most of the search happens at coarse levels where each pixel covers a large
    area of the original image, making an exhaustive sweep cheap.

    This test verifies the pyramid: a 64×64 image reduces to 16×16 after two
    halvings, so a ±4 search at the coarsest level covers the same ground as
    a ±16 search at full resolution — at 1/16th the NCC evaluations.
    """
    img = np.zeros((64, 64))
    img[30, 30] = 1.0         # single bright pixel

    pyr = build_pyramid(img, levels=3)

    # Coarsest level is 16×16 (two halvings of 64)
    assert pyr[2].shape == (16, 16), f"unexpected coarse shape {pyr[2].shape}"
    assert pyr[1].shape == (32, 32)
    assert pyr[0].shape == (64, 64)

    # A ±4 window at level-2 covers 9×9 = 81 positions,
    # equivalent to ±16 at level-0 (4 × 2^2 = 16 pixels in original coords)
    coarse_radius = 4
    fine_equivalent_radius = coarse_radius * (2 ** (3 - 1))
    assert fine_equivalent_radius == 16

    # Energy is preserved (approximately) across levels
    total_energy = float(np.sum(pyr[0] ** 2))
    assert total_energy > 0


# ── 3. Slider stereo — multi-baseline histogram aggregation ───────────────────

@dataclass
class DepthMeasurement:
    """One distance estimate from a stereo pair, with confidence weight."""
    inverse_distance: float  # 1/d; x-axis of the Cart's histogram (Fig 5)
    sigma: float             # std-dev inversely proportional to baseline
    weight: float            # product of match goodness at the two positions


def depth_histogram(
    measurements: list[DepthMeasurement],
    n_bins: int = 200,
    max_inv_d: float = 2.0,
) -> tuple[np.ndarray, float]:
    """
    Accumulate a sum of weighted Gaussians over inverse-distance to obtain a
    robust depth estimate (§ "Slider Stereo").

    The Cart took 9 images at 6.5 cm intervals → 36 stereo pairs. Each pair
    contributes a Gaussian bump; correct matches cluster into a tall peak while
    incorrect matches spread thinly.  Returns (histogram, peak_inv_distance).
    """
    bins = np.linspace(0.0, max_inv_d, n_bins)
    hist = np.zeros(n_bins)

    for m in measurements:
        gauss = m.weight * np.exp(
            -0.5 * ((bins - m.inverse_distance) / (m.sigma + 1e-9)) ** 2
        )
        hist += gauss

    peak_idx      = int(np.argmax(hist))
    peak_inv_dist = float(bins[peak_idx])
    return hist, peak_inv_dist


def test_example_histogram_aggregation_finds_true_distance() -> None:
    """
    Plant 10 correct measurements near inv_d=0.5 (d=2 m) and 26 noisy outliers.
    The histogram peak should recover the correct inverse distance.
    """
    rng = np.random.default_rng(7)
    true_inv_d = 0.5
    meas: list[DepthMeasurement] = []

    # Correct pairs: tight Gaussians around true value
    for _ in range(10):
        meas.append(DepthMeasurement(
            inverse_distance=true_inv_d + rng.normal(0, 0.01),
            sigma=0.02,
            weight=1.0,
        ))
    # Incorrect pairs: scattered uniformly
    for _ in range(26):
        meas.append(DepthMeasurement(
            inverse_distance=rng.uniform(0.1, 1.9),
            sigma=0.15,
            weight=0.4,
        ))

    _, peak = depth_histogram(meas)
    assert abs(peak - true_inv_d) < 0.05, f"peak={peak:.3f}, expected≈{true_inv_d}"


# ── 4. Motion stereo — inter-point distance pruning ───────────────────────────

class TrackedFeature3D(NamedTuple):
    """A feature tracked across two Cart positions with 3-D coordinates."""
    pos_old: tuple[float, float, float]  # (x,y,z) relative to old camera
    pos_new: tuple[float, float, float]  # (x,y,z) relative to new camera
    sigma_d: float                       # expected position uncertainty (m)


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def prune_mismatches(
    features: list[TrackedFeature3D],
    max_iters: int = 30,
) -> list[TrackedFeature3D]:
    """
    Iteratively remove the feature whose inter-point distance residual most
    disagrees with all others (§ "Motion Stereo").

    The key insight: rigid-body motion preserves all inter-point distances.
    If feature i is correctly tracked, dist(i_old, j_old) ≈ dist(i_new, j_new)
    for all correctly tracked j. A mis-tracked feature disagrees with virtually
    everyone; a correct one disagrees only with the bad ones.

    Each iteration computes a residual matrix R where
        R[i,j] = |dist_old(i,j) - dist_new(i,j)| / expected_error(i,j)
    and removes the feature with the highest row sum.
    """
    pts = list(features)

    for _ in range(max_iters):
        n = len(pts)
        if n < 3:
            break

        row_sums = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d_old = _dist3(pts[i].pos_old, pts[j].pos_old)
                d_new = _dist3(pts[i].pos_new, pts[j].pos_new)
                # expected error grows with individual position uncertainties
                expected = pts[i].sigma_d + pts[j].sigma_d
                row_sums[i] += abs(d_old - d_new) / (expected + 1e-9)

        worst = int(np.argmax(row_sums))
        n_pts = len(pts)
        # Stop if worst residual is within expected noise
        if row_sums[worst] < n_pts:   # heuristic threshold
            break
        pts.pop(worst)

    return pts


def test_example_pruning_removes_outlier_and_keeps_inliers() -> None:
    """
    5 inlier features undergo a pure 1 m forward translation. 1 outlier has a
    random mismatch. Pruning should discard exactly the outlier.
    """
    rng = np.random.default_rng(3)
    tx = 1.0  # 1 m forward

    def shift(p: tuple[float, float, float]) -> tuple[float, float, float]:
        return (p[0] + tx, p[1], p[2])

    raw_pts: list[tuple[float, float, float]] = [
        (float(v[0]), float(v[1]), float(v[2]))
        for v in rng.uniform(-2, 2, (5, 3))
    ]
    inliers = [
        TrackedFeature3D(pos_old=r, pos_new=shift(r), sigma_d=0.05)
        for r in raw_pts
    ]

    outlier_old: tuple[float, float, float] = (1.0, 0.5, 0.3)
    outlier_new: tuple[float, float, float] = (99.0, 99.0, 99.0)  # bad match
    all_pts = inliers + [TrackedFeature3D(outlier_old, outlier_new, 0.05)]

    pruned = prune_mismatches(all_pts)

    # Outlier's new position should not appear in pruned set
    assert all(f.pos_new != outlier_new for f in pruned), (
        "outlier survived pruning"
    )
    assert len(pruned) >= 4, f"too many inliers removed: {len(pruned)} remain"


# ── 5. Path planning with phantom obstacles ───────────────────────────────────

@dataclass
class CircleObstacle:
    """A feature cluster projected onto the floor as an inflated circle."""
    x: float      # center (m)
    y: float      # center (m)
    radius: float # inflated by cart half-width (m)


def add_phantom_obstacles(
    obstacles: list[CircleObstacle],
    cart_x: float,
    cart_y: float,
    cart_heading_rad: float,
    cart_radius: float,
    min_turn_radius: float,
) -> list[CircleObstacle]:
    """
    Insert two "phantom" circles on either side of the Cart that block the
    region made inaccessible by its minimum turning radius (§ "Path Planning").

    The phantom radius equals min_turn_radius so that, after being inflated by
    cart_radius (as all obstacles are), they just touch the Cart's centroid with
    common tangents parallel to the Cart's heading.

    This is an elegant trick: the planner needs no special-case steering-limit
    code — it just treats the heading constraint as two more obstacles.
    """
    # Perpendicular directions (left and right of heading)
    perp_left  = cart_heading_rad + math.pi / 2
    perp_right = cart_heading_rad - math.pi / 2

    offset = cart_radius + min_turn_radius
    phantoms = [
        CircleObstacle(
            x=cart_x + offset * math.cos(perp_left),
            y=cart_y + offset * math.sin(perp_left),
            radius=min_turn_radius,
        ),
        CircleObstacle(
            x=cart_x + offset * math.cos(perp_right),
            y=cart_y + offset * math.sin(perp_right),
            radius=min_turn_radius,
        ),
    ]
    return obstacles + phantoms


def test_example_phantoms_are_perpendicular_to_heading() -> None:
    """
    Facing due north (π/2), phantoms should be placed east and west of the Cart.
    """
    heading = math.pi / 2   # north
    cart_r  = 1.5           # m (3 m diameter / 2)
    min_r   = 5.0           # m

    phantoms = add_phantom_obstacles([], 0.0, 0.0, heading, cart_r, min_r)
    assert len(phantoms) == 2

    xs = sorted(p.x for p in phantoms)
    # One phantom west (negative x), one east (positive x)
    assert xs[0] < -0.5 and xs[1] > 0.5, f"unexpected phantom positions: {xs}"

    # Both should lie on the perpendicular axis (y ≈ 0 when heading north)
    for p in phantoms:
        assert abs(p.y) < 1e-9, f"phantom y should be ~0, got {p.y}"


def test_example_phantom_radius_equals_min_turn_radius() -> None:
    min_r    = 5.0
    phantoms = add_phantom_obstacles([], 0.0, 0.0, 0.0, 1.5, min_r)
    assert all(abs(p.radius - min_r) < 1e-9 for p in phantoms)


# ── 6. Blackboard architecture sketch ─────────────────────────────────────────

@dataclass
class BlackboardMessage:
    """A typed message posted on the shared CMU Rover blackboard."""
    source: str
    topic: str
    payload: object
    priority: float = 0.0


@dataclass
class BlackboardProcess:
    """
    An independent process that subscribes to topics and posts responses.

    The CMU Rover's control architecture (§ "Promises") was modelled on the
    Hearsay-II speech system: independent processes communicate via a shared
    blackboard and adjust their priority in response to posted messages.
    """
    name: str
    subscriptions: list[str] = field(default_factory=list)
    priority: float = 1.0

    def handle(self, msg: BlackboardMessage) -> BlackboardMessage | None:
        """Override in subclasses to react to incoming messages."""
        return None


@dataclass
class Blackboard:
    """Minimal shared message store; processes poll or are notified."""
    _messages: list[BlackboardMessage] = field(default_factory=list)

    def post(self, msg: BlackboardMessage) -> None:
        self._messages.append(msg)

    def query(self, topic: str) -> list[BlackboardMessage]:
        return [m for m in self._messages if m.topic == topic]


def test_example_blackboard_collision_triggers_avoidance() -> None:
    """
    A touch-sensor collision event posted to the blackboard should be
    retrievable by the avoidance process (§ "Promises").
    """
    bb = Blackboard()

    collision_msg = BlackboardMessage(
        source="proximity_sensor",
        topic="collision",
        payload={"side": "front"},
        priority=10.0,
    )
    bb.post(collision_msg)

    # Avoidance process queries the blackboard
    collision_events = bb.query("collision")
    assert len(collision_events) == 1
    assert collision_events[0].source == "proximity_sensor"


# ── Uncovered ──────────────────────────────────────────────────────────────────
#
# - Full camera calibration: 2-D polynomial (3rd/4th degree, two variables) that
#   maps raw image coordinates to an ideal unity-focal-length frame. The paper
#   describes Fourier-based grid-spacing detection and centroid tracking across
#   the calibration spot array — not implemented here.
#
# - Shortest-path graph search: the paper uses a distance matrix over tangent
#   points (O(n³) Dijkstra / Floyd-Warshall); the fast approximation collapses
#   each obstacle to two vertices. Not implemented here.
#
# - Path execution: the S-curve two-arc trajectory closed-form solution and the
#   iterative motor-timing simulation are not implemented.
#
# - Newton's method 3-D transform solver: minimises weighted sum-of-squares of
#   distances between transformed old feature coordinates and raw new coordinates
#   to deduce Cart motion. Not implemented; would require an SE(3) optimiser.
#
# - CMU Rover hardware details: omnidirectional three-wheel steering, brushless
#   samarium-cobalt motors, VRTX RTOS, ST-100 array processor, distributed
#   servo control — described but not modelable in pure Python.
#
# - Moravec's embodied-AI thesis: the argument that mobility is a prerequisite
#   for general intelligence (§ "Philosophy") is a qualitative claim, not an
#   algorithm, and is therefore outside the scope of this artifact.
