"""
Machine Perception of Three-Dimensional Solids
Lawrence G. Roberts, 1963
MIT PhD Thesis (Technical Report 315, MIT Lincoln Laboratory)

NOTE: Learning artifact. Illustrates the major conceptual contributions of Roberts'
thesis through typed, runnable Python code. Not a reimplementation of the original
FORTRAN program; all implementations use stdlib + numpy only and are simplified for
clarity. Run with: pytest concepts_machine_perception_3d_solids_1963.py -v
"""
# fmt: off

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


# ── 1. Roberts Cross Edge Operator ──────────────────────────────────────────
#
# Roberts' first contribution was a 2×2 discrete gradient operator for detecting
# edges in digitised images.  The operator approximates the image gradient via
# two diagonal-difference kernels:
#
#   Gx kernel:  [+1  0]       Gy kernel:  [0  +1]
#               [ 0 -1]                   [-1   0]
#
# Gradient magnitude: |G| = sqrt(Gx² + Gy²)  (or |Gx|+|Gy| for speed)
# Design criteria stated by Roberts:
#   1. Edges must be well-localised (minimal smear).
#   2. Background should contribute as little noise as possible.
#   3. Edge intensity should match human perception of contrast.
#
# The 2×2 kernel was chosen for computational economy on 1963 hardware: only
# four pixel reads and two subtractions are needed per output pixel.

ROBERTS_GX: NDArray[np.float64] = np.array([[1.0,  0.0],
                                             [0.0, -1.0]])

ROBERTS_GY: NDArray[np.float64] = np.array([[0.0,  1.0],
                                             [-1.0, 0.0]])


def roberts_cross(image: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return gradient-magnitude image using the Roberts cross operator.

    Parameters
    ----------
    image:
        2-D float array of pixel intensities (any scale).

    Returns
    -------
    Gradient magnitude array, same shape as *image* minus one row/column
    on the bottom/right (valid convolution region).
    """
    h, w = image.shape
    out = np.zeros((h - 1, w - 1), dtype=np.float64)
    for r in range(h - 1):
        for c in range(w - 1):
            patch = image[r:r+2, c:c+2]
            gx = float(np.sum(patch * ROBERTS_GX))
            gy = float(np.sum(patch * ROBERTS_GY))
            out[r, c] = math.sqrt(gx * gx + gy * gy)
    return out


def test_example_roberts_cross_flat_region() -> None:
    """A uniform region produces zero gradient everywhere."""
    image = np.ones((5, 5), dtype=np.float64) * 128.0
    mag = roberts_cross(image)
    assert mag.shape == (4, 4)
    assert np.allclose(mag, 0.0)


def test_example_roberts_cross_step_edge() -> None:
    """A vertical step edge (left=0, right=255) produces high gradient."""
    image = np.zeros((4, 6), dtype=np.float64)
    image[:, 3:] = 255.0
    mag = roberts_cross(image)
    # Columns at the step boundary should have non-zero gradient
    assert np.any(mag[:, 2] > 0)


def test_example_roberts_cross_diagonal_edge() -> None:
    """The operator is maximally sensitive to 45° edges by design."""
    image = np.zeros((4, 4), dtype=np.float64)
    # Anti-diagonal bright strip
    image[0, 3] = 255.0
    image[1, 2] = 255.0
    image[2, 1] = 255.0
    image[3, 0] = 255.0
    mag = roberts_cross(image)
    # Should detect gradient transitions near the diagonal
    assert mag.max() > 0.0


# ── 2. Homogeneous Coordinates and 4×4 Transformation Matrices ──────────────
#
# Roberts systematised the use of 4×4 homogeneous matrices so that rotation,
# translation, scaling, and perspective projection could all be expressed as
# matrix multiplications.  A 3-D point (x, y, z) is embedded as the
# 4-vector (x, y, z, 1); any chain of transforms is a single matrix product.
#
# Standard building blocks:
#   translate(tx, ty, tz)  — 4×4 T with last column [tx, ty, tz, 1]
#   scale(sx, sy, sz)      — diagonal 4×4 S
#   rotate_y(theta)        — rotation about Y axis
#   perspective(d)         — projects onto the plane z=0 with focal length d
#
# This unified representation was essential for the hidden-line step, which
# needed to apply the same transform to every model vertex.

def translate(tx: float, ty: float, tz: float) -> NDArray[np.float64]:
    """4×4 homogeneous translation matrix."""
    m = np.eye(4, dtype=np.float64)
    m[0, 3] = tx
    m[1, 3] = ty
    m[2, 3] = tz
    return m


def scale(sx: float, sy: float, sz: float) -> NDArray[np.float64]:
    """4×4 homogeneous scale matrix."""
    return np.diag([sx, sy, sz, 1.0]).astype(np.float64)


def rotate_y(theta: float) -> NDArray[np.float64]:
    """4×4 homogeneous rotation about the Y axis (theta in radians)."""
    c, s = math.cos(theta), math.sin(theta)
    m = np.eye(4, dtype=np.float64)
    m[0, 0] =  c;  m[0, 2] = s
    m[2, 0] = -s;  m[2, 2] = c
    return m


def perspective_project(
    point_h: NDArray[np.float64],
    focal_length: float,
) -> tuple[float, float]:
    """Project a homogeneous 3-D point onto the 2-D image plane.

    Uses the pinhole model: x' = f*X/Z, y' = f*Y/Z.
    """
    x, y, z, w = point_h
    if w != 1.0:
        x, y, z = x / w, y / w, z / w
    if z == 0.0:
        raise ZeroDivisionError("Point on focal plane (z=0)")
    return (focal_length * x / z, focal_length * y / z)


def apply_transform(
    matrix: NDArray[np.float64],
    point: tuple[float, float, float],
) -> NDArray[np.float64]:
    """Apply a 4×4 homogeneous matrix to a 3-D point."""
    p = np.array([point[0], point[1], point[2], 1.0], dtype=np.float64)
    return matrix @ p


def test_example_homogeneous_translation() -> None:
    """Translation by (1,2,3) moves a point correctly."""
    T = translate(1.0, 2.0, 3.0)
    result = apply_transform(T, (0.0, 0.0, 0.0))
    assert np.allclose(result, [1.0, 2.0, 3.0, 1.0])


def test_example_homogeneous_chain() -> None:
    """Chained scale then translate equals the composed matrix product."""
    S = scale(2.0, 2.0, 2.0)
    T = translate(10.0, 0.0, 0.0)
    # translate(scale(point))
    composed = T @ S
    pt = (1.0, 1.0, 1.0)
    via_chain = apply_transform(composed, pt)
    manually = apply_transform(T, (2.0, 2.0, 2.0))
    assert np.allclose(via_chain, manually)


def test_example_perspective_projection() -> None:
    """A point at (1, 1, 2) with focal length 2 projects to (1, 1) on the image."""
    T = np.eye(4, dtype=np.float64)
    ph = apply_transform(T, (1.0, 1.0, 2.0))
    px, py = perspective_project(ph, focal_length=2.0)
    assert math.isclose(px, 1.0)
    assert math.isclose(py, 1.0)


# ── 3. Polyhedral Scene Model ────────────────────────────────────────────────
#
# Roberts restricted the scene domain to polyhedral solids (bodies bounded by
# planar faces).  Each prototype model is stored as a set of vertices and edges.
# The matcher looks for an affine transformation T that maps a stored model's
# projected edges onto the detected line segments in the image.
#
# Primitive model types in the thesis: cube, wedge, hexagonal prism.
# Any observed solid was assumed to be a transformed instance of one of these.


@dataclass
class PolyhedralModel:
    """A prototype polyhedral solid stored in canonical coordinates."""
    name: str
    vertices: list[tuple[float, float, float]]   # (x, y, z)
    edges: list[tuple[int, int]]                  # index pairs into vertices


def unit_cube() -> PolyhedralModel:
    """Return the canonical unit-cube prototype (8 vertices, 12 edges)."""
    verts: list[tuple[float, float, float]] = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),  # bottom face
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),  # top face
    ]
    edges: list[tuple[int, int]] = [
        (0,1),(1,2),(2,3),(3,0),   # bottom
        (4,5),(5,6),(6,7),(7,4),   # top
        (0,4),(1,5),(2,6),(3,7),   # verticals
    ]
    return PolyhedralModel("cube", verts, edges)


def project_model(
    model: PolyhedralModel,
    transform: NDArray[np.float64],
    focal_length: float,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Project all model edges onto the 2-D image plane.

    Returns a list of (start_2d, end_2d) tuples for each edge.
    """
    projected: dict[int, tuple[float, float]] = {}
    for i, v in enumerate(model.vertices):
        ph = apply_transform(transform, v)
        projected[i] = perspective_project(ph, focal_length)

    result: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for a, b in model.edges:
        result.append((projected[a], projected[b]))
    return result


def test_example_cube_projection_identity() -> None:
    """A cube projected through identity transform has all edges at finite 2-D coords."""
    cube = unit_cube()
    # Place cube 5 units in front of camera
    T = translate(0.0, 0.0, 5.0)
    segs = project_model(cube, T, focal_length=1.0)
    assert len(segs) == 12
    for (x0, y0), (x1, y1) in segs:
        assert math.isfinite(x0) and math.isfinite(y0)
        assert math.isfinite(x1) and math.isfinite(y1)


def test_example_cube_projection_scaled() -> None:
    """Scaling the cube makes projected edges farther apart."""
    cube = unit_cube()
    base = translate(0.0, 0.0, 5.0)
    big  = translate(0.0, 0.0, 5.0) @ scale(3.0, 3.0, 3.0)
    segs_base = project_model(cube, base, focal_length=1.0)
    segs_big  = project_model(cube, big, focal_length=1.0)
    def span(segs: list[tuple[tuple[float,float],tuple[float,float]]]) -> float:
        xs = [p[0] for seg in segs for p in seg]
        return max(xs) - min(xs)
    assert span(segs_big) > span(segs_base)


# ── 4. Image Line Segment Representation ────────────────────────────────────
#
# After edge detection, Roberts grouped edge pixels into straight-line segments
# via a form of line fitting.  Each detected segment is described by its
# endpoints and an approximate gradient direction.


class LineSegment(NamedTuple):
    """A detected 2-D line segment in the image."""
    x0: float
    y0: float
    x1: float
    y1: float
    gradient_angle: float   # radians, approximate edge direction


def segment_length(seg: LineSegment) -> float:
    dx = seg.x1 - seg.x0
    dy = seg.y1 - seg.y0
    return math.sqrt(dx * dx + dy * dy)


def test_example_line_segment_length() -> None:
    seg = LineSegment(0.0, 0.0, 3.0, 4.0, 0.0)
    assert math.isclose(segment_length(seg), 5.0)


# ── 5. Model Matching via Least-Squares Transform Estimation ─────────────────
#
# Roberts' matching strategy:
#   1. Choose a hypothesis: this image region is an instance of prototype P.
#   2. Identify correspondences between image line segments and model edges.
#   3. Solve for the 4×4 transform T (9 degrees of freedom for a rigid solid)
#      that minimises the reprojection error of model edges onto image segments.
#   4. Accept the hypothesis if the residual error is below a threshold.
#
# The solve reduces to a linear system when homogeneous coordinates are used:
# each point correspondence gives two equations (x' = T*X projected, y' = T*X).
# With ≥ 4 correspondences the system is overdetermined and solved by LS.
#
# Below we illustrate the correspondence structure, not the full FORTRAN solver.


@dataclass
class ModelHypothesis:
    """A candidate interpretation: image region ← transformed prototype."""
    prototype: PolyhedralModel
    correspondences: list[tuple[int, LineSegment]]  # (model edge idx, image seg)
    residual: float = 0.0
    accepted: bool = False


def score_hypothesis(
    hyp: ModelHypothesis,
    transform: NDArray[np.float64],
    focal_length: float,
    threshold: float = 5.0,
) -> ModelHypothesis:
    """Evaluate a hypothesis by reprojection error and flag acceptance."""
    segs = project_model(hyp.prototype, transform, focal_length)
    total_err = 0.0
    for model_edge_idx, image_seg in hyp.correspondences:
        mx0, my0 = segs[model_edge_idx][0]
        mx1, my1 = segs[model_edge_idx][1]
        # Midpoint-to-midpoint reprojection error as a simple proxy
        img_mx = (image_seg.x0 + image_seg.x1) / 2
        img_my = (image_seg.y0 + image_seg.y1) / 2
        mod_mx = (mx0 + mx1) / 2
        mod_my = (my0 + my1) / 2
        total_err += math.sqrt((img_mx - mod_mx)**2 + (img_my - mod_my)**2)
    residual = total_err / max(len(hyp.correspondences), 1)
    return ModelHypothesis(
        prototype=hyp.prototype,
        correspondences=hyp.correspondences,
        residual=residual,
        accepted=residual < threshold,
    )


def test_example_hypothesis_accepted_on_perfect_projection() -> None:
    """A hypothesis built from the model's own projection should be accepted."""
    cube = unit_cube()
    T = translate(0.0, 0.0, 5.0)
    segs_2d = project_model(cube, T, focal_length=1.0)
    # Build image segments directly from projected model
    image_segs = [
        LineSegment(a[0], a[1], b[0], b[1], 0.0)
        for a, b in segs_2d
    ]
    correspondences = list(enumerate(image_segs))
    hyp = ModelHypothesis(cube, correspondences)
    scored = score_hypothesis(hyp, T, focal_length=1.0, threshold=1e-9)
    assert scored.accepted
    assert scored.residual < 1e-9


def test_example_hypothesis_rejected_on_wrong_transform() -> None:
    """A wrong transform produces high residual and is rejected."""
    cube = unit_cube()
    T_true  = translate(0.0, 0.0, 5.0)
    T_wrong = translate(3.0, 3.0, 5.0)   # cube way off to the side
    segs_2d = project_model(cube, T_true, focal_length=1.0)
    image_segs = [
        LineSegment(a[0], a[1], b[0], b[1], 0.0)
        for a, b in segs_2d
    ]
    correspondences = list(enumerate(image_segs))
    hyp = ModelHypothesis(cube, correspondences)
    scored = score_hypothesis(hyp, T_wrong, focal_length=1.0, threshold=0.01)
    assert not scored.accepted


# ── 6. Hidden-Line Removal via Back-Face Culling ─────────────────────────────
#
# Roberts' final pipeline stage produced a clean line drawing of the inferred
# 3-D solid by eliminating edges that would be hidden from the viewer.
# His method (the first systematic hidden-line algorithm) tested each face of
# the polyhedron:
#
#   1. Compute the outward face normal N in camera space.
#   2. Compute the view direction V from the face centroid toward the camera.
#   3. If dot(N, V) ≤ 0, the face is back-facing → its edges may be hidden.
#
# This is now called "back-face culling".  Roberts also handled occlusion
# between separate objects using a depth-sort (painter's algorithm precursor).


@dataclass
class Face:
    """A planar face of a polyhedral solid."""
    vertex_indices: list[int]   # ordered CCW when viewed from outside
    edge_indices: list[int]


def face_normal(
    face: Face,
    vertices: list[tuple[float, float, float]],
) -> tuple[float, float, float]:
    """Compute the outward unit normal of a planar face via cross product."""
    v0 = np.array(vertices[face.vertex_indices[0]], dtype=np.float64)
    v1 = np.array(vertices[face.vertex_indices[1]], dtype=np.float64)
    v2 = np.array(vertices[face.vertex_indices[2]], dtype=np.float64)
    edge1 = v1 - v0
    edge2 = v2 - v0
    normal = np.cross(edge1, edge2)
    length = float(np.linalg.norm(normal))
    if length == 0.0:
        return (0.0, 0.0, 0.0)
    n = normal / length
    return (float(n[0]), float(n[1]), float(n[2]))


def is_back_facing(
    face: Face,
    vertices: list[tuple[float, float, float]],
    camera_position: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bool:
    """Return True if the face normal points away from the camera."""
    normal = face_normal(face, vertices)
    centroid = tuple(
        sum(vertices[i][k] for i in face.vertex_indices) / len(face.vertex_indices)
        for k in range(3)
    )
    view = tuple(camera_position[k] - centroid[k] for k in range(3))
    dot = sum(normal[k] * view[k] for k in range(3))
    return dot <= 0.0


def visible_edges(
    model: PolyhedralModel,
    faces: list[Face],
    camera_position: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> list[int]:
    """Return indices of edges belonging to at least one front-facing face."""
    front_facing_edges: set[int] = set()
    for face in faces:
        if not is_back_facing(face, model.vertices, camera_position):
            front_facing_edges.update(face.edge_indices)
    return sorted(front_facing_edges)


def cube_faces() -> list[Face]:
    """Six faces of the unit cube in CCW winding (viewed from outside)."""
    return [
        Face([0,1,2,3], [0,1,2,3]),   # bottom (z=0)
        Face([4,7,6,5], [4,5,6,7]),   # top    (z=1) — reversed for outward normal
        Face([0,4,5,1], [8,4,9,0]),   # front  (y=0)
        Face([2,6,7,3], [1,5,11,2]),  # back   (y=1)
        Face([0,3,7,4], [3,11,7,8]),  # left   (x=0)
        Face([1,5,6,2], [9,6,10,1]),  # right  (x=1)
    ]


def test_example_hidden_line_back_face_culling() -> None:
    """Camera above and to the front should see top, front, and one side face."""
    cube = unit_cube()
    # Translate cube so it sits in positive Z
    cube.vertices = [(x, y, z + 3.0) for x, y, z in cube.vertices]
    faces = cube_faces()
    camera = (0.5, -2.0, 0.0)   # in front of and above
    vis = visible_edges(cube, faces, camera)
    # At least some edges must be visible
    assert len(vis) > 0
    assert len(vis) <= 12  # cannot exceed total edge count


def test_example_hidden_line_all_hidden_behind_camera() -> None:
    """A face whose normal points directly away from the camera is back-facing."""
    cube = unit_cube()
    # Bottom face vertices [0,1,2,3] are at z=0, wound CCW when seen from +Z.
    # Cross product of edge1=(1,0,0) and edge2=(0,1,0) gives normal=(0,0,+1).
    # Camera below the cube (z=-10) means view vector points in -Z → dot < 0 → back-facing.
    bottom = cube_faces()[0]
    assert is_back_facing(bottom, cube.vertices, camera_position=(0.5, 0.5, -10.0))


# ── 7. Full Pipeline Summary ─────────────────────────────────────────────────
#
# Roberts' complete system operated in four stages:
#
#   Stage 1 – Digitisation
#       Analogue photograph → 8-bit grey-level raster image (64×64 in practice).
#
#   Stage 2 – Edge detection
#       Apply Roberts cross operator; threshold gradient magnitude;
#       thin and link edge pixels into straight-line segments.
#
#   Stage 3 – Model matching
#       For each prototype solid, hypothesise a 4×4 transform T that aligns
#       the prototype's projected edges with the detected segments.
#       Solve for T by least squares; accept if residual < threshold.
#
#   Stage 4 – Hidden-line rendering
#       Apply accepted T to the matched prototype; cull back faces;
#       project surviving edges to 2-D; render a clean line drawing.
#
# The pipeline was the first end-to-end system to take a photograph and produce
# a geometric 3-D interpretation — establishing the model-based vision paradigm.


@dataclass
class PipelineResult:
    """Summary record produced by one run of the Roberts pipeline."""
    num_detected_segments: int
    matched_prototype: str | None
    transform: NDArray[np.float64] | None
    residual: float
    visible_edge_count: int
    success: bool


def test_example_pipeline_result_structure() -> None:
    """PipelineResult captures the key outputs of the four-stage process."""
    result = PipelineResult(
        num_detected_segments=8,
        matched_prototype="cube",
        transform=np.eye(4, dtype=np.float64),
        residual=0.03,
        visible_edge_count=9,
        success=True,
    )
    assert result.matched_prototype == "cube"
    assert result.visible_edge_count == 9
    assert result.success


# ── Uncovered ──
#
# The following aspects of the thesis are not illustrated above:
#
# - Actual line-fitting / Hough-like grouping of edge pixels into segments
#   (Roberts used a least-squares line fitter on connected edge chains).
# - The full 9-DOF non-linear least-squares solver for finding T given
#   image-to-model correspondences (Roberts used a linearised iterative scheme).
# - Handling of multiple objects in the same scene (depth-sort / z-buffer
#   precursor for inter-object occlusion).
# - The wedge and hexagonal-prism prototype models beyond the cube.
# - Intensity-based surface-normal estimation (Roberts also derived a
#   photometric shading model, an early precursor to shape-from-shading).
# - The ground-plane constraint used to resolve ambiguous interpretations.
# - Computational performance details (the system ran on an IBM 7094,
#   processing one image in approximately 20–40 minutes).
