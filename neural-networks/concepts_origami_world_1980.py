"""
Kanade (1980) — "A Theory of Origami World"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── Origami world: surfaces vs. solid objects ─────────────────────────────────
# §2 / §3.1: The Huffman-Clowes-Waltz labeling assumes the trihedral world —
# exactly three planes meet at every corner, forming solid polyhedral objects.
# Limitation: a simple box (open-faced cube) or W-folded paper is "impossible"
# in that world because free-standing surfaces have no solid interior.
#
# Origami world replaces solids with *surfaces* as the basic stand-alone units.
# Surfaces can be free-extending (1-surface or 2-surface vertices allowed),
# which enables drawing understanding that the trihedral world cannot handle.

class WorldModel(str, Enum):
    TRIHEDRAL = "trihedral"     # Huffman-Clowes-Waltz; solid objects; 3 planes per corner
    ORIGAMI   = "origami"       # Kanade; surfaces as basic units; free edges allowed


# ── Line labels ───────────────────────────────────────────────────────────────
# §3.1: Each edge in 3-D maps to a line in the 2-D drawing. The label encodes
# the 3-D physical meaning of that edge.

class LineLabel(str, Enum):
    CONVEX     = "+"    # two surfaces meet and form a convexity
    CONCAVE    = "-"    # two surfaces meet and form a concavity
    OCC_RIGHT  = "->"   # occluding boundary; surface to the RIGHT occludes the LEFT
    OCC_LEFT   = "<-"   # occluding boundary; surface to the LEFT occludes the RIGHT


# ── Junction types ────────────────────────────────────────────────────────────
# §3.1 / Fig. 8: Junctions classified by number of lines and geometric shape.
# Names mostly after Guzman (1968) and Waltz (1975).

class JunctionType(str, Enum):
    L     = "L"      # 2 lines; interior angle < 180°
    ARROW = "ARROW"  # 3 lines; one line bisects the angle between the other two
    FORK  = "FORK"   # 3 lines; symmetric 3-way junction
    T     = "T"      # 3 lines; one line terminates at another (T-bar)
    K     = "K"      # 4 lines; one pair of crossing lines with one terminating
    X     = "X"      # 4 lines; two lines cross
    PSI   = "PSI"    # 4 lines; named after the Greek letter
    XK    = "XK"     # 5 lines
    AST   = "AST"    # 6 lines; asterisk-like


# ── Junction dictionary: legal label counts ───────────────────────────────────
# §3.2 / Table 1: The up-to-3-surface restriction (at most 3 planes of different
# orientations meeting at a vertex) constrains which label combinations are legal.
# "Legal" = physically realizable in the Origami world.
# These counts come from exhaustive enumeration (4096 combinations checked per eye position).
#
# The Origami dictionary is strictly richer than the Huffman-Clowes dictionary
# because up-to-3-surface vertices include 1- and 2-surface configurations.

@dataclass(frozen=True)
class JunctionDictionaryEntry:
    """
    §3.2 Table 1: One row of the junction dictionary.
    n_legal_origami: number of legal label combos in Origami world.
    n_legal_trihedral: number of legal label combos in Huffman-Clowes world.
    Note for T junctions: 4 extra labels are added for occlusion cases where the
    upper half-plane is in front and occludes the edge behind (not actual vertices).
    """
    junction_type:      JunctionType
    n_legal_origami:    int   # Origami world label count
    n_legal_trihedral:  int   # Huffman-Clowes world label count (for comparison)


JUNCTION_DICTIONARY: list[JunctionDictionaryEntry] = [
    JunctionDictionaryEntry(JunctionType.L,     n_legal_origami=8,  n_legal_trihedral=4),
    JunctionDictionaryEntry(JunctionType.ARROW, n_legal_origami=15, n_legal_trihedral=3),
    JunctionDictionaryEntry(JunctionType.FORK,  n_legal_origami=9,  n_legal_trihedral=5),
    JunctionDictionaryEntry(JunctionType.T,     n_legal_origami=12, n_legal_trihedral=4),
    JunctionDictionaryEntry(JunctionType.K,     n_legal_origami=19, n_legal_trihedral=0),
    JunctionDictionaryEntry(JunctionType.X,     n_legal_origami=7,  n_legal_trihedral=0),
    JunctionDictionaryEntry(JunctionType.PSI,   n_legal_origami=22, n_legal_trihedral=0),
    JunctionDictionaryEntry(JunctionType.XK,    n_legal_origami=41, n_legal_trihedral=0),
    JunctionDictionaryEntry(JunctionType.AST,   n_legal_origami=16, n_legal_trihedral=0),
]
# Note: K, X, PSI, XK, AST do not appear in the trihedral world at all.
# They arise only when surfaces can be free-standing (Origami world).


# ── Up-to-3-surface vertex ────────────────────────────────────────────────────
# §3.2: Key restriction that keeps the dictionary finite and useful.
# At most 3 surfaces of DIFFERENT orientations meet at any vertex.
# Orientations must be "general" — each has a component perpendicular to the other two.
# This generalizes trihedral (which requires exactly 3) by also allowing 1 or 2 surfaces.

@dataclass(frozen=True)
class VertexType:
    """
    §3.2: Characterizes the vertex by how many distinct surface orientations meet.
    n_surfaces = 1: free edge tip (a single surface edge)
    n_surfaces = 2: fold or crease between two surfaces
    n_surfaces = 3: corner where three surfaces meet (trihedral-equivalent)
    Restriction: no more than 3 allowed in the Origami world.
    """
    n_surfaces: int   # 1, 2, or 3


# ── Global consistency problem ────────────────────────────────────────────────
# §3.3: Local junction filtering is not sufficient. A labeling can be locally
# consistent at every junction but globally impossible because the same region
# appears to be two incompatible surfaces.
#
# Key example (Fig. 12): Region R1 (ABED) and R2 (ACBEFD) are connected at
# two convex edges AD and BE. Every junction A through F has a legal label, but
# the two planar surfaces cannot both be convex from two different edges — one
# would have to bend. The junction dictionary misses this because it only checks
# *local* combinations at each junction independently.

@dataclass
class GlobalConsistencyProblem:
    """
    §3.3: Waltz filtering on junction labels is necessary but not sufficient.
    In the Origami world, weaker vertex restrictions → more anomalous interpretations.
    Need an additional check: are the assigned surface orientations globally consistent?
    """
    local_filter_sufficient: bool = False   # junction filtering alone does not suffice
    global_check_needed:     bool = True    # surface orientation consistency check required


# ── Gradient space ───────────────────────────────────────────────────────────
# §3.3 / §3.3.3: A planar surface -z = ax + by + c is represented by the point
# (a, b) in gradient space (the c offset does not affect orientation).
# All points on a given surface share the same gradient point.
# Two surfaces meeting at a convex (+) edge: their gradient points lie on the
# same side of the gradient-space line dual to the edge direction.
# This gives a geometric handle on global surface orientation consistency.

@dataclass(frozen=True)
class GradientPoint:
    """
    §3.3.3: Represents the orientation of a planar surface -z = ax + by + c.
    (a, b) uniquely identifies the surface tilt; c is the offset.
    Two surfaces with the same gradient point are parallel.
    """
    a: float   # gradient in x direction
    b: float   # gradient in y direction


# ── Spanning angle ─────────────────────────────────────────────────────────────
# §3.3 / §3.5: For each labeled junction, the legal label set constrains
# which gradient space angles are possible for the adjacent surfaces.
# The "spanning angle" S_γ is the arc (set of possible gradient directions)
# for a surface adjacent to a junction path γ.
# Combining spanning angles from multiple paths to the same region:
#   S_γ1 ∩ S_γ2 = the feasible angle range; if empty → interpretation impossible.
#   S_γ1 ∪ S_γ2 = the possible range (used when different paths are alternatives).

@dataclass
class SpanningAngle:
    """
    §3.3 / §3.5: Angular range (in gradient space) over which a surface's
    gradient point may lie, given all label constraints along a path.
    Stored as an interval [lo, hi] in radians; "empty" means no valid orientation.
    """
    lo:    float          # lower bound of feasible angle range (radians)
    hi:    float          # upper bound of feasible angle range (radians)
    empty: bool = False   # True if the intersection reduced to the empty set

    def intersect(self, other: "SpanningAngle") -> "SpanningAngle":
        """Narrow the feasible range: S_γ1 ∩ S_γ2."""
        new_lo = max(self.lo, other.lo)
        new_hi = min(self.hi, other.hi)
        if new_lo > new_hi:
            return SpanningAngle(lo=0.0, hi=0.0, empty=True)
        return SpanningAngle(lo=new_lo, hi=new_hi)

    def union(self, other: "SpanningAngle") -> "SpanningAngle":
        """Widen the feasible range: S_γ1 ∪ S_γ2."""
        return SpanningAngle(lo=min(self.lo, other.lo), hi=max(self.hi, other.hi))


# ── Surface Connection Graph (SCG) ────────────────────────────────────────────
# §3.3 / §3.5: The SCG captures global surface adjacency derived from the
# junction dictionary. Nodes = regions (surfaces); arcs = adjacency established
# by the junction dictionary from a specific junction label combination.
# Filtering on the SCG iteratively tightens spanning angles until stable.

@dataclass
class SCGNode:
    """One region (visible surface) in the line drawing."""
    region_id: int
    gradient:  Optional[GradientPoint] = None   # assigned after filtering


@dataclass
class SCGArc:
    """
    §3.3: An arc in the Surface Connection Graph.
    Links two adjacent regions; carries the gradient-space constraint between them.
    spanning_angle: feasible orientation range for the source region given this arc.
    """
    from_region: int
    to_region:   int
    label:       LineLabel
    spanning:    SpanningAngle


@dataclass
class SurfaceConnectionGraph:
    """
    §3.3 / §3.5: Global surface orientation consistency structure.
    Built from the junction dictionary during the forward labeling pass.
    Used for an iterative filtering pass that narrows spanning angles.
    Interpretation fails if any spanning angle becomes empty.
    """
    nodes: list[SCGNode]
    arcs:  list[SCGArc]

    def is_consistent(self) -> bool:
        """Return True only if no arc has an empty spanning angle."""
        return all(not arc.spanning.empty for arc in self.arcs)


# ── Three-phase labeling procedure ────────────────────────────────────────────
# §3.6: The complete labeling algorithm has three phases.

@dataclass
class LabelingPhase:
    """
    §3.6: One phase of the three-phase Origami labeling procedure.
    Phase 1 — Waltz filtering on junction labels:
      Propagate junction dictionary constraints; eliminate locally inconsistent labels.
    Phase 2 — Tree search + SCG filtering:
      Enumerate consistent labelings; check each with SCG to prune globally invalid ones.
    Phase 3 — Final SCG consistency check:
      Verify remaining interpretations pass the full spanning-angle intersection test.
    """
    phase_number:  int   # 1, 2, or 3
    description:   str
    filter_type:   str   # "junction_dictionary", "scg_spanning_angle", or "full_scg"


LABELING_PROCEDURE: list[LabelingPhase] = [
    LabelingPhase(
        phase_number=1,
        description="Waltz filtering: propagate junction dictionary; remove locally invalid labels",
        filter_type="junction_dictionary",
    ),
    LabelingPhase(
        phase_number=2,
        description="Tree search over remaining label combinations + SCG spanning-angle filtering",
        filter_type="scg_spanning_angle",
    ),
    LabelingPhase(
        phase_number=3,
        description="Final global SCG consistency check; empty spanning angle → reject interpretation",
        filter_type="full_scg",
    ),
]


# ── Augmented junction dictionary ─────────────────────────────────────────────
# §3.4: The junction dictionary is augmented with gradient-space information.
# For each legal junction label, the dictionary also records the allowable
# gradient-space relationships between adjacent surfaces.
# This lets Phase 2 immediately propagate orientation constraints as labels are assigned.

@dataclass
class AugmentedJunctionLabel:
    """
    §3.4: One entry in the augmented junction dictionary.
    Combines a legal label combination with its gradient-space constraint.
    gradient_constraint: human-readable description of the surface orientation rule.
    """
    junction_type:      JunctionType
    labels:             list[LineLabel]       # legal label assignment at this junction
    gradient_constraint: str                  # gradient-space relationship encoded


# ── Trihedral world as a subset ───────────────────────────────────────────────
# §Abstract / §4: The Huffman-Clowes labeling for trihedral solids is a proper
# subset of the Origami labeling. Every labeling valid in the trihedral world is
# also valid in the Origami world, but not vice versa.
# The Origami junction dictionary strictly contains the trihedral one.

@dataclass(frozen=True)
class SubsetRelationship:
    """
    §Abstract: Captures the formal containment of prior labeling schemes.
    """
    superset_world: str = "Origami world (Kanade 1980)"
    subset_world:   str = "Trihedral solid-object world (Huffman-Clowes-Waltz)"
    note: str = "Every trihedral labeling is Origami-legal; many Origami labelings are not trihedral"


WORLD_CONTAINMENT = SubsetRelationship()


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_junction_dictionary_sizes() -> None:
    # §3.2 Table 1: Origami dictionary is always at least as large as trihedral.
    for entry in JUNCTION_DICTIONARY:
        assert entry.n_legal_origami >= entry.n_legal_trihedral


def test_example_origami_only_junctions() -> None:
    # §3.2: K, X, PSI, XK, AST have zero legal trihedral labels — Origami-only types.
    origami_only = {JunctionType.K, JunctionType.X, JunctionType.PSI,
                    JunctionType.XK, JunctionType.AST}
    for entry in JUNCTION_DICTIONARY:
        if entry.junction_type in origami_only:
            assert entry.n_legal_trihedral == 0


def test_example_spanning_angle_intersection() -> None:
    # §3.5: Intersecting two overlapping spanning angles produces a narrower range.
    s1 = SpanningAngle(lo=0.0, hi=1.5)
    s2 = SpanningAngle(lo=1.0, hi=2.0)
    result = s1.intersect(s2)
    assert not result.empty
    assert abs(result.lo - 1.0) < 1e-9
    assert abs(result.hi - 1.5) < 1e-9


def test_example_spanning_angle_empty_on_no_overlap() -> None:
    # §3.5: Non-overlapping spanning angles → empty → interpretation rejected.
    s1 = SpanningAngle(lo=0.0, hi=0.5)
    s2 = SpanningAngle(lo=1.0, hi=2.0)
    result = s1.intersect(s2)
    assert result.empty


def test_example_three_phase_labeling_order() -> None:
    # §3.6: Phase 1 must run before Phase 2 before Phase 3.
    phases = LABELING_PROCEDURE
    assert phases[0].phase_number == 1
    assert phases[1].phase_number == 2
    assert phases[2].phase_number == 3


def test_example_world_containment() -> None:
    # §Abstract: verify the subset relationship is recorded correctly.
    assert "Origami" in WORLD_CONTAINMENT.superset_world
    assert "Huffman" in WORLD_CONTAINMENT.subset_world


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full enumeration of all 4096 vertex configurations — the paper
#            describes the enumeration over 12 quadrant planes (Fig. 9) that
#            produces the junction dictionary; exhaustive but mechanical
# uncovered: orthographic projection formalism (§3.1) — paper assumes orthographic
#            throughout; perspective projection generalization not discussed
# uncovered: Fig. 12 anomaly formal proof — paper shows a specific 2-surface
#            example of globally inconsistent but locally consistent labeling;
#            proving impossibility requires gradient-space geometry
# uncovered: §4 comparison with Guzman, Mackworth, Huffman — detailed historical
#            comparison of prior scene analysis approaches; contextual, not algorithmic
# uncovered: labeling examples §3.7 (box, cube, W-fold, complex figures) —
#            require image data and illustrated junction labels to reproduce
# uncovered: developable surfaces (Huffman paper-surface world) — §2 mentions
#            Huffman's intermediate world between planes and general surfaces;
#            separate line of work not modeled here
