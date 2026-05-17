"""
Wang & Wang (2005) — "The Fundamental Cartographical Technology of Ancient China: Forward Intersection"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from typing import NamedTuple


# ── 8-Orientation System ───────────────────────────────────────────────────────

# Ancient Chinese maps used 8 discrete compass directions ("8 orientation system",
# "Ba Fang") rather than continuous angle measurement. This coarse resolution was
# the primary source of positional error for most pre-Kangxi maps. §"Orientation System"

EIGHT_ORIENTATIONS: list[tuple[str, float]] = [
    ("N",  0.0),
    ("NE", 45.0),
    ("E",  90.0),
    ("SE", 135.0),
    ("S",  180.0),
    ("SW", 225.0),
    ("W",  270.0),
    ("NW", 315.0),
]

def quantize_bearing_to_8(bearing_deg: float) -> tuple[str, float]:
    """Snap a true bearing to the nearest of the 8 canonical orientations.

    Models the rounding implicit in ancient geographic descriptions like
    "9 Li southeast of A". The ±22.5° bin around each cardinal/intercardinal
    direction is the angular budget an ancient cartographer implicitly assumed.
    """
    bearing_deg = bearing_deg % 360.0
    min_err = 360.0
    best: tuple[str, float] = ("N", 0.0)
    for name, center in EIGHT_ORIENTATIONS:
        err = abs(((bearing_deg - center) + 180.0) % 360.0 - 180.0)
        if err < min_err:
            min_err = err
            best = (name, center)
    return best


def test_example_8orientation_quantization() -> None:
    # A bearing of 160° is "south" in the 8-orientation model (nearest center: 180°)
    name, center = quantize_bearing_to_8(160.0)
    assert name == "S"

    # A bearing of 50° rounds to NE (center 45°)
    name2, _ = quantize_bearing_to_8(50.0)
    assert name2 == "NE"

    # Demonstrates the core imprecision: two points at 165° and 195° both map to "S"
    # (the S bin runs from 157.5° to 202.5°; bearings within it are indistinguishable)
    assert quantize_bearing_to_8(165.0)[0] == quantize_bearing_to_8(195.0)[0] == "S"


# ── Distance Units: Li and Bu ──────────────────────────────────────────────────

# Ancient Chinese travel distances were recorded in Li and Bu. §"THE RAISING OF THE QUESTION"
# 1 Bu = 6 Chi (roughly 1.4 m by Han standards)
# 1 Li = 300 Bu (roughly 415 m)
# "Yin Qi" — bamboo-strip tape of length 1 Yin (≈ 20 m) used for baseline measurement

BU_PER_LI: int = 300
CHI_PER_BU: int = 6
METERS_PER_CHI: float = 0.231          # approximate Han-Dynasty chi
METERS_PER_BU: float = CHI_PER_BU * METERS_PER_CHI
METERS_PER_LI: float = BU_PER_LI * METERS_PER_BU


def li_to_meters(li: float) -> float:
    return li * METERS_PER_LI


def bu_to_meters(bu: float) -> float:
    return bu * METERS_PER_BU


def test_example_distance_units() -> None:
    # Liu Hui's Hai Dao Suan Jing baseline: 1000 Bu between observation towers
    # 1 Bu = 6 Chi × 0.231 m ≈ 1.386 m, so 1000 Bu ≈ 1386 m
    baseline_m = bu_to_meters(1000)
    assert 1300 < baseline_m < 1500   # roughly 1386 m

    # 1 Li = 300 Bu ≈ 415 m; 9 Li ≈ 3735 m
    assert 3500 < li_to_meters(9) < 4000


# ── Point Positioning via Single Bearing + Distance ───────────────────────────

class Point2D(NamedTuple):
    x: float   # east  (m)
    y: float   # north (m)


def place_point(origin: Point2D, bearing_deg: float, distance_m: float) -> Point2D:
    """Compute the position of a target given bearing and distance from a known point.

    This is the basic 'one-reference' method used before forward intersection was
    understood. Bearing is clockwise from north.
    """
    rad = math.radians(bearing_deg)
    return Point2D(
        x=origin.x + distance_m * math.sin(rad),
        y=origin.y + distance_m * math.cos(rad),
    )


def test_example_single_reference_ambiguity() -> None:
    # Paper's illustrative problem: A and B on an east-west line; C and D each
    # described as "9 Li southeast" of A and B respectively. §"THE RAISING OF THE QUESTION"
    A = Point2D(0.0, 0.0)
    B = Point2D(li_to_meters(10.0), 0.0)   # B is 10 Li east of A
    dist = li_to_meters(9.0)

    # Both C and D are placed at "SE" (135°) from their respective origins
    C = place_point(A, 135.0, dist)
    D = place_point(B, 135.0, dist)

    # C and D are far apart on a modern map, but the 8-orientation model cannot
    # distinguish them — both are simply "southeast, 9 Li" from their anchors.
    separation = math.hypot(C.x - D.x, C.y - D.y)
    assert separation > 1000   # real separation > 1 km
    # Yet an indoor cartographer using only 8-orientation data might conflate them.


# ── Forward Intersection ───────────────────────────────────────────────────────

# "Forward intersection" (前方交会, qian fang jiao hui): given two known station
# points and bearings to an unknown target, solve for the target's position.
# The paper argues this method was implicitly used in ancient China at least by
# the 2nd century B.C., formalized later by Liu Hui. §"THE USE OF FORWARD INTERSECTION"

def forward_intersection(
    station_a: Point2D,
    bearing_a_deg: float,
    station_b: Point2D,
    bearing_b_deg: float,
) -> Point2D | None:
    """Compute the unknown point P from two sighting lines (forward intersection).

    Each sighting line is defined by a station and a bearing to the target.
    Returns None if lines are parallel (no unique solution).

    Intersection angle θ between 45° and 90° gives best precision. §"THE GEOMETRICAL BASIS"
    """
    # Convert bearings to direction vectors
    ra = math.radians(bearing_a_deg)
    rb = math.radians(bearing_b_deg)
    dx_a, dy_a = math.sin(ra), math.cos(ra)
    dx_b, dy_b = math.sin(rb), math.cos(rb)

    # Solve: station_a + t*dir_a == station_b + s*dir_b
    # t*dx_a - s*dx_b = station_b.x - station_a.x
    # t*dy_a - s*dy_b = station_b.y - station_a.y
    det = dx_a * (-dy_b) - (-dx_b) * dy_a
    if abs(det) < 1e-9:
        return None   # lines are parallel

    rhs_x = station_b.x - station_a.x
    rhs_y = station_b.y - station_a.y
    t = (rhs_x * (-dy_b) - (-dx_b) * rhs_y) / det

    return Point2D(
        x=station_a.x + t * dx_a,
        y=station_a.y + t * dy_a,
    )


def intersection_angle(
    station_a: Point2D,
    bearing_a_deg: float,
    station_b: Point2D,
    bearing_b_deg: float,
) -> float:
    """Return the acute angle (°) between the two sighting lines at the target.

    Paper specifies 45°–90° as the optimal range for minimum positional error.
    """
    p = forward_intersection(station_a, bearing_a_deg, station_b, bearing_b_deg)
    if p is None:
        return 0.0
    # Bearing from target back to each station
    da_x = station_a.x - p.x
    da_y = station_a.y - p.y
    db_x = station_b.x - p.x
    db_y = station_b.y - p.y
    cos_theta = (da_x * db_x + da_y * db_y) / (
        math.hypot(da_x, da_y) * math.hypot(db_x, db_y) + 1e-12
    )
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_theta))))


def test_example_forward_intersection() -> None:
    # Two observation towers 1000 Bu apart (Liu Hui's Hai Dao setup).
    # Tower A at origin, tower B due north.
    baseline = bu_to_meters(1000)
    A = Point2D(0.0, 0.0)
    B = Point2D(0.0, baseline)

    # Target island at roughly 500 Bu east and 500 Bu north of A
    target_true = Point2D(bu_to_meters(500), bu_to_meters(500))

    # Compute bearings from each tower to the target
    bearing_from_A = math.degrees(math.atan2(
        target_true.x - A.x, target_true.y - A.y
    )) % 360
    bearing_from_B = math.degrees(math.atan2(
        target_true.x - B.x, target_true.y - B.y
    )) % 360

    result = forward_intersection(A, bearing_from_A, B, bearing_from_B)
    assert result is not None
    assert abs(result.x - target_true.x) < 1.0   # sub-meter accuracy with exact bearings
    assert abs(result.y - target_true.y) < 1.0

    angle = intersection_angle(A, bearing_from_A, B, bearing_from_B)
    assert 45.0 <= angle <= 90.0   # confirms good geometry for this example


def test_example_poor_intersection_angle() -> None:
    # Near-parallel sightlines → large positional uncertainty
    A = Point2D(0.0, 0.0)
    B = Point2D(bu_to_meters(1000), 0.0)

    # Both stations sighting almost due north (2° apart) → intersection far away, angle tiny
    angle = intersection_angle(A, 1.0, B, 359.0)
    assert angle < 10.0   # bad geometry; paper warns deviation increases for small angles


# ── Mawang Dui Map Precision Assessment ───────────────────────────────────────

# The Mawang Dui Map (2nd c. B.C., scale ~1:170,000, area ~10,000 km²) showed
# surprisingly high relative precision for central-region points and some survey
# routes. The paper uses this as evidence that forward intersection was applied.
# §"THE USE OF FORWARD INTERSECTION IN ANCIENT CARTOGRAPHY"

@dataclass
class SurveyRoute:
    """One of the 22 survey lines identified on the Mawang Dui Map."""
    name: str
    length_km: float
    azimuth_deviation_deg: float    # measured vs modern map
    length_deviation_km: float      # measured vs modern map


MAWANG_DUI_ROUTES: list[SurveyRoute] = [
    # The paper specifically cites a 91 km route with zero azimuth deviation
    # and only 2 km length deviation as the most precise.
    SurveyRoute("Route-91km-exemplary", 91.0,  0.0, 2.0),
    # Other routes ranged 38–114 km; deviations were generally small in central region.
    SurveyRoute("Route-38km-typical",   38.0,  3.5, 1.5),
    SurveyRoute("Route-114km-outer",   114.0,  8.0, 6.0),
]


def route_precision_score(route: SurveyRoute) -> float:
    """Composite precision score (lower is better).

    Combines normalized azimuth and length deviations. Not from the paper —
    illustrates how relative precision could be compared across routes.
    """
    azimuth_norm = route.azimuth_deviation_deg / 10.0    # 10° as rough ceiling
    length_norm  = route.length_deviation_km / route.length_km
    return (azimuth_norm + length_norm) / 2.0


def test_example_mawang_dui_precision() -> None:
    scores = [(r.name, route_precision_score(r)) for r in MAWANG_DUI_ROUTES]
    # The 91 km exemplary route should have the best (lowest) score
    best = min(scores, key=lambda t: t[1])
    assert best[0] == "Route-91km-exemplary"


# ── Jiu Yi Shan Triangle Analysis ─────────────────────────────────────────────

# The paper's central case study: Jiu Yi Shan (sacred mountain, south Hunan)
# is represented on the Mawang Dui Map with 7 column marks from the west and
# 9 column marks from the north — interpreted as intersection observation counts
# from two perpendicular orientations. §"THE USE OF FORWARD INTERSECTION"

@dataclass
class TriangleSide:
    length_km: float
    azimuth_deviation_deg: float
    length_deviation_km: float


@dataclass
class IntersectionTriangle:
    """Three-point triangle used to verify forward-intersection accuracy.

    The two base vertices are known control points (river intersections);
    the apex is the candidate peak of Jiu Yi Shan.
    """
    sides: list[TriangleSide] = field(default_factory=list)

    def max_azimuth_deviation(self) -> float:
        return max(s.azimuth_deviation_deg for s in self.sides)

    def max_length_deviation(self) -> float:
        return max(s.length_deviation_km for s in self.sides)


def test_example_jiu_yi_shan_triangle() -> None:
    # Paper reports sides of 26–30 km with deviations "all close to zero"
    triangle = IntersectionTriangle(sides=[
        TriangleSide(26.0, 0.5, 0.2),
        TriangleSide(28.0, 0.3, 0.1),
        TriangleSide(30.0, 0.4, 0.3),
    ])
    # Near-zero deviations support forward-intersection hypothesis over Chong Cha Fa,
    # which would have been impractical across rugged 26–30 km terrain.
    assert triangle.max_azimuth_deviation() < 1.0
    assert triangle.max_length_deviation() < 0.5


# ── Chong Cha Fa vs. Forward Intersection ─────────────────────────────────────

# "Chong Cha Fa" — tower-doubling method: set up observation towers twice, apply
# Gou Gu (Pythagorean) principle. Works for nearby inaccessible points on open
# terrain, but impractical over long distances or complex geomorphology.
# The paper argues Chong Cha Fa cannot explain Mawang Dui precision at 26–30 km
# across mountainous terrain. §"THE USE OF FORWARD INTERSECTION"

def chong_cha_fa_applicable(
    baseline_km: float,
    target_distance_km: float,
    terrain_complexity: str,   # "flat" | "hilly" | "mountainous"
) -> bool:
    """Heuristic for whether Chong Cha Fa is a plausible survey method.

    Direct line-of-sight between towers and target must be achievable.
    Baseline must be a practical fraction of the distance to the target.
    """
    if terrain_complexity == "mountainous":
        return False   # paper's argument: Jiu Yi Shan terrain rules this out
    if baseline_km / target_distance_km < 0.05:
        return False   # baseline too short relative to target distance
    return True


def test_example_chong_cha_fa_limitation() -> None:
    # Jiu Yi Shan: ~30 km sides, mountainous — Chong Cha Fa ruled out
    assert not chong_cha_fa_applicable(1.0, 30.0, "mountainous")

    # Liu Hui's island problem: short distances, flat sea — Chong Cha Fa applicable
    assert chong_cha_fa_applicable(bu_to_meters(1000) / 1000, 5.0, "flat")


# ── Pei Xiu's Six Principles ──────────────────────────────────────────────────

# Pei Xiu (3rd c. A.D.) codified six cartographic parameters. Three of them
# (Gao Xia, Fang Xie, Qu Zhi) describe the transformation of indirect distance
# measurements into horizontal planar distances — the geometric core of
# forward intersection. §"THE GEOMETRICAL BASIS OF THE FORWARD INTERSECTION"

PEI_XIU_PRINCIPLES: dict[str, str] = {
    "Fen Lü":   "fractional graduation — map scale",
    "Zhun Wang": "correct orientation — direction reference",
    "Dao Li":   "route distances — travel measurement",
    "Gao Xia":  "height differences — elevation correction",
    "Fang Xie": "oblique vs straight — slope-to-horizontal correction",
    "Qu Zhi":   "curved vs straight — route-to-straight-line correction",
}

# The paper links Kao Jiao / Jiao He / Can Hu — three indirect survey verbs —
# to "measuring one unknown point from two accessible points", i.e. forward intersection.
PEI_XIU_INTERSECTION_VERBS: dict[str, str] = {
    "Jiao":         "rectification — aligning observed data",
    "Kan (Hu) Jiao": "comparison and rectification — cross-checking two data sets",
    "Kao Jiao":     "verification by intersection — measure unknown from two known points",
    "Jiao He":      "intersection agreement — confirming intersection result",
    "Can Hu":       "cross-reference — multi-orientation observation",
}


def test_example_pei_xiu_principles_coverage() -> None:
    # All six principles must be present; three geometric ones are the key ones
    geometric = {"Gao Xia", "Fang Xie", "Qu Zhi"}
    assert geometric.issubset(PEI_XIU_PRINCIPLES)
    assert len(PEI_XIU_PRINCIPLES) == 6


# ── Shen Kuo's Fei Niao (Flying-Bird) Model ───────────────────────────────────

# Shen Kuo (11th c. A.D.) proposed "Qu Niao Fei Zhi Shu" — the flying-bird
# measurement method — to determine horizontal distance and direct orientation
# by correcting for height, slope, and curvature. The paper re-interprets
# "Hu Tong" and "Bang Yan" as intersection terms. §"THE GEOMETRICAL BASIS"

@dataclass
class FlyingBirdCorrection:
    """Shen Kuo's three-step horizontal-distance correction (Fei Niao model).

    Transforms a route measurement (Qu Zhi) through a sloped terrain (Fang Xie)
    at varying elevation (Gao Xia) into horizontal planar distance.
    """
    route_distance_m: float      # Qu Zhi: actual travel distance
    elevation_change_m: float    # Gao Xia: total height gain/loss
    mean_slope_deg: float        # Fang Xie: average slope angle

    def slope_to_horizontal(self) -> float:
        """Apply Fang Xie correction: slant → horizontal distance."""
        # cos(slope) converts slant distance to horizontal
        return self.route_distance_m * math.cos(math.radians(self.mean_slope_deg))

    def horizontal_distance(self) -> float:
        """Full Fei Niao correction to horizontal planar distance."""
        # Simplified: subtract vertical component via Pythagorean (Gou Gu) reduction
        slant_corrected = self.slope_to_horizontal()
        # Further subtract residual height effect (Gao Xia)
        return math.sqrt(max(0.0, slant_corrected**2 - self.elevation_change_m**2))


def test_example_fei_niao_correction() -> None:
    # A mountain route of 5000 m at 15° mean slope with 800 m total elevation gain
    correction = FlyingBirdCorrection(
        route_distance_m=5000.0,
        elevation_change_m=800.0,
        mean_slope_deg=15.0,
    )
    horiz = correction.horizontal_distance()
    # Must be less than route distance and greater than zero
    assert 0 < horiz < correction.route_distance_m
    # For these values, horizontal distance should be roughly 4700–4800 m
    assert 4500 < horiz < 5000


# ── Gui Yi Instrument (Ancient Plane-Table) ───────────────────────────────────

# Gui Yi: two intersecting rotatable arms; one arm aligns to a reference direction,
# the other serves as alidade for bearing measurement. Predates 3rd c. B.C.
# Analogous to a modern plane-table + alidade, enabling graphic forward intersection.
# §"THE USE OF FORWARD INTERSECTION IN ANCIENT CARTOGRAPHY"

@dataclass
class GuiYiObservation:
    """One sighting from a Gui Yi station.

    The instrument allowed the cartographer to mark bearing lines graphically
    on a sketch; the intersection of two such lines from different stations
    fixed an inaccessible point without trigonometric calculation.
    """
    station: Point2D
    target_name: str
    bearing_deg: float   # measured clockwise from north via the alidade arm

    def bearing_vector(self) -> tuple[float, float]:
        """Unit direction vector (east, north) corresponding to this sighting."""
        rad = math.radians(self.bearing_deg)
        return (math.sin(rad), math.cos(rad))


def graphic_intersection(obs_a: GuiYiObservation, obs_b: GuiYiObservation) -> Point2D | None:
    """Find the intersection of two Gui Yi sighting lines (graphic method).

    Ancient cartographers drew these as physical lines on a surface and read
    off the intersection point — no numeric computation needed.
    """
    p = forward_intersection(
        obs_a.station, obs_a.bearing_deg,
        obs_b.station, obs_b.bearing_deg,
    )
    return p


def test_example_gui_yi_graphic_intersection() -> None:
    # Two Gui Yi stations 5000 m apart on an east-west baseline
    station_west = Point2D(0.0, 0.0)
    station_east = Point2D(5000.0, 0.0)

    # Both observe a distant mountain peak due north of the midpoint
    obs_west = GuiYiObservation(station_west, "peak", 45.0)    # NE from west station
    obs_east = GuiYiObservation(station_east, "peak", 315.0)   # NW from east station

    peak = graphic_intersection(obs_west, obs_east)
    assert peak is not None
    # Peak should be at (2500, 2500) — equidistant north of both stations
    assert abs(peak.x - 2500.0) < 1.0
    assert abs(peak.y - 2500.0) < 1.0


# ── Multi-Orientation Observation as Empirical Forward Intersection ────────────

# The paper documents traveler accounts where the same landmark was observed
# from many angles along a journey — Heng Shan visible 18 times, Huang Niu Shan
# visible continuously for 3 days. This is "empirical forward intersection"
# without formal mathematical framing. §"THE GEOMETRICAL BASIS"

@dataclass
class TravelObservation:
    """One observation of a fixed landmark during travel.

    Ancient travel essays encoded these as "X Li [direction] of [city]"
    entries. Accumulating observations from multiple positions along a route
    provides the same geometric constraint as formal forward intersection.
    """
    observer_position: Point2D
    landmark_name: str
    compass_direction: str   # e.g. "SE" — one of 8 orientations


def count_independent_constraints(
    observations: list[TravelObservation],
) -> int:
    """Count observations from geometrically distinct directions.

    A landmark seen from the same direction twice adds no new constraint.
    Two orthogonal observations (as on the Mawang Dui Map for Jiu Yi Shan)
    provide the minimum for a forward intersection fix.
    """
    unique_directions: set[str] = {obs.compass_direction for obs in observations}
    return len(unique_directions)


def test_example_jiu_yi_shan_observations() -> None:
    # Mawang Dui Map shows 7 marks (west view) and 9 marks (north view) for Jiu Yi Shan.
    # These represent peaks counted from two perpendicular orientations — two independent
    # bearing lines that enable forward intersection. §"THE USE OF FORWARD INTERSECTION"
    observations = [
        TravelObservation(Point2D(-30000, 0),   "JiuYiShan", "E"),   # looking east (from west)
        TravelObservation(Point2D(0, 30000),    "JiuYiShan", "S"),   # looking south (from north)
    ]
    constraints = count_independent_constraints(observations)
    assert constraints == 2   # minimum needed for forward intersection


def test_example_heng_shan_multiple_observations() -> None:
    # Heng Shan visible 18 times (9 facing, 9 away) during a 700 km river journey.
    # Multiple distinct bearing lines overdetermine the mountain's position.
    import random
    random.seed(42)
    observations = [
        TravelObservation(
            Point2D(random.uniform(-350000, 350000), random.uniform(-100000, 100000)),
            "HengShan",
            random.choice([o[0] for o in EIGHT_ORIENTATIONS]),
        )
        for _ in range(18)
    ]
    # With 18 random observations across 8 directions, at least 4 distinct directions
    assert count_independent_constraints(observations) >= 4


# ── Geographical Description Format (8-Orientation + Distance) ────────────────

# The canonical ancient Chinese geographic text format: each entity described by
# its direction and distance from a named reference point, using the 8-orientation
# system. This is the raw data source that cartographers used for indoor map
# compilation. §"THE ORIENTATION SYSTEM IN ANCIENT CHINA"

@dataclass
class GeographicEntry:
    """One entry in the style of Shan Hai Jing or Han Shu Di Li Zhi.

    Format: "TARGET is DISTANCE Li DIRECTION of REFERENCE"
    Example: "Qie Mo is 6820 Li [southeast] of Chang An"
    """
    target: str
    reference: str
    direction: str      # one of 8 orientations
    distance_li: float


def reconstruct_position(
    reference_pos: Point2D,
    entry: GeographicEntry,
) -> Point2D:
    """Place the target on a sketch map from a geographic text entry."""
    bearing = dict(EIGHT_ORIENTATIONS).get(entry.direction, 0.0)
    dist_m = li_to_meters(entry.distance_li)
    return place_point(reference_pos, bearing, dist_m)


def test_example_geographic_description_format() -> None:
    # Han Shu Xi Yu Zhuan entry: Chang An is 6820 Li SE of Qie Mo →
    # equivalently, Qie Mo is 6820 Li NW of Chang An.
    chang_an = Point2D(0.0, 0.0)
    entry = GeographicEntry(
        target="QieMo",
        reference="ChangAn",
        direction="NW",
        distance_li=6820.0,
    )
    qie_mo = reconstruct_position(chang_an, entry)
    # Should be northwest of Chang An
    assert qie_mo.x < chang_an.x   # west
    assert qie_mo.y > chang_an.y   # north


# ── Liu Hui's Survey Method (Hai Dao Suan Jing) ───────────────────────────────

# Liu Hui (3rd c. A.D.) generalized the "repeated tower" method in Hai Dao Suan Jing,
# derived from Jiu Zhang Suan Shu problems. Key principle: for inaccessible targets,
# observe from multiple stations aligned with the target ("San Xiang Zhi" — three
# objects in a line). Uses Gou Gu (Pythagorean) similar-triangle calculation.
# §"THE GEOMETRICAL BASIS OF THE FORWARD INTERSECTION"

def liu_hui_island_height(
    tower_height_bu: float,
    baseline_bu: float,
    front_step_back_bu: float,
    rear_step_back_bu: float,
) -> float:
    """Compute island height from Liu Hui's Hai Dao Suan Jing first problem.

    Two identical towers of height h, separated by baseline D.
    Front tower: step back f Bu from base to sight the island peak at eye level.
    Rear tower:  step back r Bu from base to sight the island peak at eye level.

    Formula (from Liu Hui): H = h * D / (r - f) + h
    where H is the island height above sea level.
    """
    if rear_step_back_bu <= front_step_back_bu:
        raise ValueError("Rear step-back must exceed front step-back")
    return tower_height_bu * baseline_bu / (rear_step_back_bu - front_step_back_bu) + tower_height_bu


def liu_hui_island_distance(
    tower_height_bu: float,
    baseline_bu: float,
    front_step_back_bu: float,
    rear_step_back_bu: float,
) -> float:
    """Compute horizontal distance to the island base (Hai Dao Suan Jing problem 1).

    Formula: dist = front_step_back * baseline / (rear_step_back - front_step_back)
    """
    if rear_step_back_bu <= front_step_back_bu:
        raise ValueError("Rear step-back must exceed front step-back")
    return front_step_back_bu * baseline_bu / (rear_step_back_bu - front_step_back_bu)


def test_example_liu_hui_island() -> None:
    # Classic Hai Dao Suan Jing parameters: towers 30 Bu tall, baseline 1000 Bu
    # Step-back values chosen to give a clean answer.
    h, D = 30.0, 1000.0
    f, r = 123.0, 127.0   # hypothetical step-back values

    height = liu_hui_island_height(h, D, f, r)
    dist   = liu_hui_island_distance(h, D, f, r)

    # Height must exceed tower height (island is taller than the observation towers)
    assert height > h
    # Distance must be positive
    assert dist > 0
    # Verify proportionality: height - h is proportional to baseline / (r - f)
    assert abs((height - h) - h * D / (r - f)) < 1e-6


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Resection method — paper mentions it alongside forward intersection but does not develop it mathematically
# uncovered: 24-orientation system (Shen Kuo's compass) — paper contrasts with 8-orientation but provides no worked examples
# uncovered: Ji Li Hua Fang (square grid method) — mentioned as the dominant mapping technique; no geometric model given
# uncovered: Fen Du Fa (365¼ degree astronomical system) — referenced as contrast to geographic orientation; not developed
# uncovered: Emperor Kangxi / Qianlong national surveys — named as counterexamples using real field survey; no technical detail
# uncovered: Shi Pan instrument (divination board / early compass) — described structurally but not modeled computationally
# uncovered: Gou Gu (Pythagorean theorem) in Liu Hui's proofs — algebraic derivations cited but not reproduced in full
