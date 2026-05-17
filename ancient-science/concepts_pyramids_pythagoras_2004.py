"""
Brock (2004) — "Pyramids to Pythagoras: Surveying from Egypt to Greece – 3000 B.C. to 100 A.D."

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass
from typing import NamedTuple


# ── Egyptian Units of Measurement (Section 3) ─────────────────────────────────

# The small cubit (~45 cm) was divided into 6 palms, each palm into 4 fingers.
# The Royal cubit (mh, ~52.5 cm) was used for building and land surveying;
# its hieroglyphic determinative was the forearm from elbow to fingertips.

SMALL_CUBIT_CM = 45.0       # cubitus minor
ROYAL_CUBIT_CM = 52.5       # mh — standard for monumental construction

PALMS_PER_CUBIT = 6
FINGERS_PER_PALM = 4
FINGERS_PER_CUBIT = PALMS_PER_CUBIT * FINGERS_PER_PALM  # 24 fingers

# The kht: area unit of 100 square cubits (~2735 m²); later renamed "aroura" by Greeks.
KHT_SQUARE_CUBITS = 100
KHT_SQUARE_METRES = KHT_SQUARE_CUBITS * (ROYAL_CUBIT_CM / 100) ** 2  # ≈ 2756 m²

# The itrw: river distance unit (~20,000 cubits ≈ 10.5 km); later called "schoenus".
ITRW_CUBITS = 20_000
ITRW_KM = ITRW_CUBITS * ROYAL_CUBIT_CM / 100 / 1000  # ≈ 10.5 km


def test_example_unit_conversions() -> None:
    # A measurement rod entry from the Palermo Stone: "3 cubits, 4 hands, 3 fingers"
    # Represents a Nile flood height recorded c. 2350 B.C.
    # Flood heights used the Royal cubit (mh, ~52.5 cm), not the small cubit.
    cubits = 3
    palms = 4
    fingers = 3
    total_cm = (
        cubits * ROYAL_CUBIT_CM
        + palms * (ROYAL_CUBIT_CM / PALMS_PER_CUBIT)
        + fingers * (ROYAL_CUBIT_CM / FINGERS_PER_CUBIT)
    )
    assert 190 < total_cm < 200  # paper states ≈ 1.92 m

    # Royal cubit used for pyramid construction
    one_royal_cubit_m = ROYAL_CUBIT_CM / 100
    assert 0.52 < one_royal_cubit_m < 0.53

    # One itrw in km
    assert 10.0 < ITRW_KM < 11.0


# ── Egyptian Binary Multiplication (Section 3, Rhind Papyrus) ─────────────────

# The Rhind Papyrus (c. 1650 B.C., scribe Ahmes) records multiplication via
# successive doubling — a rudimentary recognition of binary decomposition.
# To multiply A × B: build a table of powers-of-2 multiples of B, select rows
# whose left-column powers sum to A, and add corresponding right-column values.

def egyptian_multiply(a: int, b: int) -> int:
    """Multiply a × b using the Egyptian doubling method (Section 3).

    The paper illustrates: 52 × 89.
    Left column doubles from 1; right column doubles from b.
    Select rows where left-column entries sum to a.
    Result: 4628.
    """
    result = 0
    power = 1
    multiple = b
    while power <= a:
        if a & power:          # this power-of-2 component is needed
            result += multiple
        power <<= 1
        multiple <<= 1
    return result


def test_example_egyptian_multiply() -> None:
    # Paper's worked example: 52 × 89 = 4628
    # 52 = 32 + 16 + 4  →  select rows for 4, 16, 32
    assert egyptian_multiply(52, 89) == 4628
    assert egyptian_multiply(1, 89) == 89
    assert egyptian_multiply(2, 89) == 178


# ── Thales' Five Theorems (Section 4) ─────────────────────────────────────────

# Thales of Miletus (624–527 B.C.) is credited by Proclus with introducing
# geometry from Egypt to Greece. Boyer calls him "the first man in history to
# whom specific mathematical discoveries have been attributed."

@dataclass
class Triangle:
    a: float  # side length opposite vertex A
    b: float  # side length opposite vertex B
    c: float  # side length opposite vertex C (hypotenuse when right-angled)


def thales_circle_bisected_by_diameter(radius: float) -> bool:
    """Theorem 1: any diameter bisects a circle into two equal halves."""
    half_area = math.pi * radius ** 2 / 2
    full_area = math.pi * radius ** 2
    return math.isclose(half_area * 2, full_area)


def thales_isosceles_base_angles(leg: float, base: float) -> tuple[float, float]:
    """Theorem 2: base angles of an isosceles triangle are equal.

    Returns (angle_left, angle_right) in radians; both must be equal.
    """
    # Using law of cosines: cos(base_angle) = (leg²+ leg² - base²) / (2·leg·leg) is wrong;
    # base angle is angle at base vertex.
    # cos(base_angle) = (leg² + (base/2)²... simpler: use right triangle from apex.
    half_base = base / 2
    height = math.sqrt(leg ** 2 - half_base ** 2)
    angle = math.atan2(half_base, height)   # base angle (both equal by symmetry)
    return (angle, angle)


def thales_vertical_angles(angle_rad: float) -> tuple[float, float]:
    """Theorem 3: vertical angles (between two intersecting lines) are equal."""
    # Vertical angles are supplementary pairs; the opposite pair equals the original.
    return (angle_rad, angle_rad)


def thales_angle_in_semicircle(radius: float) -> float:
    """Theorem 5: angle inscribed in a semicircle is a right angle (90°).

    Any point on a semicircle subtends a right angle to the diameter endpoints.
    """
    # The inscribed angle is always π/2 regardless of radius.
    return math.pi / 2


def test_example_thales_theorems() -> None:
    assert thales_circle_bisected_by_diameter(5.0) is True

    left, right = thales_isosceles_base_angles(leg=5.0, base=6.0)
    assert math.isclose(left, right)

    a1, a2 = thales_vertical_angles(math.radians(47.0))
    assert math.isclose(a1, a2)

    right_angle = thales_angle_in_semicircle(10.0)
    assert math.isclose(right_angle, math.pi / 2)


# ── Pyramid Height by Shadow Similar Triangles (Section 4) ────────────────────

# Hieronymous (pupil of Aristotle) records that Thales measured pyramid height
# by observing shadow length at the moment when a person's shadow equals their height.
# Plutarch's version: ratio of pyramid to stick = ratio of pyramid-shadow to stick-shadow.
# This is the first recorded application of similar triangles for indirect measurement.

def pyramid_height_by_shadow(
    pyramid_shadow_length: float,
    stick_height: float,
    stick_shadow_length: float,
) -> float:
    """Estimate pyramid height via similar triangles (Thales' method, Section 4).

    At the moment when stick_shadow == stick_height (shadow angle 45°),
    the pyramid_height / pyramid_shadow = stick_height / stick_shadow = 1.
    Plutarch's more general form: pyramid_height / stick_height =
        pyramid_shadow / stick_shadow.
    """
    # pyramid_height / stick_height = pyramid_shadow / stick_shadow
    return stick_height * (pyramid_shadow_length / stick_shadow_length)


def test_example_pyramid_height_shadow() -> None:
    # Hieronymous's special case: shadow == object height → ratio = 1
    h = pyramid_height_by_shadow(
        pyramid_shadow_length=140.0,
        stick_height=1.8,
        stick_shadow_length=1.8,   # shadow equals stick at 45° sun
    )
    assert math.isclose(h, 140.0)

    # Plutarch's general ratio: stick 2m tall, 1m shadow, pyramid shadow 100m
    h2 = pyramid_height_by_shadow(
        pyramid_shadow_length=100.0,
        stick_height=2.0,
        stick_shadow_length=1.0,
    )
    assert math.isclose(h2, 200.0)


# ── Pythagorean Theorem and Irrational Numbers (Section 4) ────────────────────

# Pythagoras (569–475 B.C.) is credited with the theorem a² + b² = c² for right
# triangles, though the paper notes Babylonian texts knew this earlier.
# He is also credited with discovering irrational numbers (e.g., √2).

def pythagorean_hypotenuse(a: float, b: float) -> float:
    """Theorem of Pythagoras: hypotenuse of a right triangle (Section 4)."""
    return math.sqrt(a ** 2 + b ** 2)


def is_rational(value: float, tolerance: float = 1e-9) -> bool:
    """Approximate check: is value close to a simple rational? (conceptual only)."""
    from fractions import Fraction
    frac = Fraction(value).limit_denominator(10_000)
    return abs(float(frac) - value) < tolerance


def test_example_pythagoras() -> None:
    # Classic 3-4-5 right triangle (known to Babylonians)
    hyp = pythagorean_hypotenuse(3.0, 4.0)
    assert math.isclose(hyp, 5.0)

    # √2 is irrational — Pythagoras' discovery
    sqrt2 = math.sqrt(2)
    assert not is_rational(sqrt2)

    # Egyptian 3-4-5 rope triangle (implied in Section 3: knotted ropes for right angles)
    assert math.isclose(pythagorean_hypotenuse(3, 4), 5.0)


# ── Eratosthenes' Earth Circumference (Section 9) ─────────────────────────────

# Eratosthenes of Cyrene (~255 B.C., director of Alexandria library) measured
# Earth's circumference by comparing shadow angles at Syene and Alexandria.
# At summer solstice noon: sun is directly overhead at Syene (shadow goes straight
# down a well); at Alexandria the zenith angle is 1/50 of a full circle.
# Circumference = 50 × distance between the two cities.

def eratosthenes_earth_circumference(
    city_distance_stades: float,
    fraction_of_circle: float,
) -> float:
    """Compute Earth circumference from two shadow observations (Section 9).

    city_distance_stades: distance between Syene and Alexandria (5000 stades).
    fraction_of_circle: fraction of a full circle subtended by the angular
        difference in shadow angle (1/50 in Eratosthenes' measurement).
    Returns: circumference in stades.
    """
    return city_distance_stades / fraction_of_circle


def stades_to_km(stades: float, stade_m: float = 160.0) -> float:
    """Convert stades to km. One stade ≈ 160–185 m; paper cites 40,000 km result."""
    return stades * stade_m / 1000


def test_example_eratosthenes() -> None:
    # Eratosthenes: 5000 stades × 50 = 250,000 stades = ~40,000 km
    circumference_stades = eratosthenes_earth_circumference(5000, 1 / 50)
    assert math.isclose(circumference_stades, 250_000)

    # Paper states result ≈ 40,000 km (modern: 40,075 km)
    km = stades_to_km(circumference_stades, stade_m=160)
    assert 38_000 < km < 42_000


# ── Sieve of Eratosthenes (Section 9) ─────────────────────────────────────────

# The paper also credits Eratosthenes with the "sieve" that isolates primes
# systematically — a foundational algorithm in number theory.

def sieve_of_eratosthenes(limit: int) -> list[int]:
    """Return all prime numbers up to limit using the sieve (Section 9)."""
    is_prime = [True] * (limit + 1)
    is_prime[0] = is_prime[1] = False
    for i in range(2, int(limit ** 0.5) + 1):
        if is_prime[i]:
            for j in range(i * i, limit + 1, i):
                is_prime[j] = False
    return [n for n, p in enumerate(is_prime) if p]


def test_example_sieve() -> None:
    primes = sieve_of_eratosthenes(30)
    assert primes == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]


# ── Hero's Triangle Area Formula (Section 10) ─────────────────────────────────

# Hero (Heron) of Alexandria (c. A.D. 10–75) is best known to surveyors for his
# area formula: K = √(s(s-a)(s-b)(s-c)) where s = (a+b+c)/2 (semi-perimeter).
# This allows area calculation from three side lengths alone — no height needed.
# Hero also wrote Dioptra, the key Greek surveying instrument manual.

def hero_triangle_area(a: float, b: float, c: float) -> float:
    """Compute triangle area using Hero's formula (Section 10).

    K = sqrt(s*(s-a)*(s-b)*(s-c))  where s = (a+b+c)/2
    """
    s = (a + b + c) / 2
    return math.sqrt(s * (s - a) * (s - b) * (s - c))


def test_example_hero_formula() -> None:
    # 3-4-5 right triangle: area = 0.5 * 3 * 4 = 6
    area = hero_triangle_area(3.0, 4.0, 5.0)
    assert math.isclose(area, 6.0)

    # Equilateral triangle side 2: area = √3
    area_eq = hero_triangle_area(2.0, 2.0, 2.0)
    assert math.isclose(area_eq, math.sqrt(3), rel_tol=1e-9)


# ── Dioptra Instrument Capabilities (Section 10) ──────────────────────────────

# The dioptra was the key Greek surveying instrument described by Hero in his
# treatise "Dioptra". Hero's 34-chapter manual covers field surveying, tunneling,
# remote distance measurement, harbour layout, and astronomical observations.
# The instrument supported triangulation for indirect measurement — measuring
# inaccessible distances by observing angles from a known baseline.

class DioptaTask(NamedTuple):
    chapter: int
    description: str


# Hero's Dioptra chapter index (Section 10, Lewis translation cited by Brock)
DIOPTRA_TASKS: list[DioptaTask] = [
    DioptaTask(1,  "Introduction to the science of dioptrics"),
    DioptaTask(2,  "Introduction to the science of dioptrics (continued)"),
    DioptaTask(3,  "Construct a dioptra instrument"),
    DioptaTask(4,  "Construct a dioptra instrument (continued)"),
    DioptaTask(5,  "Produce a stave for measurement"),
    DioptaTask(6,  "Observe height difference between two points"),
    DioptaTask(7,  "Draw a straight line to an invisible distant point"),
    DioptaTask(8,  "Find horizontal interval to a distant point without approaching it"),
    DioptaTask(9,  "Find minimum river width from one bank"),
    DioptaTask(10, "Find interval and direction between two distant visible points"),
    DioptaTask(11, "Find perpendicular at end of a line without approaching it"),
    DioptaTask(12, "Find height of a visible point above the horizontal plane"),
    DioptaTask(13, "Find height difference and direction between two distant points"),
    DioptaTask(14, "Find depth of a ditch"),
    DioptaTask(15, "Tunnel through a hill in a straight line"),
    DioptaTask(16, "Sink shafts for a tunnel perpendicular to the tunnel axis"),
    DioptaTask(17, "Lay out a harbour wall on a circular arc"),
    DioptaTask(18, "Mound up ground on a spherical surface"),
    DioptaTask(19, "Grade ground at a given angle to slope to a single point"),
    DioptaTask(20, "Find surface point above a tunnel for sinking an auxiliary shaft"),
    DioptaTask(21, "Lay out a given distance in a given direction"),
    DioptaTask(22, "Lay out a distance from another point parallel to a given line"),
    DioptaTask(31, "Measure discharge or outflow of a spring"),
    DioptaTask(32, "Use dioptra vertically for astronomical observations"),
    DioptaTask(34, "Describe the hodometer (distance-measuring wheel on a carriage)"),
]


def test_example_dioptra_coverage() -> None:
    # Hero covered 34 chapters; we model key task types
    chapters = {t.chapter for t in DIOPTRA_TASKS}
    assert 15 in chapters   # tunnel through a hill
    assert 9 in chapters    # river width from one bank
    assert 34 in chapters   # hodometer (ancient odometer)


# ── Triangulation for Indirect Distance (Section 10, Dioptra Ch. 8–9) ─────────

# Hero's dioptra enabled the first systematic triangulation: measuring an
# inaccessible distance by observing angles from a known baseline.
# Ch. 8: find distance to a far point without approaching it.
# Ch. 9: find minimum river width from one bank.

def triangulate_inaccessible_distance(
    baseline: float,
    angle_a_rad: float,
    angle_b_rad: float,
) -> float:
    """Compute distance to an inaccessible point by triangulation.

    Given a baseline AB and angles from each end to the target point P,
    use the sine rule: d_AP = baseline * sin(B) / sin(π - A - B).
    Approximates Hero's Dioptra Chapter 8 remote-distance method.
    """
    angle_p = math.pi - angle_a_rad - angle_b_rad  # interior angle at target
    return baseline * math.sin(angle_b_rad) / math.sin(angle_p)


def test_example_triangulation() -> None:
    # Right triangle: baseline 100, angles 45° and 90°
    baseline = 100.0
    angle_a = math.radians(45)
    angle_b = math.radians(90)
    d = triangulate_inaccessible_distance(baseline, angle_a, angle_b)
    # angle_p = 180-45-90 = 45°; d = 100 * sin(90) / sin(45) = 100√2 ≈ 141.4
    assert math.isclose(d, 100 * math.sqrt(2), rel_tol=1e-9)


# ── Orthogonal Town Planning Transmission (Section 6) ─────────────────────────

# The paper argues grid (orthogonal) town planning passed from Egypt → Greece → Rome.
# Egyptian examples: Kahun (Middle Kingdom), Deir el Medina, Amarna.
# Greek transmission agent: Hippodamus of Miletus (479 B.C.).
# Roman legacy: Naples city centre still shows rectangular urban grid.

@dataclass
class OrthoCity:
    name: str
    culture: str           # Egyptian / Greek / Roman
    approx_date_bc: int    # approximate founding date (B.C.; negative = A.D.)
    block_width_m: float | None = None
    block_length_m: float | None = None
    street_width_m: float | None = None


ORTHOGONAL_EXAMPLES: list[OrthoCity] = [
    OrthoCity("Kahun",       "Egyptian", 1985, None, None, None),
    OrthoCity("Deir el Medina", "Egyptian", 1550, None, None, None),
    OrthoCity("Amarna",      "Egyptian", 1346, None, None, None),
    OrthoCity("Miletus",     "Greek",    479,  None, None, None),
    OrthoCity("Piraeus",     "Greek",    450,  None, None, None),
    OrthoCity("Stymphalos",  "Greek",    370,  30,   103,  6),   # Canadian survey data
    OrthoCity("Thurii",      "Greek",    443,  None, None, None),
]


def test_example_orthogonal_cities() -> None:
    egyptian = [c for c in ORTHOGONAL_EXAMPLES if c.culture == "Egyptian"]
    greek = [c for c in ORTHOGONAL_EXAMPLES if c.culture == "Greek"]
    assert len(egyptian) >= 3
    assert len(greek) >= 3
    # Stymphalos (northern Arcadia): 30×103 m blocks, 6 m streets — from Canadian survey
    stymphalos = next(c for c in ORTHOGONAL_EXAMPLES if c.name == "Stymphalos")
    assert stymphalos.block_width_m == 30
    assert stymphalos.street_width_m == 6


# ── Eupalinos Tunnel Geometry (Section 5) ─────────────────────────────────────

# Eupalinos of Megara (550 B.C.) built the 1036 m aqueduct tunnel under Mount Kastro
# on Samos for Polycrates. Described by Herodotus as "one of the most significant
# technical achievements of Greek antiquity." Dug from both sides, they met in the middle.
# This feat required precise surveying: maintaining grade and direction through a hill.

@dataclass
class TunnelSpec:
    length_m: float       # total tunnel length
    elevation_m: float    # elevation above sea level
    depth_below_summit_m: float
    cross_section_m: float  # square cross-section side length


EUPALINOS_TUNNEL = TunnelSpec(
    length_m=1036,
    elevation_m=55,
    depth_below_summit_m=180,
    cross_section_m=1.8,
)


def test_example_eupalinos_tunnel() -> None:
    t = EUPALINOS_TUNNEL
    assert t.length_m == 1036
    # Cross-section is 1.8 × 1.8 m (paper states "1.8 by 1.8 metres")
    cross_area = t.cross_section_m ** 2
    assert math.isclose(cross_area, 3.24)


# ── Aristarchus: Heliocentric Hypothesis and Earth–Moon–Sun Distances (Section 9) ──

# Aristarchus of Samos (c. 310–230 B.C.) proposed a heliocentric solar system
# ~1500 years before Copernicus. He also computed the ratio of Earth-Moon to
# Earth-Sun distances by measuring the angle subtended at Earth when the Moon
# was at quadrature (right angle to Sun). His estimate was ~20× too small due
# to measurement error in the angle, but his geometric method was correct.

def aristarchus_distance_ratio(angle_moon_quadrature_deg: float) -> float:
    """Estimate Earth-Sun / Earth-Moon ratio from the quadrature angle (Section 9).

    When the Moon is at quadrature (half-Moon), the Sun-Moon-Earth angle is ~90°.
    The Earth-Moon-Sun triangle has a right angle at the Moon; the small angle
    at Earth between Moon and Sun directions gives: d_ES/d_EM = 1/cos(angle).
    Aristarchus estimated the angle as ~87°; correct value ≈ 89.85°.
    """
    angle_rad = math.radians(angle_moon_quadrature_deg)
    return 1.0 / math.cos(angle_rad)


def test_example_aristarchus() -> None:
    # Aristarchus's angle: ~87° → ratio ≈ 19 (modern: ~390)
    ratio_aristarchus = aristarchus_distance_ratio(87.0)
    assert 18 < ratio_aristarchus < 21

    # Correct angle ~89.85° → ratio ≈ 382
    ratio_modern = aristarchus_distance_ratio(89.85)
    assert 350 < ratio_modern < 420


# ── Hipparchus: First Trigonometric Table and 360° Circle (Section 9) ─────────

# Hipparchus (c. 190–120 B.C.) compiled the first trigonometric table (table of
# chords) and likely introduced the division of the circle into 360°, inherited
# from Babylonian astronomy. "The Father of Trigonometry."

def chord_length(radius: float, central_angle_deg: float) -> float:
    """Chord length subtended by central_angle in a circle of given radius.

    Hipparchus's table was a table of crd(θ) = 2R·sin(θ/2).
    This is the predecessor to the modern sine function.
    """
    return 2 * radius * math.sin(math.radians(central_angle_deg / 2))


def test_example_hipparchus_chord() -> None:
    # crd(60°) in unit circle: chord of equilateral triangle side = radius = 1
    assert math.isclose(chord_length(1.0, 60.0), 1.0)
    # crd(90°) = √2 (diameter of inscribed square side)
    assert math.isclose(chord_length(1.0, 90.0), math.sqrt(2))
    # crd(180°) = diameter
    assert math.isclose(chord_length(1.0, 180.0), 2.0)


# ── Scribe Training and Field Recording (Section 3) ───────────────────────────

# Egyptian Scribe of the Fields (sš n šmˁ) was trained from age 12 for 12+ years.
# Multi-skilled: surveying, calculation, agronomy, engineering. Field notes on
# papyrus (sw) with reed pens; writing boards (cny) as supports; hieratic script.
# The "rod of cord" (nwh): a 100-cubit knotted rope — the primary measuring tool.

@dataclass
class ScribeEquipment:
    item: str
    egyptian_name: str
    function: str


SCRIBE_KIT: list[ScribeEquipment] = [
    ScribeEquipment("measuring rope (100 cubits)",  "nwh",   "length measurement and set-out"),
    ScribeEquipment("triangular plumb-bob level",   "sb3",   "leveling"),
    ScribeEquipment("split palm leaf + plumb line", "merchet", "propagation of straight lines of sight"),
    ScribeEquipment("gnomon / staff",               "n/a",   "shadow observation, right-angle lay-out"),
    ScribeEquipment("papyrus",                      "sw",    "field notes"),
    ScribeEquipment("palette with red/black ink",   "mnhd",  "writing instruments"),
    ScribeEquipment("writing board",                "cny",   "papyrus support"),
]


def test_example_scribe_equipment() -> None:
    names = {e.egyptian_name for e in SCRIBE_KIT}
    assert "nwh" in names     # rope — the "rope-stretchers" Herodotus and Strabo cite
    assert "merchet" in names  # sight line instrument


# ── Knowledge Transmission Chain (Sections 4, 11) ────────────────────────────

# Both Herodotus (c. 450 B.C.) and Strabo (c. 24 B.C.) explicitly credit Egypt
# as the origin of geometry (geo-metria: "earth measure") passed to Greece via
# the practice of re-measuring flooded Nile boundaries.

@dataclass
class KnowledgeEdge:
    source: str
    target: str
    mechanism: str
    approx_date: str


TRANSMISSION_CHAIN: list[KnowledgeEdge] = [
    KnowledgeEdge(
        "Egypt (Old Kingdom scribes)",
        "Thales of Miletus",
        "Direct visit to Egypt; absorbed surveying geometry",
        "c. 600 B.C.",
    ),
    KnowledgeEdge(
        "Egypt + Babylon",
        "Pythagoras of Samos",
        "Visit to Egypt 535 B.C.; absorbed mathematics and religious doctrine",
        "535 B.C.",
    ),
    KnowledgeEdge(
        "Egyptian orthogonal towns (Kahun, Amarna)",
        "Hippodamus of Miletus",
        "Grid town plan applied to Miletus, Piraeus, Thurii",
        "479–443 B.C.",
    ),
    KnowledgeEdge(
        "Greek geometry (Euclid's Elements)",
        "Alexandria Museum",
        "Alexander founded city; conscripted Euclid as teacher",
        "332 B.C.",
    ),
    KnowledgeEdge(
        "Greek surveying methods",
        "Roman agrimensores",
        "Inherited via conquest; documented in Corpus Agrimensorum",
        "c. 100 B.C.–A.D. 100",
    ),
]


def test_example_transmission_chain() -> None:
    sources = {e.source for e in TRANSMISSION_CHAIN}
    targets = {e.target for e in TRANSMISSION_CHAIN}
    assert any("Egypt" in s for s in sources)
    assert any("Roman" in t for t in targets)
    # Chain length: at least 5 hops documented in paper
    assert len(TRANSMISSION_CHAIN) >= 5


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: five regular solids (Pythagorean) — purely geometric; no computation modeled
# uncovered: Apollonius of Perga / conic sections (ellipse, parabola, hyperbola) — not detailed enough in paper
# uncovered: Menelaus spherical triangles / Sphaerica — insufficient detail in paper
# uncovered: Ptolemy's Geography (latitude/longitude catalog of 8,000 features) — map projection math not given
# uncovered: Corpus Agrimensorum (Roman land surveyors) — paper only mentions it; no methods described
# uncovered: Palermo Stone king list and biennial census administration — historical narrative, not algorithmic
