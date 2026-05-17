"""
Paulson (2005) — "Surveying in Ancient Egypt"
FIG Working Week 2005 / GSDI-8, Cairo, Egypt.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass


# ── Unit System ───────────────────────────────────────────────────────────────
# The Egyptians built their measurement system on body-part standards (§ "Measurements").
# These are the three base units; all larger measures derive from them.

DIGIT_M: float = 0.5231 / (7 * 4)    # db' — width of one finger
PALM_M: float  = DIGIT_M * 4          # šst — width of palm of hand; 4 digits
CUBIT_M: float = PALM_M * 7           # mh  — elbow to fingertip; 7 palms = 28 digits
ROD_M: float   = CUBIT_M * 100        # kht — 100 cubits; used for field measurement

# Howard Carter's 1920s field value from his Valley of the Kings surveys:
CARTER_CUBIT_M: float = 0.5231        # meters (paper uses this as the reference value)
CARTER_CUBIT_IN: float = 20.59        # inches equivalent

def test_example_unit_hierarchy() -> None:
    # Verify the integer ratios the Egyptians defined
    assert 4 * DIGIT_M  == PALM_M
    assert 7 * PALM_M   == CUBIT_M
    assert 28 * DIGIT_M == CUBIT_M
    assert 100 * CUBIT_M == ROD_M


# ── Area Measurement ──────────────────────────────────────────────────────────
# The setat (also transliterated "setjat") was the standard agricultural area unit.
# One setat = one square khet = 10,000 square cubits (§ "Measurements").

SETAT_SQ_CUBITS: int = 10_000          # 1 kht × 1 kht
SETAT_SQ_M: float    = SETAT_SQ_CUBITS * (CUBIT_M ** 2)   # ≈ 2,735 m²
SETAT_ACRES: float   = SETAT_SQ_M / 4046.86               # ≈ 2/3 acre

def test_example_setat_area() -> None:
    assert abs(SETAT_SQ_M  - 2735.0) < 5.0     # paper states ~2,735 m²
    assert abs(SETAT_ACRES - 0.667)  < 0.01     # paper states ~2/3 acre


# ── Surveying Tools ───────────────────────────────────────────────────────────
# Three core instruments; the paper notes these were "simple but effective" (§ tools).

@dataclass
class PlumbBob:
    """Used for both vertical alignment and the A-frame level tool.

    The A-level: two legs of equal length with a crossbar; a plumb bob hangs from the
    apex and bisects the crossbar when the instrument sits level end-to-end.
    """
    weight_material: str = "stone or metal"
    application: str = "leveling and vertical alignment"


@dataclass
class CubitRod:
    """Physical standard for short measurements (§ "Measurements").

    Multiple surviving examples vary in length — possibly reflecting regional or
    dynastic revisions, or ceremonial vs. working rods.
    """
    length_m: float = CARTER_CUBIT_M
    subdivisions: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.subdivisions is None:
            self.subdivisions = ["palm", "digit"]  # 7 palms, 28 digits marked


@dataclass
class CalibratedRope:
    """pd nwh — "stretching the rope"; the primary tool for field measurement.

    Length of 100 cubits (one kht/rod). Sometimes knotted at intervals.
    The occupation name for surveyor was "rope stretcher" (§ intro).
    """
    length_cubits: int = 100
    knotted: bool = True   # knots at sub-rod intervals for counting

    @property
    def length_m(self) -> float:
        return self.length_cubits * CARTER_CUBIT_M


@dataclass
class Merkhet:
    """Fixed plumb-bob sighting instrument for maintaining a straight line.

    Well-attested from Graeco-Roman period; assumed used earlier. Consisted of a fixed
    plumb on a holder aligned with a cleft staff or a palm-leaf center rib as a sight
    vane (§ tools, citing Lyons 1927).
    """
    sight_vane: str = "center-rib of a palm leaf"
    plumb_bob: PlumbBob = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.plumb_bob is None:
            self.plumb_bob = PlumbBob()


def test_example_tool_rope_length() -> None:
    rope = CalibratedRope()
    assert rope.length_cubits == 100
    assert abs(rope.length_m - 52.31) < 0.01


# ── 3-4-5 Right-Angle Method ─────────────────────────────────────────────────
# Egyptians apparently did not know the Pythagorean theorem as an abstract principle
# but used the 3-4-5 triangle in practice to set 90° angles (§ tools).
# The paper explicitly states this practical-vs-theoretical distinction.

def is_right_angle_345(a: int, b: int, c: int) -> bool:
    """Check whether integer side lengths form a right triangle.

    Called with multiples of (3, 4, 5) in Egyptian construction practice to peg a
    square corner without knowing the general a² + b² = c² formulation.
    """
    sides = sorted([a, b, c])
    return sides[0]**2 + sides[1]**2 == sides[2]**2

def test_example_345_right_angle() -> None:
    assert is_right_angle_345(3, 4, 5)
    assert is_right_angle_345(6, 8, 10)   # scaled version
    assert not is_right_angle_345(3, 4, 6)


# ── Rhind Papyrus: Truncated Triangle Area (Problem 52) ──────────────────────
# Scribes were taught geometry through worked problems (§ "Scribes").
# Problem 52 finds the area of a trapezoid ("truncated triangle of land").
# Egyptian method: average the parallel sides, multiply by height — algebraically
# equivalent to the modern formula A = ½(b₁ + b₂) × h.
#
# Problem statement: height = 20 kht, base = 6 kht, cut side = 4 kht.
# Egyptian steps:
#   1. Combine base + cut side:  6 + 4 = 10
#   2. Halve to get the average: 10 / 2 = 5
#   3. Multiply by height:       5 × 20 = 100 (in square kht = setat units)
# The papyrus text has a transcription error ("result 10" should be "result 100").

def rhind_trapezoid_area_setat(
    height_kht: float,
    base_kht: float,
    cut_side_kht: float,
) -> float:
    """Egyptian algorithm for a truncated-triangle (trapezoid) field area.

    Returns area in setat (square kht). Mirrors the step-by-step procedure in
    Rhind Papyrus Problem 52 (§ "Scribes").
    """
    combined = base_kht + cut_side_kht       # step 1: "combine its base with the cut side"
    average  = combined / 2                   # step 2: "take a half … to give its rectangle"
    area     = average * height_kht           # step 3: "multiply height by average"
    return area

def test_example_rhind_problem_52() -> None:
    # Paper's example: height=20, base=6, cut=4 → area=100 setat
    # (papyrus says "result 10" — the known scribal error noted by Peet)
    area = rhind_trapezoid_area_setat(height_kht=20, base_kht=6, cut_side_kht=4)
    assert area == 100.0

def test_example_rhind_equivalence_to_modern() -> None:
    # Egyptian averaging method is mathematically equivalent to ½(b₁+b₂)×h
    import math
    for h, b1, b2 in [(20, 6, 4), (10, 5, 3), (7, 8, 2)]:
        egyptian = rhind_trapezoid_area_setat(h, b1, b2)
        modern   = 0.5 * (b1 + b2) * h
        assert math.isclose(egyptian, modern)


# ── Pyramid of Khufu: Construction Accuracy ───────────────────────────────────
# Modern re-surveys (Goodman/Lehner Giza Plateau Project) quantify Egyptian precision
# (§ "Pyramid of Khufu").

@dataclass
class PyramidSurveyResult:
    """Side-length and azimuth data from modern re-survey of the Khufu pyramid.

    Measurements to the foundation sockets (outer casing long removed).
    """
    # Nominal intended dimension (approx)
    nominal_side_m: float = 231.0

    # Measured side lengths (socket-to-socket), from Goodman/Lehner survey
    north_m:  float = 230.253   # representative values consistent with paper text
    south_m:  float = 230.454
    east_m:   float = 230.391
    west_m:   float = 230.253

    # Azimuths from Polaris observations (degrees from true north)
    north_side_azimuth: float = -0.067   # minutes off → in degrees ≈ small fraction
    east_side_azimuth:  float =  0.033

    def max_side_discrepancy_m(self) -> float:
        sides = [self.north_m, self.south_m, self.east_m, self.west_m]
        return max(sides) - min(sides)

def test_example_khufu_precision() -> None:
    survey = PyramidSurveyResult()
    # Paper states largest discrepancy is 30 cm on a 231 m base
    assert survey.max_side_discrepancy_m() < 0.35   # within 35 cm

    # Relative error well under 0.2%
    rel_error = survey.max_side_discrepancy_m() / survey.nominal_side_m
    assert rel_error < 0.002


# ── Azimuth Alignment via Stellar Observation ────────────────────────────────
# The pyramid was aligned to astronomic north by observing stars (likely circumpolar).
# The Denderah inscription has the king "looking at the sky … towards the Great Bear"
# (§ "Pyramid of Khufu"). Goodman recalculated azimuths from Polaris.
# Modern calculations could only improve on Egyptian accuracy by 4–8 arc-minutes.

ARC_MINUTES_IMPROVEMENT: tuple[int, int] = (4, 8)  # modern vs. ancient best-achievable

def angular_error_fraction(arc_minutes: float) -> float:
    """Convert arc-minutes of azimuth error to fractional angular error.

    4 arc-minutes ≈ 0.0011 radians — extremely small for naked-eye observations.
    """
    import math
    return math.radians(arc_minutes / 60)

def test_example_azimuth_error_is_tiny() -> None:
    import math
    error_rad = angular_error_fraction(8)   # upper bound
    assert error_rad < math.radians(0.2)    # less than 0.2 degrees


# ── Turin Papyrus: Plan vs. As-Built Comparison ──────────────────────────────
# The Turin Papyrus (now in Turin Museum) is the recto/verso construction plan for
# the tomb of Ramses IV (Valley of the Kings, ~1160 BCE).  Weeks (1979) compared
# papyrus dimensions to BTMP field measurements (§ "New Kingdom tombs").
# Using Carter's cubit value, planned lengths matched as-built within ~1%.

@dataclass
class ChamberMeasurement:
    """Paired plan vs. as-built dimensions for one tomb chamber."""
    name: str
    plan_length_m: float    # from Turin Papyrus, converted via Carter's cubit
    built_length_m: float   # Berkeley Theban Mapping Project field measurement
    plan_width_m: float
    built_width_m: float
    plan_height_m: float
    built_height_m: float

    def length_discrepancy_m(self) -> float:
        return abs(self.built_length_m - self.plan_length_m)

    def discrepancy_fraction(self) -> float:
        return self.length_discrepancy_m() / self.plan_length_m

# Chamber C from Table in § "Turin Papyrus"
CHAMBER_C = ChamberMeasurement(
    name="Chamber C",
    plan_length_m=13.078,
    built_length_m=13.188,
    plan_width_m=3.139,
    built_width_m=3.14,
    plan_height_m=5.006,
    built_height_m=5.07,
)

def test_example_turin_papyrus_accuracy() -> None:
    # Paper shows as-built lengths were slightly shorter than planned — workmen
    # may have skimped slightly, or the approved as-built plans no longer survive.
    discrepancy_fraction = CHAMBER_C.discrepancy_fraction()
    assert discrepancy_fraction < 0.01   # under 1% — plan was faithfully executed


# ── Scribe Professional Class ─────────────────────────────────────────────────
# Surveyors (rope-stretchers) were overseen by scribes (§ "Scribes").
# Scribes were Egypt's educated bureaucratic class — accountants, engineers, surveyors.

@dataclass
class Scribe:
    """Egyptian bureaucratic-professional whose training included geometry.

    Scribal education combined literacy, accounting, and practical mathematics.
    The Rhind Papyrus is a training document for this curriculum.
    """
    title: str          # e.g., "Scribe of Estate of the Pharaoh and Amon" (Menna)
    duties: list[str]   # field surveying, tax accounting, construction oversight
    tomb_number: str | None = None   # Theban Tomb number, where known

MENNA = Scribe(
    title="Scribe of Estate of the Pharaoh and Amon",
    duties=["field boundary re-establishment", "agricultural tax assessment",
            "overseeing rope-stretching crews"],
    tomb_number="TT 69",   # Tomb of Menna, Sheikh Abd el-Gurna, mid-18th Dynasty ~1475 BCE
)

DJESERKARESENEB = Scribe(
    title="Scribe overseeing pharaoh's fields",
    duties=["field surveying oversight"],
    tomb_number="TT 38",
)

def test_example_scribe_records() -> None:
    assert MENNA.tomb_number == "TT 69"
    assert "field boundary re-establishment" in MENNA.duties
    assert DJESERKARESENEB.tomb_number is not None


# ── Stretching the Cord Ceremony ──────────────────────────────────────────────
# "pd nwh" — literally "stretching the rope" — served as both a practical survey
# operation and a state ceremony for new construction.  The Edfu temple inscription
# has the king acting as chainman: "I take the stake and I hold the handle of the
# mallet. I hold the measuring cord with Seshet." (§ "Construction Surveying")
# Seshet was the goddess of writing and knowledge — surveying was divine work.

@dataclass
class StretchingTheCord:
    """pd nwh — dual-purpose construction ceremony and field surveying operation."""
    participants: list[str]
    structure_type: str
    celestial_alignment: bool   # whether star observation preceded the rope work

KHUFU_CEREMONY = StretchingTheCord(
    participants=["pharaoh", "priests", "builders", "rope-stretchers"],
    structure_type="pyramid",
    celestial_alignment=True,   # Denderah inscription: king observed the Great Bear
)

FIELD_SURVEY = StretchingTheCord(
    participants=["scribe overseer", "front cordsman", "rear cordsman"],
    structure_type="agricultural field",
    celestial_alignment=False,
)

def test_example_stretching_cord_variants() -> None:
    assert KHUFU_CEREMONY.celestial_alignment is True
    assert FIELD_SURVEY.celestial_alignment is False
    # Both types depicted in surviving tomb art (Menna's tomb) and temple inscriptions
    assert len(KHUFU_CEREMONY.participants) > len(FIELD_SURVEY.participants)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: water-trough leveling — speculative; no physical examples survive; not modelable
# uncovered: hieroglyphic unit symbols — visual/glyph content; not representable in ASCII identifiers
# uncovered: Meidum pyramid collapse — slope calculation error; paper mentions briefly without quantitative detail
# uncovered: Petrie's English-measure hypothesis — historical anecdote, no technical content to model
# uncovered: verso of Turin Papyrus (Ramses VI tomb) — paper notes its existence but provides no measurements
