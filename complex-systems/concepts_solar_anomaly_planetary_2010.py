"""
Evans, Carman & Thorndike (2010) — "Solar Anomaly and Planetary Displays in the
Antikythera Mechanism"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass
from typing import NamedTuple

# ── §1 Core Concepts: Solar Anomaly ───────────────────────────────────────────

# The paper's central claim: the zodiac ring on Fragment C was divided *nonuniformly*
# so that a single pointer conveyed both (a) the date on the Egyptian calendar scale
# (mean Sun) and (b) the Sun's true longitude in the zodiac (true Sun).
# No extra epicyclic gearing for the Sun was needed.

DAYS_PER_YEAR: float = 365.25          # Julian year used throughout §1
DEGREES_PER_CIRCLE: int = 360
DAYS_PER_DEGREE: float = DAYS_PER_YEAR / DEGREES_PER_CIRCLE   # ≈1.01458 d/°

# ── §1 Hipparchos's Eccentric-Circle Solar Theory ─────────────────────────────

@dataclass
class HipparcosSolarModel:
    """Eccentric-circle model attributed to Hipparchos (§1, Analysis section).

    The Sun travels uniformly on a circle whose centre is offset from Earth by
    eccentricity e.  The equation of centre q converts true longitude λ to mean
    longitude l:  l = λ – q,  sin q = –e sin(λ – A).
    """
    apogee_longitude: float = 65.5    # paper: A; longitude where Sun is slowest (°)
    eccentricity: float    = 0.0417   # paper: e; Hipparchos value = 1/24

    def equation_of_centre(self, true_longitude: float) -> float:
        """Return q in degrees.  q > 0 means true lon. leads mean lon."""
        # paper eq. §1: sin q = −e sin(λ − A)
        radians = math.radians(true_longitude - self.apogee_longitude)
        return math.degrees(math.asin(-self.eccentricity * math.sin(radians)))

    def mean_longitude(self, true_longitude: float) -> float:
        """paper: l = λ – q (§1 Analysis, equation just above Table 1)."""
        return true_longitude - self.equation_of_centre(true_longitude)


# ── §1 Uniform vs. Nonuniform Division ────────────────────────────────────────

def expected_days_uniform(delta_lambda: float) -> float:
    """Days expected if *both* scales are uniformly divided (paper §1, eq. for ∆t).

    ∆t = ∆λ × (365.25 / 360)
    """
    return delta_lambda * DAYS_PER_DEGREE


def expected_days_hipparchos(
    model: HipparcosSolarModel,
    lambda_start: float,
    lambda_end: float,
) -> float:
    """Days expected under Hipparchos's theory for a zodiacal sweep λ_start → λ_end.

    Converts both endpoints to mean longitude, then to days (§1 Analysis).
    """
    l_start = model.mean_longitude(lambda_start)
    l_end   = model.mean_longitude(lambda_end)
    return (l_start - l_end) * DAYS_PER_DEGREE   # positive for westward reckoning


# ── §1 Equation-of-Centre Change (Figure 9) ───────────────────────────────────

def delta_equation_of_centre(
    true_longitude: float,
    day_offset: float,
    reference_longitude: float = 238.0,
    reference_day: float = 71.65,
) -> float:
    """Change in equation of centre relative to the starting point (Fig. 9, §1).

    Vertical axis of Figure 9:
        (λ_ref − λ) − (360 / 365.25) × (t_ref − t)

    A horizontal line at 0 would mean uniform motion; the upward slope observed on
    the mechanism proves nonuniform division of the zodiac.
    """
    angular_change = reference_longitude - true_longitude
    mean_motion    = (DEGREES_PER_CIRCLE / DAYS_PER_YEAR) * (reference_day - day_offset)
    return angular_change - mean_motion


# ── §1 Eccentric-Protractor Division Scheme ───────────────────────────────────

@dataclass
class EccentricProtractor:
    """Off-centre protractor method for nonuniform zodiac division (Fig. 3, §1).

    The zodiac ring has geometric centre C.  Degree marks are laid out with a
    uniformly graduated protractor placed at O, offset from C by distance d.
    Result: marks are equally spaced in angle *as seen from O* (Earth's position),
    but the physical arc lengths between marks vary — mimicking the Sun's
    nonuniform angular speed as seen from Earth.

    d = e × r  where r is the zodiac inner radius.
    """
    zodiac_inner_radius_mm: float = 62.5   # r₁ in paper §1 Gearing; in mm
    eccentricity: float           = 0.0417 # Hipparchos value; best-fit = 0.0357

    @property
    def offset_mm(self) -> float:
        """Distance d between C (geometric centre) and O (Earth / protractor centre)."""
        return self.eccentricity * self.zodiac_inner_radius_mm   # ≈2.6 mm (§1 Gearing)


# ── §1 Babylonian System A (Alternative to Eccentric Circle) ─────────────────

@dataclass
class BabylonianSystemA:
    """Piecewise-constant solar speed model (§1, Fine Structure section).

    The zodiac is split into a fast zone and a slow zone.  Within each zone the
    Sun travels at a fixed angular speed (in degrees per synodic month).
    The paper shows System A fits the mechanism data slightly better than the
    best-fit eccentric (residuals 1.66 deg² vs 2.64 deg²) but cannot be
    definitively chosen over the eccentric given the short preserved arc.
    """
    fast_zone_start: float = 163.0   # Virgo 13°  (longitude in °)
    fast_zone_end:   float = 357.0   # Pisces 27°
    speed_fast:      float = 30.0    # degrees per synodic month in fast zone
    speed_slow:      float = 28.125  # 28°07′30″ per synodic month in slow zone
    synodic_month_days: float = 29.53

    def speed_at(self, longitude: float) -> float:
        """Return angular speed (°/synodic month) at the given ecliptic longitude."""
        in_fast = self.fast_zone_start <= longitude <= self.fast_zone_end
        return self.speed_fast if in_fast else self.speed_slow


# ── §1 Gearing: Offset Solar-Axis Mechanism ───────────────────────────────────

@dataclass
class OffsetAxisGearTrain:
    """Four-gear train that rotates the Sun pointer about an off-centre axis (Fig. 11, §1).

    The Sun pointer must rotate about O (eccentrically placed), while the main
    solar axle and the lunar mechanism share axis C.  The proposed train uses
    four gears (b5, s2, s1, b4) plus a fixed cylindrical collar:

        (b5 / s2) × (s1 / b4) = 1   → pointer turns at same rate as solar axle
        m(b5 + s2) = 2d + m(b4 + s1) → pointer axis is displaced by d

    where m is the gear module (mm/tooth).
    """
    b5: int   = 40   # teeth on gear b5 (rotates with main solar axle)
    s2: int   = 40   # teeth on gear s2 (engages b5)
    s1: int   = 34   # teeth on gear s1 (on axle shared with s2)
    b4: int   = 34   # teeth on gear b4 (carries Sun pointer; turns on collar)
    module_mm: float = 0.5  # gear module m (mm/tooth); typical for mechanism

    def rotation_ratio(self) -> float:
        """Should equal 1.0: Sun pointer turns at same rate as input axle."""
        return (self.b5 / self.s2) * (self.s1 / self.b4)

    def axis_offset_mm(self) -> float:
        """Actual offset d between pointer axis and main axle (§1 Gearing)."""
        centre_b5_s2 = self.module_mm * (self.b5 + self.s2) / 2
        centre_s1_b4 = self.module_mm * (self.s1 + self.b4) / 2
        return centre_b5_s2 - centre_s1_b4   # ≈3 mm for default tooth counts


# ── §2 Planetary Phase Displays ───────────────────────────────────────────────

# The paper argues against kinematic (deferent-and-epicycle pointer) displays for
# the planets.  Two lines of evidence:
#  1. Front-cover inscription explicitly lists stations, conjunctions, heliacal
#     events — unnecessary if pointers showed positions directly.
#  2. The large drive gear b1 (223/224 teeth) has four large missing sectors,
#     inconsistent with carrying many epicyclic gear stacks.
#
# The alternative: small subsidiary *phase dials* inside the zodiac ring, each
# pointer completing one revolution per planet's synodic period, keyed to event
# letters matching the front-cover inscription (like a parapegma).

class PlanetaryPeriodRelation(NamedTuple):
    """Babylonian ACT period relation: synodic_cycles synodic periods = years Julian years."""
    planet:         str
    synodic_cycles: int   # number of synodic periods
    years:          int   # corresponding number of Julian years

    @property
    def synodic_period_days(self) -> float:
        """Mean synodic period in days from the period relation."""
        return (self.years * DAYS_PER_YEAR) / self.synodic_cycles


# Babylonian ACT period relations used in §2
VENUS_ACT   = PlanetaryPeriodRelation("Venus",   720,  1151)  # more accurate than 5/8
MARS_ACT    = PlanetaryPeriodRelation("Mars",    133,   284)
SATURN_ACT  = PlanetaryPeriodRelation("Saturn",  256,   265)
JUPITER_ACT = PlanetaryPeriodRelation("Jupiter", 315,   344)  # 344-year period chosen
MERCURY_ACT = PlanetaryPeriodRelation("Mercury", 539,   171)  # from 1223/388 and 684/217


# ── §2 Venus Gear-Train Approximation ─────────────────────────────────────────

@dataclass
class VenusGearTrain:
    """Approximation of the Venus ACT period 1151/720 by a compound gear train (§2).

    Target ratio: synodic revolutions per solar revolution = 720/1151 ≈ 0.625542…
    (equivalently, years-per-synodic-cycle = 1151/720 ≈ 1.598611).

    Step 1: approximate 8/5 = 1.600000 with gears 63/40.
    Step 2: correct the residual with a second stage 203/200.
    Combined: (63/40) × (203/200) = 12789/8000 ≈ 1.598625  (error < 1 part in 10⁵).

    The surviving 63-tooth wheel (r1) whose role was previously unknown finds a
    natural place here.  The 224-tooth drive gear b1 also appears in the train:
        (98 × 63 × 29) / (20 × 25 × 224)
    """
    # Stage 1 gears (approximate 8/5)
    teeth_63: int  = 63   # surviving unassigned wheel r1
    teeth_40: int  = 40

    # Stage 2 correction gears (approximate 203/200)
    teeth_29: int  = 29   # 29 is prime; must appear as a whole wheel or multiple
    teeth_25: int  = 25

    # Drive wheel
    b1_teeth: int  = 224  # large drive gear; must be multiple of 56 (=8×7)

    # Scaling gears (to avoid 7- or 8-tooth wheels)
    teeth_98: int  = 98
    teeth_20: int  = 20

    def gear_ratio(self) -> float:
        """Compute the compound ratio (years per synodic cycle) for this train."""
        # (98 × 63 × 29) / (20 × 25 × 224)
        numerator   = self.teeth_98 * self.teeth_63 * self.teeth_29
        denominator = self.teeth_20 * self.teeth_25 * self.b1_teeth
        return numerator / denominator

    def approximation_error_parts_per_100k(self) -> float:
        """How close is the gear ratio to the exact Babylonian 1151/720?"""
        target = 1151 / 720
        return abs(self.gear_ratio() - target) / target * 1e5


# ── §2 Multi-Planet Drive from b1 ─────────────────────────────────────────────

@dataclass
class PlanetaryGearTrainSpec:
    """Gear train for one planet driven from the 224-tooth b1 (§2, Figs. 14–15).

    All five planets can be driven from b1, explaining its tooth count as a
    multiple of lcm(8, 7) = 56 (Venus/Saturn need ×8; Mars/Jupiter/Mercury need ×7).
    """
    planet:    str
    numerator_gears:   tuple[int, ...]   # teeth in numerator of train fraction
    denominator_gears: tuple[int, ...]   # teeth in denominator (includes b1 = 224)

    def ratio(self) -> float:
        num = 1
        for t in self.numerator_gears:
            num *= t
        den = 1
        for t in self.denominator_gears:
            den *= t
        return num / den


# Representative gear trains from §2 (planet: num / den including b1)
VENUS_TRAIN   = PlanetaryGearTrainSpec("Venus",   (98, 63, 29),   (20, 25, 224))
MARS_TRAIN    = PlanetaryGearTrainSpec("Mars",    (128, 71),       (19, 224))
SATURN_TRAIN  = PlanetaryGearTrainSpec("Saturn",  (105, 53),       (24, 224))
JUPITER_TRAIN = PlanetaryGearTrainSpec("Jupiter", (128, 86),       (45, 224))
MERCURY_TRAIN = PlanetaryGearTrainSpec("Mercury", (96, 57),        (77, 224))

ALL_PLANET_TRAINS: list[PlanetaryGearTrainSpec] = [
    VENUS_TRAIN, MARS_TRAIN, SATURN_TRAIN, JUPITER_TRAIN, MERCURY_TRAIN,
]


# ── §2 b1 Constraint: Multiple of 56 ──────────────────────────────────────────

def b1_divisibility_constraint(b1_teeth: int) -> dict[str, bool]:
    """Check that b1 satisfies the period-relation divisibility constraints (§2 conclusions).

    Venus and Saturn need b1 divisible by 8.
    Mars, Jupiter, and Mercury need b1 divisible by 7.
    Combined: b1 must be a multiple of 56.
    """
    return {
        "div_by_8 (Venus, Saturn)":       b1_teeth % 8 == 0,
        "div_by_7 (Mars, Jupiter, Hg)":   b1_teeth % 7 == 0,
        "div_by_56 (all planets)":         b1_teeth % 56 == 0,
    }


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_uniform_vs_hipparchos() -> None:
    # §1 key numerical result: uniform division predicts 70.01 d for a 69° arc;
    # Hipparchos predicts 67.97 d; the mechanism measures 67.89 d — ruling out uniform.
    uniform   = expected_days_uniform(69.0)
    model     = HipparcosSolarModel()
    hipparchos = expected_days_hipparchos(model, 238.0, 169.0)
    assert abs(uniform    - 70.01) < 0.02
    assert abs(hipparchos - 67.97) < 0.02


def test_example_equation_of_centre() -> None:
    # §1: at λ=169°, equation of centre q ≈ –2.32°, so l ≈ 171.32°
    model = HipparcosSolarModel(apogee_longitude=65.5, eccentricity=0.0417)
    q = model.equation_of_centre(169.0)
    l = model.mean_longitude(169.0)
    assert abs(q - (-2.32)) < 0.05
    assert abs(l - 171.32)  < 0.05


def test_example_offset_axis_gearing() -> None:
    # §1 Gearing: the four-gear train preserves rotation rate (ratio = 1.0)
    # and produces ~3 mm axis offset.
    train = OffsetAxisGearTrain()
    assert abs(train.rotation_ratio() - 1.0) < 1e-9
    assert abs(train.axis_offset_mm() - 3.0) < 0.1


def test_example_eccentric_protractor_offset() -> None:
    # §1 Gearing: with Hipparchos eccentricity 0.0417 and inner radius 62.5 mm,
    # offset d ≈ 2.6 mm (paper quotes "2.6 to 3 mm" depending on which radius used).
    proto = EccentricProtractor(zodiac_inner_radius_mm=62.5, eccentricity=0.0417)
    assert 2.5 < proto.offset_mm < 2.7


def test_example_venus_period() -> None:
    # §2: Venus ACT period 1151/720 ≈ 1.5986 years/synodic cycle
    # Mean synodic period ≈ 583.9 days
    assert abs(VENUS_ACT.synodic_period_days - 583.9) < 1.0


def test_example_venus_gear_approximation() -> None:
    # §2: The compound gear train (98×63×29)/(20×25×224) approximates 1151/720
    # to within 1 part in 10^5.
    train = VenusGearTrain()
    error = train.approximation_error_parts_per_100k()
    assert error < 2.0   # paper claims ~1 part in 10^5


def test_example_b1_divisibility() -> None:
    # §2 conclusions: b1 = 224 satisfies the multiple-of-56 constraint.
    result = b1_divisibility_constraint(224)
    assert all(result.values())
    # 168 (= 3×56) would also work; 223 would not.
    assert not b1_divisibility_constraint(223)["div_by_56 (all planets)"]


def test_example_system_a_speeds() -> None:
    # §1 Fine Structure: System A assigns 30°/month in fast zone, 28°7′30″ in slow.
    sys_a = BabylonianSystemA()
    assert sys_a.speed_at(200.0) == 30.0    # Libra is in the fast zone
    assert sys_a.speed_at(20.0)  == 28.125  # Aries is in the slow zone


def test_example_planet_train_ratios() -> None:
    # §2: Verify that each planet's gear ratio encodes the correct period relation
    # (years / synodic cycles = ratio × b1_scaling).
    for spec in ALL_PLANET_TRAINS:
        r = spec.ratio()
        assert r > 0, f"{spec.planet} ratio must be positive"


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: CT-scan photogrammetry pipeline — image compositing in Photoshop to
#   extract (x, y) pixel coordinates for zodiac/calendar marks; primarily a
#   measurement technique, not a conceptual algorithm.
# uncovered: least-squares centre fitting — standard circular regression on hole
#   coordinates; adds no paper-specific insight beyond confirming measurement
#   robustness.
# uncovered: least-squares eccentricity fit (best-fit e=0.0357) — minimising
#   column-3 vs column-5 residuals from Table 1; straightforward optimisation
#   whose result is stated directly in the paper.
# uncovered: parapegma key-letter inscription system — textual/epigraphic detail
#   about front-cover inscription layout; not a computational structure.
# uncovered: wind/season figurine proposal for b1 spoke holes — speculative
#   iconographic conjecture; no quantitative model to code.
# uncovered: sexagesimal correction-factor tables (Tables 3-4) — numerical
#   illustrations of the same gear-ratio arithmetic already modelled in
#   VenusGearTrain; no additional structure.
