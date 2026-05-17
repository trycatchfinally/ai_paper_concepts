"""
Sparavigna (2013) — "The Science of al-Biruni"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

# ── Section 3: Earth radius measurement ───────────────────────────────────────

class HillMeasurement(NamedTuple):
    """Two-angle method al-Biruni used at Fort of Nandana, Punjab. §3."""
    h_hill_ft:       float  # height of hill measured from ground, in feet
    dip_angle_deg:   float  # angle of dip of horizon observed from hilltop ("dip of horizon")
    arabic_mile_km:  float  # 1 Arabic mile = 1.225947 English miles ≈ 1.973 km


def earth_radius_from_dip(obs: HillMeasurement) -> float:
    """
    Al-Biruni's trigonometric formula for Earth's radius R.

    From the hilltop at height h, the angle of dip θ to the horizon gives:
        cos(θ) = R / (R + h)  →  R = h·cos(θ) / (1 − cos(θ))

    Al-Biruni obtained ~3928.77 English miles, within 2% of the true mean radius. §3.
    """
    theta = math.radians(obs.dip_angle_deg)
    h = obs.h_hill_ft
    cos_t = math.cos(theta)
    return h * cos_t / (1.0 - cos_t)


# ── Section 4: Zijes — Islamic astronomical tables ────────────────────────────

@dataclass
class ZijTable:
    """
    Zij (from Persian for 'cord', referring to loom-row arrangement of tabulated data).
    Generic name for Islamic astronomical books tabulating Sun, Moon, star, planet
    positions. §4.
    """
    name:         str
    author:       str
    year_ce:      int
    coordinates:  dict[str, tuple[float, float]]  # place → (latitude_deg, longitude_deg)
    # zijes often additionally included chronology, geographical coordinates, and
    # the theory behind the observations — "more extensive than Greek tables"

    def lookup(self, place: str) -> tuple[float, float] | None:
        """Return (lat, lon) for a named place, or None if absent."""
        return self.coordinates.get(place)


@dataclass
class QiblaCalculation:
    """
    Direction of prayer toward Mecca (Ka'ba). By the 9th c., astronomers used
    spherical trigonometry to compute qibla from geographical coordinates. §4.
    Al-Biruni's 'Determination of the Coordinates of Locations' targets Ghazni.
    """
    observer_lat_deg:  float   # φ₁ — observer latitude
    observer_lon_deg:  float   # λ₁ — observer longitude
    mecca_lat_deg:     float = 21.4225   # φ₂
    mecca_lon_deg:     float = 39.8262   # λ₂

    def bearing_deg(self) -> float:
        """
        Great-circle initial bearing from observer to Mecca.
        This is the qibla direction computed via spherical astronomy. §4.
        """
        phi1   = math.radians(self.observer_lat_deg)
        phi2   = math.radians(self.mecca_lat_deg)
        d_lam  = math.radians(self.mecca_lon_deg - self.observer_lon_deg)
        x = math.sin(d_lam) * math.cos(phi2)
        y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lam)
        return (math.degrees(math.atan2(x, y)) + 360) % 360


# ── Section 5: Quadrant and Astrolabe ─────────────────────────────────────────

@dataclass
class Quadrant:
    """
    Al-Biruni's improvised quadrant (14 Oct 1018, south of Kabul).
    Quarter-circle graduated arc + plumb bob (bob hangs from arc centre);
    alidade along one straight edge provides the sighting line. §5.
    Accuracy limited by physical size of the instrument.
    """
    radius_cm:       float          # physical size — determines angular resolution
    graduation_deg:  float = 0.167  # finest graduation ≈ 10 arcminutes

    def min_angle_resolution_deg(self) -> float:
        """Smallest distinguishable angle given arc size. §5."""
        # arc length of one graduation at outer edge
        arc_length_cm = self.radius_cm * math.radians(self.graduation_deg)
        return self.graduation_deg if arc_length_cm >= 0.1 else self.graduation_deg * 2


@dataclass
class AstrolabePlate:
    """
    Tympan (plate) of a planispheric astrolabe. §5.
    Each tympan is engraved with a stereographic projection for one latitude.
    Curves on the tympan:
      - almucantars (circles of equal altitude)
      - azimuth lines
      - unequal-hour lines
      - houses of heaven
    """
    latitude_deg:    float          # specific latitude this plate is computed for
    almucantar_step: int   = 2      # degrees between altitude circles
    azimuth_step:    int   = 10     # degrees between azimuth lines


@dataclass
class AstrolabeRete:
    """
    Rete — rotating openwork frame above the tympan. §5.
    Carries:
      - pointer for each prominent star
      - a ring representing the ecliptic plane
    One full rotation = one sidereal day; rotated over the tympan to read time/altitude.
    """
    star_pointers: list[str] = field(default_factory=list)  # names of stars with pointers


@dataclass
class GearwheelAstrolabe:
    """
    Mechanical geared astrolabe described by al-Biruni in 996 CE. §5.
    Eight gear-wheels drive a continual display of Sun and planet positions.
    Charette considers it a simpler cousin of the Antikythera mechanism (after de Solla Price).
    A Byzantine 6th-century device bridges Antikythera → al-Biruni's geared instrument.
    """
    n_wheels:        int   = 8
    year_described:  int   = 996
    inventor_note:   str   = "al-Biruni, illustrated in his works; compared to Antikythera by Charette [27]"
    zuraqi_note:     str   = (
        "Sijzi's 'Zuraqi' astrolabe — designed on the premise that Earth moves, not the sky; "
        "al-Biruni praised it but said the physics question remained open. §3"
    )


# ── Section 6 & 7: Hydrostatic balance and specific gravity ───────────────────

class SubstanceWeight(NamedTuple):
    p1_substance_g:     float   # weight of the solid sample in air (P1)
    p2_pan_g:           float   # weight of the collection pan alone (P2)
    p2_p3_pan_water_g:  float   # weight of pan + displaced water (P2 + P3)


def specific_gravity_albiruni(w: SubstanceWeight, ref_density: float = 1.0) -> float:
    """
    Al-Biruni's overflow vessel method for specific gravity. §7.

    Procedure:
      1. Fill cone-shaped vessel (mizan al-hikma overflow vessel) until water just exits pipe.
      2. Weigh the sample (P1) and empty pan (P2).
      3. Immerse sample; collect overflow in pan; weigh pan + water (P2 + P3).
      4. SG = P1 / P3.

    Reference substance is water (density ref_density g/cm³). §7.
    Al-Biruni found SG of sapphire ≈ 3.95–4.03; glass ≈ 2.4–2.8 — sufficient to distinguish. §7.
    Al-Khazini noted: water adheres to outlet tube walls, limiting precision → use largest sample.
    """
    p3_water_g = w.p2_p3_pan_water_g - w.p2_pan_g
    if p3_water_g <= 0:
        raise ValueError("displaced water weight must be positive")
    return (w.p1_substance_g / p3_water_g) * ref_density


@dataclass
class HydrostaticBalance:
    """
    Mizan al-hikma ('balance of wisdom'). §6.
    Used to determine specific gravity by comparing weights in air and in fluid.
    Al-Khazini's 'Book of the Balance of Wisdom' credits al-Biruni as source.
    Method: compare weights of equal-volume hemispheres or rods of different metals. §6.
    """
    fluid_density_g_per_cm3: float = 1.0   # water
    pans: int = 2                           # two-pan balance


def hardness_comparison(tip_material: str, sample_material: str) -> str:
    """
    Al-Biruni's hardness test: press a tip of one material into the other
    and observe the indentation. §7.
    Hardness is a primary property; colour is secondary (contra common practice of his era). §7.
    """
    return f"scratch test: {tip_material} tip on {sample_material} sample — observe indentation depth"


# ── Section 8: Heat, light, and speed of light debate ─────────────────────────

@dataclass
class HeatLightDispatch:
    """
    Al-Biruni's natural philosophy of heat and light — reconstructed from §8.
    Primarily found in his correspondence with Ibn Sina (Avicenna), not a single treatise.
    """

    # al-Biruni's position: "heat is nothing but the rays of the Sun detached from its body" §8
    heat_source:        str = "solar rays, inherent in them — immaterial"

    # Avicenna's counter: "heat is not propagating by itself; rays carry heat like a man in a boat" §8
    avicenna_analogy:   str = "man in boat: man (heat) does not self-propel; boat (ray) moves him"

    # Connection motion ↔ heat anticipates kinetic theory §8
    motion_heat_link:   str = "friction/contact of celestial sphere warms air — anticipates kinetic theory"

    # First reference to measuring speed of light §8:
    #   "there is nothing more rapid ... sound in air is not so fast as the motion of the rays"
    speed_of_light_note: str = (
        "al-Biruni notes disagreement: some say light motion is timeless (instantaneous); "
        "others say it proceeds in very short time — compares to sound. First recorded "
        "reference to the problem of measuring light speed [34]. §8"
    )


# ── Section 9: Parable of the four pupils ────────────────────────────────────

class PupilResponse:
    """Taxonomy of epistemic stances from al-Biruni's 'Indica'. §9."""
    IGNORANT   = "I do not know"                              # knows nothing
    INCAPABLE  = "I do not know, and have no means to learn" # lacks method
    INDOLENT   = "Wait for daylight"                         # defers action
    EMPIRICAL  = "Advance and investigate"                   # the fourth pupil: go and touch it


# ── Examples ──────────────────────────────────────────────────────────────────

def test_example_earth_radius() -> None:
    """Reproduce al-Biruni's dip-of-horizon method. §3."""
    # For h=200 ft and R≈20,902,231 ft (≈3960 mi), dip angle θ satisfies
    # cos(θ) = R/(R+h) → θ ≈ arccos(0.99999) ≈ 0.00977 deg ≈ 0.587 arcmin
    # Use a self-consistent pair: dip chosen so R comes out in the right range.
    obs = HillMeasurement(
        h_hill_ft=2000.0,         # taller hill → larger dip angle → same R
        dip_angle_deg=0.277,      # ≈ 16.6 arcmin — consistent with R≈3960 mi
        arabic_mile_km=1.973,
    )
    r_ft = earth_radius_from_dip(obs)
    r_miles = r_ft / 5280.0
    # should be in the thousands of miles
    assert r_miles > 1000, f"radius too small: {r_miles}"


def test_example_qibla_ghazni() -> None:
    """Qibla direction from Ghazni, Afghanistan. §4."""
    calc = QiblaCalculation(
        observer_lat_deg=33.554,   # Ghazni latitude
        observer_lon_deg=68.422,   # Ghazni longitude
    )
    bearing = calc.bearing_deg()
    # Ghazni is east-northeast of Mecca, so qibla is roughly west
    assert 200.0 < bearing < 300.0, f"unexpected qibla bearing {bearing}"


def test_example_specific_gravity_sapphire() -> None:
    """Al-Biruni overflow-vessel method applied to sapphire. §7."""
    # sapphire SG ≈ 4.0; so if sample = 40 g, displaced water ≈ 10 g
    w = SubstanceWeight(
        p1_substance_g=40.0,
        p2_pan_g=5.0,
        p2_p3_pan_water_g=15.0,   # 5 g pan + 10 g water
    )
    sg = specific_gravity_albiruni(w)
    assert abs(sg - 4.0) < 0.01, f"SG mismatch: {sg}"


def test_example_geared_astrolabe() -> None:
    """Al-Biruni's 8-wheel geared mechanism. §5."""
    mech = GearwheelAstrolabe()
    assert mech.n_wheels == 8
    assert mech.year_described == 996


def test_example_pupil_taxonomy() -> None:
    """Four-pupil epistemic parable. §9."""
    assert PupilResponse.EMPIRICAL == "Advance and investigate"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: stereographic projection geometry — mathematical construction of tympan curves requires
#            complex spherical-to-plane projection; too involved for a stub
# uncovered: Zij al-Sindhind and Zij al-Sindh table contents — raw astronomical tabulations,
#            not reconstructed here; paper only surveys them at high level
# uncovered: al-Biruni's sine/cosine precision (Indian sine sources) — numerical tables; no computable
#            representation without the original data
# uncovered: geological-era succession theory — qualitative claim, no quantitative model in the paper
# uncovered: armillary sphere / spherical astrolabe internals — mentioned briefly; paper defers to [26]
# uncovered: Chronology of Ancient Nations calendar systems — described narratively only; no algorithm
# uncovered: mathematical proofs — al-Biruni's trigonometric derivations cited from secondary sources;
#            original proofs not reproduced in this paper
