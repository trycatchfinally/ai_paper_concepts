"""
Nuttall, Penny, George, Frain (2020) — "Ancient Voyaging Capacity in the Pacific: Lessons for the Future"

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


# ── Hull taxonomy ─────────────────────────────────────────────────────────────
# Part II: Three fundamental hull architectures evolved in the Pacific.
# All share shallow draft (sail over reefs, beach without falling over) as a
# design constraint alien to deep-water European naval tradition.

class HullType(str, Enum):
    CATAMARAN  = "catamaran"   # two equal hulls, unidirectional, tacks through the wind
    PROA       = "proa"        # asymmetric: one main hull + windward outrigger/second hull; shunts
    DRUA       = "drua"        # hybrid: two hulls with leeward one larger; shunting rig (§Part II)


class StabilityStrategy(str, Enum):
    BALLAST_KEEL = "ballast_keel"    # Western: vertical counterweight; requires deep draft
    FORM_SPREAD  = "form_spread"     # Pacific: horizontal lever arm via outrigger or second hull


# ── Vessel specification ───────────────────────────────────────────────────────
# Part II: Performance data recorded by European observers and modern researchers.
# Paper cites Kalia carrying 50-ton burden at >15 knots; TePuke clocked >10 kts cruise.

@dataclass
class VesselSpec:
    name:                str            # indigenous name (e.g. Drua, TePuke, Kalia, Sakman)
    culture:             str            # e.g. "Fiji", "Tonga", "Taumako/Santa Cruz"
    hull_type:           HullType
    stability_strategy:  StabilityStrategy
    max_length_m:        Optional[float]  # Kalia reported up to 118 ft (~36 m)
    draft_m:             Optional[float]  # Kalia drew < 3 ft (~0.9 m); shallow reef access
    max_speed_kts:       Optional[float]  # Kalia > 15 kts; TePuke ~10 kts cruise
    windward_angle_deg:  Optional[float]  # degrees off wind; TePuke < 55°; proa < 50°
    notes:               str = ""


TEPUKE = VesselSpec(
    name="TePuke", culture="Taumako, Solomon Islands",
    hull_type=HullType.PROA,
    stability_strategy=StabilityStrategy.FORM_SPREAD,
    max_length_m=None,           # minimum 6 fadom (~10.8 m) by Taumako measure
    draft_m=None,                # submarine hull keeps displacement below waterline
    max_speed_kts=10.0,          # 1980 measurement; TeAlo Lili >15 kts in 30 kt side-wind (2013)
    windward_angle_deg=55.0,     # "better than 55 degrees" (George observation)
    notes="SWATH hull design (paper: 'submarine hulls'); can carry 3 TeAlo Lili on deck",
)

KALIA = VesselSpec(
    name="Kalia", culture="Tonga",
    hull_type=HullType.DRUA,
    stability_strategy=StabilityStrategy.FORM_SPREAD,
    max_length_m=36.0,    # 118 ft
    draft_m=0.9,          # < 3 ft
    max_speed_kts=15.0,
    windward_angle_deg=None,
    notes="Drua class; 'ship of an empire'; could carry 50-ton burden",
)


# ── Shunting rig ──────────────────────────────────────────────────────────────
# Part II: Proas are bilaterally symmetric end-to-end (not side-to-side like catamarans).
# To "tack," a proa shunts: the sail is removed from the current bow and re-set at the
# other end, which becomes the new bow. The outrigger always stays to windward.
# Shunting is unique to Pacific and Indonesian craft; tacking is the Western method.

class TackingMethod(str, Enum):
    TACK   = "tack"    # bow crosses the wind; catamaran, Western sloop
    SHUNT  = "shunt"   # ends swap roles; rig moves from old bow to new bow; proa only


@dataclass
class ManeuverRecord:
    vessel:  VesselSpec
    method:  TackingMethod
    outrigger_stays_windward: bool  # proa invariant: windward side never changes
    notes:   str = ""


# ── Navigation system: Te Nohoanga Te Matangi (TNTM) ─────────────────────────
# §Te Nohoanga Te Matangi: Taumako's complete navigational knowledge system.
# 32 named wind positions around the horizon form the anchor; each position
# correlates with: celestial rises/sets, swell patterns, seasons, cloud signs,
# animal behaviour, "Te Lapa" (underwater light flashes indicating land routes).
# The system is "deictic" — navigator is the fixed point; the world flows past.

@dataclass
class WindPosition:
    name:     str          # indigenous name, e.g. one of 32 compass positions
    index:    int          # 0–31, ordered around horizon
    opposite: int          # index of the paired reciprocal position (for return voyage)


@dataclass
class CelestialAsterist:
    """A star, star group, or dark-sky shape used as a waypoint."""
    name:        str
    wind_index:  int   # which of the 32 wind positions this rise/set aligns with
    is_dark_shape: bool = False  # Polynesian navigation also uses dark nebulae


@dataclass
class NavigationSystem:
    """
    Te Nohoanga Te Matangi — the wind positioning system of Taumako (§TNTM).
    Ontologically distinct from latitude/longitude grid mapping:
      - navigator is the only fixed point; islands 'move' past
      - each wind position paired with its opposite for two-way voyaging
      - learned as a knowledge system, not plotted on a chart
    """
    name:           str                      # "Te Nohoanga Te Matangi"
    wind_positions: list[WindPosition]       # 32 positions; paper calls this a "wind compass"
    asterisms:      list[CelestialAsterist]  # celestial bodies correlated to wind positions
    routes:         dict[str, list[int]]     # destination → sequence of wind position indices


def make_tntm_skeleton() -> NavigationSystem:
    """Sketch of the TNTM structure; paper describes 32 positions but does not list all names."""
    positions = [WindPosition(name=f"pos_{i}", index=i, opposite=(i + 16) % 32)
                 for i in range(32)]
    return NavigationSystem(
        name="Te Nohoanga Te Matangi",
        wind_positions=positions,
        asterisms=[],    # paper does not enumerate individual asterisms in full
        routes={},       # specific routes are oral knowledge; not reproduced here
    )


# ── SWATH hull principle ───────────────────────────────────────────────────────
# Part II: Pacific designers achieved what modern naval architects call SWATH
# (Small-Waterplane-Area Twin-Hull) by keeping hull volume *below* the waterline.
# Less waterplane area → less wave-generating resistance → faster, steadier ride.
# The paper calls this out explicitly as an engineering principle independently re-derived.

@dataclass
class HullHydrodynamics:
    waterplane_area:   str   # "small" or "large"
    drag_regime:       str   # "wave-generating" (large WPA) vs. "friction-dominant" (small WPA)
    stability_source:  str   # "form" (multihull spread) or "ballast" (keel weight)
    reef_access:       bool  # can sail over reefs and beach without supports


PACIFIC_HULL = HullHydrodynamics(
    waterplane_area="small",           # submarine hull; volume below waterline
    drag_regime="friction-dominant",   # wave drag reduced; friction drag slight increase
    stability_source="form",
    reef_access=True,
)

WESTERN_HULL = HullHydrodynamics(
    waterplane_area="large",
    drag_regime="wave-generating",
    stability_source="ballast",
    reef_access=False,                 # deep draft requires harbour; excludes atoll access
)


# ── TePuke construction sequence ─────────────────────────────────────────────
# §TePuke, Vaka o Lata: 30-step process; community effort spanning ~2 years
# (with steel adzes; longer with stone tools). Sequence involves:
#   garden planting → cordage making → timber selection/floating → shaping → lashing → sail weaving
# All materials locally sourced; vessel fully disassemble-able and field-repairable.

@dataclass
class ConstructionPhase:
    step:        int
    description: str
    lead_group:  str    # who leads (e.g., "elders/children", "men/boys", "women/children")


CONSTRUCTION_PHASES: list[ConstructionPhase] = [
    ConstructionPhase(1,  "Plant gardens to feed workforce daily", "women/children"),
    ConstructionPhase(2,  "Make first kilometers of cordage; plan resource harvests", "elders/children"),
    ConstructionPhase(3,  "Harvest timber (Tamanu / Callophylum inophylum); float logs to sea", "men/boys"),
    ConstructionPhase(4,  "Season main hull in lagoon; remove layers progressively while drying", "men/boys"),
    ConstructionPhase(5,  "Adze and shape hull; apply mastic of breadfruit sap + bark fibre", "men/boys"),
    ConstructionPhase(6,  "Fit crossbeams (Te Lakau halava); lash outrigger floats", "men/boys"),
    ConstructionPhase(7,  "Weave pandanus sail panels; sew with sennit", "women/children"),
    ConstructionPhase(8,  "Fit booms (grown to shape; flex in use)", "men/boys"),
    # ... up to step 30; paper notes 30 steps total but does not enumerate all
]


# ── Voyaging network model ────────────────────────────────────────────────────
# Introduction: Before European contact, Pacific shipping was "rhizomatic" —
# each navigator knew local seaways and exchanged knowledge at the edges of range.
# Returns were always planned; proa/drua windward performance guaranteed upwind return.

@dataclass
class VoyagingRoute:
    origin:         str
    destination:    str
    distance_nm:    float
    vessel_type:    str
    known_by:       str   # "oral tradition", "experimental voyage", "historical record"
    notes:          str = ""


HOKULE_A_ROUTE = VoyagingRoute(
    origin="Hawaii",
    destination="Tahiti",
    distance_nm=2500.0,
    vessel_type="catamaran (Hokule'a)",
    known_by="experimental voyage (1976, Mau Piailug navigator)",
    notes="31-day non-stop; reopened seaway last used 400–1400 CE; no instruments",
)


# ── Climate / sustainability argument ─────────────────────────────────────────
# Part III: Pacific island domestic shipping is most expensive per unit distance on earth.
# Paper argues Indigenous sail technology could provide decarbonised connectivity.
# IMO target: ≥50% emissions reduction by 2050 (2018 declaration).

@dataclass
class ShippingChallenge:
    region:               str
    cost_per_unit:        str     # relative descriptor; paper calls it "most expensive"
    vessel_age:           str     # "aged fleet" of imported fossil-fuel ships
    climate_vulnerability: str   # atolls face sea-level rise, cyclones; ships = lifeline
    indigenous_solution:  str    # what traditional design offers


PACIFIC_CHALLENGE = ShippingChallenge(
    region="Pacific Island domestic shipping",
    cost_per_unit="highest per unit distance per capita globally",
    vessel_age="old, inefficient, undermaintained imported fleet",
    climate_vulnerability="atolls face inundation; shipping is only connectivity",
    indigenous_solution="shallow-draft, sail-powered, locally built, carbon-neutral proa/drua",
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_proa_vs_catamaran() -> None:
    # Illustrate the windward-angle advantage of the proa hull form.
    # Paper: catamaran ~70° off wind best; proa <50°; TePuke <55° observed.
    proa_angle  = 50.0   # degrees off wind
    cat_angle   = 70.0   # degrees off wind
    advantage   = cat_angle - proa_angle  # 20° advantage for proa on windward legs
    _ = advantage


def test_example_tntm_reciprocal_pairing() -> None:
    # TNTM: each outward wind position has a paired opposite for the return leg.
    # Vessel design (double-ended proa) mirrors this: bow and stern are interchangeable.
    tntm = make_tntm_skeleton()
    for wp in tntm.wind_positions:
        partner = tntm.wind_positions[wp.opposite]
        assert partner.opposite == wp.index  # reciprocity holds


def test_example_swath_hull_comparison() -> None:
    # Demonstrate the conceptual contrast between Pacific and Western hull strategies.
    assert PACIFIC_HULL.reef_access  is True
    assert WESTERN_HULL.reef_access is False
    assert PACIFIC_HULL.waterplane_area  == "small"
    assert WESTERN_HULL.stability_source == "ballast"


def test_example_vessel_specs() -> None:
    # TePuke: slower than Kalia but remarkable; Kalia: highest performance drua recorded.
    tepuke_angle = TEPUKE.windward_angle_deg
    assert tepuke_angle is not None and tepuke_angle < 60.0
    assert KALIA.max_speed_kts is not None and KALIA.max_speed_kts >= 15.0


def test_example_construction_sequence() -> None:
    # First phase is always food provision (feeding the workforce comes before any hull work).
    first_phase = CONSTRUCTION_PHASES[0]
    assert "garden" in first_phase.description.lower()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Te Aliki Kaveia's full 32-position TNTM named wind list — oral knowledge;
#            the paper describes the structure but does not reproduce all 32 names
# uncovered: Te Lapa (underwater light flashes used for land-finding) — a perceptual
#            phenomenon cited but not mechanically modelled in the paper
# uncovered: Drua construction materials and lashing geometry detail — specialist
#            ethnobotany (Banack & Cox 1987); beyond paper scope
# uncovered: quantitative trade-route economics (bola = fleet of 100; cargo volumes) —
#            historical estimates only; no mathematical model given
# uncovered: IMO decarbonisation projections — policy numbers, not architectural insight
