"""
Nasiri and Mafakheri (2015) — "Qanat water supply systems: a revisit of sustainability perspectives"
Environ Syst Res 4:13. DOI 10.1186/s40068-015-0039-9

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Structural components of a Qanat system (Section: "Qanat system") ─────────

class QanatComponent(Enum):
    MOTHER_WELL = "mother_well"   # initial deep borehole reaching the water table
    GALLERY     = "gallery"       # slightly sloped underground tunnel; main conduit
    SHAFTS      = "shafts"        # vertical access wells along the gallery route
    OUTLET      = "outlet"        # surface emergence point ("Kariz mouth")


@dataclass
class MotherWell:
    """
    The mother well (Section: "Mother well") — first excavation, sets the hydraulic head.
    Located on alluvial deposits at mountain/hill base where the water table is
    naturally protected from surface contamination.
    """
    depth_m: float          # deepest known: >300 m (Gonabad Qanat, ~2,700 years old)
    diameter_m: float       # typical 0.8–1.0 m, hand-dug by Muqannis
    water_table_height_m: float  # must be high enough to sustain gallery slope to outlet


@dataclass
class Gallery:
    """
    The gallery (Section: "Gallery") — the sloped underground tunnel that conveys water
    by gravity from the mother well to the outlet. Cross-section is elliptical.
    """
    length_m: float             # ranges from hundreds of metres to 120 km (Zarach Qanat, Yazd)
    slope_pct: float            # ~0.5 % is typical; see slope trade-off below
    height_m: float             # 1.2–2.0 m (ergonomic minimum for Muqanni access)
    width_m: float              # 0.8–1.0 m
    bed_sealed: bool = False    # mortar lining used in advanced Qanats to reduce erosion
    clay_rings: bool = False    # baked clay rings for loose-soil sections (collapse prevention)


@dataclass
class Shaft:
    """
    Access shaft (Section: "Shafts") — vertical wells at 20–50 m intervals along
    the gallery, used during construction for spoil removal and ventilation, and
    afterward for maintenance access and cleaning.
    """
    spacing_m: float   # 20–50 m between consecutive shafts
    depth_m: float     # increases toward the mother well as gallery goes deeper


@dataclass
class QanatSystem:
    """
    Complete Qanat system (Fig. 1).  Built incrementally from outlet toward mother well
    by Muqannis — craftsmen with empirical geology knowledge passed through apprenticeship.
    """
    mother_well: MotherWell
    gallery: Gallery
    shafts: list[Shaft] = field(default_factory=list)
    outlet_x_m: float = 0.0   # surface coordinate; chosen near villages/farmland


# ── Slope trade-off (Section: "Gallery") ──────────────────────────────────────

def erosion_risk(slope_pct: float) -> float:
    """
    Higher slope → faster flow → more erosive shear stress on gallery walls and bed.
    Returns a relative erosion index (dimensionless; higher = worse).
    Paper states: "Highly sloped tunnels are subject to more erosion as water flows
    at a higher speed."
    """
    # Erosion scales roughly with velocity squared; velocity ∝ sqrt(slope) by Manning.
    return float(slope_pct ** 0.5)   # simplified proxy for wall shear


def sedimentation_risk(slope_pct: float) -> float:
    """
    Lower slope → slower flow → suspended particles drop → sediment accumulation.
    Returns a relative sedimentation index (dimensionless; higher = worse).
    Paper states: "less sloped galleries need frequent maintenance due to sedimentation."
    """
    # Invert the erosion relationship; trade-off is symmetric in log space.
    return float(1.0 / (slope_pct ** 0.5))


def test_example_slope_tradeoff() -> None:
    """
    At ~0.5 % slope the two risks are approximately balanced — the empirical optimum
    used by most Iranian Qanats (Section: "Gallery").
    """
    optimal_slope = 0.5   # percent
    low_slope     = 0.1
    high_slope    = 2.0

    # At optimal slope, erosion and sedimentation risks are moderate
    assert erosion_risk(optimal_slope)       < erosion_risk(high_slope)
    assert sedimentation_risk(optimal_slope) < sedimentation_risk(low_slope)

    # The trade-off: improving one risk worsens the other
    assert erosion_risk(low_slope)           < erosion_risk(high_slope)
    assert sedimentation_risk(low_slope)     > sedimentation_risk(high_slope)


# ── Gravity-driven flow — no operational energy cost (Section: "Sustainability") ──

class WaterSupplyTechnology(Enum):
    QANAT         = "qanat"
    DIESEL_WELL   = "diesel_well"
    ELECTRIC_WELL = "electric_well"


@dataclass
class OperationalProfile:
    """
    Operational energy and cost profile for a water withdrawal technology (Table 2).
    Power need is in horse-power per litre-per-second of yield.
    Withdrawal cost is in 1,000 Rials per cubic metre (at 10 % interest rate).
    """
    technology: WaterSupplyTechnology
    power_hp_per_lps: float          # 0.0 for Qanat — gravity does the work
    cost_per_m3_at_10pct: float      # life-cycle cost including capital amortisation


TECHNOLOGY_PROFILES: dict[WaterSupplyTechnology, OperationalProfile] = {
    WaterSupplyTechnology.QANAT: OperationalProfile(
        technology            = WaterSupplyTechnology.QANAT,
        power_hp_per_lps      = 0.0,   # no pump; gravity conveyance (Section: "Energy efficiency")
        cost_per_m3_at_10pct  = 41.2,  # Haeri 2003; Table 2
    ),
    WaterSupplyTechnology.DIESEL_WELL: OperationalProfile(
        technology            = WaterSupplyTechnology.DIESEL_WELL,
        power_hp_per_lps      = 4.24,
        cost_per_m3_at_10pct  = 89.6,  # Table 2
    ),
    WaterSupplyTechnology.ELECTRIC_WELL: OperationalProfile(
        technology            = WaterSupplyTechnology.ELECTRIC_WELL,
        power_hp_per_lps      = 2.60,
        cost_per_m3_at_10pct  = 67.5,  # Table 2
    ),
}


def test_example_qanat_cost_advantage() -> None:
    """
    Over a full life-cycle the Qanat is the cheapest option and requires zero
    operational power — its only 'fuel' is elevation head stored by geology
    (Section: "Energy efficiency", "Life cycle cost").
    """
    qanat  = TECHNOLOGY_PROFILES[WaterSupplyTechnology.QANAT]
    diesel = TECHNOLOGY_PROFILES[WaterSupplyTechnology.DIESEL_WELL]
    elec   = TECHNOLOGY_PROFILES[WaterSupplyTechnology.ELECTRIC_WELL]

    assert qanat.power_hp_per_lps == 0.0                      # purely passive
    assert qanat.cost_per_m3_at_10pct < elec.cost_per_m3_at_10pct
    assert qanat.cost_per_m3_at_10pct < diesel.cost_per_m3_at_10pct


# ── Water table siting logic (Section: "Mother well") ─────────────────────────

@dataclass
class AquiferSite:
    """
    Candidate site for a mother well.  Suitability requires adequate water table
    height AND sufficient slope to drive gravity flow to the intended outlet.
    """
    distance_to_outlet_m: float
    water_table_elevation_m: float  # above sea level
    outlet_elevation_m: float       # above sea level

    @property
    def hydraulic_slope_pct(self) -> float:
        """
        Slope available between water table and outlet.
        Must exceed minimum threshold (empirically ~0.5 %) to sustain flow.
        """
        if self.distance_to_outlet_m == 0:
            return float("inf")
        rise = self.water_table_elevation_m - self.outlet_elevation_m
        return (rise / self.distance_to_outlet_m) * 100.0

    def is_viable(self, min_slope_pct: float = 0.5) -> bool:
        """
        Paper: "If one of these trial wells could reach the water at a height
        that provides an acceptable slope for water flow toward the Qanat outlet
        it is selected as the mother well."  (Section: "Mother well")
        """
        return (
            self.water_table_elevation_m > self.outlet_elevation_m
            and self.hydraulic_slope_pct >= min_slope_pct
        )


def test_example_site_viability() -> None:
    viable = AquiferSite(
        distance_to_outlet_m    = 5_000,
        water_table_elevation_m = 300.0,
        outlet_elevation_m      = 250.0,
    )
    # slope = (300-250)/5000 * 100 = 1.0 % — above threshold
    assert viable.is_viable()

    too_flat = AquiferSite(
        distance_to_outlet_m    = 20_000,
        water_table_elevation_m = 251.0,
        outlet_elevation_m      = 250.0,
    )
    # slope = (251-250)/20000 * 100 = 0.005 % — below 0.5 % threshold
    assert not too_flat.is_viable()


# ── Water quantity management — seasonal adjustment (Section: "Water quantity") ─

class Season(Enum):
    SPRING = "spring"    # high snowmelt recharge; potential surplus
    SUMMER = "summer"    # peak irrigation demand
    FALL   = "fall"      # lower demand; water savings mode
    WINTER = "winter"    # lowest demand; water savings mode


@dataclass
class QanatOperation:
    """
    Operational adjustments described in Section "Water quantity and availability".
    Qanat operators modulate the gallery opening and use a storage pond at the outlet
    to buffer diurnal (day/night) and seasonal demand variation.
    """
    season: Season
    gallery_opening_fraction: float  # 0.0–1.0; reduced in low-demand seasons
    night_storage_pond_active: bool  # excess night flow diverted to pond for daytime use

    def is_conservation_mode(self) -> bool:
        """Low-demand seasons warrant reduced gallery opening to preserve the aquifer."""
        return self.season in {Season.FALL, Season.WINTER}


def test_example_seasonal_operation() -> None:
    summer_ops = QanatOperation(Season.SUMMER, gallery_opening_fraction=1.0, night_storage_pond_active=True)
    winter_ops = QanatOperation(Season.WINTER, gallery_opening_fraction=0.6, night_storage_pond_active=False)

    assert not summer_ops.is_conservation_mode()
    assert winter_ops.is_conservation_mode()
    assert summer_ops.gallery_opening_fraction > winter_ops.gallery_opening_fraction


# ── Aquifer recharge augmentation (Section: "Water table recharge") ───────────

@dataclass
class UndergroundDam:
    """
    Artificial recharge infrastructure sometimes paired with a Qanat to sustain
    water table level when natural replenishment is insufficient.
    Example: Jandaq Qanat, Iran — dam 25 m long, 1.5 m wide, 7 m deep (Section: "Water table recharge").
    """
    length_m: float    # 25 m for Jandaq example
    width_m: float     # 1.5 m
    depth_m: float     # 7 m

    @property
    def volume_m3(self) -> float:
        return self.length_m * self.width_m * self.depth_m


def test_example_jandaq_dam() -> None:
    jandaq_dam = UndergroundDam(length_m=25.0, width_m=1.5, depth_m=7.0)
    assert jandaq_dam.volume_m3 == 262.5   # 25 × 1.5 × 7


# ── System dynamics causal-loop model (Fig. 2) ────────────────────────────────

class CausalSign(Enum):
    POSITIVE = "+"   # change in source triggers same-direction change in target
    NEGATIVE = "-"   # change in source triggers opposite-direction change in target


class CausalLoop(Enum):
    """
    The three feedback loops identified in Fig. 2.
    CONSERVATION: Qanat share → water conservation → supports Qanat share (reinforcing).
    SCARCITY:     water scarcity → more deep wells → overexploitation → more scarcity (reinforcing).
    BALANCE:      Qanat share ─ deep-well share (balancing — one displaces the other).
    """
    CONSERVATION = "conservation_reinforcing"
    SCARCITY     = "scarcity_reinforcing"
    BALANCE      = "qanat_deepwell_balancing"


class CausalLink(NamedTuple):
    source: str
    target: str
    sign: CausalSign
    loop: CausalLoop


CAUSAL_LINKS: list[CausalLink] = [
    # Reinforcing conservation loop (center of Fig. 2)
    CausalLink("qanat_share",           "water_conservation",      CausalSign.POSITIVE, CausalLoop.CONSERVATION),
    CausalLink("water_conservation",    "qanat_share",             CausalSign.POSITIVE, CausalLoop.CONSERVATION),

    # Reinforcing scarcity/overexploitation loop (right side of Fig. 2)
    CausalLink("deep_well_share",       "groundwater_overexploit", CausalSign.POSITIVE, CausalLoop.SCARCITY),
    CausalLink("groundwater_overexploit","water_scarcity",         CausalSign.POSITIVE, CausalLoop.SCARCITY),
    CausalLink("water_scarcity",        "deep_well_share",         CausalSign.POSITIVE, CausalLoop.SCARCITY),

    # Balancing link between Qanat and deep-well shares
    CausalLink("qanat_share",           "deep_well_share",         CausalSign.NEGATIVE, CausalLoop.BALANCE),
    CausalLink("deep_well_share",       "qanat_share",             CausalSign.NEGATIVE, CausalLoop.BALANCE),
]


def test_example_causal_loop_structure() -> None:
    """
    Fig. 2 contains two reinforcing loops and one balancing relationship.
    The scarcity loop is a vicious cycle: more deep wells → overexploitation
    → scarcity → demand for even more deep wells.
    The conservation loop is virtuous: more Qanats → conservation → sustains Qanats.
    """
    reinforcing = [l for l in CAUSAL_LINKS if l.loop != CausalLoop.BALANCE]
    balancing   = [l for l in CAUSAL_LINKS if l.loop == CausalLoop.BALANCE]

    # Every link in the scarcity loop is positive (self-amplifying)
    scarcity_links = [l for l in reinforcing if l.loop == CausalLoop.SCARCITY]
    assert all(l.sign == CausalSign.POSITIVE for l in scarcity_links)

    # Balancing links are negative in both directions
    assert all(l.sign == CausalSign.NEGATIVE for l in balancing)


# ── Sustainability dimensions (Section: "Sustainability perspectives") ─────────

class SustainabilityDimension(Enum):
    ENERGY_EFFICIENCY    = "energy_efficiency"     # zero operational power
    LIFE_CYCLE_COST      = "life_cycle_cost"        # long service life vs deep-well ~20 yr
    WATER_CONSERVATION   = "water_conservation"     # gravity-limited extraction = no overuse
    SALINITY_CONTROL     = "salinity_control"       # freshwater flush prevents soil salinisation
    COMMUNITY_EMPOWERMENT = "community_empowerment" # participatory water rights management
    CONTAMINATION_AVOIDANCE = "contamination_avoidance"  # deep source, sealed conduit


@dataclass
class SustainabilityAssessment:
    """
    Structured assessment of a water supply technology against the paper's
    sustainability dimensions (Section: "Sustainability perspectives").
    """
    technology: WaterSupplyTechnology
    scores: dict[SustainabilityDimension, int]  # 1 (poor) … 5 (excellent)

    def overall_score(self) -> float:
        return sum(self.scores.values()) / len(self.scores)


def test_example_sustainability_comparison() -> None:
    """
    Qanat scores higher than deep wells across all sustainability dimensions
    identified in the paper.
    """
    qanat_assessment = SustainabilityAssessment(
        technology = WaterSupplyTechnology.QANAT,
        scores = {
            SustainabilityDimension.ENERGY_EFFICIENCY:       5,  # zero power
            SustainabilityDimension.LIFE_CYCLE_COST:         4,  # centuries of use
            SustainabilityDimension.WATER_CONSERVATION:      5,  # gravity-limited flow
            SustainabilityDimension.SALINITY_CONTROL:        4,  # freshwater from mountains
            SustainabilityDimension.COMMUNITY_EMPOWERMENT:   4,  # collective management
            SustainabilityDimension.CONTAMINATION_AVOIDANCE: 4,  # sealed underground conduit
        },
    )
    diesel_assessment = SustainabilityAssessment(
        technology = WaterSupplyTechnology.DIESEL_WELL,
        scores = {
            SustainabilityDimension.ENERGY_EFFICIENCY:       1,  # continuous fuel use
            SustainabilityDimension.LIFE_CYCLE_COST:         2,  # ~20-yr lifespan + spares
            SustainabilityDimension.WATER_CONSERVATION:      1,  # pump at will → overuse
            SustainabilityDimension.SALINITY_CONTROL:        2,
            SustainabilityDimension.COMMUNITY_EMPOWERMENT:   2,  # individual permits
            SustainabilityDimension.CONTAMINATION_AVOIDANCE: 3,
        },
    )
    assert qanat_assessment.overall_score() > diesel_assessment.overall_score()


# ── Historical decline dynamics (Section: "Challenges and issues", Table 1) ───

class DeclineDriver(Enum):
    """Factors contributing to declining Qanat share in water supply."""
    RURAL_URBAN_MIGRATION   = "rural_urban_migration"      # reduces maintenance workforce
    DEEP_WELL_PROLIFERATION = "deep_well_proliferation"    # lowers water table; dries Qanats
    WATER_TABLE_DROP        = "water_table_drop"           # dewatering from overexploitation
    CLIMATE_CHANGE          = "climate_change"             # reduced recharge rates
    CONSTRUCTION_TIME       = "construction_time"          # years vs months for a deep well
    LACK_OF_FUNDING         = "lack_of_funding"            # heritage maintenance gap


class QanatStatusRecord(NamedTuple):
    """One row from Table 1: national Qanat census snapshots in Iran."""
    decade: str
    active_count: int
    annual_discharge_bcm: float   # billion cubic metres


IRAN_QANAT_STATUS: list[QanatStatusRecord] = [
    QanatStatusRecord("1950s", 21_000, 18.1),
    QanatStatusRecord("1970s", 22_000,  7.7),   # count held but discharge halved
    QanatStatusRecord("2008",  18_400,  7.5),
]


def test_example_decline_trajectory() -> None:
    """
    Discharge fell dramatically even while count was stable (1950s→1970s),
    indicating individual Qanats were drying up or losing yield — consistent
    with water table decline from deep-well overexploitation.
    """
    fifties = IRAN_QANAT_STATUS[0]
    seventies = IRAN_QANAT_STATUS[1]
    modern  = IRAN_QANAT_STATUS[2]

    # Discharge more than halved from 1950s to 1970s
    assert seventies.annual_discharge_bcm < fifties.annual_discharge_bcm / 2

    # Count slightly higher in 1970s but discharge was already collapsed
    assert seventies.active_count >= fifties.active_count
    assert seventies.annual_discharge_bcm < fifties.annual_discharge_bcm

    # Modern count lower than either historical baseline
    assert modern.active_count < seventies.active_count


# ── Hybrid well concept (Section: "Water conservation") ───────────────────────

@dataclass
class HybridWell:
    """
    A Qanat-like gallery attached to a deep well to increase well yield in
    low-yielding aquifers where a Qanat alone is insufficient (Helweg 1973,
    cited in Section "Water conservation"). The gallery extends the effective
    capture zone without requiring pump power proportional to well depth.
    """
    gallery_length_m: float   # lateral gallery captures a wider aquifer cross-section
    well_depth_m: float       # depth to intersect the water table
    gallery_slope_pct: float  # same optimisation as standalone Qanat gallery


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GIS and remote sensing for mother-well siting — paper notes these
#            modern tools can cut cost/time but gives no quantitative model
# uncovered: coliform contamination risk model — mentioned qualitatively only;
#            no data or formula given
# uncovered: water rights allocation mechanism — noted as socially important
#            but no formal distribution algorithm is described in the paper
# uncovered: inter-basin transmission pipes — cited as an alternative but not
#            structurally analysed
