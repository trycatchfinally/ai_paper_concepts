"""
Sabir (2023) — "Irrigation System in Ancient Mesopotamia"
Athens Journal of History, Vol. 10, pp. 1–16.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple


# ── Geographic framing ────────────────────────────────────────────────────────

class Region(Enum):
    NORTHERN_ASSYRIA  = auto()   # hilly, rain-fed, wheat/cattle viable
    SOUTHERN_BABYLONIA = auto()  # flat alluvium, beyond rain-fed limit, requires irrigation
    AKKAD             = auto()   # northern Babylonian river plain
    DELTA_PLAIN       = auto()   # southerly delta, marshes ("Ahwar"), saline risk


@dataclass
class RiverProfile:
    name: str
    length_km: int
    source: str             # "Kurdistan/Taurus mountains"
    flood_months: list[str] # months when snowmelt peaks
    primary_tributaries: list[str]
    commercial_importance: str  # relative navigability / depth


def test_example_river_profiles() -> None:
    # §"Tigris River" and §"Euphrates River": two rivers with different hydraulic characters
    tigris = RiverProfile(
        name="Tigris",
        length_km=1900,
        source="Lake Van / Kurdistan mountains",
        flood_months=["April", "May", "June"],  # snowmelt from Taurus/Zagros
        primary_tributaries=["Great Zab", "Little Zab", "Diyala"],
        commercial_importance="high — deeper channel, better navigation",
    )
    euphrates = RiverProfile(
        name="Euphrates",
        length_km=2700,
        source="Eastern Turkey high mountains",
        flood_months=["April", "May", "June"],
        primary_tributaries=[],  # exotic stream; no major tributaries in lower Mesopotamia
        commercial_importance="limited — shallow, flat-bottomed boats only",
    )
    # Both converge at Shatt al-Arab before entering the Persian Gulf
    assert tigris.length_km < euphrates.length_km
    # Lower Mesopotamia was primarily irrigated from the Euphrates (§"Water Resources")
    assert euphrates.name == "Euphrates"


# ── Seasonal water-timing mismatch ────────────────────────────────────────────

class SeasonalState(Enum):
    WINTER_DRY   = auto()   # rivers at low volume; some rain; crop growth window
    SPRING_FLOOD = auto()   # snowmelt peaks Apr–Jun; AFTER main crop harvest in April
    SUMMER_DRY   = auto()   # extreme heat (up to 50 °C); rivers reduced to stagnant meanders
    AUTUMN_TRANSITION = auto()


@dataclass
class AgriculturalCalendar:
    main_crop_harvest_month: str   # "April" — barley/wheat harvest
    peak_flood_months: list[str]   # ["April", "May", "June"] — paradoxically late
    growing_season: list[str]      # months requiring reliable water supply


def test_example_timing_mismatch() -> None:
    # §"Temperate and Climate Change": the central problem — flood arrives AFTER harvest
    # This is not a gift but a hazard; water arrives when it is no longer useful
    calendar = AgriculturalCalendar(
        main_crop_harvest_month="April",
        peak_flood_months=["April", "May", "June"],
        growing_season=["November", "December", "January", "February", "March"],
    )
    # Flood peak overlaps harvest, then soil bakes dry through summer
    overlap = set(calendar.peak_flood_months) & {calendar.main_crop_harvest_month}
    assert "April" in overlap  # the mismatch: flood arrives at harvest, not at planting


# ── Irrigation infrastructure components ─────────────────────────────────────

class InfrastructureComponent(Enum):
    CANAL         = auto()  # human-dug channel diverting river water to fields
    LEVEE         = auto()  # earthen embankment holding back flood; natural or artificial
    RESERVOIR     = auto()  # storage basin buffering seasonal surplus for dry months
    DYKE          = auto()  # flood-control barrier protecting settlements
    SLUICE        = auto()  # regulator gate controlling flow rate between segments
    FEEDER_DITCH  = auto()  # small last-mile channel from canal to individual fields


@dataclass
class CanalSegment:
    upstream_source: str          # river or reservoir feeding this segment
    downstream_target: str        # field, settlement, or next canal
    silt_deposition_rate: str     # "high" — the primary maintenance burden
    maintenance_action: str       # "periodic dredging; eventually excavate parallel canal"


def test_example_canal_silt_problem() -> None:
    # §"Agricultural Techniques": canals fill with silt quickly, require constant dredging
    # When spoil banks grew too high, a parallel canal had to be dug alongside the old one
    seg = CanalSegment(
        upstream_source="Euphrates",
        downstream_target="agricultural fields near Ur",
        silt_deposition_rate="high",
        maintenance_action="dredge periodically; excavate parallel canal when banks overflow",
    )
    assert "parallel canal" in seg.maintenance_action


class LeveeType(Enum):
    NATURAL  = auto()   # formed by repeated flooding depositing alluvium (3–4 m above flood basin)
    SUMERIAN = auto()   # artificial; built by packing mud around fir-hardened reed bundles


def test_example_levee_construction() -> None:
    # §"Agricultural Techniques": Sumerians replicated natural levees artificially
    # Reed bundles fired for hardness, bound, then packed with mud — composite construction
    levee_type: LeveeType = LeveeType.SUMERIAN
    core_material: str = "fir-hardened reeds tied together"
    packing: str = "mud"
    height_above_flood_basin_m: float = 3.5  # natural levees reach 3–4 m (§"Water Resources")
    assert levee_type == LeveeType.SUMERIAN
    assert core_material.startswith("fir-hardened reeds")
    assert packing == "mud"
    assert height_above_flood_basin_m > 0


# ── Water-distribution network topology ──────────────────────────────────────

@dataclass
class IrrigationNetwork:
    """
    The full branching network: river → main canal → branch canals → feeder ditches → fields.
    Paper §"Agricultural Techniques": Sumerians first cut canals between the two rivers,
    routing water from one river across fields to the other river as drain.
    """
    source_river: str
    main_canals: list[str]
    storage_reservoirs: list[str]
    drain_river: str                    # water exits to second river (Tigris or Euphrates)
    inter_village_extent: bool          # True: network crosses village boundaries


def test_example_network_structure() -> None:
    network = IrrigationNetwork(
        source_river="Euphrates",
        main_canals=["Irnina branch", "Zubi branch", "Kish branch"],  # 3rd–2nd mill. BCE channels
        storage_reservoirs=["large storage basins near fields"],
        drain_river="Tigris",
        inter_village_extent=True,  # the political consequence (§"Difficulties")
    )
    # Once the network crossed village boundaries, maintenance became a collective-action problem
    assert network.inter_village_extent is True


# ── Emergence of centralized governance ──────────────────────────────────────

class GovernanceDriver(Enum):
    CANAL_CONSTRUCTION   = auto()   # large-scale digging requires coordinated labor
    SILT_MAINTENANCE     = auto()   # recurring dredging across multiple villages
    WATER_ALLOCATION     = auto()   # dispute resolution; rationing in dry years
    ARMY_TRANSPORT       = auto()   # canals also moved troops; military interest
    LABOR_ACCOUNTING     = auto()   # Babylonian math used to compute wages (§"Techniques")


@dataclass
class CentralizedStateFeature:
    feature: str
    enabled_by: GovernanceDriver
    evidence: str


def test_example_irrigation_state_link() -> None:
    # §Introduction and §Conclusions: large-scale irrigation is argued to be a precondition
    # for state formation — the "hydraulic hypothesis" framing in the paper
    features = [
        CentralizedStateFeature(
            feature="full-time labor specialization",
            enabled_by=GovernanceDriver.CANAL_CONSTRUCTION,
            evidence="surplus food freed workers from farming",
        ),
        CentralizedStateFeature(
            feature="water law and dispute resolution",
            enabled_by=GovernanceDriver.WATER_ALLOCATION,
            evidence="government legislation for water distribution mentioned in paper",
        ),
        CentralizedStateFeature(
            feature="mathematical wage accounting",
            enabled_by=GovernanceDriver.LABOR_ACCOUNTING,
            evidence="Babylonian mathematicians computed canal-worker salaries (Muroi, cited §Techniques)",
        ),
        CentralizedStateFeature(
            feature="canal as military supply line",
            enabled_by=GovernanceDriver.ARMY_TRANSPORT,
            evidence="canals useful for transporting goods and armies (§Techniques)",
        ),
    ]
    drivers = {f.enabled_by for f in features}
    assert GovernanceDriver.LABOR_ACCOUNTING in drivers


# ── Division of labor as emergent consequence ─────────────────────────────────

class Occupation(NamedTuple):
    title: str
    prerequisite: str   # what irrigation-enabled surplus made this role possible


def test_example_division_of_labor() -> None:
    # §Introduction: "division of labor" — paper's term for occupational specialization
    # Irrigation surplus → food security → workers freed from subsistence farming
    new_occupations: list[Occupation] = [
        Occupation("craftworker",         "food surplus from irrigated fields"),
        Occupation("religious figure",    "temple institutions funded by surplus"),
        Occupation("government employee", "administrative apparatus for water management"),
        Occupation("merchant",            "surplus goods traded via river/canal transport"),
    ]
    assert all(o.prerequisite for o in new_occupations)
    # All depend on the chain: irrigation → surplus → freed labor → specialization
    titles = [o.title for o in new_occupations]
    assert "craftworker" in titles


# ── Agricultural technology progression ──────────────────────────────────────

class ToolMaterial(Enum):
    CLAY   = auto()   # earliest tools: clay sickles, hoes
    COPPER = auto()   # intermediate period
    BRONZE = auto()   # copper + tin alloy; widespread by 2500 BCE


@dataclass
class FarmingInnovation:
    name: str
    approximate_date_bce: int | None
    material: ToolMaterial | None
    productivity_effect: str


def test_example_technology_progression() -> None:
    # §"Agricultural Techniques": sequential tool and technique improvements
    innovations = [
        FarmingInnovation("clay/copper sickles and hoes",  None,  ToolMaterial.CLAY,   "basic cultivation"),
        FarmingInnovation("bronze-tipped plows",           2500,  ToolMaterial.BRONZE, "faster soil turning → larger fields"),
        FarmingInnovation("seed funnel attached to plow",  None,  None,                "simultaneous plowing and planting; fewer workers needed"),
        FarmingInnovation("canal irrigation",              7000,  None,                "reliable water supply in sub-desert zone; scale agriculture"),
    ]
    # Bronze adoption quantified at 2500 BCE; canal irrigation estimated 7000 years ago
    bronze_plow = next(i for i in innovations if "bronze" in i.name)
    assert bronze_plow.approximate_date_bce == 2500


# ── Salinization and long-run degradation ─────────────────────────────────────

@dataclass
class LandDegradationProcess:
    mechanism: str
    geographic_zone: str
    modern_scale: str   # current extent compared to historical


def test_example_salinization_risk() -> None:
    # §"Water Resources": Aeolian landforms including deflation basins "undergo intense
    # salinization"; marshlands now ~1/10 of former territory
    degradation = LandDegradationProcess(
        mechanism=(
            "Irrigation raises water table; evaporation concentrates salts in topsoil. "
            "Aeolian deflation removes dried salt crust, spreads salinity."
        ),
        geographic_zone="southern alluvial plain, areas removed from active fluvial deposition",
        modern_scale="marshlands (Ahwar) reduced to ~10% of former territory",
    )
    assert "10%" in degradation.modern_scale


# ── Collective-action problem and village interdependence ─────────────────────

@dataclass
class CollectiveActionChallenge:
    problem: str
    consequence_if_unresolved: str
    resolution_mechanism: str


def test_example_collective_action() -> None:
    # §"Difficulties in Building and Maintaining a Complex Irrigation":
    # a single clogged canal could spoil the whole network; maintenance required
    # inter-village coordination — the proximate cause of centralized authority
    challenge = CollectiveActionChallenge(
        problem="silt clogs any canal segment; one failure propagates to whole network",
        consequence_if_unresolved="crop failure across all villages sharing the canal",
        resolution_mechanism=(
            "workers drawn from multiple villages; shared reservoir balancing; "
            "eventually government oversight and water law"
        ),
    )
    assert "multiple villages" in challenge.resolution_mechanism


# ── Channel avulsion and landscape instability ────────────────────────────────

class AvulsionEra(NamedTuple):
    period: str
    event: str
    source: str   # cited in paper


def test_example_euphrates_avulsions() -> None:
    # §"Euphrates River": repeated channel migrations from 3rd mill. BCE onward
    # Avulsions near Sippar/Fallujah; westward shift produced new dominant branches
    avulsions: list[AvulsionEra] = [
        AvulsionEra("3rd millennium BCE",  "Irnina/Zubi/Kish branches active",        "Morozova 2005"),
        AvulsionEra("2nd millennium BCE",  "Babylonian branch becomes dominant; westward shift", "Morozova 2005"),
        AvulsionEra("1st millennium BCE",  "Pallukkatu branch appears west of Babylonian branch", "Morozova 2005"),
    ]
    assert len(avulsions) == 3
    # Channel migration forced repeated re-engineering of canal intakes
    assert all("BCE" in a.period for a in avulsions)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: shaduf and other water-lifting devices — paper does not describe lifting
#            technology; focuses on gravity-fed canal networks
# uncovered: specific Sumerian administrative texts / clay tablet records — cited
#            indirectly (Muroi on wage accounting) but not analyzed in detail
# uncovered: cross-cultural comparison with Egyptian and Indus Valley irrigation —
#            mentioned in introduction as motivation but not developed in the paper
# uncovered: quantitative crop yield data — paper discusses surplus qualitatively
#            only; no yield figures or field-size statistics are given
# uncovered: legal codes governing water rights (e.g. Code of Hammurabi) — implied
#            by "government legislation" mention but not examined in this paper
