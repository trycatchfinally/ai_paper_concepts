"""
De Feo et al. (2013) — "Historical and Technical Notes on Aqueducts from Prehistoric to Medieval Times"
Water 2013, 5, 1996–2025; doi:10.3390/w5041996

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

# ── Civilizational Timeline ────────────────────────────────────────────────────
# Paper traces aqueduct development over ~5500 years across multiple civilizations.
# Table 3 and Table 4 catalog specific aqueducts with quantitative attributes.

class Era(Enum):
    BRONZE_AGE          = auto()   # ca. 3300–1100 BC  — Mesopotamia, Minoan Crete
    ANCIENT_EGYPT       = auto()   # ca. 3000–67 BC    — lift irrigation, no gravity aqueducts
    INDUS_VALLEY        = auto()   # ca. 2600–1900 BC  — subterranean urban plumbing
    PRE_COLUMBIAN       = auto()   # ca. 2600 BC–1530 AD — Maya, Nazca, Inca
    CHINESE_DYNASTIES   = auto()   # ca. 770 BC–1911 AD — open canal systems
    HITTITE             = auto()   # ca. 1700–1180 BC  — conical ceramic pipes, dams
    URARTU              = auto()   # ca. 1000–700 BC   — carved-bedrock channels
    PERSIAN             = auto()   # 550–331 BC        — qanat invention and diffusion
    ETRUSCAN            = auto()   # ca. 800–100 BC    — qanat-like tunnels, drainage
    HELLENIC            = auto()   # ca. 480–67 BC     — Eupalinos, Pergamon siphon
    NABATAEAN           = auto()   # concurrent with Hellenistic — desert spring tapping
    ROMAN               = auto()   # ca. 50–300 AD apex — scale, opus signinum, lead pipes
    BYZANTINE           = auto()   # ca. 300–1453 AD   — repair/extension of Roman system
    MEDIEVAL            = auto()   # ca. 500–1500 AD   — local cisterns, Bottini
    OTTOMAN             = auto()   # ca. 14th–20th c.  — re-introduced large-scale aqueducts


# ── Water Source Typology ──────────────────────────────────────────────────────
# Section 2, Table 1: sources used by Bronze Age civilizations.

class WaterSourceType(Enum):
    RIVER_CANAL          = auto()  # short canal connected to permanent river
    FLOOD_STORAGE        = auto()  # canals + reservoirs storing seasonal flood water
    RAINWATER_HARVESTING = auto()  # gutters and cisterns collecting rainfall
    WELLS                = auto()  # dug wells accessing groundwater
    SPRING_AQUEDUCT      = auto()  # gravity aqueduct from spring at altitude
    UNDERGROUND_CISTERN  = auto()  # subsurface cistern filled manually or by runoff
    SPRINGS              = auto()  # direct spring collection


# ── Aqueduct Conveyance Types ─────────────────────────────────────────────────
# Paper definition (Section 1): an aqueduct is any artificial structure
# (channel, canal, pipeline, inverted siphon, reservoir, tunnel) that conveys
# water from source to target.

class ConveyanceType(Enum):
    OPEN_CHANNEL        = auto()   # surface-flow masonry channel following contours
    BURIED_CHANNEL      = auto()   # masonry channel covered with soil
    TERRACOTTA_PIPE     = auto()   # fired-clay pipes (Minoan, Hittite, Hellenic)
    LEAD_PIPE           = auto()   # pressurized lead pipe, Western Roman Empire
    STONE_SIPHON        = auto()   # hollowed ashlar blocks, Eastern Roman Empire
    QANAT_TUNNEL        = auto()   # subterranean gravity-drain with vertical shaft access
    ROCK_CUT_CHANNEL    = auto()   # channel excavated directly in bedrock


# ── Qanat Structure ───────────────────────────────────────────────────────────
# Sections 3, 6.4: qanat — series of well-like vertical shafts connected by
# a gently sloping tunnel. Invented ca. 7th c. BC in Iran; spread under
# Persian Empire. Different from an aqueduct tunnel: qanat collects water
# at/below groundwater level; aqueduct transports water captured elsewhere.

@dataclass
class QanatSegment:
    shaft_depth_m: float           # depth of vertical access shaft at this station
    tunnel_length_to_next_m: float # horizontal distance to next shaft
    slope_percent: float           # gradient of connecting tunnel (gentle, gravity-fed)


@dataclass
class Qanat:
    name: str
    origin_region: str
    total_length_km: float
    segments: list[QanatSegment] = field(default_factory=list)
    # Distinguishing feature: entirely a water-collecting system below groundwater;
    # water drains by gravity — no pumping required (Section 3).


# ── Inverted Siphon ───────────────────────────────────────────────────────────
# Sections 6.6, 6.8: inverted siphon — pressurized pipe crossing a valley
# or depression, using potential energy difference to push water uphill on
# the far side. Named "inverted" because the pipe dips down then rises.
# Key examples: Pergamon (~180 m pressure head, lead, 200 BC); Aspendos
# (triple siphon, limestone blocks, 3rd c. AD).

@dataclass
class InvertedSiphon:
    aqueduct_name: str
    pipe_material: str             # "lead", "limestone_ashlar", "terracotta"
    max_pressure_head_m: float     # maximum hydrostatic head the siphon must withstand
    length_km: float
    # Aspendos detail: perforated limestone blocks with 28 cm central hole;
    # block ends cut to socket attachments; lime-oil sealant (Section 6.8, [54]).
    tower_count: int = 0           # air-escape towers (Aspendos used 2 towers + acropolis)


# ── Roman Channel Cross-Section ───────────────────────────────────────────────
# Section 6.8, Figure 10: standard Roman buried masonry channel construction.
# Floor and sidewalls lined with opus signinum (waterproof red cement) with
# quarter-round fillets at wall-floor junction. Channel typically half to
# two-thirds full during operation.

@dataclass
class RomanChannelSection:
    internal_width_m: float
    internal_height_m: float
    vault_type: str                    # "semi_circular", "pointed_arch" (medieval)
    lining: str = "opus_signinum"      # characteristic red waterproof cement
    quarter_round_fillet: bool = True  # seals wall-floor joint against leakage
    # Carbonate (calcite) deposits accumulate inside; used for dating and
    # paleoclimate reconstruction (Section 6.8, [62]).
    fill_fraction: float = 0.6         # typically 0.5–0.67 full during operation


# ── Aqueduct Bridge ───────────────────────────────────────────────────────────
# Section 6.8: bridges used to cross valleys up to ~50 m deep.
# Segovia: 1200 m long, 35 m max height, 166 pillars, 1st c. AD.

@dataclass
class AqueductBridge:
    name: str
    location: str
    max_height_m: float
    length_m: float
    arch_type: str          # "semi_circular" (Roman) or "pointed" (medieval/Ottoman)
    tier_count: int         # 1 = single tier; 3 = triple tier for deepest valleys
    pillar_count: int = 0


# ── Aqueduct Record ───────────────────────────────────────────────────────────
# Structured summary of an individual aqueduct, drawing from Tables 2–4.

@dataclass
class AqueductRecord:
    name: str
    location: str
    civilization: Era
    construction_period: str           # e.g. "530–520 BC", "1st century AD"
    length_km: Optional[float]         # None when unknown
    flow_rate_m3_per_day: Optional[float]
    source_type: WaterSourceType
    primary_conveyance: ConveyanceType
    slope_cm_per_km: Optional[float]   # gradient; Nîmes famously ~8 cm/km (0.008%)
    includes_siphon: bool = False
    includes_tunnel: bool = False
    includes_bridge: bool = False


# ── Slope Engineering ─────────────────────────────────────────────────────────
# Section 6.8: Roman surveyors achieved extremely gentle, regular slopes
# without modern geodetic equipment. The Nîmes aqueduct maintained ~8 cm/km
# slope over long sections — an exceptional precision achievement.
# Three design constraints driven by slope (Section 6.8):
#   1. Need for regular slope throughout
#   2. Must cross valleys (bridges, siphons, tunnels)
#   3. Delivery head maximized in city water tower for distribution

def compute_head_loss_m(slope_cm_per_km: float, length_km: float) -> float:
    """
    Total elevation drop from slope and length.
    slope_cm_per_km: hydraulic gradient expressed as cm per km
    Returns metres of head loss (positive = downhill flow direction).
    """
    slope_m_per_m = (slope_cm_per_km / 100) / 1000   # convert cm/km → m/m
    return slope_m_per_m * length_km * 1000           # total drop in metres


# ── Hydraulic Lift Devices (Egypt / Nile) ─────────────────────────────────────
# Section 3: Egypt could not build gravity aqueducts (no elevated water sources).
# Instead used mechanical lift devices for agriculture.

class EgyptianLiftDevice(Enum):
    SHADUF         = auto()  # counterweighted pole + rope + bucket; human-powered
    TANBUR         = auto()  # Archimedes' screw (called "tanbur" in Egyptian context)
    SAQIYA         = auto()  # animal-powered waterwheel


# ── Underground Gallery (Nazca Puquios) ──────────────────────────────────────
# Section 5: Nazca culture (100 BC–800 AD) built underground galleries called
# "puquios" — stone-covered channels collecting groundwater and conducting it
# to arid surface zones via spiral-formed descending ramp access points.

@dataclass
class NazcaPuquio:
    length_m: float            # typically 500–1500 m
    depth_m: float             # typically 10–20 m below ground
    cross_section_m2: float    # average ~1 m² (narrow gallery)
    shaft_spacing_m: float     # 10–180 m between access openings
    # Terminates in a cocha (reservoir) from which water distributed via
    # open irrigation channels for agriculture.


# ── Roman Supply Network (Multi-Branch) ──────────────────────────────────────
# Section 6.8: Serino (Aqua Augusta) aqueduct — longest in Southern Italy.
# 96 km main channel, 7 branches to towns including Pompeii, Herculaneum,
# Puteoli. Ended in Piscina Mirabilis (12,600 m³ reservoir, Misenum).
# Most aqueducts had one source and one target; Serino was notable exception.

@dataclass
class AqueductNetwork:
    name: str
    main_channel_length_km: float
    branches: list[str]            # named branch targets
    terminal_reservoir_name: Optional[str]
    terminal_reservoir_capacity_m3: Optional[float]
    daily_flow_m3: Optional[float]

SERINO_AQUEDUCT = AqueductNetwork(
    name="Aqua Augusta (Serino)",
    main_channel_length_km=96.0,
    branches=["Nola", "Pompeii", "Acerra", "Herculaneum", "Atella",
              "Pausillipon", "Nisida", "Puteoli", "Cumae", "Baiae"],
    terminal_reservoir_name="Piscina Mirabilis",
    terminal_reservoir_capacity_m3=12_600.0,
    daily_flow_m3=None,
)

# Rome itself: 11 aqueducts over 500 years, combined 500+ km, 1.13 × 10⁶ m³/day
ROME_SUPPLY_SUMMARY = {
    "aqueduct_count": 11,
    "total_length_km": 500,
    "total_daily_flow_m3": 1_130_000,
    "daily_per_capita_liters": 200,   # to 500 L/person — public baths dominant use
}


# ── Tunnel Construction Techniques ────────────────────────────────────────────
# Section 6.8: Two main tunnel approaches:
#   1. Qanat-fashion: vertical shafts at regular intervals, connected underground.
#   2. Two-heading: excavation from both mountain sides simultaneously
#      (e.g., Eupalinos of Samos, Anio Novus, Saldae aqueduct).
# Gallery tunnel variant: shafts driven horizontally into steep rock faces
# (e.g., Gadara, Jordan — longest gallery tunnel, 92 km).

class TunnelMethod(Enum):
    QANAT_FASHION     = auto()  # vertical shafts + connecting underground gallery
    DUAL_HEADING      = auto()  # simultaneous excavation from two mountain faces
    GALLERY_OBLIQUE   = auto()  # horizontal shafts into steep walls, avoiding landslides
    ROCK_CUT_OPEN     = auto()  # open gully excavated from above in steep/rock terrain


@dataclass
class AqueductTunnel:
    name: str
    method: TunnelMethod
    length_km: float
    # Eupalinos (Samos): 1036 m tunnel, dual-heading, completed ca. 520 BC;
    # in use until ~5th c. AD (Section 6.6).


# ── Carbonate Deposit Analysis ────────────────────────────────────────────────
# Section 6.8: carbonate (calcite) layers accumulate inside Roman aqueduct
# channels. Used for: relative dating, construction/maintenance history,
# water quality/quantity estimation, paleoclimate reconstruction, earthquake
# detection. Last deposit layer indicates gradual decay when maintenance ceased.

@dataclass
class CarbonateLayer:
    layer_index: int           # stratigraphic position (0 = oldest)
    thickness_mm: float
    isotopic_signature: str    # δ¹⁸O, δ¹³C — encodes climate/temperature
    lamination_type: str       # "annual", "seasonal", or "aperiodic"
    # Seismic events produce characteristic disruption signatures [63]


# ── Civilizational Technology Transfer ────────────────────────────────────────
# Section 9 (Discussion): the paper's central thesis — aqueduct technology
# propagated and was adapted across civilizations rather than invented independently
# in most cases. Key transmission chains identified:
#
#   Minoan → Mycenaean → Hellenic → Roman
#   Persian qanat → Chinese Xinjiang, Central Asia, Byzantine Syria/Jordan
#   Roman → Byzantine → Ottoman (Istanbul, 16th c. Sinan works)
#
# Independent parallel invention also documented:
#   Maya (Palenque) — empirical knowledge of closed-channel pressure
#   Nazca — puquio galleries
#   Pre-Inca — Cumbe Mayo channel (1500 BC, 9 km, volcanic rock)

@dataclass
class TechnologyTransferEdge:
    source_civilization: Era
    target_civilization: Era
    technology: str                # e.g. "qanat", "inverted_siphon", "opus_signinum"
    evidence_type: str             # "archaeological", "historical_record", "typological"
    approximate_date: str


KNOWN_TRANSFER_EDGES: list[TechnologyTransferEdge] = [
    TechnologyTransferEdge(Era.PERSIAN, Era.CHINESE_DYNASTIES,
                           "qanat", "historical_record", "ca. 1st c. BC"),
    TechnologyTransferEdge(Era.ROMAN, Era.BYZANTINE,
                           "channel_aqueduct", "archaeological", "ca. 4th c. AD"),
    TechnologyTransferEdge(Era.BYZANTINE, Era.OTTOMAN,
                           "large_scale_aqueduct", "historical_record", "ca. 15th c. AD"),
    TechnologyTransferEdge(Era.HELLENIC, Era.ROMAN,
                           "inverted_siphon", "archaeological", "ca. 2nd c. BC"),
]


# ── Ottoman Distinctive Features ─────────────────────────────────────────────
# Section 8: Ottoman aqueducts share identifiable structural vocabulary:
#   - Numerous arched bridges combining pointed and regular arches
#   - Metal and wooden tensile strengthening elements
#   - Covered and underground conduits
#   - Maintenance exempted from taxation (social incentive mechanism)

@dataclass
class OttomanAqueductFeatures:
    mixed_arch_types: bool = True          # pointed + semi-circular in same branch
    tensile_elements: list[str] = field(
        default_factory=lambda: ["metal_ties", "wooden_ties"])
    maintenance_tax_exemption: bool = True # both Muslim and Christian workers exempted


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_qanat_gravity_flow() -> None:
    # Illustrates how a qanat delivers water without pumping via gentle downslope.
    qanat = Qanat(
        name="Kharga Oasis qanat",
        origin_region="Iran / Achaemenid Persia",
        total_length_km=18.0,   # maximum documented length (Section 3)
        segments=[
            QanatSegment(shaft_depth_m=20, tunnel_length_to_next_m=100, slope_percent=0.5),
            QanatSegment(shaft_depth_m=15, tunnel_length_to_next_m=100, slope_percent=0.5),
        ],
    )
    assert qanat.total_length_km <= 18.0


def test_example_nimes_slope_precision() -> None:
    # Illustrates the extraordinary precision of Roman gradient control.
    # Nîmes aqueduct: ~8 cm/km slope over tens of km (Section 6.8).
    drop = compute_head_loss_m(slope_cm_per_km=8.0, length_km=50.0)
    # 50 km at 8 cm/km → 4 m total drop
    assert abs(drop - 4.0) < 0.01


def test_example_aspendos_siphon() -> None:
    # Models the Aspendos triple inverted siphon (3rd c. AD).
    # Three siphons crossed a 1.5 km valley; pressure pipeline of perforated
    # limestone blocks (Section 6.8).
    siphon = InvertedSiphon(
        aqueduct_name="Aspendos",
        pipe_material="limestone_ashlar_perforated",
        max_pressure_head_m=30.0,    # valley depth estimate
        length_km=1.5,
        tower_count=2,               # two intermediate towers for air escape
    )
    assert siphon.tower_count == 2


def test_example_pergamon_high_pressure_siphon() -> None:
    # Pergamon siphon: 3 km long, 180 m pressure head, lead pipes (ca. 200 BC).
    # At 180 m head, gauge pressure ≈ 1.8 MPa — remarkable for ancient lead pipe.
    siphon = InvertedSiphon(
        aqueduct_name="Madradag (Pergamon)",
        pipe_material="lead",
        max_pressure_head_m=180.0,
        length_km=3.0,
        tower_count=0,
    )
    pressure_pa = siphon.max_pressure_head_m * 9_810   # ρgh with ρ=1000, g=9.81
    assert pressure_pa > 1_700_000  # > 1.7 MPa


def test_example_roman_channel_cross_section() -> None:
    # Standard Roman channel: masonry, opus signinum lining, half-full operation.
    section = RomanChannelSection(
        internal_width_m=0.6,
        internal_height_m=1.2,
        vault_type="semi_circular",
        fill_fraction=0.6,
    )
    wetted_area_m2 = section.internal_width_m * (section.internal_height_m * section.fill_fraction)
    assert wetted_area_m2 < section.internal_width_m * section.internal_height_m


def test_example_aqueduct_record_eupalinos() -> None:
    # Eupalinos tunnel of Samos: dual-heading, 1036 m tunnel section, started 530 BC.
    record = AqueductRecord(
        name="Eupalinos",
        location="Samos, Greece",
        civilization=Era.HELLENIC,
        construction_period="530–520 BC",
        length_km=2.8,            # total aqueduct length > 2800 m
        flow_rate_m3_per_day=None,
        source_type=WaterSourceType.SPRING_AQUEDUCT,
        primary_conveyance=ConveyanceType.QANAT_TUNNEL,
        slope_cm_per_km=None,
        includes_tunnel=True,
    )
    assert record.civilization == Era.HELLENIC


def test_example_technology_transfer_chain() -> None:
    # Shows how qanat technology spread from Persia to China.
    persian_to_china = [e for e in KNOWN_TRANSFER_EDGES
                        if e.source_civilization == Era.PERSIAN
                        and e.target_civilization == Era.CHINESE_DYNASTIES]
    assert len(persian_to_china) == 1
    assert persian_to_china[0].technology == "qanat"


def test_example_serino_multi_branch_network() -> None:
    # Serino aqueduct: exceptional multi-target network supplying 10+ towns.
    assert len(SERINO_AQUEDUCT.branches) >= 7
    assert SERINO_AQUEDUCT.terminal_reservoir_capacity_m3 == 12_600.0


def test_example_rome_per_capita_consumption() -> None:
    # Roman baths drove per-capita water use of 200–500 L/day.
    per_capita = ROME_SUPPLY_SUMMARY["daily_per_capita_liters"]
    assert 200 <= per_capita <= 500


def test_example_nazca_puquio_geometry() -> None:
    # Nazca puquios: narrow underground galleries, ~1 m² cross-section.
    puquio = NazcaPuquio(
        length_m=1000,
        depth_m=15,
        cross_section_m2=1.0,
        shaft_spacing_m=90,   # mid-range of 10–180 m documented spacing
    )
    volume_m3 = puquio.length_m * puquio.cross_section_m2
    assert volume_m3 == 1000.0


def test_example_carbonate_dating() -> None:
    # Carbonate layers used as proxy archive for dating and paleoclimate.
    layer = CarbonateLayer(
        layer_index=0,
        thickness_mm=2.5,
        isotopic_signature="d18O=-6.2 d13C=-4.1",
        lamination_type="annual",
    )
    assert layer.layer_index == 0  # oldest layer at bottom


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Cumbe Mayo zigzag channel design — anti-erosion gradient reduction via plan geometry; would need 2D path modeling
# uncovered: Perge colonnaded-street cascade obstacles — obstacle hydraulics increasing channel stage; requires CFD
# uncovered: Minoan terracotta pipe joint geometry — tapered socket-and-spigot form; artifact-level detail
# uncovered: specific Chinese Zheng Guo Qu hydrology — 300 km open canal; incomplete quantitative data in paper
# uncovered: Bottini (Siena) network topology — 25 km underground rainwater network; no structural detail in paper
# uncovered: Byzantine cistern capacity enumeration — Basilica cistern and others; no dimensions given in paper
# uncovered: ROMAQ database schema — external database of Roman aqueduct locations; not described structurally
# uncovered: mathematical proof of Eupalinos dual-heading alignment — surveying geometry; beyond paper scope
