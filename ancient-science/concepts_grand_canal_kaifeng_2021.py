"""
Huang et al. (2021) — "Rise and Fall of the Grand Canal in the Ancient Kaifeng City of
China: Role of the Grand Canal and Water Supply in Urban and Regional Development"
Water 2021, 13, 1932. https://doi.org/10.3390/w13141932

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple


# ── Canal Phase Taxonomy ──────────────────────────────────────────────────────

class CanalStatus(Enum):
    """Operational state of a canal segment. Section 2–3 track how status
    determined Kaifeng's economic fate at each dynastic transition."""
    UNBLOCKED   = auto()  # "unblocked for navigation" — full commerce possible
    SILTED      = auto()  # bed accretion reduces draft; trade impaired
    OVERGROUND  = auto()  # sedimentation raises bed above surrounding land
    ABANDONED   = auto()  # "army horses walked on it" — Bianhe c. 1165–1173
    REROUTED    = auto()  # politically rerouted away from city (Yuan Dynasty)


class TransportMode(Enum):
    """Modes compared in Tables 1–2. Section 4 conclusion uses cost ratios
    to explain why water dominance determined city hierarchies."""
    SMALL_SHIP   = auto()
    LARGE_SHIP   = auto()
    SEDAN_CHAIR  = auto()
    MULE_HORSE   = auto()
    DONKEY       = auto()
    CARRYING_POLE = auto()


# ── Transport Cost Model ──────────────────────────────────────────────────────

class TransportRate(NamedTuple):
    """Price data from Jiangnan region, late 19th century (Tables 1–2).
    Units: wen (copper cash); li ≈ 0.5 km; dan ≈ 60 kg dry measure."""
    mode: TransportMode
    wen_per_100_li: float      # normalised cost per 100 li
    is_water: bool             # True → waterway; False → land route
    cargo_type: str            # "passenger" or "freight"


def transport_cost_ratio(water_rate: float, land_rate: float) -> float:
    """Water cost as a fraction of land cost.
    Paper computes: passenger 150/400 ≈ 0.375; freight 7/290 ≈ 0.024.
    Section 4 cites these ratios to explain why canal blockage was existential
    for cities — switching to land multiplied logistics cost 4–40×."""
    return water_rate / land_rate


def test_example_transport_cost_ratios() -> None:
    # Section 4, Tables 1–2: paper averages from Jiangnan late-19th-century data
    avg_land_passenger_wen  = 400.0   # wen / person / 100 li
    avg_water_passenger_wen = 150.0   # wen / person / 100 li
    avg_land_freight_wen    = 290.0   # wen / dan  / 100 li
    avg_water_freight_wen   = 7.0     # wen / dan  / 100 li

    passenger_ratio = transport_cost_ratio(avg_water_passenger_wen, avg_land_passenger_wen)
    freight_ratio   = transport_cost_ratio(avg_water_freight_wen,   avg_land_freight_wen)

    # water passenger ≈ 38 % of land cost
    assert abs(passenger_ratio - 0.375) < 0.01
    # water freight < 3 % of land cost — the decisive advantage
    assert freight_ratio < 0.03


# ── Four-Canal Radial Network ─────────────────────────────────────────────────

@dataclass
class CanalSegment:
    """One named waterway in Kaifeng's 'cobweb' network (Section 2.3.1, Figure 5).
    Four canals arranged radially, interconnected via the Hulong River."""
    name: str
    entry_direction: str      # compass bearing into the outer city
    exit_direction: str       # bearing out
    primary_function: str     # grain transport, palace supply, etc.
    status: CanalStatus = CanalStatus.UNBLOCKED


def build_four_canal_system() -> list[CanalSegment]:
    """Northern Song 'four canal systems' (Sections 2.2, 2.3.1).
    Dredged / constructed after Song unified whole country and chose Kaifeng
    (Dongjing, Eastern Capital) as its capital."""
    return [
        CanalSegment(
            name="Bianhe River",          # 汴河 — Tongji Canal of the Sui Dynasty
            entry_direction="southeast",
            exit_direction="northwest",
            primary_function="grain tribute from Southeastern Six Ways; 3–8 million dans/year",
        ),
        CanalSegment(
            name="Wuzhang River",         # 五丈河
            entry_direction="northeast",
            exit_direction="north",
            primary_function="regional goods distribution",
        ),
        CanalSegment(
            name="Jinshui River",         # 金水河
            entry_direction="west",
            exit_direction="imperial_palace",
            primary_function="palace water supply — 'went directly to the imperial palace'",
        ),
        CanalSegment(
            name="Caihe River (Huimin)", # 蔡河 / 惠民河
            entry_direction="south",
            exit_direction="south",      # circled city in two branches, rejoined Hulong River
            primary_function="commercial traffic; encircled Nandong and Zhuque Gates",
        ),
    ]


def test_example_four_canal_system() -> None:
    canals = build_four_canal_system()
    assert len(canals) == 4                  # Section 2.2: "four canal systems"
    palace_feeds = [c for c in canals if "palace" in c.primary_function]
    assert len(palace_feeds) == 1            # Jinshui went directly to imperial palace
    grain_canal = canals[0]
    assert "grain" in grain_canal.primary_function


# ── Canal Governance Mechanisms ───────────────────────────────────────────────

class DredgingSchedule(Enum):
    """Maintenance regimes recorded in Section 2.3.2."""
    ANNUAL          = auto()   # early Northern Song — riverbeds dredged every year
    TRIENNIAL       = auto()   # after 1015: every 3–5 years (Emperor Zhenzong)
    DEPARTMENTAL    = auto()   # 1051: Rivers and Canals Dept established (Emperor Renzong)
    SUPERVISOR_ONLY = auto()   # 1058: department abolished; water supervisor retained


@dataclass
class BankStabilizationMethod:
    """Erosion and sedimentation control techniques. Section 2.3.2."""
    name: str
    description: str
    species: list[str] = field(default_factory=list)   # tree species where applicable


def canal_maintenance_toolkit() -> list[BankStabilizationMethod]:
    """Three complementary methods used on Bianhe River (Section 2.3.2)."""
    return [
        BankStabilizationMethod(
            name="Wood banks",
            description=(
                "Tree branches bundled, connected, placed on both banks, "
                "fixed with piles — controlled sediment buildup and slow flow"
            ),
        ),
        BankStabilizationMethod(
            name="Riparian tree planting",
            description=(
                "Mandatory tree planting ordered by Emperor Taizu (962 AD); "
                "officers' appraisals linked to plantation results"
            ),
            species=[
                "Salix matsudana (willow)",    # tolerates waterlogging; fast-growing
                "Ulmus pumima (elm)",           # stiff wood for dredging materials
                "Populus spp. (aspen)",
                "Amygdalus persica (peach)",
                "Sophora japonica (locust)",    # confirmed by archaeology and poems
            ],
        ),
        BankStabilizationMethod(
            name="Annual dredging",
            description=(
                "Regular removal of silt; practice suspended 1015; "
                "Rivers and Canals Dept. formalised 1051, abolished 1058"
            ),
        ),
    ]


def test_example_canal_maintenance_toolkit() -> None:
    methods = canal_maintenance_toolkit()
    assert len(methods) == 3
    willow = next(
        s for m in methods for s in m.species if "willow" in s
    )
    assert "Salix" in willow   # archaeologically attested (Section 2.3.2)


# ── Rise-Fall Periodization ───────────────────────────────────────────────────

@dataclass
class DynasticPhase:
    """One episode in Kaifeng's canal-linked trajectory. Sections 2–3."""
    dynasty: str
    approx_years: str          # CE unless otherwise noted
    canal_event: str           # what changed in the canal system
    city_outcome: str          # resulting urban trajectory
    canal_status: CanalStatus


def kaifeng_rise_fall_timeline() -> list[DynasticPhase]:
    """Causal chain: canal state → city fate. The paper's central argument
    is that this sequence is not coincidental — canal access was the decisive
    variable, not geography or military strength alone."""
    return [
        DynasticPhase(
            dynasty="Warring States / Wei",
            approx_years="364 BC–",
            canal_event="Honggou Ditch dug; city named Daliang",
            city_outcome="prosperity of Daliang",
            canal_status=CanalStatus.UNBLOCKED,
        ),
        DynasticPhase(
            dynasty="Qin conquest",
            approx_years="c. 225 BC",
            canal_event="Qin submerged the city with water (military inundation)",
            city_outcome="city destroyed",
            canal_status=CanalStatus.ABANDONED,
        ),
        DynasticPhase(
            dynasty="Sui Dynasty",
            approx_years="581–618",
            canal_event="Emperor Yang dug Tongji Canal (Bianhe); ~2700 km connected",
            city_outcome="Bianzhou elevated to nationwide canal transportation center",
            canal_status=CanalStatus.UNBLOCKED,
        ),
        DynasticPhase(
            dynasty="Tang Dynasty",
            approx_years="618–907",
            canal_event="Canal became Tang 'lifeline'; political center's tax artery",
            city_outcome="Bianzhou became famous commercial capital",
            canal_status=CanalStatus.UNBLOCKED,
        ),
        DynasticPhase(
            dynasty="Northern Song",
            approx_years="960–1127",
            canal_event="Four-canal radial net; 3000–7000 ships/year; peak record",
            city_outcome="Kaifeng: >1 million population; world's largest city",
            canal_status=CanalStatus.UNBLOCKED,
        ),
        DynasticPhase(
            dynasty="Later Northern Song (decline)",
            approx_years="c. 1060–1127",
            canal_event="Political corruption; dredging neglected; Yellow R. silting",
            city_outcome="Canal functions lost; trade and population decline begins",
            canal_status=CanalStatus.SILTED,
        ),
        DynasticPhase(
            dynasty="Southern Song / Jin",
            approx_years="1127–1279",
            canal_event="Political center moved to Lin'an (Hangzhou); Bianhe silted over",
            city_outcome="Bianhe became cornfields; Kaifeng lost political status",
            canal_status=CanalStatus.OVERGROUND,
        ),
        DynasticPhase(
            dynasty="Yuan Dynasty",
            approx_years="1271–1368",
            canal_event="Beijing–Hangzhou Grand Canal dug (1283–1293); bypassed Central Plains",
            city_outcome="Kaifeng marginalized; grain route no longer passed through it",
            canal_status=CanalStatus.REROUTED,
        ),
        DynasticPhase(
            dynasty="Qing Dynasty (end)",
            approx_years="c. 1800–1912",
            canal_event="Yellow River floods repeatedly destroyed remaining water systems",
            city_outcome="Kaifeng became ordinary town in Central Plains",
            canal_status=CanalStatus.ABANDONED,
        ),
    ]


def test_example_rise_fall_timeline() -> None:
    phases = kaifeng_rise_fall_timeline()
    song_peak = next(p for p in phases if "Northern Song" == p.dynasty)
    assert song_peak.canal_status == CanalStatus.UNBLOCKED
    yuan = next(p for p in phases if "Yuan" in p.dynasty)
    assert yuan.canal_status == CanalStatus.REROUTED   # decisive blow: rerouted around Kaifeng


# ── Bilateral Interaction Model ───────────────────────────────────────────────

@dataclass
class FeedbackLoop:
    """The paper's Section 2.3 is structured as a bilateral causation argument:
    canal → city, and city → canal. This models each direction."""
    direction: str       # "canal_to_city" or "city_to_canal"
    mechanism: str       # causal pathway
    evidence: str        # historical evidence cited


def bilateral_canal_city_interactions() -> list[FeedbackLoop]:
    """Section 2.3.1 (canal → city) and 2.3.2 (city → canal).
    Kaifeng's case is the paper's 'typical example' of this co-evolution."""
    return [
        # Section 2.3.1 — forward loops
        FeedbackLoop(
            direction="canal_to_city",
            mechanism="Grain tribute logistics: Southeastern Six Ways → capital",
            evidence="3–8 million dans/year transported; sustained 100,000 troops",
        ),
        FeedbackLoop(
            direction="canal_to_city",
            mechanism="Agglomeration effect: merchants, materials, information",
            evidence="Merchant princes from all areas; GNP >10× Han and Tang Dynasties",
        ),
        FeedbackLoop(
            direction="canal_to_city",
            mechanism="Urban size expansion: population and spatial growth",
            evidence="Outer city perimeter >26 km; population >1 million (>1.5 million at peak)",
        ),
        FeedbackLoop(
            direction="canal_to_city",
            mechanism="Commercial revolution: neighborhood market → street-alley system",
            evidence="Naito Konan's 'Theory on Changes in Tang and Song': canal-era transformation",
        ),
        # Section 2.3.2 — reverse loops
        FeedbackLoop(
            direction="city_to_canal",
            mechanism="State canal governance: dredging schedules, wood banks, tree planting",
            evidence="Full-time canal officers; Rivers and Canals Dept. (1051–1058); riparian species confirmed by archaeology",
        ),
        FeedbackLoop(
            direction="city_to_canal",
            mechanism="Capital status attracts investment in canal infrastructure",
            evidence="Later Zhou's Zhou Shizong dredged canal net before Northern Song capital choice",
        ),
    ]


def test_example_bilateral_interactions() -> None:
    loops = bilateral_canal_city_interactions()
    forward  = [l for l in loops if l.direction == "canal_to_city"]
    backward = [l for l in loops if l.direction == "city_to_canal"]
    assert len(forward) >= 3
    assert len(backward) >= 2
    # governance appears in the city→canal direction
    assert any("governance" in l.mechanism.lower() for l in backward)


# ── Grain Tribute Flow Model ──────────────────────────────────────────────────

class Region(NamedTuple):
    name: str
    role: str   # "source" or "sink"


def southeastern_six_ways() -> tuple[list[Region], Region]:
    """Tribute grain source regions feeding Kaifeng (Section 2.3.1).
    'Six Ways' (Liulu) were administrative circuits of the Song empire.
    The sink was Dongjing (Kaifeng) as the capital and military garrison."""
    sources = [
        Region("Liangzhe",  "source"),   # modern Zhejiang / Jiangsu south
        Region("Huainan",   "source"),   # Huai River south bank
        Region("Jiangdong", "source"),   # lower Yangtze south
        Region("Jiangxi",   "source"),   # modern Jiangxi province
        Region("Hubei",     "source"),   # middle Yangtze north
        Region("Hunan",     "source"),   # middle Yangtze south
    ]
    sink = Region("Dongjing (Kaifeng)", "sink")
    return sources, sink


def test_example_six_ways() -> None:
    sources, sink = southeastern_six_ways()
    assert len(sources) == 6            # "Southeastern Six Ways" — exactly six circuits
    assert sink.role == "sink"
    assert all(s.role == "source" for s in sources)


# ── Modern Infrastructure Continuity ─────────────────────────────────────────

@dataclass
class ModernCanalReuse:
    """Section 4 observation: the eastern route of China's South-to-North Water
    Diversion Project (2002–) largely follows the original Grand Canal channel.
    Ancient hydraulic geometry retained value across 1400+ years."""
    project_name: str
    start_year: int
    direction: str          # "south_to_north" — inverse of Song tribute flow
    route_overlap: str      # degree of channel reuse
    ancient_precedent: str  # which canal dynasty established the path


def south_north_diversion() -> ModernCanalReuse:
    return ModernCanalReuse(
        project_name="South-to-North Water Diversion Project (南水北调)",
        start_year=2002,
        direction="south_to_north",
        route_overlap="Eastern route mostly follows original Grand Canal channel",
        ancient_precedent="Sui–Tang Grand Canal and Yuan Beijing–Hangzhou Grand Canal",
    )


def test_example_modern_canal_reuse() -> None:
    project = south_north_diversion()
    assert project.start_year == 2002
    # The direction is the same south-to-north axis used for Song grain tribute
    assert "south_to_north" in project.direction
    assert "Grand Canal" in project.ancient_precedent


# ── Central Place Theory Application ─────────────────────────────────────────

@dataclass
class CentralPlaceHierarchy:
    """G. William Skinner's application of Christaller's Central Place Theory
    to Song China (Section 2.3.1). Canal/road nets enabled regional specialisation
    and trade expansion, forming a city hierarchy."""
    theorist: str
    framework: str
    region_divided_into: int     # Skinner divided China into 9 macro-regions
    north_china_cycle_peak: str  # when the Kaifeng-centred cycle peaked
    mechanism: str               # how canal enabled the hierarchy


def test_example_central_place_application() -> None:
    cph = CentralPlaceHierarchy(
        theorist="G. William Skinner",
        framework="Christaller Central Place Theory applied to Chinese urban history",
        region_divided_into=9,
        north_china_cycle_peak="Northern Song Dynasty",
        mechanism=(
            "Canal and road net enabled revenue collection, regional specialisation "
            "of extractive and manufacturing industries, and trade area expansion"
        ),
    )
    assert cph.region_divided_into == 9
    assert "Northern Song" in cph.north_china_cycle_peak


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Yellow River diversion hydraulics (Section 3.3) — paper describes
#   southeastward channel migration and levee breaches in narrative prose; no
#   quantitative model of sediment load or discharge that could be represented
#   as typed data structures without fabricating values not in the text.
# uncovered: Singapore ABC Waters Programme (Section 4) — briefly cited as
#   a contemporary parallel; no structural detail in the paper warranting a
#   separate concept beyond the ModernCanalReuse dataclass.
# uncovered: Figures 1–8 (maps, paintings, route diagrams) — visual content
#   not reproducible in typed Python without data tables absent from the text.
# uncovered: Reference [53] price table micro-data beyond the paper's own
#   averages — individual route-level entries exist in Tables 1–2 but are
#   partial scans in the extracted text; averages used in test are sufficient.
