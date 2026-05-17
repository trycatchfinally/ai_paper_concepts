"""
Deming (2020) — "The Aqueducts and Water Supply of Ancient Rome"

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


# ── Aqueduct source types ─────────────────────────────────────────────────────

class WaterSourceType(Enum):
    SPRING       = auto()  # most common — groundwater springs, often augmented by tunneling (p. 155)
    RIVER        = auto()  # surface water; prone to turbidity after rain (Anio Novus example, p. 153)
    LAKE         = auto()  # Aqua Alsietina; Frontinus called it "unwholesome" (p. 153)
    WELL         = auto()  # supplemental — Romans were prolific well-diggers (p. 154)
    CISTERN      = auto()  # supplemental storage; also used overnight for bath peak demand (p. 154)


@dataclass
class WaterSource:
    source_type: WaterSourceType
    augmented_by_tunneling: bool = False  # driving adits to increase groundwater yield (p. 155)
    settling_tank_present: bool = False   # tanks reduced turbidity; still insufficient for Anio Novus


def test_example_water_source_classification() -> None:
    # Most aqueducts drew from springs, not rivers (Hodge 1992 via p. 155)
    aqua_marcia_source = WaterSource(
        source_type=WaterSourceType.SPRING,
        augmented_by_tunneling=True,
    )
    aqua_alsietina_source = WaterSource(
        source_type=WaterSourceType.LAKE,
        settling_tank_present=False,
    )
    anio_novus_source = WaterSource(
        source_type=WaterSourceType.RIVER,
        settling_tank_present=True,  # had a settling tank but still arrived discolored after rain
    )
    assert aqua_marcia_source.source_type == WaterSourceType.SPRING
    assert aqua_alsietina_source.source_type == WaterSourceType.LAKE
    assert anio_novus_source.settling_tank_present is True


# ── Channel cross-section and construction ────────────────────────────────────

@dataclass
class AqueductChannel:
    """Specus — the covered masonry channel that carried most Roman aqueduct water."""
    width_m: float        # Aqua Marcia: 0.9 m wide (p. 155)
    height_m: float       # Aqua Marcia: 2.4 m tall — sized for human maintenance access
    depth_below_grade_m: float  # typically 0.5–1.0 m below ground, covered (p. 155)
    waterproof_lining: bool = True  # opus signinum cement on bottom and sides

    @property
    def human_accessible(self) -> bool:
        # Minimum dimensions were set by maintenance need, not by flow capacity (p. 155)
        return self.height_m >= 1.8 and self.width_m >= 0.6


def test_example_channel_access() -> None:
    aqua_marcia = AqueductChannel(width_m=0.9, height_m=2.4, depth_below_grade_m=0.75)
    assert aqua_marcia.human_accessible is True

    minimal_channel = AqueductChannel(width_m=0.5, height_m=1.5, depth_below_grade_m=0.5)
    assert minimal_channel.human_accessible is False


# ── Gradient and slope engineering ────────────────────────────────────────────

@dataclass
class ChannelGradient:
    """Slope of the aqueduct channel — all flow was gravity-driven (p. 156)."""
    fall_m_per_km: float  # Roman aqueducts: typically 1.5–3.0 m/km (Hodge 1992 via p. 119)

    def classify(self) -> str:
        # Jerwan (Assyrian) ran at ~12.5 m/km — steeper than Roman practice (p. 119)
        if self.fall_m_per_km < 1.5:
            return "shallow"
        elif self.fall_m_per_km <= 3.0:
            return "roman_typical"
        else:
            return "steep"


def test_example_gradient_classification() -> None:
    roman_typical = ChannelGradient(fall_m_per_km=2.0)
    jerwan_assyrian = ChannelGradient(fall_m_per_km=12.5)
    assert roman_typical.classify() == "roman_typical"
    assert jerwan_assyrian.classify() == "steep"


# ── Topographic obstacles and engineering solutions ───────────────────────────

class ObstacleType(Enum):
    VALLEY   = auto()  # crossed by arcade bridges or viaducts
    RIVER    = auto()  # bridged (Pont du Gard) or siphoned (Lyon aqueduct)
    HILL     = auto()  # pierced by tunnels; adits also augmented spring flow
    LOWPOINT = auto()  # siphon inverted — water descends and ascends under pressure


@dataclass
class HydraulicObstacleSolution:
    obstacle: ObstacleType
    solution: str         # descriptive label
    example: str          # historical instance from the paper
    max_height_m: Optional[float] = None


def test_example_obstacle_solutions() -> None:
    solutions: list[HydraulicObstacleSolution] = [
        HydraulicObstacleSolution(
            obstacle=ObstacleType.RIVER,
            solution="arcade_bridge",
            example="Pont du Gard, three tiers of arches, 49 m height (p. 156)",
            max_height_m=49.0,
        ),
        HydraulicObstacleSolution(
            obstacle=ObstacleType.LOWPOINT,
            solution="inverted_siphon",
            # Lyon: nine lead pipes, 16.6 km combined length (p. 156)
            example="Lyon aqueduct siphon, 16.6 km of lead pipe",
        ),
        HydraulicObstacleSolution(
            obstacle=ObstacleType.HILL,
            solution="tunnel",
            example="Tunnel of Eupalinos, Samos, sixth century BC (p. 158)",
        ),
    ]
    assert solutions[0].max_height_m == 49.0
    assert solutions[1].solution == "inverted_siphon"
    assert len(solutions) == 3


# ── Pipe materials ─────────────────────────────────────────────────────────────

class PipeMaterial(Enum):
    LEAD      = auto()  # fistulae — expensive, flexible, used everywhere; sinter made it safer (p. 155)
    TERRACOTTA = auto()  # used by Greeks and Romans for smaller lines (p. 154)
    STONE     = auto()  # also employed (p. 155)
    WOOD      = auto()  # common in outer empire (Germany); less durable (p. 155)


@dataclass
class Fistula:
    """Roman lead water pipe (fistula)."""
    material: PipeMaterial
    external_diameter_m: float  # typical lead pipe: ~0.27 m external diameter (p. 156)
    sinter_lined: bool = False   # mineral deposits from hard water insulated pipe from lead contact

    @property
    def lead_leaching_risk(self) -> str:
        # Vitruvius warned against lead; sinter layer mitigated risk in practice (p. 155)
        if self.material != PipeMaterial.LEAD:
            return "none"
        return "low" if self.sinter_lined else "high"


def test_example_fistula_lead_risk() -> None:
    typical_pipe = Fistula(
        material=PipeMaterial.LEAD,
        external_diameter_m=0.27,
        sinter_lined=True,  # hard spring water deposited mineral layer quickly
    )
    assert typical_pipe.lead_leaching_risk == "low"

    new_pipe = Fistula(
        material=PipeMaterial.LEAD,
        external_diameter_m=0.27,
        sinter_lined=False,
    )
    assert new_pipe.lead_leaching_risk == "high"


# ── The quinaria: Roman flow measurement ──────────────────────────────────────

@dataclass
class Quinaria:
    """
    Roman unit of pipe area used as a proxy for flow rate.
    One quinaria = pipe with diameter 2.3125 cm (p. 156).
    Dimensionally incorrect as a flow unit — Romans had no means to measure velocity.
    They used cross-sectional area as a relative flow proxy (p. 156).
    """
    count: float  # number of quinaria units

    DIAMETER_CM: float = 2.3125          # canonical quinaria diameter (Hodge 1992)
    M3_PER_DAY_PER_UNIT: float = 40.0   # modern estimate: 40 m³/day per quinaria (p. 156)

    def estimated_daily_volume_m3(self) -> float:
        # Frontinus reported 14,018 quinaria total → ~560,720 m³/day for Rome (p. 156)
        return self.count * self.M3_PER_DAY_PER_UNIT

    @property
    def dimensional_note(self) -> str:
        return "area_not_volume_per_time"  # the fundamental measurement error Frontinus made


def test_example_rome_total_discharge() -> None:
    frontinus_total = Quinaria(count=14_018)
    # Frontinus (c. AD 97) measured total aqueduct discharge as 14,018 quinaria
    estimated = frontinus_total.estimated_daily_volume_m3()
    assert 500_000 < estimated < 600_000  # modern scholars estimate 520k–635k m³/day


# ── Distribution network: castellum and ajutage ───────────────────────────────

class AjutageSize(Enum):
    """25 standardized bronze nozzle sizes regulated flow from distribution tanks (p. 156)."""
    SIZE_1  = 1
    SIZE_5  = 5
    SIZE_10 = 10
    SIZE_25 = 25  # largest standard size


@dataclass
class Castellum:
    """
    Settling/distribution tank at the entry point of aqueduct water into a city.
    Water flowed from the castellum through bronze nozzles (ajutages/calices) into
    lead distribution pipes (fistulae). Flow was also stopped by bronze stopcocks (p. 156).
    """
    name: str
    ajutage_sizes: list[AjutageSize] = field(default_factory=list)
    public_basin_count: int = 0    # lacus — Frontinus enumerated 591 public basins (p. 154)

    def controls_flow_by_diameter(self) -> bool:
        # Romans controlled volume by nozzle bore area, not by velocity measurement
        return True


def test_example_castellum_distribution() -> None:
    rome_distribution = Castellum(
        name="Rome main distribution",
        ajutage_sizes=[AjutageSize.SIZE_1, AjutageSize.SIZE_5, AjutageSize.SIZE_10],
        public_basin_count=591,  # Frontinus' count of public lacus
    )
    assert rome_distribution.controls_flow_by_diameter() is True
    assert rome_distribution.public_basin_count == 591


# ── Sinter accumulation and maintenance burden ────────────────────────────────

@dataclass
class SinterAccumulation:
    """
    Mineral deposits (sinter/travertine) from hard spring water coating channel interiors.
    At Nîmes: 0.46 m thickness in ~200 years (p. 155). Paradoxically also protected
    lead pipes from water contact (p. 155).
    """
    location: str
    thickness_m: float    # accumulated mineral layer
    years_elapsed: int

    @property
    def annual_rate_mm_per_year(self) -> float:
        return (self.thickness_m * 1000) / self.years_elapsed

    def flow_restriction_risk(self) -> str:
        # Sinter could "reduce and choke off flow if not removed" (p. 155)
        if self.thickness_m > 0.3:
            return "severe"
        elif self.thickness_m > 0.1:
            return "moderate"
        return "low"


def test_example_sinter_at_nimes() -> None:
    nimes = SinterAccumulation(
        location="Roman aqueduct at Nîmes, France",
        thickness_m=0.46,
        years_elapsed=200,
    )
    assert nimes.annual_rate_mm_per_year == pytest_approx(2.3, rel=0.01)
    assert nimes.flow_restriction_risk() == "severe"


def pytest_approx(value: float, rel: float = 1e-6) -> object:
    """Minimal stand-in for pytest.approx to keep the file stdlib-only."""
    class _Approx:
        def __eq__(self, other: object) -> bool:
            if not isinstance(other, (int, float)):
                return NotImplemented
            return abs(other - value) <= rel * abs(value)
        def __repr__(self) -> str:
            return f"~{value}"
    return _Approx()


# ── Water access rights and theft ─────────────────────────────────────────────

class WaterGrantStatus(Enum):
    PERSONAL   = auto()  # grant expired at death of holder — non-heritable (p. 156)
    IMPERIAL   = auto()  # required Emperor's grant to connect private property
    ILLEGAL    = auto()  # illicit pipes — widespread problem Frontinus found on taking office


@dataclass
class WaterGrant:
    holder: str
    status: WaterGrantStatus
    heritable: bool = False  # "right to granted water does not pass to heirs" (Frontinus, p. 156)

    def is_valid_after_death(self) -> bool:
        return self.heritable and self.status == WaterGrantStatus.PERSONAL


def test_example_water_grant_non_heritable() -> None:
    patrician_grant = WaterGrant(
        holder="Wealthy senator",
        status=WaterGrantStatus.PERSONAL,
        heritable=False,  # Frontinus was explicit: rights lapsed on death
    )
    assert patrician_grant.is_valid_after_death() is False

    illegal_hookup = WaterGrant(
        holder="Unknown farmer",
        status=WaterGrantStatus.ILLEGAL,
    )
    assert illegal_hookup.status == WaterGrantStatus.ILLEGAL


# ── 11 aqueducts of Rome: chronological record ───────────────────────────────

@dataclass
class RomanAqueduct:
    name: str
    year_built: int      # negative = BC
    source_type: WaterSourceType
    notable_note: str = ""


def test_example_eleven_aqueducts_chronology() -> None:
    aqueducts: list[RomanAqueduct] = [
        RomanAqueduct("Aqua Appia",       -312, WaterSourceType.SPRING,   "first aqueduct; built by censor Appius Claudius"),
        RomanAqueduct("Anio Vetus",        -272, WaterSourceType.RIVER,    "drew from Anio River"),
        RomanAqueduct("Aqua Marcia",       -144, WaterSourceType.SPRING,   "0.9 m wide × 2.4 m tall; praised for purity"),
        RomanAqueduct("Aqua Tepula",       -126, WaterSourceType.SPRING,   ""),
        RomanAqueduct("Aqua Julia",         -33, WaterSourceType.SPRING,   "built under Agrippa"),
        RomanAqueduct("Aqua Virgo",         -19, WaterSourceType.SPRING,   "last functioning in medieval period"),
        RomanAqueduct("Aqua Alsietina",      -2, WaterSourceType.LAKE,     "unwholesome; used for naumachiae"),
        RomanAqueduct("Aqua Claudia",        52, WaterSourceType.SPRING,   "completed by Claudius; praised for purity"),
        RomanAqueduct("Anio Novus",          52, WaterSourceType.RIVER,    "arrived discolored after rain despite settling tank"),
        RomanAqueduct("Aqua Traiana",       109, WaterSourceType.SPRING,   "begun by Trajan"),
        RomanAqueduct("Aqua Alexandrina",   226, WaterSourceType.SPRING,   "last of the 11 aqueducts"),
    ]
    assert len(aqueducts) == 11
    # Over ~500 years of construction (312 BC to AD 226)
    span = aqueducts[-1].year_built - aqueducts[0].year_built
    assert span == 538
    # Most drew from springs
    spring_fed = [a for a in aqueducts if a.source_type == WaterSourceType.SPRING]
    assert len(spring_fed) > len(aqueducts) // 2


# ── Cloaca Maxima: sewer preceding aqueducts ─────────────────────────────────

@dataclass
class CloacaMaxima:
    """
    Rome's great sewer — preceded the first aqueduct (Aqua Appia, 312 BC) by centuries.
    Originally built as an open drainage canal; covered during second century BC (p. 157).
    Initiated by Tarquinius Priscus (reigned 616–579 BC) to drain the Roman Forum.
    """
    construction_start_bc: int = 616   # Tarquinius Priscus
    first_covered_bc: int = 200        # approximate — covered in second century BC
    original_function: str = "open_drainage_canal"
    later_function: str = "combined_sewage_and_overflow"

    def years_before_first_aqueduct(self) -> int:
        # Aqua Appia: 312 BC
        return 616 - 312


def test_example_cloaca_precedes_aqueducts() -> None:
    cloaca = CloacaMaxima()
    assert cloaca.years_before_first_aqueduct() == 304
    assert cloaca.original_function == "open_drainage_canal"


# ── Thermal bath system (thermae) ─────────────────────────────────────────────

class BathRoom(Enum):
    NATATIO    = auto()  # swimming pool
    CALDARIUM  = auto()  # hot room
    TEPIDARIUM = auto()  # warm room
    FRIGIDARIUM = auto() # cold room — note: paper has typo "frigidarium" (p. 154)


@dataclass
class Thermae:
    """
    Large imperial bath complex. Cited as potentially the greatest single driver
    of aqueduct construction (Hodge via p. 153). Heated by hypocaust (under-floor).
    """
    name: str
    area_main_ha: float
    area_grounds_ha: float
    daily_capacity: int
    rooms: list[BathRoom] = field(default_factory=list)
    hypocaust: bool = True   # under-floor central heating system

    @property
    def total_area_ha(self) -> float:
        return self.area_main_ha + self.area_grounds_ha


def test_example_baths_of_caracalla() -> None:
    caracalla = Thermae(
        name="Baths of Caracalla",
        area_main_ha=2.4,    # main building footprint (p. 154)
        area_grounds_ha=9.0, # surrounding gardens and complex (p. 154)
        daily_capacity=10_000,
        rooms=[
            BathRoom.NATATIO,
            BathRoom.CALDARIUM,
            BathRoom.TEPIDARIUM,
            BathRoom.FRIGIDARIUM,
        ],
    )
    assert caracalla.total_area_ha == pytest_approx(11.4, rel=0.01)
    assert caracalla.daily_capacity == 10_000
    assert BathRoom.CALDARIUM in caracalla.rooms


# ── Predecessor hydraulic systems ─────────────────────────────────────────────

@dataclass
class PredecessorSystem:
    civilization: str
    technology: str
    approximate_date_bc: int
    notes: str


def test_example_predecessor_systems() -> None:
    predecessors: list[PredecessorSystem] = [
        PredecessorSystem(
            civilization="Assyrian (Sennacherib)",
            technology="stone_aqueduct_bridge",
            approximate_date_bc=700,
            # Jerwan: 9 m high, 22 m wide, 280 m long; gradient ~12.5 m/km (p. 119–120)
            notes="Jerwan aqueduct; ~443,520 stone blocks; gradient 12.5 m/km",
        ),
        PredecessorSystem(
            civilization="Persian/Middle Eastern",
            technology="qanat",
            approximate_date_bc=900,
            # underground tunnel carrying groundwater to surface (p. 129)
            notes="Underground tunnels km-long; still in use today in arid regions",
        ),
        PredecessorSystem(
            civilization="Greek (Samos)",
            technology="bored_tunnel",
            approximate_date_bc=550,
            # Tunnel of Eupalinos: cut from both ends simultaneously (p. 158)
            notes="Tunnel of Eupalinos; terracotta pipe in hewn floor trough; dual-heading excavation",
        ),
        PredecessorSystem(
            civilization="Etruscan",
            technology="cuniculi_drainage",
            approximate_date_bc=600,
            # cuniculi: drainage tunnels to remove excess water from arable land (p. 174)
            notes="Drainage tunnels; Roman expertise in drainage likely inherited from Etruscans",
        ),
    ]
    assert len(predecessors) == 4
    dates = [p.approximate_date_bc for p in predecessors]
    assert max(dates) == 900  # qanats are oldest


# ── Decay and medieval survival ───────────────────────────────────────────────

@dataclass
class AqueductDeclineEvent:
    year_ad: int
    description: str


def test_example_decline_timeline() -> None:
    events: list[AqueductDeclineEvent] = [
        AqueductDeclineEvent(537,  "Goths severed aqueducts during siege; Belisarius also blocked them"),
        AqueductDeclineEvent(602,  "Pope Gregory I: aqueducts 'scorned and neglected'"),
        AqueductDeclineEvent(700,  "Only four aqueducts functioning after Pope Hadrian I repairs"),
        AqueductDeclineEvent(1200, "All aqueducts defunct except Aqua Virgo"),
        AqueductDeclineEvent(1455, "Pope Nicholas V initiates Aqua Virgo restoration"),
        AqueductDeclineEvent(1570, "Aqua Virgo restoration completed under Pope Pius V"),
        AqueductDeclineEvent(1762, "Trevi Fountain (terminus of restored Aqua Virgo) completed"),
    ]
    # Aqua Virgo was the sole survivor through the medieval period
    virgo_mentions = [e for e in events if "Virgo" in e.description or "Trevi" in e.description]
    assert len(virgo_mentions) >= 2
    # Restoration spanning ~300 years from Nicholas V to Trevi completion
    assert events[-1].year_ad - events[-3].year_ad == 307


# ── Sanitation gap: infrastructure vs health outcomes ────────────────────────

@dataclass
class SanitationGap:
    """
    Despite abundant aqueduct water, life expectancy at birth was only 20–30 years (p. 162).
    Romans lacked germ theory; sewers and toilets created contamination vectors.
    Most insulae (apartment blocks) had no sewer connection (p. 157).
    """
    life_expectancy_at_birth_years: int     # Hopkins 1966 estimate: ≤30 years
    insula_sewer_connection_rate: str       # "virtually none" (Koloski-Ostrow 2011)
    gas_trap_known: bool = False             # absence created H₂S/methane explosion risk (p. 157)
    germ_theory_known: bool = False          # Romans knew empirically baths caused infection

    def hydraulic_investment_vs_health(self) -> str:
        if not self.germ_theory_known and self.life_expectancy_at_birth_years < 35:
            return "high_investment_low_outcome"
        return "consistent"


def test_example_sanitation_gap() -> None:
    rome = SanitationGap(
        life_expectancy_at_birth_years=25,
        insula_sewer_connection_rate="virtually_none",
        gas_trap_known=False,
        germ_theory_known=False,
    )
    assert rome.hydraulic_investment_vs_health() == "high_investment_low_outcome"
    # Modern sanitation not achieved until Chadwick's Sanitary Report (1842) (p. 162)
    chadwick_year = 1842
    assert chadwick_year - 226 > 1600  # centuries after last aqueduct was built


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: naumachia (mock naval battle arena) — water use too peripheral for a dedicated concept
# uncovered: specific epigraphic sources (inscriptions) — textual scholarship, not engineering structure
# uncovered: Frontinus' administrative role as curator aquarum in detail — not a data structure
# uncovered: hardness chemistry of spring water — only mentioned qualitatively; no quantitative data given
# uncovered: stercorarii (manure merchants and cesspit economy) — sanitation economics, mentioned briefly
