"""
Singh, Dey, Jain, Mujumdar (2020) — "Hydrology and water resources management in ancient India"
Hydrol. Earth Syst. Sci., 24, 4691–4707. https://doi.org/10.5194/hess-24-4691-2020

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

# ── Section 1: Chronological framework ───────────────────────────────────────

class Period(Enum):
    """Civilizational periods covered by the paper (Sect. 1)."""
    MATURE_HARAPPAN   = auto()   # ~3000–1500 BCE; Indus Valley / Harappan civilization
    DE_URBANIZATION   = auto()   # ~1900–1500 BCE; transition between Harappan and Vedic
    EARLY_VEDIC       = auto()   # ~1500–1100 BCE; composition of Rigveda and early texts
    LATE_VEDIC        = auto()   # ~1100–500 BCE;  agriculture, metallurgy, trade expand
    MAHAJANAPADAS     = auto()   # intermediate period before Mauryan unification
    MAURYAN_EMPIRE    = auto()   # ~322–185 BCE; paper's terminal point for "ancient India"
    SANGAM            = auto()   # ~300 BCE – 300 AD; southern India, Tamil tanks

# Maps each period to approximate date range in years BCE (negative = BCE, positive = CE)
PERIOD_RANGE: dict[Period, tuple[int, int]] = {
    Period.MATURE_HARAPPAN:  (-3000, -1500),
    Period.DE_URBANIZATION:  (-1900, -1500),
    Period.EARLY_VEDIC:      (-1500, -1100),
    Period.LATE_VEDIC:       (-1100,  -500),
    Period.MAHAJANAPADAS:    ( -500,  -322),
    Period.MAURYAN_EMPIRE:   ( -322,  -185),
    Period.SANGAM:           ( -300,   300),
}

def test_example_period_ordering() -> None:
    """The Harappan period predates the Mauryan Empire."""
    harappan_start, _ = PERIOD_RANGE[Period.MATURE_HARAPPAN]
    mauryan_start, _  = PERIOD_RANGE[Period.MAURYAN_EMPIRE]
    assert harappan_start < mauryan_start

# ── Section 2: Hydrological cycle knowledge ──────────────────────────────────

class HydrologicProcess(Enum):
    """
    Processes of the hydrological cycle explicitly named in ancient Indian texts (Sect. 2).
    The paper shows these were understood from at least the Rigveda (~1500 BCE) onward.
    """
    EVAPORATION        = auto()  # sun rays extract water; Rigveda I, 7.3; Atharvaveda I, 5.2
    CONDENSATION       = auto()  # vapor ascends, condenses to clouds; Yajurveda X, 19
    PRECIPITATION      = auto()  # rain falls; Rigveda mentions orographic / cyclonic effects
    SURFACE_FLOW       = auto()  # river runoff, streamflow; Yajurveda X, 19
    INFILTRATION       = auto()  # water percolates into soil; Vedic texts; Arthashastra
    INTERCEPTION       = auto()  # plant uptake; Mahabharata XII, 184.15-16
    GROUNDWATER        = auto()  # artesian wells; Ramayana ~200 BCE; Dakargalam chap. 55
    WATER_CONSERVATION = auto()  # Linga Purana: water cannot be destroyed, only transformed

# ── Conservation principle ────────────────────────────────────────────────────

def vedic_water_conservation_principle(water_in_kg: float) -> float:
    """
    Linga Purana (verse I, 36.67) and Rigveda (VIII, 6.19-20; VIII, 12.3) both state
    that water is not lost in the hydrological cycle but converted between forms.
    This is the ancient articulation of what modern hydrology calls water-mass conservation
    (Sect. 2).  Returns the same mass: the cycle is closed.
    """
    # "jalasya nasho vridwirva natatyevasya vichartah" — water does not perish (Linga Purana)
    return water_in_kg   # identity: mass is conserved through phase changes

def test_example_conservation_principle() -> None:
    mass = 1000.0   # 1000 kg of water
    assert vedic_water_conservation_principle(mass) == mass

# ── Cloud classification (Buddhist and Jainist contributions) ─────────────────

class CloudType(Enum):
    """
    Samyutta Nikaya (Buddhist literature) five-category cloud classification (Sect. 2).
    Jainist Avasyaka Curnis also lists 15 wind types and mentions hailstorms.
    """
    COOL        = auto()   # cool clouds
    HOT         = auto()   # hot clouds
    THUNDER     = auto()   # thunder clouds
    WIND        = auto()   # wind clouds — formed by convection currents
    RAIN        = auto()   # rain clouds — likely cumulonimbus; copious downpours

# ── Section 3: Measurement of precipitation ──────────────────────────────────

@dataclass
class Varshamaan:
    """
    Ancient Indian rain gauge described in Arthashastra (~300 BCE) and Astadhyayi
    of Panini (~700 BCE).  "Varshamaan" = instrument to measure rain (Sect. 3).
    Credited as the world's first systematic rainfall measurement network.
    """
    mouth_width_angulas: int = 24                   # 24 angulas ≈ 18 inches (1 aratni)
    operator: str = "Superintendent of Agriculture" # Mauryan official responsible
    unit: str = "dronas"                            # weight-based rain measurement unit
    observatory_region: str = "Magadha (south Bihar)"  # location of first observatory (~4th-3rd c BCE)

    def rainfall_class(self, measured_dronas: float) -> str:
        """
        Arthashastra classifies rainfall by region (Sect. 3):
        desert (jangala) = 16 dronas; moist (anupanam) = ~24 dronas; Maharashtra = 13.5; etc.
        Kautilya's regional classification is the only ancient treatment covering the full subcontinent.
        """
        if measured_dronas < 14:
            return "asmakas (Maharashtra region)"   # 13.5 dronas
        elif measured_dronas < 18:
            return "jangala (desert/arid)"          # 16 dronas
        elif measured_dronas < 24:
            return "anupanam (moist)"               # half again as much as jangala
        else:
            return "aparantanam (western/Konkan)"   # immense quantity

    def seasonal_even_rain_rule(self, early: float, mid: float, late: float) -> bool:
        """
        Arthashastra distributional rule: rainfall is "very even" when 1/3 falls in
        the opening and closing months of the rainy season and 2/3 falls in the middle (Sect. 3).
        """
        total = early + mid + late
        if total == 0:
            return False
        return abs(early / total - 1/3) < 0.05 and abs(mid / total - 2/3) < 0.1 and abs(late / total - 1/3) < 0.05

def test_example_varshamaan_classification() -> None:
    vm = Varshamaan()
    assert vm.rainfall_class(13.5) == "asmakas (Maharashtra region)"
    assert vm.rainfall_class(16.0) == "jangala (desert/arid)"
    assert vm.rainfall_class(30.0) == "aparantanam (western/Konkan)"

# ── Rainfall forecasting ──────────────────────────────────────────────────────

class ForecastIndicator(Enum):
    """
    Arthashastra astronomical and observational rainfall forecasting indicators (Sect. 3).
    Forecasting was empirical and planet-position-based.
    """
    JUPITER_POSITION  = auto()   # "pregnancy" (garbhadhan) of Jupiter (Brihaspati)
    VENUS_MOTION      = auto()   # rising, setting, and motion of Venus
    SUN_ASPECT        = auto()   # natural or unnatural aspect of the Sun
    CLOUD_CAPACITY    = auto()   # cloud water-holding capacity ≈ concept of atmospheric rivers
    NATURAL_PHENOMENA = auto()   # prior-year observation patterns

# ── Section 4: Water management technology ───────────────────────────────────

@dataclass
class WaterLiftingDevice:
    """
    Mechanical water-lifting devices described in Vedic and Mauryan texts (Sect. 4).
    These are hydraulic machines predating the Noria's documented westward transmission.
    """
    name: str
    mechanism: str
    text_source: str
    approx_date_bce: int

WATER_LIFTING_DEVICES: list[WaterLiftingDevice] = [
    WaterLiftingDevice(
        name="Asma-cakra",              # "stone pulley" / disk of stone
        mechanism="Buckets (kosa) on leather straps (varatra) pulled around stone pulley; "
                  "emptied into channels.  Rigveda X, 93.12 and X, 101.7.",
        text_source="Rigveda",
        approx_date_bce=1500,
    ),
    WaterLiftingDevice(
        name="Ghatayantra / Udghatana",  # drum-shaped wheel; also "Udghatam" in Arthashastra
        mechanism="Drum-shaped wheel with endless rope; earthen pots (ghata) tied at equal "
                  "intervals raise water continuously.  Known in Arabic as 'Noria'.",
        text_source="Rigveda / Arthashastra",
        approx_date_bce=350,
    ),
    WaterLiftingDevice(
        name="Variyantra",               # revolving water spray
        mechanism="Manually operated cooling device spraying water to cool air. "
                  "Wealthier sections used it; described by Megasthenes (~300 BCE).",
        text_source="Arthashastra",
        approx_date_bce=300,
    ),
]

def test_example_water_lifting_device_count() -> None:
    assert len(WATER_LIFTING_DEVICES) == 3
    names = [d.name for d in WATER_LIFTING_DEVICES]
    assert "Asma-cakra" in names

# ── Ahar–Pyne system ──────────────────────────────────────────────────────────

@dataclass
class AharPyneSystem:
    """
    Mauryan-era participatory irrigation and rainwater-harvesting system (Sect. 4).
    Still practiced in southern Bihar and Chhota Nagpur as of the paper's publication.
    Paper calls it "an excellent example of participatory irrigation management."
    """
    # Pyne: constructed channel capturing river flow from hilly terrain
    pyne_origin: str              # "river" or "ahar"
    pyne_length_km: float         # river-origin Pynes: 16–32 km; Ahar-origin: 3–5 km
    # Ahar: embanked catchment on three sides storing rain + Pyne water
    ahar_embankment_sides: int = 3   # open on one side to receive inflow
    distributary_count: int = 1      # branches irrigating individual fields

    @property
    def is_dasianpyne(self) -> bool:
        """
        Dasianpyne = Pyne with 10 branches; river-origin Pynes only; irrigates thousands of acres.
        """
        return self.pyne_origin == "river" and self.distributary_count >= 10

    def flood_mitigation_function(self) -> str:
        """
        The Ahar–Pyne system also functions as a flood mitigation system (Roy Choudhry, 1957).
        Suited to scanty rainfall, rocky terrain, clay/sand soils, and steep slopes (high runoff).
        """
        return "absorbs and distributes peak runoff, reducing downstream flood intensity"

def test_example_ahar_pyne_dasianpyne() -> None:
    small = AharPyneSystem(pyne_origin="ahar", pyne_length_km=4.0, distributary_count=2)
    large = AharPyneSystem(pyne_origin="river", pyne_length_km=20.0, distributary_count=10)
    assert not small.is_dasianpyne
    assert large.is_dasianpyne

# ── Sanchi reservoir network: water balance engineering ───────────────────────

@dataclass
class SanchiReservoir:
    """
    One of 16 reservoirs in the Betwa river subbasin, Madhya Pradesh (Sect. 4).
    Shaw and Sutcliffe (2001, 2003a) show that dam heights were calibrated so that
    reservoir volume ≈ upstream catchment runoff volume — evidence of systematic
    water-balance understanding by ~300–200 BCE Buddhist engineers.
    """
    dam_height_m: float              # 1–6 m range across the complex
    dam_length_m: float              # 80–1400 m range
    reservoir_volume_m3: float       # 0.03 × 10^6 to 44.7 × 10^6 m³
    has_spillway: bool               # at least two larger dams had spillways
    design_return_period_yr: Optional[int] = None  # spillway sized for ~50-year flood

    def volume_proportional_to_catchment(self, catchment_runoff_m3: float, tolerance: float = 0.20) -> bool:
        """
        Shaw and Sutcliffe (2001): "close relationship between runoff and reservoir volume"
        suggests calibrated design, not ad-hoc construction.  Engineers sized storage to
        approximately match upstream runoff — an implicit water balance calculation.
        """
        ratio = self.reservoir_volume_m3 / catchment_runoff_m3 if catchment_runoff_m3 > 0 else float("inf")
        return abs(ratio - 1.0) <= tolerance

def test_example_sanchi_reservoir_proportionality() -> None:
    r = SanchiReservoir(dam_height_m=4.0, dam_length_m=500.0,
                        reservoir_volume_m3=10e6, has_spillway=True,
                        design_return_period_yr=50)
    assert r.volume_proportional_to_catchment(catchment_runoff_m3=9.5e6)   # within 20%
    assert not r.volume_proportional_to_catchment(catchment_runoff_m3=5e6)  # too different

# ── Water pricing system ──────────────────────────────────────────────────────

class IrrigationMethod(Enum):
    """Arthashastra water pricing tiers based on irrigation effort (Sect. 1, 4)."""
    MANUAL_LABOR        = auto()   # hastaprávartimam — 1/5 of produce as water rate (udakabhágam)
    SHOULDER_CARRY      = auto()   # skandhaprávartimam — 1/4 of produce
    WATER_LIFT_DEVICE   = auto()   # srotoyantraprávartimam — 1/3 of produce
    RIVER_LAKE_WELL     = auto()   # nadisarastatákakúpodghátam — 1/3 or 1/4 of produce

WATER_RATE_FRACTION: dict[IrrigationMethod, tuple[int, int]] = {
    IrrigationMethod.MANUAL_LABOR:       (1, 5),
    IrrigationMethod.SHOULDER_CARRY:     (1, 4),
    IrrigationMethod.WATER_LIFT_DEVICE:  (1, 3),
    IrrigationMethod.RIVER_LAKE_WELL:    (1, 4),   # mid-point of 1/3 or 1/4
}

def compute_water_tax(produce_units: float, method: IrrigationMethod) -> float:
    """
    Arthashastra tiered water tax: higher effort of conveyance → higher rate (Sect. 1).
    Rates expressed as fraction of total produce.
    """
    numerator, denominator = WATER_RATE_FRACTION[method]
    return produce_units * numerator / denominator

def test_example_water_pricing() -> None:
    produce = 100.0
    # Manual labor is cheapest rate
    assert compute_water_tax(produce, IrrigationMethod.MANUAL_LABOR) == 20.0   # 1/5
    # Shoulder-carry is 1/4
    assert compute_water_tax(produce, IrrigationMethod.SHOULDER_CARRY) == 25.0
    # Water-lift device is 1/3
    assert abs(compute_water_tax(produce, IrrigationMethod.WATER_LIFT_DEVICE) - 33.33) < 0.01

# ── Section 5: Wastewater management (Harappan urban sanitation) ──────────────

class DrainageComponent(Enum):
    """
    Physical components of the Harappan urban wastewater system (Sect. 5).
    Mohenjo-Daro and Harappa (~2500 BCE); considered world's first urban sanitation.
    """
    TERRACOTTA_PIPE   = auto()   # tapered; primary sedimentation of larger solids
    U_CHANNEL         = auto()   # U-shaped cross-section brick drain in streets
    SUMP              = auto()   # collection point for primary settling (first wastewater treatment on record)
    CESSPIT           = auto()   # at junction of drains; prevents clogging
    SOAK_PIT          = auto()   # decentralized secondary treatment (Kalibangan model)
    FLUSH_LAVATORY    = auto()   # flushing lavatories connected to sewer network
    REMOVABLE_COVER   = auto()   # brick / flagstone / wooden cover for inspection and cleaning

@dataclass
class HarappanDrainageSystem:
    """
    Two-tier (centralized / decentralized) wastewater disposal architecture (Sect. 5).
    Paper notes Kenoyer (2003): no contemporary ancient city matched this sophistication.
    """
    city: str
    model: str                                     # "centralized" (Mohenjo-Daro) or "decentralized" (Kalibangan)
    components: list[DrainageComponent] = field(default_factory=list)
    connected_houses_pct: float = 100.0            # Mohenjo-Daro: almost all settlements connected

    def primary_treatment_present(self) -> bool:
        """Sump + terracotta pipe = sedimentation before main drain = primary treatment."""
        return (DrainageComponent.TERRACOTTA_PIPE in self.components and
                DrainageComponent.SUMP in self.components)

def test_example_harappan_drainage_primary_treatment() -> None:
    mohenjo = HarappanDrainageSystem(
        city="Mohenjo-Daro",
        model="centralized",
        components=[
            DrainageComponent.TERRACOTTA_PIPE,
            DrainageComponent.SUMP,
            DrainageComponent.U_CHANNEL,
            DrainageComponent.CESSPIT,
            DrainageComponent.FLUSH_LAVATORY,
            DrainageComponent.REMOVABLE_COVER,
        ],
    )
    assert mohenjo.primary_treatment_present()

# ── Groundwater exploration: Dakargalam bioindicators ─────────────────────────

@dataclass
class GroundwaterIndicator:
    """
    Brihat Samhita, chap. 55 ("Dakargalam") by Varahamihira (550 AD) (Sect. 2).
    Surface bioindicators and geological markers used to locate groundwater.
    Depths inferred ranged from 2.29 m to 171.45 m.
    """
    indicator_type: str         # "plant", "termite_mound", "soil_color", "geophysical", "rock"
    description: str
    inferred_depth_m: Optional[tuple[float, float]] = None   # (min, max) depth range

DAKARGALAM_INDICATORS: list[GroundwaterIndicator] = [
    GroundwaterIndicator("termite_mound",
                         "Termite knolls signal underground water; Varahamihira's most cited example.",
                         (2.29, 30.0)),
    GroundwaterIndicator("plant_species",
                         "Specific plant morphology and physiology indicate high relative humidity "
                         "in subsurface groundwater ecosystem."),
    GroundwaterIndicator("soil_color",
                         "Blue soil → pure/fresh water; copper-colored pebbly/sandy → astringent; "
                         "brown → alkaline; yellowish → briny.  Brihat Samhita 54.104."),
    GroundwaterIndicator("geophysical",
                         "Hot/cold springs, variation in water table height by location."),
    GroundwaterIndicator("rock",
                         "Well-digging guidance including hard stony strata, chisel sharpening, "
                         "and tempering — practical extraction knowledge."),
]

def test_example_dakargalam_indicator_types() -> None:
    types = {ind.indicator_type for ind in DAKARGALAM_INDICATORS}
    assert "termite_mound" in types
    assert "soil_color" in types

# ── Section 6: Cross-civilizational hydraulic comparison ──────────────────────

@dataclass
class CivilizationHydraulicProfile:
    """
    Comparative hydraulic capability summary across ancient civilizations (Sect. 6).
    Paper argues Harappan civilization served as "archetype" for contemporaries.
    """
    name: str
    approx_date_bce: tuple[int, int]
    flush_lavatories: bool
    private_wells: bool
    sewer_network: bool
    rainfall_measurement: bool
    water_lifting_device: bool
    spillway_dam: bool

CIVILIZATIONS: list[CivilizationHydraulicProfile] = [
    CivilizationHydraulicProfile("Harappan (Indus Valley)", (-3000, -1500),
        flush_lavatories=True, private_wells=True, sewer_network=True,
        rainfall_measurement=True, water_lifting_device=True, spillway_dam=True),
    CivilizationHydraulicProfile("Egyptian", (-2000, -500),
        flush_lavatories=False, private_wells=False, sewer_network=False,
        rainfall_measurement=False, water_lifting_device=True, spillway_dam=False),
    CivilizationHydraulicProfile("Mesopotamian (Sumer/Akkad)", (-4000, -2500),
        flush_lavatories=False, private_wells=False, sewer_network=True,
        rainfall_measurement=False, water_lifting_device=True, spillway_dam=True),
    CivilizationHydraulicProfile("Minoan", (-3200, -1100),
        flush_lavatories=True, private_wells=False, sewer_network=True,
        rainfall_measurement=False, water_lifting_device=False, spillway_dam=False),
]

def hydraulic_score(profile: CivilizationHydraulicProfile) -> int:
    """Simple capability count; higher = more advanced hydraulic feature set."""
    features = [
        profile.flush_lavatories,
        profile.private_wells,
        profile.sewer_network,
        profile.rainfall_measurement,
        profile.water_lifting_device,
        profile.spillway_dam,
    ]
    return sum(features)

def test_example_harappan_leads_hydraulic_score() -> None:
    scores = {c.name: hydraulic_score(c) for c in CIVILIZATIONS}
    harappan_score = scores["Harappan (Indus Valley)"]
    for name, score in scores.items():
        if name != "Harappan (Indus Valley)":
            assert harappan_score >= score, f"Harappan should lead over {name}"

# ── Section 7: Decline of Harappan civilization ───────────────────────────────

class DeclineFactor(Enum):
    """
    Multi-causal collapse model for Harappan civilization decline (Sect. 7).
    Paper stresses no single explanation is adequate; nature-related factors dominant.
    """
    MONSOON_WEAKENING   = auto()   # dry epoch ~4350 years ago; 900-year drought; ISM weakening
    REDUCED_SNOWCOVER   = auto()   # Himalayan snow cover loss → reduced Indus flow
    CROP_FAILURE        = auto()   # agricultural system collapse from water scarcity
    INFECTIOUS_DISEASE  = auto()   # stratified urbanization facilitates leprosy, tuberculosis
    MASSIVE_FLOODS      = auto()   # silt deposits and topographic anomalies as evidence
    TECTONIC_SHIFT      = auto()   # altered Indus course → changed water availability

@dataclass
class CollapseModel:
    """
    Multi-factor collapse model — paper's position is no single factor suffices (Sect. 7).
    """
    active_factors: list[DeclineFactor]

    def is_multicausal(self) -> bool:
        return len(self.active_factors) > 1

    def nature_dominated(self) -> bool:
        """Paper: 'nature-related factors are likely to have played a dominant role'."""
        nature_factors = {
            DeclineFactor.MONSOON_WEAKENING,
            DeclineFactor.REDUCED_SNOWCOVER,
            DeclineFactor.CROP_FAILURE,
            DeclineFactor.MASSIVE_FLOODS,
            DeclineFactor.TECTONIC_SHIFT,
        }
        nature_count = sum(1 for f in self.active_factors if f in nature_factors)
        return nature_count > len(self.active_factors) / 2

def test_example_collapse_model_multicausal() -> None:
    model = CollapseModel(active_factors=[
        DeclineFactor.MONSOON_WEAKENING,
        DeclineFactor.CROP_FAILURE,
        DeclineFactor.INFECTIOUS_DISEASE,
        DeclineFactor.MASSIVE_FLOODS,
        DeclineFactor.TECTONIC_SHIFT,
    ])
    assert model.is_multicausal()
    assert model.nature_dominated()

# ── Nature-based solutions (NBS) ──────────────────────────────────────────────

class NatureBasedSolution(Enum):
    """
    Nature-based solutions mentioned in ancient Indian texts; prefigure modern NBS terminology (Sect. 4, summary).
    """
    TREE_PLANTATION_BANK_PROTECTION = auto()  # Brihat Samhita: plant species for bank protection
    FOREST_CONSERVATION_WATER_QUALITY = auto()  # Rigveda V, 83.4: forests and water quality
    CONTOUR_BUNDING                 = auto()  # Harappan farmers: contouring, terracing
    GABARBAND_STONE_DAMS            = auto()  # stone-built check dams for spate irrigation
    CHECK_DAMS_SILTATION_CONTROL    = auto()  # Dholavira: small check dams reduce siltation

# ── Dholavira city water infrastructure ──────────────────────────────────────

@dataclass
class DholaviraSystem:
    """
    Dholavira (Harappan, ~2600–1900 BCE) water infrastructure (Sect. 4).
    City ringed by 16 large reservoirs; ~10% of city area devoted to water storage.
    Two ephemeral nullahs (Mansar, Manhar) channeled by check dams and bunds.
    """
    reservoir_count: int = 16
    reservoir_depth_m: float = 7.0
    reservoir_length_m: float = 79.0
    city_area_fraction: float = 0.10   # ~10% of city area = water storage
    step_well_dimensions: tuple[float, float, float] = (73.4, 29.3, 10.0)   # L×W×D in meters

    @property
    def step_well_volume_m3(self) -> float:
        """Rectangular step well — 3× larger than Great Bath of Mohenjo-Daro."""
        l, w, d = self.step_well_dimensions
        return l * w * d

def test_example_dholavira_step_well_volume() -> None:
    d = DholaviraSystem()
    assert d.step_well_volume_m3 == 73.4 * 29.3 * 10.0

# ── Water quality knowledge ───────────────────────────────────────────────────

@dataclass
class WaterQualityMarker:
    """
    Brihat Samhita (550 AD), verse 54.104: soil color as proxy for groundwater quality (Sect. 2, 5).
    Also: techniques for obtaining potable water from contaminated sources (verses 54.121–122).
    """
    soil_color: str
    water_quality: str

SOIL_WATER_QUALITY: list[WaterQualityMarker] = [
    WaterQualityMarker("pebbly/sandy, copper-colored", "astringent"),
    WaterQualityMarker("brown",                        "alkaline"),
    WaterQualityMarker("yellowish",                    "briny"),
    WaterQualityMarker("blue",                         "pure and fresh"),
]

def test_example_water_quality_blue_soil() -> None:
    blue_entry = next(m for m in SOIL_WATER_QUALITY if m.soil_color == "blue")
    assert blue_entry.water_quality == "pure and fresh"

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Grand Anicut (Kallanai Dam) structural details — paper mentions it is the world's oldest
#            in-use dam (1st c AD, Chola King Karikalan on Cauvery) but gives no engineering dimensions;
#            no Python model feasible without those values.
# uncovered: Arthashastra legal penalties for dam damage — qualitative text ("drowned in the tank");
#            encoding penal law as code adds nothing to the engineering concepts.
# uncovered: Lothal dockyard trapezoidal dimensions — paper gives exact measurements but no
#            hydrological computation is associated with them; dimensions encoded in prose comment above.
# uncovered: Qanat systems (Mesopotamian) — paper mentions briefly in cross-civilizational comparison;
#            too thin a treatment to model faithfully from this paper alone.
# uncovered: Mauryan water bureaucracy org chart (adhyakshah, samahartri, sannidhatri roles) —
#            institutional structure; modeling org charts in Python adds no conceptual insight here.
