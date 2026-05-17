"""
Hucker (2010) — "Surveying Roman Aqueducts"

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

# ── Section 1: Aqueduct Use Cases ─────────────────────────────────────────────

class AqueductPurpose(Enum):
    CIVIL     = "civil"      # §1.2.1 — public fountains, baths, toilets, sewer flushing
    MINING    = "mining"     # §1.2.2 — hydraulic mining; high pressure, steep gradient, frequently relocated
    CANAL     = "canal"      # §1.2.3 — marine transport and mill power; canalized rivers/streams


@dataclass
class WaterDemand:
    purpose:           AqueductPurpose
    gradient_style:    str    # §1.2 — "flat" for civil/canal, "steep" for mining
    source_type:       str    # §1.3.3 — springs (civil), dammed streams (mining), rivers (canal)
    is_permanent:      bool   # mining aqueducts relocated to follow the mining face; civil ones fixed


# ── Section 1.3: Supply Scale ──────────────────────────────────────────────────

@dataclass
class AqueductSystem:
    """Scale data for Rome and two case-study aqueducts (§1.3, §2.3)."""
    name:              str
    total_length_km:   float   # channel length in km
    daily_volume_m3:   float   # m³/day delivered
    population:        int     # served population
    gradient_cm_per_km: float  # mean slope — flatter = harder to survey
    below_ground_pct:  float   # §5.1.3 — ~80% of typical aqueduct is cut-and-cover

    @property
    def litres_per_person_per_day(self) -> float:
        return (self.daily_volume_m3 * 1000) / max(self.population, 1)


ROME_SYSTEM = AqueductSystem(
    name="Rome (11 aqueducts)",
    total_length_km=5_000,     # §1.3.1 — recorded total exceeds 5,000 km across the empire
    daily_volume_m3=1_400_000, # 300 m imperial gallons ≈ 1.4 million m³
    population=1_000_000,
    gradient_cm_per_km=float("nan"),  # aggregate; not stated per §1.3.1
    below_ground_pct=0.80,
)

NIMES = AqueductSystem(
    name="Eure Aqueduct (Nimes)",
    total_length_km=50,        # §2.3.1 — 50 km route avoiding Garrigue hills
    daily_volume_m3=37_000,    # §1.3.1 — 35–38,000 m³/day for ~30,000 people
    population=30_000,
    gradient_cm_per_km=30,     # §2.3.1 — mean <30 cm/km; 8 cm/km in central section
    below_ground_pct=0.80,
)

EIFEL = AqueductSystem(
    name="Eifel Aqueduct (Cologne)",
    total_length_km=95,        # §2.3.2 — 95 km main line, 130 km with spurs
    daily_volume_m3=20_000,    # §1.3.1
    population=0,              # not given in paper
    gradient_cm_per_km=float("nan"),
    below_ground_pct=0.90,     # §2.3.2 — "mainly in a concrete tunnel below ground"
)


# ── Section 2.3.2: Sectional Construction ─────────────────────────────────────

ROMAN_FOOT_M = 0.296           # 1 Roman foot ≈ 0.296 m

@dataclass
class ConstructionSection:
    """
    §2.3.2 — Eifel aqueduct was built in separate 15,000 Roman-foot sections.
    Surveyors had to align and match the channel at each join point.
    """
    length_roman_feet: int
    worker_count:      int
    construction_months: int

    @property
    def length_m(self) -> float:
        return self.length_roman_feet * ROMAN_FOOT_M


EIFEL_SECTION = ConstructionSection(
    length_roman_feet=15_000,  # ≈ 4,400 m per section
    worker_count=2_500,
    construction_months=16,
)


# ── Section 3.1: Gradient Constraints ─────────────────────────────────────────

@dataclass
class GradientSpec:
    """
    §3.1.3 — Gradients must sustain flow without causing scour.
    Vitruvius (De Architectura Book 8) recommended ≥ 1:200.
    """
    min_slope_ratio:      float   # e.g. 1/4000 = 0.00025 (flattest recorded)
    max_slope_ratio:      float   # e.g. 1/300 = 0.0033 (steeper end of normal range)
    vitruvius_minimum:    float   # 1/200 = 0.005 (Vitruvius recommendation, §3.1.3)
    level_tolerance_mm_per_25m: float  # §3.1.2 — Nimes required 4 mm per 25 m control


CIVIL_GRADIENT = GradientSpec(
    min_slope_ratio=1 / 4_000,
    max_slope_ratio=1 / 300,
    vitruvius_minimum=1 / 200,
    level_tolerance_mm_per_25m=4.0,  # §3.1.2 — benchmark accuracy needed at Pont du Gard
)


# ── Section 3.2: Surveying Instruments ────────────────────────────────────────

class InstrumentFunction(Enum):
    ALIGNMENT = "alignment"         # horizontal direction-finding
    LEVEL     = "level"             # vertical height transfer
    DISTANCE  = "distance"          # horizontal distance measurement
    MULTI     = "alignment+level"   # instruments capable of both


@dataclass
class SurveyingInstrument:
    """Roman surveying tools; all naked-eye — no optics (§3.2.7)."""
    name:         str
    latin_name:   str
    function:     InstrumentFunction
    primary_user: str          # "military" | "civilian" | "both"
    notes:        str


GROMA = SurveyingInstrument(
    # §3.2.1 — iron staff (~1.5 m) with rotating cross-arm ("stelleta") and plumb-bobs
    # Excavated in Pompeii 1912 by Della Corte; cross-arm ~25 cm, stelleta arms ~1 m
    # Plumb-bob at centre = "umbilicus soli"; difficult in wind (immerse tips in water)
    name="Groma",
    latin_name="ferramentum",
    function=InstrumentFunction.ALIGNMENT,
    primary_user="military",
    notes="establishes straight lines and right angles; recalibrated with 3-4-5 triangles (§3.2.2)",
)

DIOPTRA = SurveyingInstrument(
    # §3.2.3 — Greek invention; described by Hero of Alexandria
    # Mechanical (no optical eyepiece); threaded H/V adjustment + water level
    # Alidade rotates for horizontal or vertical sighting; combined with staff for levelling
    # Used flat = plan table; used vertically = inclined angle measurement
    name="Dioptra",
    latin_name="dioptra",
    function=InstrumentFunction.MULTI,
    primary_user="military",
    notes="high-status precision instrument; used for preliminary survey and primary level control (§5.1.1–5.1.2)",
)

CHOROBATES = SurveyingInstrument(
    # §3.2.4 — "chorobates" / "core ab beh tez" (land walker); described by Vitruvius
    # 6 m horizontal rod; perpendicular legs at each end; diagonal braces
    # Two plumb-bobs on diagonal scribes confirm level; groove on top = fallback water level
    # Paired with decempeda staff for height transfer; crews of assistants required
    name="Chorobates",
    latin_name="chorobates",
    function=InstrumentFunction.LEVEL,
    primary_user="military",
    notes="rugged; used for day-to-day gradient control during construction (§5.1.4); low accuracy over 6 m sighting",
)

LIBRA_AQUARIA = SurveyingInstrument(
    # §3.2.5 — "librae aquariae" or water balance level; mentioned by Vitruvius and in
    # Corpus handbooks 350 years later; speculative reconstruction by J Lewis
    # Proposed: 2 m tube mounted as a balance; fore-and-back sights with staff target
    # Longer sighting distance than chorobates → higher accuracy
    name="Libra Aquaria",
    latin_name="libra aquaria",
    function=InstrumentFunction.LEVEL,
    primary_user="military",
    notes="used for initial survey benchmarks; higher precision than chorobates (§3.2.5)",
)

DECEMPEDA = SurveyingInstrument(
    # §3.2.6 — calibrated hardwood rod with metal ends; ~3 m (10 Roman feet)
    # Used end-over-end for horizontal distance; plumb-bobs on slopes
    # "Preferred distance-measuring device" — robust but slow
    name="Decempeda",
    latin_name="decempeda",
    function=InstrumentFunction.DISTANCE,
    primary_user="both",
    notes="10 Roman feet ≈ 3 m; also served as staff/target for chorobates (§3.2.4, §3.2.6)",
)

LIBELLA = SurveyingInstrument(
    # §3.2.9 — carpenter/mason's A-frame with plumb-bob; shown on tombstones
    # Precursor of the modern spirit level; used for stone-laying and day-to-day construction
    name="Libella",
    latin_name="libella",
    function=InstrumentFunction.LEVEL,
    primary_user="civilian",
    notes="artisan tool for laying stones; not a precision survey instrument (§3.2.9)",
)

ALL_INSTRUMENTS: list[SurveyingInstrument] = [
    GROMA, DIOPTRA, CHOROBATES, LIBRA_AQUARIA, DECEMPEDA, LIBELLA,
]


# ── Section 3.2.7: Absent Technologies ────────────────────────────────────────

class AbsentTechnology(Enum):
    """
    §3.2.7 — technologies the Romans lacked or did not use for aqueduct surveying.
    Understanding the absence clarifies what naked-eye precision actually achieved.
    """
    OPTICAL_INSTRUMENTS = "no telescopes or magnifying lenses"
    MAGNETIC_COMPASS    = "compass not used (no record)"
    ACCURATE_LONGITUDE  = "E-W maps distorted; latitude derivable from sun/gnomon"


# ── Section 4: Surveyor Classes ────────────────────────────────────────────────

@dataclass
class SurveyorClass:
    """§4 — Two distinct tracks: military (Immunes) and civilian (Agrimensors)."""
    name:         str
    latin_name:   str
    status:       str
    training:     list[str]
    role:         str


MILITARY_SURVEYOR = SurveyorClass(
    name="Military Surveyor",
    latin_name="Immunes",          # §4.1 — "Immunes": exempt from dangerous/tedious duties
    status="Praetorian Guard rank within the army hierarchy",
    training=["geometry", "astronomy", "cosmology"],
    role="major infrastructure; all critical Roman structures",
)

CIVILIAN_SURVEYOR = SurveyorClass(
    name="Agrimensor (civilian surveyor)",
    latin_name="Agrimensor",       # §4.2 — dedicated professional organization
    status="skilled civilian profession",
    training=["astrology", "geometry", "Corpus handbook methods"],
    role="land surveying; secondary infrastructure",
)


# ── Section 5: Construction Workflow ──────────────────────────────────────────

@dataclass
class ConstructionPhase:
    name:        str
    instruments: list[SurveyingInstrument]
    description: str


PRELIMINARY_SURVEY = ConstructionPhase(
    # §5.1.1 — water engineers locate source; surveyors cover all possible routes quickly
    # Produces maps or models; hydraulic profile (gradients, shutes, stilling basins) established
    name="Preliminary Survey",
    instruments=[DIOPTRA, LIBRA_AQUARIA],
    description="fast multi-route coverage; hydraulic analysis of gradients and structures",
)

MAIN_SURVEY = ConstructionPhase(
    # §5.1.2 — chosen route cleared; line and level controls carefully set
    # Dioptra by chief surveyor; Libra aquaria for precise benchmarks
    name="Main Survey",
    instruments=[DIOPTRA, LIBRA_AQUARIA],
    description="precise benchmark network along chosen alignment",
)

CONSTRUCTION_SURVEY = ConstructionPhase(
    # §5.1.4 — setting-out reference points; line and level monitoring during works
    # Chorobates crews for day-to-day levelling; Groma + plumb-bobs + libella for alignment
    name="Construction Surveying",
    instruments=[CHOROBATES, GROMA, LIBELLA, DECEMPEDA],
    description="reference points, lines, and level monitoring throughout construction",
)

WORKFLOW: list[ConstructionPhase] = [
    PRELIMINARY_SURVEY,
    MAIN_SURVEY,
    CONSTRUCTION_SURVEY,
]


# ── Section 5.1.3: Channel Cross-Section ──────────────────────────────────────

@dataclass
class ChannelSpec:
    """Typical aqueduct channel geometry and material (§5.1.3)."""
    width_m:              float   # typically 1 m
    depth_m:              float   # typically 2 m
    wall_max_height_m:    float   # walls up to 2 m; above 2 m → arcade/arch substructure
    max_tunnel_length_m:  int     # §5.1.3 — tunnels no longer than 800 m
    manhole_spacing_m:    tuple[int, int]  # 1 or 2 actus (35 m or 71 m) for inspection
    materials:            list[str]


STANDARD_CHANNEL = ChannelSpec(
    width_m=1.0,
    depth_m=2.0,
    wall_max_height_m=2.0,
    max_tunnel_length_m=800,
    manhole_spacing_m=(35, 71),   # 1 actus ≈ 35 m; 2 actus ≈ 71 m
    materials=[
        "stone blocks",
        "concrete (opus caementicium)",
        "waterproof plaster (opus signinum)",
        "lead pipes (siphons and city distribution)",
        "terracotta pipes in concrete surround",
    ],
)


# ── Section 3.1.2: Pont du Gard Precision Constraint ─────────────────────────

@dataclass
class BridgeConstraint:
    """
    §3.1.2 — The Pont du Gard required surveying to millimetre-scale precision
    because equal-width arches in tiers 1 and 2, and 3 arches aligned in tier 3,
    left no vertical tolerance if the architectural appearance was to be maintained.
    """
    name:                str
    height_m:            float
    length_m:            float
    max_arch_span_m:     float
    mass_tonnes:         int
    level_tolerance_mm:  float   # §3.1.2 — 4 mm per 25 m over kilometres


PONT_DU_GARD = BridgeConstraint(
    name="Pont du Gard",
    height_m=50,
    length_m=350,
    max_arch_span_m=25,
    mass_tonnes=50_000,           # §2.3.1 — 50,000 tons of limestone ashlar
    level_tolerance_mm=4.0,       # 4 mm per 25 m = 16 cm/km max error budget
)


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_water_per_capita() -> None:
    # illustrates §1.3.1 — Rome's per-capita supply vs. modern comparison
    assert ROME_SYSTEM.litres_per_person_per_day > 1_000  # paper states >1,000 L/person/day
    assert NIMES.litres_per_person_per_day > 1_000


def test_example_eifel_section_length() -> None:
    # illustrates §2.3.2 — 15,000 Roman feet ≈ 4,400 m per construction section
    section_m = EIFEL_SECTION.length_m
    assert 4_300 < section_m < 4_500  # paper states "approx 4400 m"


def test_example_gradient_compliance() -> None:
    # illustrates §3.1.3 — Nimes mean gradient vs. Vitruvius minimum recommendation
    nimes_slope = NIMES.gradient_cm_per_km / 100_000  # convert cm/km to dimensionless ratio
    vitruvius_min = CIVIL_GRADIENT.vitruvius_minimum   # 1/200
    # Nimes is flatter than Vitruvius recommended — achievable only with precise levelling
    assert nimes_slope < vitruvius_min


def test_example_instrument_functions() -> None:
    # illustrates §3.2 — each instrument's primary function
    alignment_tools = [i for i in ALL_INSTRUMENTS if i.function == InstrumentFunction.ALIGNMENT]
    level_tools     = [i for i in ALL_INSTRUMENTS if i.function == InstrumentFunction.LEVEL]
    multi_tools     = [i for i in ALL_INSTRUMENTS if i.function == InstrumentFunction.MULTI]
    assert len(alignment_tools) >= 1  # at least Groma
    assert len(level_tools)     >= 3  # Chorobates, Libra Aquaria, Libella
    assert len(multi_tools)     >= 1  # Dioptra


def test_example_workflow_phases() -> None:
    # illustrates §5.1 — three-phase construction sequence
    assert len(WORKFLOW) == 3
    assert WORKFLOW[0].name == "Preliminary Survey"
    assert WORKFLOW[2].name == "Construction Surveying"
    # Chorobates only appears in construction, not preliminary survey
    assert CHOROBATES not in WORKFLOW[0].instruments
    assert CHOROBATES in WORKFLOW[2].instruments


def test_example_channel_structure() -> None:
    # illustrates §5.1.3 — wall-to-arcade transition threshold
    height = STANDARD_CHANNEL.wall_max_height_m
    assert height == 2.0  # at exactly 2 m, arcade/arch substructure begins


def test_example_pont_du_gard_precision() -> None:
    # illustrates §3.1.2 — 4 mm / 25 m tolerance over 50 km total length
    total_length_m = NIMES.total_length_km * 1_000
    intervals = total_length_m / 25
    cumulative_error_budget_mm = PONT_DU_GARD.level_tolerance_mm * intervals
    # if each 25 m interval is held to 4 mm, cumulative budget ≈ 8,000 mm = 8 m
    # but mean gradient of 30 cm/km over 50 km = 15 m total fall —
    # any systematic level error would have reversed the flow
    assert cumulative_error_budget_mm > 0


def test_example_absent_technology_impact() -> None:
    # illustrates §3.2.7 — absence of optical instruments and compass shaped methodology
    naked_eye_tools = [i for i in ALL_INSTRUMENTS]
    has_optics = any("optical" in i.notes.lower() for i in naked_eye_tools)
    assert not has_optics  # all instruments are naked-eye only


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: siphon hydraulics — inverted siphons (lead pipes) mentioned §5.1.3 but hydraulics not detailed in paper
# uncovered: stilling basin flow regulation — undershot/overshot gates noted §5.1.1 but not elaborated
# uncovered: hydraulic mining aqueducts — §1.2.2 distinguishes them but no case study is given
# uncovered: Valens aqueduct (Constantinople) — mentioned §1.4.2 as 250 km but not analysed
# uncovered: Roman rope-and-cord distance measurement — §3.2.7 mentions 2% variation in tests; not modelled
# uncovered: odometer wagon (calculus) — §3.2.7 device described but mechanics not detailed
# uncovered: astronomical orientation methods — §3.2.7 notes surveyors trained in astronomy; method not reconstructed
# uncovered: 3-4-5 triangle recalibration of Groma — §3.2.2 mentions it; geometric proof left as math
