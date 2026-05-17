"""
Jotheri et al. (2025) — "Identifying the preserved network of irrigation canals
in the Eridu region, southern Mesopotamia"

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

import numpy as np


# ── Canal Taxonomy ────────────────────────────────────────────────────────────
# Paper distinguishes three tiers of water infrastructure in the Eridu network
# (Results section): primary/large canals, minor/branch canals, and farms.

class CanalTier(Enum):
    PRIMARY = auto()   # connected directly to ancient Euphrates; 1–9 km long, 2–5 m wide
    BRANCH  = auto()   # connected to primary canals; 10–200 m long, 1–2 m wide
    # farms are not canals but are bounded by branch canals on their perimeter


@dataclass
class Canal:
    tier: CanalTier
    length_m: float   # along-channel distance in metres
    width_m: float    # channel width in metres

    def is_within_spec(self) -> bool:
        """Check that canal dimensions fall inside ranges reported in Results."""
        if self.tier is CanalTier.PRIMARY:
            return (1_000 <= self.length_m <= 9_000) and (2.0 <= self.width_m <= 5.0)
        if self.tier is CanalTier.BRANCH:
            return (10 <= self.length_m <= 200) and (1.0 <= self.width_m <= 2.0)
        return False


def test_example_canal_dimensions() -> None:
    primary = Canal(CanalTier.PRIMARY, length_m=4_500, width_m=3.5)
    branch  = Canal(CanalTier.BRANCH,  length_m=80,    width_m=1.5)
    assert primary.is_within_spec()
    assert branch.is_within_spec()

    # A canal connected to the river but only 0.5 km long falls outside the observed range
    short_primary = Canal(CanalTier.PRIMARY, length_m=500, width_m=3.0)
    assert not short_primary.is_within_spec()


# ── Farm Unit ─────────────────────────────────────────────────────────────────
# Results: >700 farms identified; each farm 500–20 000 m²;
# branch canals run around the perimeter of each farm.

@dataclass
class Farm:
    area_m2: float
    perimeter_canals: list[Canal] = field(default_factory=list)

    def is_within_spec(self) -> bool:
        return 500 <= self.area_m2 <= 20_000

    def add_perimeter_canal(self, canal: Canal) -> None:
        assert canal.tier is CanalTier.BRANCH, "farms are bounded by branch canals"
        self.perimeter_canals.append(canal)


def test_example_farm_bounds() -> None:
    farm = Farm(area_m2=8_000)
    assert farm.is_within_spec()

    tiny = Farm(area_m2=100)
    assert not tiny.is_within_spec()

    farm.add_perimeter_canal(Canal(CanalTier.BRANCH, length_m=50, width_m=1.2))
    assert len(farm.perimeter_canals) == 1


# ── Crevasse Splay Mechanics ──────────────────────────────────────────────────
# Introduction (Figure 2): crevasse splays are natural or artificial breaks in a
# river levee that release water onto the floodplain through a fissure channel.
# Early farmers extended these into managed irrigation by digging short canals and
# adding barrages to control water flow. This is the geomorphological origin of
# the entire irrigation system.

class LeveeBreachType(Enum):
    NATURAL    = auto()  # spontaneous rupture during flood
    ARTIFICIAL = auto()  # deliberate cut made by farmers


@dataclass
class CrevasseSplay:
    breach_type: LeveeBreachType
    fissure_width_m: float         # width of the break in the levee crest
    fan_area_m2: float             # area of the downstream depositional fan
    managed: bool = False          # True once a barrage + canals are added

    def convert_to_managed(self) -> None:
        """
        Simulate the key cultural step: farmers extend the natural fissure channel,
        dig short canals, and add a barrage to claim the splay as agricultural land.
        (Introduction; Figure 2B)
        """
        self.managed = True


def test_example_crevasse_splay_management() -> None:
    splay = CrevasseSplay(
        breach_type=LeveeBreachType.NATURAL,
        fissure_width_m=3.0,
        fan_area_m2=5_000,
    )
    assert not splay.managed
    splay.convert_to_managed()
    assert splay.managed


# ── Gravity-Fed Levee Hydrology ───────────────────────────────────────────────
# Introduction: the Mesopotamian rivers sit on elevated natural levees, so water
# flows by gravity from the levee crest down to surrounding farmland. This is
# the first of two "manageable" natural characteristics the paper identifies.

def gravity_head_m(levee_height_m: float, field_elevation_m: float) -> float:
    """
    Return the hydraulic head available to drive irrigation flow.
    Positive head means water can move from levee to field without pumping.
    (Introduction — "highly elevated levees enable water to flow by gravity")
    """
    return levee_height_m - field_elevation_m


def test_example_gravity_head() -> None:
    head = gravity_head_m(levee_height_m=5.0, field_elevation_m=2.5)
    assert head > 0, "positive head required for passive irrigation"

    submerged = gravity_head_m(levee_height_m=2.0, field_elevation_m=3.0)
    assert submerged < 0, "negative head: pumping would be required"


# ── Landscape Abandonment and Preservation ───────────────────────────────────
# Introduction: the Euphrates avulsed (shifted course) away from the Eridu region
# around the early first millennium BC. Abandonment halted overprinting by later
# Parthian/Sasanian networks that obscure earlier canals elsewhere. This explains
# why the Eridu network survived intact.

class AbandonmentCause(Enum):
    RIVER_AVULSION    = auto()  # river permanently relocated its course
    SEDIMENTATION     = auto()  # younger alluvium buried older network
    POLITICAL_DECLINE = auto()  # administrative collapse ended maintenance


@dataclass
class RegionalLandscape:
    occupied_start_bc: int    # earliest occupation date in years BC (positive int)
    occupied_end_bc: int      # latest occupation, years BC (positive int, < start)
    abandonment_cause: AbandonmentCause
    later_overprinting: bool  # True if Parthian/Sasanian canals were later built on top

    def preservation_quality(self) -> str:
        """
        Heuristic: landscapes abandoned by avulsion before Parthian overprinting
        have the best chance of preserving Bronze Age canal morphology.
        (Introduction — Eridu occupied ~6th–early 1st millennium BC)
        """
        if (
            self.abandonment_cause is AbandonmentCause.RIVER_AVULSION
            and not self.later_overprinting
        ):
            return "high"
        if self.later_overprinting:
            return "low"
        return "medium"


def test_example_eridu_preservation() -> None:
    eridu = RegionalLandscape(
        occupied_start_bc=5500,   # Early Ubaid
        occupied_end_bc=1000,     # Neo-Babylonian / early 1st millennium
        abandonment_cause=AbandonmentCause.RIVER_AVULSION,
        later_overprinting=False,
    )
    assert eridu.preservation_quality() == "high"

    typical_site = RegionalLandscape(
        occupied_start_bc=5000,
        occupied_end_bc=200,
        abandonment_cause=AbandonmentCause.SEDIMENTATION,
        later_overprinting=True,
    )
    assert typical_site.preservation_quality() == "low"


# ── Multi-Method Remote Sensing Survey ───────────────────────────────────────
# Methodology: the study combined geological maps, multi-resolution satellite images
# (including historic CORONA imagery from 1968), drone photography, and ground-truth
# fieldwork. Each source type contributes different discriminating power.

class DataSource(Enum):
    GEOLOGICAL_MAP   = auto()  # regional geology and geomorphology context
    CORONA_IMAGE     = auto()  # declassified US spy satellite, 1960s–70s, pre-development
    MODERN_SATELLITE = auto()  # high-resolution commercial imagery (e.g. DigitalGlobe 2006)
    DRONE_IMAGE      = auto()  # centimetre-scale ground-truth for small canals (Figure 4)
    FIELD_PHOTO      = auto()  # direct observation of canal cross-sections


@dataclass
class SurveyDataset:
    sources: list[DataSource]

    def covers_temporal_baseline(self) -> bool:
        """CORONA provides pre-development baseline (~1968); without it the survey
        cannot distinguish ancient from recent agricultural features."""
        return DataSource.CORONA_IMAGE in self.sources

    def has_ground_truth(self) -> bool:
        """Ground-truth via drone or field photography validates remote-sensing
        interpretations (Methodology — 'ground-checking of remote-sensing work')."""
        return DataSource.DRONE_IMAGE in self.sources or DataSource.FIELD_PHOTO in self.sources


def test_example_survey_completeness() -> None:
    eridu_survey = SurveyDataset(sources=[
        DataSource.GEOLOGICAL_MAP,
        DataSource.CORONA_IMAGE,
        DataSource.MODERN_SATELLITE,
        DataSource.DRONE_IMAGE,
        DataSource.FIELD_PHOTO,
    ])
    assert eridu_survey.covers_temporal_baseline()
    assert eridu_survey.has_ground_truth()

    satellite_only = SurveyDataset(sources=[DataSource.MODERN_SATELLITE])
    assert not satellite_only.covers_temporal_baseline()
    assert not satellite_only.has_ground_truth()


# ── Canal vs. Natural-Channel Discrimination Criteria ─────────────────────────
# Methodology (citing Jotheri 2018): the study uses morphological criteria to
# distinguish artificial canals from natural rivers. These include pattern regularity,
# cross-section shape, association with crevasse splays, presence of meanders/cut-offs,
# and stream direction relative to the levee gradient.

class ChannelFeature(Enum):
    REGULAR_PATTERN    = auto()  # straight or gently curving alignment typical of canals
    NATURAL_MEANDER    = auto()  # sinuous bends typical of rivers
    CUT_OFF_OXBOW      = auto()  # abandoned meander loop — river signature
    LEVEE_GRADIENT_FIT = auto()  # flow direction consistent with levee slope — canal signature
    CREVASSE_CONNECTION= auto()  # channel originates at a levee breach — canal indicator


def classify_channel(features: set[ChannelFeature]) -> str:
    """
    Heuristic classifier following Jotheri (2018) criteria cited in Methodology.
    Returns 'artificial' or 'natural' based on which feature set dominates.
    """
    artificial_score = sum([
        ChannelFeature.REGULAR_PATTERN     in features,
        ChannelFeature.LEVEE_GRADIENT_FIT  in features,
        ChannelFeature.CREVASSE_CONNECTION in features,
    ])
    natural_score = sum([
        ChannelFeature.NATURAL_MEANDER in features,
        ChannelFeature.CUT_OFF_OXBOW   in features,
    ])
    return "artificial" if artificial_score > natural_score else "natural"


def test_example_channel_classification() -> None:
    canal_features = {
        ChannelFeature.REGULAR_PATTERN,
        ChannelFeature.LEVEE_GRADIENT_FIT,
        ChannelFeature.CREVASSE_CONNECTION,
    }
    assert classify_channel(canal_features) == "artificial"

    river_features = {
        ChannelFeature.NATURAL_MEANDER,
        ChannelFeature.CUT_OFF_OXBOW,
    }
    assert classify_channel(river_features) == "natural"


# ── Network Scale Statistics ──────────────────────────────────────────────────
# Results: >200 primary canals, >4000 branch canals, >700 farms identified.
# These counts are cumulative across all occupation periods (Conclusions).

class NetworkStats(NamedTuple):
    primary_canals: int    # directly connected to Euphrates
    branch_canals:  int    # connected to primary canals
    farms:          int    # enclosed agricultural parcels


ERIDU_NETWORK = NetworkStats(
    primary_canals=200,   # "more than 200" (Results)
    branch_canals=4_000,  # "more than 4000" (Results)
    farms=700,            # "more than 700" (Results)
)


def branch_to_primary_ratio(stats: NetworkStats) -> float:
    """
    Average number of branch canals feeding off each primary canal.
    Reflects the hierarchical fan-out of the distribution network.
    """
    return stats.branch_canals / stats.primary_canals


def test_example_network_scale() -> None:
    ratio = branch_to_primary_ratio(ERIDU_NETWORK)
    # ~20 branch canals per primary canal on average
    assert 15 < ratio < 25

    farms_per_primary = ERIDU_NETWORK.farms / ERIDU_NETWORK.primary_canals
    assert farms_per_primary > 3, "each primary canal served multiple farms"


# ── Cumulative vs. Synchronic Network Interpretation ─────────────────────────
# Conclusions: the mapped network is an *aggregate* of all occupation phases
# (Early Ubaid → Neo-Babylonian). Not all canals were active simultaneously.
# Chronological sub-phasing requires additional fieldwork.

@dataclass
class OccupationPhase:
    name: str
    start_bc: int
    end_bc: int   # smaller value = more recent


@dataclass
class CumulativeNetwork:
    phases: list[OccupationPhase]
    canals: list[Canal]
    # phase attribution is unknown for most canals in the Eridu survey

    def unattributed_fraction(self, attributed_count: int) -> float:
        """Return fraction of canals with unknown phase attribution."""
        if not self.canals:
            return 0.0
        return 1.0 - (attributed_count / len(self.canals))


def test_example_cumulative_interpretation() -> None:
    phases = [
        OccupationPhase("Early Ubaid",     5500, 4500),
        OccupationPhase("Late Ubaid",      4500, 4000),
        OccupationPhase("Uruk",            4000, 3100),
        OccupationPhase("Early Dynastic",  3100, 2350),
        OccupationPhase("Neo-Babylonian",  2350, 1000),
    ]
    canals = [Canal(CanalTier.PRIMARY, 3_000, 3.0) for _ in range(200)]
    network = CumulativeNetwork(phases=phases, canals=canals)

    # In the 2025 paper, chronological attribution is future work: ~0% attributed
    unattr = network.unattributed_fraction(attributed_count=0)
    assert unattr == 1.0

    # If future work attributes 50 canals:
    partial = network.unattributed_fraction(attributed_count=50)
    assert np.isclose(partial, 0.75)


# ── Topographic Cross-Section as Diagnostic ───────────────────────────────────
# Methodology: topographic cross-sections are used alongside pattern and direction
# criteria to distinguish canals from rivers. A canal cut into floodplain sediment
# shows a trapezoidal or rectangular profile; a natural channel shows an asymmetric
# or compound cross-section with point bars.

def trapezoidal_cross_section_area(
    bottom_width_m: float,
    bank_slope_ratio: float,   # horizontal run per unit vertical rise (e.g. 1.5:1)
    depth_m: float,
) -> float:
    """
    Area of a trapezoidal canal cross-section.
    A = (b + z*d) * d  where b = bottom width, z = side-slope ratio, d = depth.
    Used to estimate discharge capacity from cross-sectional geometry.
    """
    return (bottom_width_m + bank_slope_ratio * depth_m) * depth_m


def test_example_cross_section() -> None:
    # A branch canal: 1 m wide bottom, 1:1 slopes, 0.5 m deep
    area = trapezoidal_cross_section_area(
        bottom_width_m=1.0,
        bank_slope_ratio=1.0,
        depth_m=0.5,
    )
    assert np.isclose(area, 0.75)   # (1.0 + 0.5) * 0.5

    # A primary canal: 3 m wide bottom, 1.5:1 slopes, 1 m deep
    area_primary = trapezoidal_cross_section_area(
        bottom_width_m=3.0,
        bank_slope_ratio=1.5,
        depth_m=1.0,
    )
    assert np.isclose(area_primary, 4.5)  # (3.0 + 1.5) * 1.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: CORONA image resolution and band characteristics — paper cites it qualitatively; no quantitative spec given
# uncovered: barrage construction details — mentioned in Figure 2 caption only; no dimensional or material data provided
# uncovered: marsh reconstruction methodology — flagged as future work in Conclusions; not yet carried out
# uncovered: cuneiform tablet cross-reference — also flagged as future work; no data in this paper
# uncovered: chronological sub-phasing of individual canals — explicitly deferred; would require additional fieldwork
# uncovered: specific SRTM topographic parameters — Figure 1 uses SRTM data but no processing workflow is described
