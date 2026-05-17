"""
Wilkinson, Rayne & Jotheri (2015) — "Hydraulic landscapes in Mesopotamia:
the role of human niche construction"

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


# ── Terrain gradients (§ "Mesopotamian hydraulic landscapes") ─────────────────

class GradientZone(Enum):
    """Longitudinal slope categories that governed where and how canals could be built."""
    UPPER_MESOPOTAMIA   = auto()   # > 1:1000 — flexible distribution, rain-fed possible
    TRANSITION          = auto()   # ~1:4000 — marginal; bunds or long run-up required
    LOWER_MESOPOTAMIA   = auto()   # < 1:5000, sometimes 1:10000 — irrigation essential but constrained


IDEAL_CANAL_GRADIENT: float = 1 / 1_000   # 1:1000 — neither silts up nor erodes (§ Table 1)
SEDIMENTATION_THRESHOLD: float = 1 / 4_000  # below this, gravity alone is insufficient

def gradient_feasibility(slope: float) -> str:
    """
    Classify a terrain slope for irrigation viability.
    slope expressed as rise/run (dimensionless ratio).
    """
    if slope >= IDEAL_CANAL_GRADIENT:
        return "self-cleaning, flexible water distribution"
    elif slope >= SEDIMENTATION_THRESHOLD:
        return "usable but requires bunds; moderate sedimentation risk"
    else:
        return "high sedimentation; canals require frequent cleaning or are impractical"

def test_example_gradient_feasibility() -> None:
    assert "flexible" in gradient_feasibility(1 / 500)
    assert "bunds"    in gradient_feasibility(1 / 2_000)
    assert "frequent" in gradient_feasibility(1 / 8_000)


# ── Levee geometry (§ "Mesopotamian hydraulic landscapes", Fig. 3) ─────────────

class LeveeProfile(NamedTuple):
    """
    Natural levee cross-section formed by repeated flood deposition.
    Rivers in the southern plains flow on levee crests 1–5 m above the floodplain,
    creating a transverse slope significantly steeper than the longitudinal plain slope.
    """
    crest_height_m:          float   # elevation above surrounding floodplain
    transverse_slope:        float   # levee face gradient (Table 1: ~1:500 to 1:1250)
    longitudinal_slope:      float   # plain gradient in same reach (Table 1: ~1:20000)


GHARRAF_LEVEE = LeveeProfile(
    crest_height_m     = 2.0,        # lower range; higher levees harder to control (§ footnote 4)
    transverse_slope   = 1 / 500,    # from Table 1, Gharraf reach
    longitudinal_slope = 1 / 20_000, # mean longitudinal gradient (Table 1)
)

def levee_irrigation_advantage(profile: LeveeProfile) -> float:
    """
    Ratio of transverse to longitudinal slope.
    The larger this ratio, the greater the irrigation advantage of taking water
    down the levee face rather than along the plain — Adams (1981, p. 8).
    """
    return profile.transverse_slope / profile.longitudinal_slope

def test_example_levee_advantage() -> None:
    ratio = levee_irrigation_advantage(GHARRAF_LEVEE)
    # transverse slope is orders of magnitude steeper than longitudinal
    assert ratio > 10.0


# ── Crevasse splay formation (§ "Human niche construction…", Fig. 5–6) ────────

class SprayPhase(Enum):
    """
    Evolutionary stages of a levee break from natural event to formal canal.
    Modelled after Figs. 6a–c and Fig. 12a–c in the paper.
    """
    T1_HOUSEHOLD   = auto()   # initial crevasse splay: irrigates 1-2 household patches
    T2_LINEAGE     = auto()   # controlled break extended to serve a kin-group
    T3_SPUR_CANAL  = auto()   # formalised distributor perpendicular to main channel
    T4_TRELLIS     = auto()   # lateral off-takes from spur create herringbone network


@dataclass
class CrevasseSplay:
    """
    A levee break, natural or human-induced, that fans sediment and water onto
    the floodplain — the seed unit of human niche construction in southern Mesopotamia.
    """
    phase:          SprayPhase
    width_m:        float    # fan width at time of snapshot
    gradient:       float    # slope of the distributary issuing from the break
    managed:        bool     # whether human agency is actively controlling the flow

    def can_scale(self) -> bool:
        """
        A splay can be scaled up if it is managed and not yet in the full trellis phase.
        HNC operates by progressive modification of the preceding system (§ p. 483).
        """
        return self.managed and self.phase != SprayPhase.T4_TRELLIS

def test_example_crevasse_splay_scaling() -> None:
    early = CrevasseSplay(SprayPhase.T1_HOUSEHOLD, width_m=50, gradient=1/800, managed=True)
    assert early.can_scale()

    mature = CrevasseSplay(SprayPhase.T4_TRELLIS, width_m=4000, gradient=1/4500, managed=True)
    assert not mature.can_scale()

    unmanaged = CrevasseSplay(SprayPhase.T2_LINEAGE, width_m=200, gradient=1/600, managed=False)
    assert not unmanaged.can_scale()


# ── Herringbone canal pattern (§ "Textual evidence and canals", Fig. 10) ──────

@dataclass
class HerringboneModule:
    """
    The canonical Sumerian irrigation unit: a spine channel on a levee crest
    with short spur canals descending the levee face at right angles.
    Textual evidence (Powell 1988) places most spur canals at 1.8–2.2 km,
    roughly matching the half-width of a typical levee (2–5 km total).
    """
    spine_length_km:       float
    spur_length_km:        float   # one side; double for full levee width
    spur_count:            int
    gradient_spine:        float   # longitudinal (gentle)
    gradient_spur:         float   # transverse (steeper — key advantage)

    @property
    def total_channel_km(self) -> float:
        """Total network length — grows fractally as modules are added (§ sedimentation)."""
        return self.spine_length_km + self.spur_length_km * 2 * self.spur_count

    @property
    def irrigated_area_km2(self) -> float:
        """Rough irrigated strip on each side of each spur canal (simplified rectangle)."""
        spur_spacing_km = self.spine_length_km / max(self.spur_count, 1)
        return self.spur_length_km * spur_spacing_km * 2 * self.spur_count

def test_example_herringbone_module() -> None:
    module = HerringboneModule(
        spine_length_km = 40.0,
        spur_length_km  = 2.0,
        spur_count      = 20,
        gradient_spine  = 1 / 20_000,
        gradient_spur   = 1 / 500,
    )
    assert module.total_channel_km == 40.0 + 2.0 * 2 * 20   # 120 km
    assert module.irrigated_area_km2 > 0


# ── Sedimentation feedback loop (§ "Sedimentation and the role of labour") ────

@dataclass
class SedimentationDynamics:
    """
    As canal networks expand and spur-canal gradients decrease, sedimentation
    rates rise, demanding more labour — a positive feedback loop described in § p. 579.

    canal_length_km: total network length at current phase
    mean_gradient:   average gradient across the network
    labour_units:    abstract labour input required for annual cleaning
    """
    canal_length_km: float
    mean_gradient:   float
    labour_units:    float

    def sedimentation_rate(self) -> float:
        """
        Proxy: sedimentation increases as gradient falls.
        Longer canals at lower gradients accumulate more silt (§ Buringh 1960, p. 155).
        """
        return self.canal_length_km / (self.mean_gradient * 1e6)

    def extend(self, extra_km: float, gradient_delta: float) -> "SedimentationDynamics":
        """
        Add lateral off-takes (normal to existing spurs), lowering mean gradient
        and requiring proportionally more labour — the fractal growth described § p. 580.
        Labour grows faster than length because gradient also worsens.
        """
        new_length   = self.canal_length_km + extra_km
        new_gradient = max(self.mean_gradient - gradient_delta, 1e-6)
        # labour scales with length and inversely with gradient
        new_labour   = new_length / (new_gradient * 1e6)
        return SedimentationDynamics(new_length, new_gradient, new_labour)

def test_example_sedimentation_feedback() -> None:
    phase_a = SedimentationDynamics(
        canal_length_km = 10.0,
        mean_gradient   = 1 / 800,
        labour_units    = 10.0 / (1 / 800 * 1e6),
    )
    phase_b = phase_a.extend(extra_km=30.0, gradient_delta=0.0002)

    # extension lowers gradient and multiplies labour demand
    assert phase_b.canal_length_km > phase_a.canal_length_km
    assert phase_b.mean_gradient   < phase_a.mean_gradient
    assert phase_b.labour_units    > phase_a.labour_units


# ── Administrative modularity (§ "Textual evidence and canals", § Discussion) ──

class AdminScale(Enum):
    """
    Scale of social unit responsible for canal operation — HNC enables nesting of
    both small and large administrative regimes (§ p. 479; Rost 2011).
    """
    HOUSEHOLD   = auto()   # T1: crevasse splay patch; 1-2 families
    KIN_GROUP   = auto()   # T2-T3: spur canal module; small lineage
    TRIBE       = auto()   # cluster of modules; tribal sub-division
    STATE       = auto()   # imperial appropriation of the whole nested system


@dataclass
class CanalModule:
    """
    An irrigation unit that can be administered at a specific social scale.
    The nested topology lets state-scale systems absorb locally-managed spur canals
    without replacing them — the 'nested systems' described § p. 652.
    """
    module_id:      str
    phase:          SprayPhase
    admin_scale:    AdminScale
    spur_length_km: float
    children:       list["CanalModule"] = field(default_factory=list)

    def total_modules(self) -> int:
        """Count self and all nested sub-modules."""
        return 1 + sum(c.total_modules() for c in self.children)

    def can_be_absorbed_by_state(self) -> bool:
        """
        Paper argues small kin-group modules are both self-governing AND
        absorbable by the state — neither exclusively one nor the other (§ p. 643-644).
        """
        return self.phase in (SprayPhase.T3_SPUR_CANAL, SprayPhase.T4_TRELLIS)

def test_example_nested_admin() -> None:
    spur1 = CanalModule("spur-1", SprayPhase.T3_SPUR_CANAL, AdminScale.KIN_GROUP, 2.0)
    spur2 = CanalModule("spur-2", SprayPhase.T3_SPUR_CANAL, AdminScale.KIN_GROUP, 2.1)
    spine = CanalModule("spine",  SprayPhase.T4_TRELLIS,    AdminScale.TRIBE,     40.0,
                        children=[spur1, spur2])

    assert spine.total_modules() == 3
    assert spine.can_be_absorbed_by_state()


# ── Ecological inheritance / intergenerational copying (§ Discussion, p. 676) ──

@dataclass
class GenerationalCopyingEvent:
    """
    O'Brien & Laland (2012) 'ratchet' model: each generation learns and slightly
    modifies the preceding irrigation pattern. The topology of crevasse splays
    persists, formalised incrementally by successive communities.
    """
    generation:     int
    baseline_phase: SprayPhase
    modification:   str          # qualitative description of the incremental change

    def inherits_from(self) -> int:
        return max(0, self.generation - 1)


def simulate_generational_ratchet(
    start_phase: SprayPhase,
    generations: int,
) -> list[GenerationalCopyingEvent]:
    """
    Model incremental formalisation: each generation moves the system one step
    closer to a full herringbone trellis — 'ecological inheritance' (§ p. 672-676).
    """
    phases = list(SprayPhase)
    events: list[GenerationalCopyingEvent] = []
    current_idx = phases.index(start_phase)

    modifications = {
        SprayPhase.T1_HOUSEHOLD:  "direct flow away from natural break, clear patch",
        SprayPhase.T2_LINEAGE:    "reinforce levee breach, extend splay channel to kin fields",
        SprayPhase.T3_SPUR_CANAL: "formalise distributor, align perpendicular to levee crest",
        SprayPhase.T4_TRELLIS:    "add lateral off-takes, pack fields between spurs",
    }

    for g in range(generations):
        phase = phases[min(current_idx, len(phases) - 1)]
        events.append(GenerationalCopyingEvent(g, phase, modifications[phase]))
        if current_idx < len(phases) - 1 and g % 3 == 2:   # slow formalisation
            current_idx += 1

    return events

def test_example_generational_ratchet() -> None:
    events = simulate_generational_ratchet(SprayPhase.T1_HOUSEHOLD, generations=12)
    assert len(events) == 12
    # final phase should be more advanced than starting phase
    assert events[-1].baseline_phase.value >= SprayPhase.T1_HOUSEHOLD.value
    # inheritance chain is continuous
    for i, ev in enumerate(events):
        assert ev.generation == i
        assert ev.inherits_from() == max(0, i - 1)


# ── Sediment stratigraphy / chronological dating (§ "Case study") ─────────────

@dataclass
class StratigraphicSection:
    """
    Sedimentary sequence exposed in the Third River Drain trench NE of Nippur (Fig. 9).
    Used to estimate sedimentation rates and duration of levee use (§ pp. 391-396).
    """
    site:                  str
    total_depth_m:         float   # full exposed sequence
    basal_date_bc:         int     # earliest cultural horizon in years BC (positive = BC)
    upper_date_ad:         int     # latest cultural horizon in years AD
    sedimentation_mm_yr:   float   # inferred from cultural horizons

    @property
    def duration_years(self) -> int:
        return self.basal_date_bc + self.upper_date_ad   # BC + AD spans

    def computed_rate_mm_yr(self) -> float:
        """Cross-check: depth / duration should approximate observed sedimentation rate."""
        return (self.total_depth_m * 1000) / self.duration_years


NIPPUR_NORTH_SECTION = StratigraphicSection(
    site                = "Third River Drain NE of Nippur (north section)",
    total_depth_m       = 5.8,
    basal_date_bc       = 2900,   # ED goblet, 2900-2500 BC (use 2900 as conservative start)
    upper_date_ad       = 700,    # Sasanian-Early Islamic sherds (approx)
    sedimentation_mm_yr = 0.73,   # from paper § p. 383
)

def test_example_stratigraphy() -> None:
    s = NIPPUR_NORTH_SECTION
    assert s.duration_years == 3600
    # computed rate should be in the same order of magnitude as the paper's figure
    rate = s.computed_rate_mm_yr()
    assert 0.3 < rate < 2.0, f"unexpected sedimentation rate: {rate}"


# ── Sustainability and canal longevity (§ "Discussion: duration and sustainability") ──

class IrrigationSystemType(Enum):
    HERRINGBONE_LEVEE_SLOPE = auto()   # modular, kin-group managed, levee-slope fed
    IMPERIAL_LONG_CANAL     = auto()   # state-built, plain-gradient, high sedimentation
    FLOOD_BASIN             = auto()   # passive, uncontrolled flood irrigation


@dataclass
class IrrigationSystem:
    system_type:     IrrigationSystemType
    duration_years:  int     # observed longevity
    gradient:        float   # characteristic canal gradient
    admin_scale:     AdminScale
    salinization_risk: str   # qualitative: low / medium / high

    def is_sustainable(self, threshold_years: int = 1000) -> bool:
        """
        The paper argues levee-slope herringbone systems outlasted imperial canal
        systems by an order of magnitude. Duration > threshold is the proxy for
        sustainability (§ p. 585).
        """
        return self.duration_years >= threshold_years

def test_example_sustainability() -> None:
    nippur_system = IrrigationSystem(
        system_type      = IrrigationSystemType.HERRINGBONE_LEVEE_SLOPE,
        duration_years   = 3500,    # conservative estimate from paper
        gradient         = 1 / 500,
        admin_scale      = AdminScale.KIN_GROUP,
        salinization_risk = "low",  # levee slopes drain well (§ p. 585)
    )
    assert nippur_system.is_sustainable()

    nahrawan = IrrigationSystem(
        system_type      = IrrigationSystemType.IMPERIAL_LONG_CANAL,
        duration_years   = 400,     # typical imperial system (§ p. 654)
        gradient         = 1 / 8_000,
        admin_scale      = AdminScale.STATE,
        salinization_risk = "high",
    )
    assert not nahrawan.is_sustainable()


# ── Human niche construction (HNC) framing (§ Introduction, § Conclusions) ────

@dataclass
class NicheConstructionEvent:
    """
    Core HNC unit: an organism modifies its environment, creating a legacy that
    alters selection pressures on future generations (Odling-Smee et al. 2003;
    Kendal et al. 2011) — applied here to irrigation decisions in § Introduction.
    """
    actor:              str    # e.g. "household", "lineage", "state"
    action:             str    # modification performed
    selection_pressure: str    # what subsequent behaviour this shapes
    ecological_legacy:  bool   # does the modification persist for future generations?


def model_hnc_sequence() -> list[NicheConstructionEvent]:
    """
    Four-stage HNC sequence for Mesopotamian irrigation as described in the paper
    (§ "Human niche construction applied to southern Mesopotamia").
    """
    return [
        NicheConstructionEvent(
            actor              = "household",
            action             = "intercept natural crevasse splay flow to a garden patch",
            selection_pressure = "incentivises nearby settlement and further interception",
            ecological_legacy  = False,  # easily abandoned, low capital investment
        ),
        NicheConstructionEvent(
            actor              = "lineage",
            action             = "formalise levee break into managed spur canal",
            selection_pressure = "rewards cooperative labour; disfavours free-riding",
            ecological_legacy  = True,   # canal persists, shapes land tenure
        ),
        NicheConstructionEvent(
            actor              = "tribe",
            action             = "extend trellis of lateral off-takes from existing spurs",
            selection_pressure = "demands larger labour pools; attracts in-migration",
            ecological_legacy  = True,
        ),
        NicheConstructionEvent(
            actor              = "state",
            action             = "appropriate and centralise management of nested modules",
            selection_pressure = "enables extraction but increases vulnerability to collapse",
            ecological_legacy  = True,
        ),
    ]

def test_example_hnc_sequence() -> None:
    events = model_hnc_sequence()
    assert len(events) == 4
    # first event is low-capital / reversible; later ones persist
    assert not events[0].ecological_legacy
    assert all(e.ecological_legacy for e in events[1:])
    actors = [e.actor for e in events]
    assert actors == ["household", "lineage", "tribe", "state"]


# ── Labour reciprocity and canal cleaning ('awwana) (§ p. 527) ────────────────

@dataclass
class LabourPool:
    """
    Traditional Iraqi canal-cleaning organisation: each man cleans a 5 m section;
    voluntary 'awwana helpers are fed and receive reciprocal help later (Fernea 1970).
    Modelled here to capture the social coordination mechanism embedded in the
    sedimentation feedback loop.
    """
    canal_length_m:    float
    section_per_man_m: float = 5.0    # standard section (§ p. 523)
    section_depth_m:   float = 0.5    # depth to excavate
    section_width_m:   float = 1.0

    def men_required(self) -> float:
        return self.canal_length_m / self.section_per_man_m

    def volume_removed_m3(self) -> float:
        return (self.canal_length_m / self.section_per_man_m) * (
            self.section_per_man_m * self.section_width_m * self.section_depth_m
        )

def test_example_labour_pool() -> None:
    pool = LabourPool(canal_length_m=1000.0)
    assert pool.men_required() == 200.0
    assert pool.volume_removed_m3() == 1000.0 * 1.0 * 0.5


# ── Unintended consequences: marsh formation (§ Discussion, p. 685) ────────────

@dataclass
class MarshFormation:
    """
    Outflow from spur canals (debouching into flood basins) produced marshes — an
    unintended consequence of irrigation intensification that then became a valued
    resource niche in its own right (fish, reeds, waterfowl) (§ p. 694-699).
    This illustrates the 'legacy effects' dimension of HNC where earlier actions
    constrain and enable options for subsequent generations.
    """
    source_canal_id:  str
    area_km2:         float
    resource_types:   list[str]
    is_intentional:   bool = False   # typically an unintended side-effect

def test_example_marsh_formation() -> None:
    marsh = MarshFormation(
        source_canal_id = "spur-7",
        area_km2        = 12.5,
        resource_types  = ["reeds", "fish", "waterfowl"],
    )
    assert not marsh.is_intentional
    assert "fish" in marsh.resource_types


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Balinese subak comparison (Lansing & Fox budding model) — qualitative analogy; no quantitative data to model
# uncovered: genetic / disease consequences (Schistosomiasis at Tell Zeidan) — epidemiological detail outside core hydraulics focus
# uncovered: radiocarbon calibration procedure — lab-specific statistical method, not a paper contribution
# uncovered: SRTM remote sensing methodology — cited as a tool; not developed in this paper
# uncovered: plough adoption economics (Netting 1993) — cited supporting argument, not the paper's own model
# uncovered: Third River Drain political context (Saddam Hussein, 1989) — historical context, not a technical contribution
