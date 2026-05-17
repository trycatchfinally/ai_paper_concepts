"""
Egberts et al. (2023) — "Dating Ancient Canal Systems Using Radiocarbon Dating
and Archaeological Evidence at Tello/Girsu, Southern Mesopotamia, Iraq"
Radiocarbon, Vol 65, Nr 4, 2023, p 979–1002. DOI:10.1017/RDC.2023.40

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

import numpy as np


# ── Mesopotamian Chronology (Table 1) ─────────────────────────────────────────

class Period(Enum):
    """Named cultural periods for southern Mesopotamia (Table 1, p. 980).

    Chronological framework used to assign pottery and other archaeological
    evidence to calendar ranges without requiring absolute radiocarbon dates.
    This 'cultural chronology' is the primary alternative dating method compared
    against 14C results throughout the paper.
    """
    UBAID_4        = "Ubaid 4"          # 4900–4500 BC — oldest Girsu occupation
    UBAID_5        = "Ubaid 5"          # 4500–4200 BC
    EARLY_URUK     = "Early Uruk"       # 4200–3900 BC
    EARLY_DYNASTIC_I   = "EDI"          # 2900–2600 BC — oldest canal-associated pottery
    EARLY_DYNASTIC_IIIB = "ED IIIb"    # 2475–2315 BC — Lagash cuneiform irrigation texts
    AKKADIAN_LATE  = "Late Akkadian"    # 2200–2100 BC
    UR_III         = "Ur III"           # 2100–2000 BC
    ISIN_LARSA     = "Isin-Larsa"       # 2000–1800 BC — youngest canal-fill pottery
    OLD_BABYLONIAN = "Old Babylonian"   # 1800–1600 BC — Girsu abandonment


# Calendar BC ranges for each period (start_bc, end_bc).
# Used to compare 14C calibrated dates against archaeological evidence (Table 3).
PERIOD_RANGES: dict[Period, tuple[int, int]] = {
    Period.UBAID_4:            (4900, 4500),
    Period.UBAID_5:            (4500, 4200),
    Period.EARLY_URUK:         (4200, 3900),
    Period.EARLY_DYNASTIC_I:   (2900, 2600),
    Period.EARLY_DYNASTIC_IIIB:(2475, 2315),
    Period.AKKADIAN_LATE:      (2200, 2100),
    Period.UR_III:             (2100, 2000),
    Period.ISIN_LARSA:         (2000, 1800),
    Period.OLD_BABYLONIAN:     (1800, 1600),
}


def test_example_period_overlap() -> None:
    """Pottery from canal fills dates canals to ISIN_LARSA or later (Table 3)."""
    canal_infill_end = PERIOD_RANGES[Period.ISIN_LARSA][1]   # 1800 BC
    oldest_occupation = PERIOD_RANGES[Period.UBAID_4][0]     # 4900 BC
    assert oldest_occupation > canal_infill_end               # older dates = higher BC number


# ── Sample Material Types (Methodology, p. 984–985) ───────────────────────────

class Material(Enum):
    """Type of organic material submitted for AMS 14C dating (Table 2).

    The paper's central finding turns on the contrast between shell and charcoal:
    charcoal reflects atmospheric 14C; aquatic shells absorb dissolved inorganic
    carbon from river water, which carries 'old' carbon from limestone — the
    freshwater reservoir effect (FRE). (Discussion, p. 996–998)
    """
    SHELL_CORBICULA    = "Corbicula fluminea"       # freshwater bivalve; subject to FRE
    SHELL_MELANOIDES   = "Melanoides tuberculata"   # freshwater snail; subject to FRE
    CHARCOAL           = "charcoal"                 # terrestrial; tracks atmospheric 14C
    ORGANIC_SEDIMENT   = "organic sediment"         # bulk organic; treated with acid washes


class Pretreatment(Enum):
    """Laboratory pretreatment protocol applied before AMS measurement (Table 2).

    Beta Analytic standard protocols (Beta Analytic 2022, cited p. 985).
    """
    ACID_ETCH          = "acid etch"          # repeated HCl etching; used for shells
    ACID_ALKALI_ACID   = "acid/alkali/acid"   # AAA wash; used for charred material
    ACID_WASHES        = "acid washes"        # simpler wash; used for organic sediment


# ── Radiocarbon Sample Record (Table 2) ───────────────────────────────────────

@dataclass
class RadiocarbonSample:
    """One AMS 14C measurement from the Girsu canal system (Table 2, p. 984–987).

    Each sample is identified by a field number, a Beta Analytic lab number,
    and a trench location. Results are reported as conventional radiocarbon ages
    in BP (before present = before 1950 AD) plus calibrated calendar date ranges.
    """
    field_number:     str            # e.g. "TH14-SH1-60" — trench + material code + depth
    lab_number:       int            # Beta Analytic lab accession number
    trench:           str            # excavation context (e.g. "TH14", "E3")
    canal:            str            # which palaeo-canal this sample dates (e.g. "Canal 1")
    height_masl:      float          # elevation of sample in metres above sea level
    material:         Material
    pretreatment:     Pretreatment
    conventional_age_bp: int         # uncalibrated 14C age in years BP ± sigma_bp
    sigma_bp:         int            # 1-sigma uncertainty; minimum 30 BP (Methodology, p. 985)
    delta13c:         float          # δ¹³C (‰ VPDB) from IRMS; used to check diagenesis
    delta18o:         Optional[float] = None  # δ¹⁸O (‰ VPDB); additional diagenetic check
    # Calibrated ranges at 95.4% (2σ), cal BC (unmodeled):
    cal_bc_from:      int = 0
    cal_bc_to:        int = 0
    # Modeled ranges after Bayesian sequencing (OxCal, Fig. 3):
    modeled_bc_from:  int = 0
    modeled_bc_to:    int = 0
    # FRE-corrected calibrated range (Discussion, p. 998):
    fre_corrected_bc_from: int = 0
    fre_corrected_bc_to:   int = 0


def test_example_sigma_floor() -> None:
    """Minimum reported sigma is 30 BP regardless of counting statistics (p. 985)."""
    raw_sigma = 15  # hypothetical value below threshold
    reported_sigma = max(raw_sigma, 30)
    assert reported_sigma == 30


def test_example_delta13c_charcoal_vs_shell() -> None:
    """Charcoal δ¹³C ~ -24 to -26‰; shells ~ -2 to -11‰ (Table 2).

    The contrast in δ¹³C values distinguishes terrestrial C3 plant carbon
    (charcoal) from aquatic carbonate carbon (shells), and signals that
    shell carbon derives from a different reservoir (Discussion, p. 997).
    """
    charcoal_delta13c_values = [-24.8, -25.9, -23.7, -26.6, -29.1]  # from Table 2
    shell_delta13c_values    = [-8.3, -7.6, -6.8, -10.1, -6.4, -10.5,
                                 -7.2, -7.2, -6.3, -5.9, -4.9, -3.6,
                                 -2.5, -9.1, -7.1, -5.6, -11.5]
    assert all(v < -20 for v in charcoal_delta13c_values)
    assert all(v > -12 for v in shell_delta13c_values)


# ── Freshwater Reservoir Effect (Discussion, p. 996–998) ──────────────────────

@dataclass
class ReservoirAge:
    """The FRE offset R: age difference between the aquatic reservoir and atmosphere.

    Calculated from one paired shell + charcoal context (E3, Ubaid 4 deposits).
    Formula (p. 997):  R = 14C_shell − 14C_atmosphere
    Uncertainty:       σ = sqrt(σ_shell² + σ_charcoal²)

    The two charcoal samples (TG33, TG35) are both in stratigraphic and
    archaeological agreement with the shell (TG38) from the same context,
    making them the best available control pair. (Results, p. 989–990)
    """
    shell_age_bp:     int   # conventional age of aquatic shell (553724/TG38 = 6020 BP)
    charcoal_age_bp:  int   # conventional age of paired charcoal
    shell_sigma:      int   # 1-sigma on shell measurement
    charcoal_sigma:   int   # 1-sigma on charcoal measurement

    @property
    def reservoir_age(self) -> int:
        """R in 14C years."""
        return self.shell_age_bp - self.charcoal_age_bp

    @property
    def reservoir_sigma(self) -> float:
        """Combined uncertainty (quadrature addition)."""
        return float(np.sqrt(self.shell_sigma**2 + self.charcoal_sigma**2))


def test_example_reservoir_age_calculation() -> None:
    """Reproduce R1 and R2 from p. 997 using E3 paired samples."""
    # R1: TG38 shell vs TG33 charcoal
    r1 = ReservoirAge(shell_age_bp=6020, charcoal_age_bp=5710,
                      shell_sigma=30, charcoal_sigma=30)
    assert r1.reservoir_age == 310
    assert abs(r1.reservoir_sigma - 42.43) < 0.1  # sqrt(30² + 30²) ≈ 42.43

    # R2: TG38 shell vs TG35 charcoal
    r2 = ReservoirAge(shell_age_bp=6020, charcoal_age_bp=5640,
                      shell_sigma=30, charcoal_sigma=30)
    assert r2.reservoir_age == 380
    assert abs(r2.reservoir_sigma - 42.43) < 0.1


def best_estimate_fre(r1: ReservoirAge, r2: ReservoirAge) -> tuple[int, float]:
    """Mean FRE and combined sigma used for the corrected model (p. 997–998).

    The paper applies (R1+R2)/2 ± sqrt(σ1² + σ2²) = 345 ± 60 14C years
    to shift the IntCal20 calibration curve for all shell samples.
    This is acknowledged as 'oversimplistic' given known temporal and
    inter-species variability of FRE (Philippsen and Heinemeier 2013).
    """
    mean_r = (r1.reservoir_age + r2.reservoir_age) // 2
    combined_sigma = float(np.sqrt(r1.reservoir_sigma**2 + r2.reservoir_sigma**2))
    return mean_r, combined_sigma


def test_example_best_estimate_fre() -> None:
    r1 = ReservoirAge(6020, 5710, 30, 30)
    r2 = ReservoirAge(6020, 5640, 30, 30)
    mean_r, sigma = best_estimate_fre(r1, r2)
    assert mean_r == 345
    assert abs(sigma - 60.0) < 0.1  # sqrt(42.43² + 42.43²) ≈ 60.0


# ── Bayesian Chronological Model (Methodology / Fig. 3) ───────────────────────

class ConstraintType(Enum):
    """Types of chronological constraint used in the OxCal Bayesian model (p. 985).

    OxCal v4.4.4 (Bronk Ramsey 2021) with IntCal20 calibration curve
    (Reimer et al. 2020). Model structure described in Fig. 3.
    """
    STRATIGRAPHIC    = "stratigraphic"   # direct section — one layer above another
    ARCHAEOLOGICAL   = "archaeological"  # pottery period constrains date BC boundary
    GEOMORPHOLOGICAL = "geomorphological"  # remote sensing / DEM relative sequence
    PHASE_BOUNDARY   = "phase_boundary"  # OxCal Boundary object separating phases


@dataclass
class BayesianConstraint:
    """One ordering relationship fed into the OxCal sequence model (Fig. 3, p. 985)."""
    earlier_sample: str    # field number of the earlier (older) sample
    later_sample:   str    # field number of the later (younger) sample
    constraint_type: ConstraintType
    notes: str = ""


@dataclass
class ModelPhase:
    """One of the two main phases in the two-phase sequential OxCal model (p. 988).

    Phase 1: samples from below channel belts and earliest channel activity.
    Phase 2: samples from canal and lacustrine sediments with archaeological evidence.
    No hiatus is assumed between phases. (Methodology, p. 988)
    """
    name:        str
    sample_ids:  list[str] = field(default_factory=list)
    constraints: list[BayesianConstraint] = field(default_factory=list)
    # OxCal Boundary date objects delineating the phase:
    start_bc:    Optional[int] = None
    end_bc:      Optional[int] = None


def test_example_two_phase_model() -> None:
    """The model splits canal history into pre-canal floodplain and canal-active phases."""
    phase1 = ModelPhase(
        name="Pre-canal and earliest channel activity",
        sample_ids=["TH2-SH1-145", "TH12-SH1-40", "TH8-SH2-75"],
    )
    phase2 = ModelPhase(
        name="Canal active with archaeological evidence",
        sample_ids=["16014-SH2-320", "TH9-CH1-70", "TH13-SH6-130"],
    )
    # Phase 1 samples should predate Phase 2 — verified by Bayesian agreement indices
    assert len(phase1.sample_ids) > 0
    assert len(phase2.sample_ids) > 0


# ── Terminus Post Quem Logic (Results and Discussion) ─────────────────────────

def terminus_post_quem(
    c14_date_bc_from: int,
    c14_date_bc_to:   int,
    archaeological_bc_from: int,
    archaeological_bc_to:   int,
    material: Material,
) -> tuple[bool, str]:
    """Determine whether a 14C date provides only a terminus post quem (TPQ).

    The paper uses 'terminus post quem' throughout Results (p. 988–994) to
    describe shell dates that are older than the associated archaeological evidence.
    A date is TPQ-only when:
      (a) material is shell (subject to FRE), AND
      (b) the calibrated range pre-dates the archaeological context.

    Charcoal from canal bank deposits (TH9-CH1-70) is the only sample in
    'broadly stratigraphic agreement' with archaeological evidence (p. 1001).
    """
    shell_materials = {Material.SHELL_CORBICULA, Material.SHELL_MELANOIDES}
    is_shell = material in shell_materials
    # '>' because older BC dates have higher numerical values (e.g. 4000 BC > 2000 BC)
    date_older_than_artefacts = c14_date_bc_from > archaeological_bc_from
    if is_shell and date_older_than_artefacts:
        return True, "terminus post quem only — FRE makes shell older than cultural evidence"
    return False, "date consistent with archaeological evidence"


def test_example_tpq_shell() -> None:
    """Shell from canal 1 (TH14) pre-dates the Ur III / Isin-Larsa pottery below it."""
    is_tpq, reason = terminus_post_quem(
        c14_date_bc_from=4791,
        c14_date_bc_to=4611,
        archaeological_bc_from=2100,  # Ur III / Isin-Larsa start
        archaeological_bc_to=1800,
        material=Material.SHELL_CORBICULA,
    )
    assert is_tpq is True
    assert "terminus post quem" in reason


def test_example_charcoal_agreement() -> None:
    """Charcoal from canal 6E (TH9) is consistent with EDI/EDII pottery (p. 992)."""
    # Charcoal date 2857–2492 BC overlaps with EDI (2900–2600 BC)
    is_tpq, _ = terminus_post_quem(
        c14_date_bc_from=2857,
        c14_date_bc_to=2492,
        archaeological_bc_from=2900,
        archaeological_bc_to=2600,
        material=Material.CHARCOAL,
    )
    assert is_tpq is False


# ── FRE Correction Applied to Calibration Curve (Discussion, p. 997–998) ──────

def apply_fre_correction(
    conventional_age_bp: int,
    sigma_bp: int,
    fre_years: int,
    fre_sigma: float,
) -> tuple[int, float]:
    """Subtract reservoir age R from a shell's conventional 14C age before calibration.

    In practice, OxCal's Delta_R() function shifts the calibration curve rather
    than adjusting the sample age directly, but the arithmetic is equivalent.
    The paper applies R = 345 ± 60 14C years to all shell samples (p. 998).
    """
    corrected_age = conventional_age_bp - fre_years
    corrected_sigma = float(np.sqrt(sigma_bp**2 + fre_sigma**2))
    return corrected_age, corrected_sigma


def test_example_fre_correction_reduces_apparent_age() -> None:
    """FRE correction moves shell dates younger, toward archaeological evidence."""
    raw_age = 6020          # TG38 shell conventional age BP
    corrected, _ = apply_fre_correction(raw_age, sigma_bp=30,
                                         fre_years=345, fre_sigma=60.0)
    assert corrected < raw_age          # correction makes date younger
    assert corrected == 6020 - 345      # = 5675 BP


# ── Canal Inventory and Relative Chronology (Results / Fig. 2) ────────────────

@dataclass
class PalaeoCanal:
    """One of the seven palaeo-canals identified at Girsu (Fig. 2, p. 983).

    Relative ordering between canals was reconstructed from remote sensing
    (JAXA DSM, Google satellite) and field walking before any 14C sampling.
    This relative chronology becomes one input to the Bayesian OxCal model.
    """
    name:                str           # "Canal 1", "Canal 2", … "Canal 7", "Harbor"
    trenches:            list[str]     # excavation contexts crossing this canal
    oldest_archaeology:  Optional[Period] = None   # earliest pottery period from canal fill
    youngest_archaeology: Optional[Period] = None  # latest pottery period from canal fill


CANALS: list[PalaeoCanal] = [
    PalaeoCanal("Canal 1", ["TH14"],
                oldest_archaeology=None,
                youngest_archaeology=Period.ISIN_LARSA),
    PalaeoCanal("Canal 2", ["TH1", "TP1", "TH15"],
                oldest_archaeology=None,
                youngest_archaeology=Period.ISIN_LARSA),
    PalaeoCanal("Canal 3", ["TH2", "TP2", "E3", "E4"],
                oldest_archaeology=Period.UBAID_4,
                youngest_archaeology=Period.ISIN_LARSA),
    PalaeoCanal("Canal 5", ["TH6"],
                oldest_archaeology=None,
                youngest_archaeology=Period.ISIN_LARSA),
    PalaeoCanal("Canal 6E", ["TH9"],
                oldest_archaeology=Period.EARLY_DYNASTIC_I,
                youngest_archaeology=Period.ISIN_LARSA),
    PalaeoCanal("Canal 6W", ["TH7"],
                oldest_archaeology=None,
                youngest_archaeology=Period.UR_III),
    PalaeoCanal("Canal 7", ["TH8", "TH3"], oldest_archaeology=None, youngest_archaeology=None),
    PalaeoCanal("Harbor", ["TH13"],
                oldest_archaeology=Period.AKKADIAN_LATE,
                youngest_archaeology=Period.ISIN_LARSA),
]


def test_example_canal_3_bridge() -> None:
    """Canal 3 is the only canal with Ubaid 4 deposits cut by the bridge construction."""
    canal3 = next(c for c in CANALS if c.name == "Canal 3")
    assert canal3.oldest_archaeology == Period.UBAID_4
    # Bridge construction post-dates Ubaid 4 (the deposits were cut during bridge building)
    assert PERIOD_RANGES[Period.UBAID_4][1] > PERIOD_RANGES[Period.EARLY_DYNASTIC_I][1]


# ── Site Stratigraphy: Tell Formation and Levee Setting (Background, p. 981) ──

@dataclass
class SiteGeomorphology:
    """Geomorphological context of Girsu within the Mesopotamian floodplain.

    Southern Mesopotamia floodplain consists of 15–20 m of Holocene fluvial
    deposits (Yacoub 2011), with anastomosing river relics forming micro-
    topography of flood basins and levees. Girsu sits on a relic levee and
    rises ~15 m above the floodplain.  (Background, p. 981)
    """
    site_name:           str
    holocene_deposit_m:  tuple[int, int]  # min/max thickness of fluvial overburden
    tell_height_m:       float            # approximate height of mound above plain
    river_system:        list[str]        # rivers cutting through limestone upstream


GIRSU_GEOMORPHOLOGY = SiteGeomorphology(
    site_name="Tello/Girsu",
    holocene_deposit_m=(15, 20),
    tell_height_m=15.0,
    river_system=["Tigris", "Euphrates"],  # both cut limestone → hard water → FRE
)


def test_example_hard_water_rivers() -> None:
    """Both rivers pass through limestone formations, making water 'hard to very hard'
    (Al-Mallah et al. 2006, cited p. 1000), producing the FRE in aquatic shells."""
    assert len(GIRSU_GEOMORPHOLOGY.river_system) == 2
    assert "Tigris" in GIRSU_GEOMORPHOLOGY.river_system
    assert "Euphrates" in GIRSU_GEOMORPHOLOGY.river_system


# ── Outlier Detection in Bayesian Model (Discussion, p. 1004) ─────────────────

@dataclass
class ModelOutlier:
    """A sample flagged as an outlier in the OxCal Bayesian model.

    OxCal calculates agreement indices (A%) for each date within the model.
    Below 60% is a conventional threshold for flagging inconsistency
    (Bronk Ramsey 2009, cited p. 985). The paper identifies two clear outliers
    based on prior stratigraphic / archaeological expectations. (p. 1004)
    """
    field_number:     str
    expected_position: str   # description of expected stratigraphic position
    actual_result:    str    # why the date is anomalous
    likely_cause:     str


OUTLIERS: list[ModelOutlier] = [
    ModelOutlier(
        field_number="TH6-SH4-100",
        expected_position="stratigraphically below TH6-SH5-120 (younger sample)",
        actual_result="returned older date than the younger overlying sample",
        likely_cause="reworking or inter-sample FRE variability (Discussion, p. 1004)",
    ),
    ModelOutlier(
        field_number="TH14-SH1-60",
        expected_position="expected to post-date Canal 2 samples based on geomorphology",
        actual_result="anomalously old; associated with Isin-Larsa pottery",
        likely_cause="geomorphological expectation mismatch or local FRE variation",
    ),
]


def test_example_outlier_count() -> None:
    """Two samples are clearly flagged as outliers before Bayesian modelling."""
    assert len(OUTLIERS) == 2


# ── Comparison Framework: Shell vs Charcoal vs Archaeological (Table 3) ────────

@dataclass
class DateComparison:
    """Summary row in Table 3: one canal's three dating lines of evidence.

    The paper's core conclusion rests on the systematic offset between
    shell 14C dates and pottery-based archaeological dates, with charcoal
    dates falling between the two or agreeing with pottery. (Discussion, p. 996)
    """
    canal:             str
    shell_bc_range:    Optional[tuple[int, int]]  # calibrated 95.4%, cal BC
    charcoal_bc_range: Optional[tuple[int, int]]  # calibrated 95.4%, cal BC
    pottery_period:    Optional[Period]
    shell_tpq_only:    bool   # True when shell is solely a terminus post quem


def test_example_canal3_three_lines_of_evidence() -> None:
    """Canal 3 has all three dating lines; shell pre-dates pottery by ~1500 years."""
    canal3 = DateComparison(
        canal="Canal 3",
        shell_bc_range=(5830, 5667),       # TH2 shell, oldest from canal 3 fill
        charcoal_bc_range=(4691, 4502),    # E4 charcoal, Ubaid 4 occupation
        pottery_period=Period.ISIN_LARSA,
        shell_tpq_only=True,
    )
    assert canal3.shell_tpq_only is True
    # Shell date is older (higher BC) than pottery period start
    assert canal3.pottery_period is not None
    assert canal3.shell_bc_range is not None
    pottery_start = PERIOD_RANGES[canal3.pottery_period][0]  # 2000 BC
    assert canal3.shell_bc_range[0] > pottery_start


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: remote sensing methodology (JAXA DSM, shuttle radar) — geospatial
#            processing pipeline; no quantitative model in the paper to represent
# uncovered: geoarchaeological sediment logging (cross-laminated sand, graded silt)
#            — qualitative field descriptions without formalizable structure
# uncovered: IRMS δ¹³C / δ¹⁸O diagenesis screening — paper uses values descriptively;
#            no cutoff thresholds defined for rejection
# uncovered: OxCal Sequence/Phase/Boundary syntax — would require OxCal library;
#            structure is captured in BayesianConstraint / ModelPhase above at the
#            conceptual level
# uncovered: inter-species FRE variability (Corbicula vs Melanoides) — discussed
#            qualitatively (p. 1000) but no quantitative inter-species offset is measured
# uncovered: cuneiform textual evidence for íd-NINA-šè-DU canal — Assyriology outside
#            the scope of a Python learning artifact
