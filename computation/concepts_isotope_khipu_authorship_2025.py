"""
Hyland et al. (2025) — "Stable isotope evidence for the participation of commoners in Inka khipu production"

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

# ── Isotope measurement types ──────────────────────────────────────────────────

class IsotopeStandard(Enum):
    """Reference standards used for delta (δ) reporting (§ Results and Discussion)."""
    VSMOW   = "Vienna Standard Mean Ocean Water"          # δ18O, δ2H
    VCDT    = "Vienna Canyon Diablo Troilite"              # δ34S
    VPDB    = "Vienna Pee Dee Belemnite"                   # δ13C
    AIR_N2  = "atmospheric nitrogen"                       # δ15N

@dataclass
class IsotopeMeasurement:
    """
    Combined C/N/S isotope analysis of a single hair sample via
    elemental analysis–isotope ratio mass spectrometry (EA-IRMS).
    All delta values in per mil (‰).
    """
    sample_id:       str
    weight_mg:       float               # paper: "Wt." column in Table 1
    d15N_measured:   float               # δ15N raw measurement
    d13C_measured:   float               # δ13C raw measurement
    d34S_measured:   float               # δ34S raw measurement
    d15N_corrected:  float               # after blank/drift correction
    d13C_corrected:  float               # after blank/drift correction
    d34S_corrected:  float               # after blank/drift correction
    pct_N:           float               # elemental % nitrogen
    pct_C:           float               # elemental % carbon
    pct_S:           float               # elemental % sulfur

    @property
    def cn_ratio(self) -> float:
        return self.pct_C / self.pct_N if self.pct_N else 0.0

    @property
    def cs_ratio(self) -> float:
        return self.pct_C / self.pct_S if self.pct_S else 0.0

# ── Diet inference from isotopes ───────────────────────────────────────────────

class PlantPathway(Enum):
    """
    Carbon isotopes distinguish C3 vs C4 plants in the diet. (§ Results)
    C3: trees, shrubs, legumes, temperate grasses, quinoa — negative δ13C
    C4: maize, sorghum — less negative δ13C; marker of elite Inka diet
    """
    C3 = "C3"  # δ13C roughly −26 to −22 ‰
    C4 = "C4"  # δ13C roughly −14 to −10 ‰

class SocialStatus(Enum):
    ELITE    = "elite"     # high meat + C4/maize diet; historically assumed khipu-makers
    COMMONER = "commoner"  # C3-heavy, low meat; low δ13C and δ15N

@dataclass
class DietarySignal:
    """
    Inferred diet class from δ13C and δ15N.
    Low δ15N → low trophic level (little animal protein).
    Low |δ13C| (very negative) → C3 plant base, little maize.
    Together these indicate a commoner diet in the Inka state. (§ Results)
    """
    d13C: float    # corrected δ13C value
    d15N: float    # corrected δ15N value

    def dominant_plant_pathway(self) -> PlantPathway:
        # Threshold is approximate; paper: −20.9 ‰ is "largely C3"
        return PlantPathway.C3 if self.d13C < -18.0 else PlantPathway.C4

    def inferred_status(self) -> SocialStatus:
        # Paper's KH0631 values: δ13C ≈ −20.9 ‰, δ15N ≈ 6.2 ‰ → commoner
        # Elite Inka consumed more meat (higher δ15N) and maize (higher δ13C).
        if self.d13C < -18.0 and self.d15N < 8.0:
            return SocialStatus.COMMONER
        return SocialStatus.ELITE

# ── Hair-as-signature model ────────────────────────────────────────────────────

class HairRole(Enum):
    """
    In Inka cosmology hair bore individual essence; human hair incorporated into
    a khipu's primary cord acted as a 'signature' of its creator. (§ Introduction)
    """
    SIGNATURE = "signature"   # marks authorship/authority of khipu creator
    RITUAL    = "ritual"      # first haircutting rite; hair kept as sacred object
    SIMULACRUM = "simulacrum" # emperor's hair clippings fashioned into life-size effigy

@dataclass
class HairSample:
    """
    Structural interpretation of the hair in KH0631's primary cord.
    Hair was folded in half and twisted; both loose end and tress-end are sampled,
    representing two periods of the individual's life separated by 8+ years. (§ Results)
    """
    length_cm:        float   # total length of hair segment; KH0631: ≥ 104 cm
    months_of_growth: float   # assumed 1 cm/month growth rate
    folded:           bool    # primary cord = hair folded in half, then twisted

    @property
    def years_represented(self) -> float:
        return self.months_of_growth / 12.0

# ── Khipu provenance and dating ────────────────────────────────────────────────

@dataclass
class KhipuSpecimen:
    """
    Physical specimen record, here focused on KH0631 (Open Khipu Repository id). (§ Introduction)
    """
    okr_id:             str              # Open Khipu Repository naming convention
    calibrated_date_CE: float            # radiocarbon calibrated date; KH0631: 1498 ± 26 CE
    date_uncertainty:   float            # ± years
    structure:          str              # "Inka-style": horizontal primary cord, decimal-knot pendants
    primary_cord_hair:  Optional[HairSample] = None
    isotope_results:    list[IsotopeMeasurement] = field(default_factory=list)

    def mean_d13C(self) -> float:
        if not self.isotope_results:
            return 0.0
        return sum(m.d13C_corrected for m in self.isotope_results) / len(self.isotope_results)

    def mean_d15N(self) -> float:
        if not self.isotope_results:
            return 0.0
        return sum(m.d15N_corrected for m in self.isotope_results) / len(self.isotope_results)

    def inferred_creator_status(self) -> SocialStatus:
        signal = DietarySignal(d13C=self.mean_d13C(), d15N=self.mean_d15N())
        return signal.inferred_status()

# ── Historical assumption vs. finding ─────────────────────────────────────────

@dataclass
class HistoricalClaim:
    """Captures the documentary record vs. the isotope finding."""
    source:      str
    claim:       str
    overturned:  bool

PRIOR_ASSUMPTION = HistoricalClaim(
    source  = "Spanish colonial chronicles",
    claim   = "khipus created exclusively by elite high-status male bureaucrats",
    overturned = True,  # paper's finding revises this
)

GUAMAN_POMA_CLAIM = HistoricalClaim(
    source  = "Felipe Guaman Poma de Ayala (indigenous chronicler)",
    claim   = "women also made khipu records, including for aqllawasi",
    overturned = False,  # corroborated by Soniche burial evidence
)

# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_kh0631_commoner_inference() -> None:
    # Illustrates the paper's central finding: KH0631 hair → commoner diet
    sample = IsotopeMeasurement(
        sample_id="6591a",
        weight_mg=0.966,
        d15N_measured=6.69,   d13C_measured=-19.40, d34S_measured=4.03,
        d15N_corrected=6.82,  d13C_corrected=-20.70, d34S_corrected=5.88,
        pct_N=12.15, pct_C=37.96, pct_S=3.19,
    )
    signal = DietarySignal(d13C=sample.d13C_corrected, d15N=sample.d15N_corrected)
    assert signal.dominant_plant_pathway() == PlantPathway.C3
    assert signal.inferred_status() == SocialStatus.COMMONER

def test_example_hair_sample_years() -> None:
    # Primary cord of KH0631: ≥ 104 cm of hair, folded in half → ~52 months × 2 = ~8.7 years
    hair = HairSample(length_cm=104.0, months_of_growth=104.0, folded=True)
    assert hair.years_represented > 8.0

def test_example_specimen_inferred_status() -> None:
    m1 = IsotopeMeasurement("6591a", 0.966, 6.69,-19.40,4.03, 6.82,-20.70,5.88, 12.15,37.96,3.19)
    m2 = IsotopeMeasurement("6591b", 0.694, 5.31,-19.41,4.41, 5.35,-21.00,6.34, 13.13,37.59,3.10)
    kh = KhipuSpecimen(
        okr_id="KH0631",
        calibrated_date_CE=1498.0,
        date_uncertainty=26.0,
        structure="Inka-style",
        isotope_results=[m1, m2],
    )
    assert kh.inferred_creator_status() == SocialStatus.COMMONER

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: OxCal radiocarbon calibration — statistical probability density calculation; not paper's main contribution
# uncovered: sulfur isotope geographic provenance — δ34S used for location-of-origin; not the focus here
# uncovered: Soniche / Armatambo burial comparisons — archaeological context; narrative rather than computable
# uncovered: aqllawasi administration structure — institutional history; no data model added
