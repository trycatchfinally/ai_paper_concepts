"""
Al-Hassani (2009) — "Al-Jazari: The Mechanical Genius"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The article surveys Al-Jazari's 1206 CE treatise *Al-Jami' bayn al-'ilm wa-'l-'amal
al-nafi' fi sinat'at al-hiyal* — a compendium of theoretical and practical mechanics
that describes 50 devices across 6 categories in enough detail to reconstruct them.
Key themes: taxonomic engineering knowledge, craft-literacy as a preservation barrier,
and the transmission of Islamic fine technology into medieval Europe.
"""
from __future__ import annotations
# fmt: off

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ── Device taxonomy ───────────────────────────────────────────────────────────

class DeviceCategory(Enum):
    """Al-Jazari's six top-level categories in the treatise (Kitab al-hiyal)."""
    WATER_CLOCKS       = auto()   # clepsydrae; timekeeping via controlled flow
    CANDLE_CLOCKS      = auto()   # burning-rate timekeepers
    EWERS_BASINS       = auto()   # hand-washing automata (wudhu' machines)
    FOUNTAINS          = auto()   # aesthetic hydraulic displays
    WATER_RAISING      = auto()   # pumps and scoops for irrigation / supply
    MISCELLANEOUS      = auto()   # automata, musical machines, etc.


@dataclass
class Device:
    """One of the 50 devices described in the treatise."""
    name: str
    category: DeviceCategory
    # True when this device's mechanism first appears in the treatise —
    # "first appear in this treatise, later entering … European mechanical engineering"
    is_first_appearance: bool = False
    # Free-text description of key innovations; maps to treatise minutiae
    innovations: list[str] = field(default_factory=list)


def test_example_device_taxonomy() -> None:
    """Treatise covers 50 devices; taxonomy spans 6 categories."""
    devices: list[Device] = [
        Device(
            name="Double-acting pump with suction pipes",
            category=DeviceCategory.WATER_RAISING,
            is_first_appearance=True,
            innovations=["double-action reciprocation", "suction pipe use"],
        ),
        Device(
            name="Elephant clock",
            category=DeviceCategory.WATER_CLOCKS,
            is_first_appearance=False,   # builds on earlier clepsydra tradition
            innovations=["weight-driven escapement", "multicultural iconography"],
        ),
        Device(
            name="Peacock wash-basin (wudhu' automaton)",
            category=DeviceCategory.EWERS_BASINS,
            is_first_appearance=False,
            innovations=["float-valve control", "servo-like trigger mechanism"],
        ),
        Device(
            name="Crankshaft-driven water scribe clock",
            category=DeviceCategory.WATER_CLOCKS,
            is_first_appearance=True,
            innovations=["crank-shaft linkage", "rotary-to-linear motion conversion"],
        ),
    ]

    by_category: dict[DeviceCategory, list[Device]] = {}
    for d in devices:
        by_category.setdefault(d.category, []).append(d)

    firsts = [d for d in devices if d.is_first_appearance]
    assert len(firsts) == 2                         # subset that are documented firsts
    assert DeviceCategory.WATER_RAISING in by_category


# ── Treatise as compendium (theory + practice) ────────────────────────────────

@dataclass
class TreatiseEntry:
    """
    One entry in Al-Jazari's compendium.
    The title keyword 'al-'ilm' (knowledge/theory) and 'al-'amal' (practice/work)
    are both present in the full Arabic title — the treatise is explicitly a union.
    """
    device: Device
    # Theoretical grounding: geometry, hydraulics, mechanical principles
    theoretical_content: str
    # Practical instructions: materials, dimensions, assembly sequence
    practical_content: str
    # Whether the description is detailed enough that a craftsman can rebuild it
    reconstruction_grade: bool   # Hill (1974): "wealth of instructions for … assembly"


def test_example_compendium_completeness() -> None:
    """
    A high-grade entry pairs theory with step-by-step assembly; low-grade entries
    (common in contemporary Arabic engineering literature) omit one or both.
    Al-Jazari was unusual because he was both engineer *and* skilled craftsman.
    """
    pump_entry = TreatiseEntry(
        device=Device(
            "Double-acting pump",
            DeviceCategory.WATER_RAISING,
            is_first_appearance=True,
            innovations=["accurate calibration of orifices", "closed-mould casting"],
        ),
        theoretical_content="hydraulic pressure, suction and delivery stroke timing",
        practical_content=(
            "dimensions of cylinders, valve placement, pipe joinery, "
            "paddle-wheel coupling; paper model used to verify design"
        ),
        reconstruction_grade=True,
    )

    # Contrast: a hypothetical entry where the craftsman kept secrets
    incomplete_entry = TreatiseEntry(
        device=Device("Unnamed automaton", DeviceCategory.MISCELLANEOUS),
        theoretical_content="general principle of counterweight drive",
        practical_content="",    # craftsman-illiterate or deliberate omission
        reconstruction_grade=False,
    )

    assert pump_entry.reconstruction_grade
    assert not incomplete_entry.reconstruction_grade


# ── Craft-literacy barrier ────────────────────────────────────────────────────

class CraftLiteracyProfile(Enum):
    """
    Why most medieval engineering knowledge was *not* preserved in writing.
    Hill (1974) identifies the three failure modes; Al-Jazari avoids all three.
    """
    CRAFTSMAN_ILLITERATE       = auto()   # skilled maker, cannot write
    SCHOLAR_NOT_CRAFTSMAN      = auto()   # can write, lacks hands-on knowledge
    CRAFTSMAN_KEEPS_SECRETS    = auto()   # literate but withholds for guild/trade reasons
    BOTH_LITERATE_AND_CRAFTSMAN = auto()  # Al-Jazari's rare combination


@dataclass
class Author:
    name: str
    profile: CraftLiteracyProfile
    # Years in active service as an engineer
    service_years: Optional[tuple[int, int]] = None


def test_example_craft_literacy_barrier() -> None:
    """Al-Jazari's dual profile is the reason his treatise has reconstruction-grade detail."""
    al_jazari = Author(
        name="Ibn al-Razzaz al-Jazari",
        profile=CraftLiteracyProfile.BOTH_LITERATE_AND_CRAFTSMAN,
        service_years=(1174, 1206),   # serving Artuqid kings; treatise completed 1206
    )

    typical_scholar = Author(
        name="(hypothetical court scholar)",
        profile=CraftLiteracyProfile.SCHOLAR_NOT_CRAFTSMAN,
    )

    assert al_jazari.profile == CraftLiteracyProfile.BOTH_LITERATE_AND_CRAFTSMAN
    assert typical_scholar.profile != CraftLiteracyProfile.BOTH_LITERATE_AND_CRAFTSMAN


# ── Knowledge transmission routes ────────────────────────────────────────────

class TransmissionRoute(Enum):
    """
    Candidate geographic channels for Islamic fine technology into Europe.
    Hill (1974) names these routes; the astrolabe is the clearest documented case.
    """
    SPAIN         = auto()   # most likely; al-Andalus as technology bridge
    SICILY        = auto()   # Norman court; Arabic-Latin translation milieu
    SOUTHERN_FRANCE = auto()
    ITALY         = auto()
    BYZANTIUM     = auto()
    SYRIA_CRUSADES = auto()  # Crusader contact with Levantine artisans


@dataclass
class TransmissionEvent:
    """
    One documented or hypothesised transfer of a mechanism or technique.
    Evidence quality ranges from 'speculative' to 'documented parallel'.
    """
    technology: str
    source_region: str
    destination_region: str
    route: TransmissionRoute
    # 'documented' | 'parallel_invention' | 'hypothesised'
    evidence_grade: str
    # Time gap between Islamic description and earliest known European appearance
    lag_years: Optional[int] = None


def test_example_transmission_routes() -> None:
    """Spain was the most likely route; astrolabe is the clearest documented case."""
    events: list[TransmissionEvent] = [
        TransmissionEvent(
            technology="astrolabe design",
            source_region="Islamic world",
            destination_region="Christian Europe",
            route=TransmissionRoute.SPAIN,
            evidence_grade="documented",
            lag_years=200,
        ),
        TransmissionEvent(
            technology="double-acting pump",
            source_region="Diyar-Bakir (Mesopotamia)",
            destination_region="Italy",
            route=TransmissionRoute.ITALY,
            evidence_grade="hypothesised",
            lag_years=None,   # evidence gap not closed as of Hill (1974)
        ),
        TransmissionEvent(
            technology="crankshaft linkage",
            source_region="Islamic Mesopotamia",
            destination_region="Europe",
            route=TransmissionRoute.SPAIN,
            evidence_grade="hypothesised",
            lag_years=None,
        ),
    ]

    documented = [e for e in events if e.evidence_grade == "documented"]
    assert len(documented) == 1
    assert documented[0].technology == "astrolabe design"

    # Spain dominates the documented/best-evidenced route
    spain_events = [e for e in events if e.route == TransmissionRoute.SPAIN]
    assert len(spain_events) == 2


# ── Manuscript copying as knowledge persistence ───────────────────────────────

@dataclass
class Manuscript:
    """
    A physical copy of the treatise. Multiple manuscript copies ensured survival
    across centuries and geographic dispersal of Islamic learning.
    """
    title_arabic: str
    copy_date_hijri: Optional[str]      # e.g. "Sha'ban 602 H"
    copy_date_ce: Optional[int]         # e.g. 1205
    location: str                       # current holding institution or region
    # Whether the copy includes the original illustrations (critical for reconstruction)
    illustrated: bool


def test_example_manuscript_copies() -> None:
    """
    Different manuscript copies span 1205–1315 CE; illustrations vary by copy.
    The Topkapi Palace copy preserves the double-acting pump drawing.
    """
    copies: list[Manuscript] = [
        Manuscript(
            title_arabic="Kitab fi Ma'rifat al-Hiyal al-Handisayya",
            copy_date_hijri="Sha'ban 602 H",
            copy_date_ce=1205,
            location="Topkapi Palace Museum Library (MS 3472)",
            illustrated=True,
        ),
        Manuscript(
            title_arabic="Kitab fi macrifat al-hiyal al-handasiyya",
            copy_date_hijri="715 H",
            copy_date_ce=1315,
            location="Syria (later Smithsonian / various collections)",
            illustrated=True,
        ),
        Manuscript(
            title_arabic="Kitab fi macrifat al-hiyal al-handasiyya",
            copy_date_hijri=None,
            copy_date_ce=1315,
            location="Smithsonian Institution, Washington",
            illustrated=True,
        ),
    ]

    illustrated_count = sum(1 for m in copies if m.illustrated)
    assert illustrated_count == 3   # all surveyed copies retain illustrations

    # Span: 1205 to 1315 = 110 years of active copying after 1206 completion
    dates = [m.copy_date_ce for m in copies if m.copy_date_ce is not None]
    assert max(dates) - min(dates) == 110


# ── Innovation inventory ───────────────────────────────────────────────────────

@dataclass
class MechanicalInnovation:
    """
    A technique or mechanism that first appears in Al-Jazari's treatise
    and later appears in European engineering literature.
    """
    name: str
    # Domain: 'hydraulics' | 'kinematics' | 'materials' | 'metrology' | 'manufacturing'
    domain: str
    later_european_adoption: bool


def test_example_innovation_inventory() -> None:
    """
    The article lists nine specific innovations attributed to Al-Jazari's treatise.
    Several crossed into European mechanical vocabulary before the Hill translation (1974).
    """
    innovations: list[MechanicalInnovation] = [
        MechanicalInnovation("double-acting pump with suction pipes", "hydraulics",    True),
        MechanicalInnovation("crankshaft in a machine",               "kinematics",   True),
        MechanicalInnovation("accurate calibration of orifices",      "metrology",    True),
        MechanicalInnovation("lamination of timber to reduce warping","materials",    True),
        MechanicalInnovation("static balancing of wheels",            "kinematics",   True),
        MechanicalInnovation("paper models to establish a design",    "manufacturing",False),  # evidence thin
        MechanicalInnovation("casting metals in closed mould boxes",  "manufacturing",True),
        MechanicalInnovation("green sand casting",                    "manufacturing",True),
        MechanicalInnovation("scrupulous assembly instructions",      "manufacturing",False),  # meta-innovation
    ]

    adopted = [i for i in innovations if i.later_european_adoption]
    assert len(adopted) == 7

    by_domain: dict[str, list[MechanicalInnovation]] = {}
    for i in innovations:
        by_domain.setdefault(i.domain, []).append(i)

    # Manufacturing dominates (4 entries); kinematics second (2)
    assert len(by_domain["manufacturing"]) == 4
    assert len(by_domain["kinematics"]) == 2


# ── Unexplored corpus problem ─────────────────────────────────────────────────

@dataclass
class ManuscriptCorpusStatus:
    """
    Ludlow & Bahrani (1978) raise the point that thousands of Arabic manuscripts
    in world libraries remain uninspected. This models the known-vs-unknown split.
    """
    total_estimated_arabic_manuscripts: int   # order-of-magnitude estimate
    closely_inspected_for_engineering: int
    # Fraction inspected; drives confidence in completeness of innovation history
    @property
    def inspection_fraction(self) -> float:
        return self.closely_inspected_for_engineering / self.total_estimated_arabic_manuscripts


def test_example_unexplored_corpus() -> None:
    """
    As of the 1978 Ludlow/Bahrani paper, the inspected fraction was tiny.
    Low inspection_fraction means the innovation record is a lower bound.
    """
    status = ManuscriptCorpusStatus(
        total_estimated_arabic_manuscripts=10_000,
        closely_inspected_for_engineering=100,   # rough order-of-magnitude
    )
    assert status.inspection_fraction < 0.02   # less than 2 % inspected


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific hydraulic geometry of the double-acting pump — article only names the innovation, no mechanics
# uncovered: Artuqid court patronage structure — mentioned briefly; no political/economic detail in this survey
# uncovered: relationship to Hero of Alexandria / Banu Musa — article doesn't address antecedents
# uncovered: full six-category breakdown with device counts per category — article gives total (50) but not per-category split
# uncovered: al-Jazari's biography before 1174 — article gives service start date but no earlier life detail
