"""
Henkelman, Jones & Stolper (2006) — "Achaemenid Elamite Administrative Tablets, 2: The Qasr-i Abu Nasr Tablet"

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

# ── Livestock Categories (Elamite) ─────────────────────────────────────────────

class LivestockClass(Enum):
    """
    Paper: transliteration lines 1-5 — five livestock categories recorded on the tablet.
    Elamite terms are debated; the paper revises Hallock's earlier glosses.
    """
    RAM           = "rap-tam"    # paper line 1: 60 ráp-tam — adult male sheep
    EWE           = "hi-du"      # paper line 2: 75 hi-du — adult female sheep
                                 #   (paper: 'hidu = "ewe" rather than "female goat"')
    YEARLING_EWE  = "ba-gi-mas"  # paper line 3: 20 ba!-gi-maš — intermediate/yearling ewe
                                 #   (paper: 'ba!  written ŠU'; bagimaš = yearling, not female goat)
    MALE_LAMB     = "ka-ri"      # paper line 4: 25 ka4-ri (or ka4-ri-ri) — male lamb
    FEMALE_LAMB   = "KI+MIN"     # paper line 5: 25 KI+MIN — female lamb (logogram repeating prior)

@dataclass
class LivestockEntry:
    """One line of the tablet's account — quantity + livestock class + sex marker."""
    quantity: int
    category: LivestockClass
    note:     str = ""   # e.g. "ba! written ŠU" — scribal variant noted in paper

# ── Tablet Text ───────────────────────────────────────────────────────────────

@dataclass
class ElamiteTabletText:
    """
    Paper: MMA 36.30.62 = PF-NN 2303, Category C6.
    Transliteration lines 1-10; translation: 205 head of small livestock,
    allocation by Hinduš, balance of the 21st year.
    """
    livestock:    list[LivestockEntry]   # paper lines 1-5
    total_head:   int                    # paper line 6: PAP 2 ME 5 = 205 (Elamite total notation)
    allocator:    str                    # paper lines 7-9: 'ka4-da-ka4 kur-mín / HAL hi-in-du-iš' = allocation by Hinduš
    regnal_year:  int                    # paper line 10: '21-me-man-na' = 21st year of Darius I
    note:         str = ""               # paper lower edge line 9: 'am-ma be-ul' = alive

    @property
    def computed_total(self) -> int:
        return sum(e.quantity for e in self.livestock)

# ── Physical Tablet Description ───────────────────────────────────────────────

@dataclass
class SealImpression:
    """
    Paper: seals section — two seal impressions on the tablet.
    Reverse seal is 'similar but not identical to PFS 32* and PFS 677*.'
    Left edge has a second, distinct seal.
    """
    location:    str   # e.g. "reverse", "left edge"
    pfs_ref:     str   # Persepolis Fortification Seal catalog reference (Garrison & Root)
    note:        str = ""

@dataclass
class AchaemenidTablet:
    """
    Paper: administrative clay tablet in Achaemenid Elamite.
    Dimensions: 3.51 × 2.49 cm. Category C6 in Hallock's classification.
    """
    accession:   str               # paper: MMA 36.30.62 = PF-NN 2303
    dimensions:  tuple[float, float]  # (width_cm, height_cm)
    category:    str               # paper: Category C6 — livestock balance tablets
    text:        ElamiteTabletText
    seals:       list[SealImpression] = field(default_factory=list)
    provenance:  str = ""          # paper: Qasr-i Abu Nasr, found November 12, 1933

# ── Administrative Formula (Category C6) ──────────────────────────────────────

class AdministrativeCategory(Enum):
    """
    Paper: 'Comparanda' section — Category C6 tablets record livestock balances.
    Parallels: PF 0283-0287 and many PF-NN texts, all Category C6.
    """
    C6_LIVESTOCK_BALANCE = "C6"   # livestock balance: count → allocator → regnal year
    # other categories exist in Persepolis Fortification archive but not discussed here

@dataclass
class PersopolisComparanda:
    """
    Paper: Category C6 tablets from the Persepolis Fortification archive
    provide close parallels for the Qasr-i Abu Nasr tablet's form and content.
    """
    pf_references: list[str]   # e.g. ["PF 0283", "PF 0285", "PF-NN 0007", ...]
    category:      AdministrativeCategory

# ── Provenance Argument ────────────────────────────────────────────────────────

class ProvenanceHypothesis(Enum):
    """
    Paper: the authors argue that the tablet most probably came from the
    Persepolis Fortification find (planted/removed in 1933-1934) rather than
    being a genuine Qasr-i Abu Nasr find. This is 'very probable, but not
    actually provable.'
    """
    GENUINE_QASR_ABU_NASR   = "qasr_genuine"   # tablet is a local Achaemenid find
    FROM_PERSEPOLIS_FIND     = "persepolis"     # paper's preferred hypothesis

@dataclass
class ProvenanceAssessment:
    hypothesis:    ProvenanceHypothesis
    confidence:    str   # paper: "very probable, but not actually provable"
    reasoning:     str   # key argument supporting the hypothesis

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_tablet_totals() -> None:
    # Verify the paper's stated total: 60+75+20+25+25 = 205 head
    entries = [
        LivestockEntry(60, LivestockClass.RAM),
        LivestockEntry(75, LivestockClass.EWE),
        LivestockEntry(20, LivestockClass.YEARLING_EWE, note="ba! written ŠU"),
        LivestockEntry(25, LivestockClass.MALE_LAMB),
        LivestockEntry(25, LivestockClass.FEMALE_LAMB),
    ]
    text = ElamiteTabletText(
        livestock=entries,
        total_head=205,
        allocator="Hinduš",
        regnal_year=21,
        note="alive",
    )
    assert text.computed_total == text.total_head

def test_example_tablet_structure() -> None:
    # Full tablet object with seals
    entries = [
        LivestockEntry(60, LivestockClass.RAM),
        LivestockEntry(75, LivestockClass.EWE),
        LivestockEntry(20, LivestockClass.YEARLING_EWE),
        LivestockEntry(25, LivestockClass.MALE_LAMB),
        LivestockEntry(25, LivestockClass.FEMALE_LAMB),
    ]
    tablet = AchaemenidTablet(
        accession="MMA 36.30.62",
        dimensions=(3.51, 2.49),
        category="C6",
        text=ElamiteTabletText(livestock=entries, total_head=205, allocator="Hinduš", regnal_year=21),
        seals=[
            SealImpression("reverse",   "similar to PFS 32*/677*", "not identical"),
            SealImpression("left edge", "unknown"),
        ],
        provenance="Qasr-i Abu Nasr, found 1933-11-12",
    )
    assert tablet.text.regnal_year == 21
    assert len(tablet.seals) == 2

def test_example_provenance_assessment() -> None:
    assessment = ProvenanceAssessment(
        hypothesis=ProvenanceHypothesis.FROM_PERSEPOLIS_FIND,
        confidence="very probable, but not actually provable",
        reasoning=(
            "Tablet emerged alongside other Achaemenid curios just weeks after "
            "Persepolis Fortification tablets became publicly known; no independent "
            "stratigraphic context; parallels with PF-NN 2303 are exact."
        ),
    )
    assert assessment.hypothesis == ProvenanceHypothesis.FROM_PERSEPOLIS_FIND

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: cuneiform sign rendering — specialized epigraphy; code adds no insight
# uncovered: full Persepolis Fortification archive schema — the paper uses it as
#   comparanda context; modeling it requires the entire Hallock 1969 corpus
# uncovered: Elamite lexical debates (hidu, bagimaš, kariri) — philological argument;
#   prose is the appropriate medium
# uncovered: Achaemenid seal typology (PFS catalog) — visual/iconographic analysis
