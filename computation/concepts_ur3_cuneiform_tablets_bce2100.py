"""
Nielsen (date unknown) — "Four Ur III Administrative Tablets in the Possession of Professor Francis Carroll, University of Manitoba" (tablets: ~2100 BCE)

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

# ── Provenance and origin ──────────────────────────────────────────────────────

class TabletOrigin(Enum):
    """
    Paper identifies two Ur III administrative centers represented in these tablets.
    Umma and Drehem were major Ur III city-states (~2112–2004 BCE).
    """
    UMMA   = "Umma"    # three of the four tablets originate here
    DREHEM = "Drehem"  # one tablet; paper: 'the fourth is from Drehem'

class ProvenanceStatus(Enum):
    """Scholarly standard for tablets not excavated under controlled conditions."""
    EXCAVATED      = "excavated"       # known stratigraphic context
    PRIVATE_COLL   = "private_collection"  # paper's tablets; chain of custody documented but pre-excavation unknown
    MUSEUM         = "museum"

@dataclass
class ProvenanceChain:
    """
    Documents known transfers of ownership. Paper traces Carroll tablets via:
    Middle East (inter-war years) → Dr. Wallace M. Foster (Detroit) → Dr. Francis Carroll (Winnipeg).
    """
    acquisitions: list[str] = field(default_factory=list)  # ordered list of custodians
    notes:        str = ""   # caveats such as 'readings provisional until collated against originals'

# ── Cuneiform sign and text representation ────────────────────────────────────

class SignType(Enum):
    """High-level classification of cuneiform sign functions."""
    LOGOGRAM    = "logogram"    # one sign = one word or morpheme
    SYLLABOGRAM = "syllabogram" # phonetic sign; used to write grammatical elements
    DETERMINATIVE = "determinative"  # semantic classifier; unpronounced

@dataclass
class CuneiformSign:
    """
    Minimal model of a cuneiform sign on an administrative tablet.
    Paper provides transliterations, not sign-level analysis.
    """
    reading:   str           # conventional Assyriological transliteration (e.g., 'EN.ZU', 'ba-zi')
    sign_type: SignType
    position:  Optional[int] = None   # line number in tablet transcription

@dataclass
class TransliterationLine:
    """
    One line of a cuneiform tablet transliteration.
    Paper follows CAD (Assyrian Dictionary) abbreviation conventions.
    """
    line_number: int
    signs:       list[CuneiformSign] = field(default_factory=list)
    translation: str = ""

# ── Administrative tablet structure ───────────────────────────────────────────

class TabletType(Enum):
    """
    All four tablets are typical Ur III administrative tablets (§ Abstract).
    Such tablets record accounting entries: deliveries, disbursements, balances.
    """
    ADMINISTRATIVE = "administrative"
    LITERARY       = "literary"
    LEXICAL        = "lexical"

@dataclass
class CuneiformTablet:
    """
    Physical tablet and its textual content.
    Paper publishes transliterations and translations of four clay tablets.
    Readings are provisional — made from photographs, not physical tablets (§ footnote 1).
    """
    id:           str                     # informal identifier (Tablet 1 .. 4 in paper)
    origin:       TabletOrigin
    tablet_type:  TabletType
    obverse:      list[TransliterationLine] = field(default_factory=list)  # recto face
    reverse:      list[TransliterationLine] = field(default_factory=list)  # verso face
    seal_legend:  str = ""                # personal seal impression; identifies official
    provisional:  bool = True             # paper: all readings provisional until collated

    def all_lines(self) -> list[TransliterationLine]:
        return self.obverse + self.reverse

    def translation_summary(self) -> str:
        parts = [ln.translation for ln in self.all_lines() if ln.translation]
        return " | ".join(parts)

# ── Ur III administrative system ──────────────────────────────────────────────

@dataclass
class Ur3AdminRecord:
    """
    Ur III (Third Dynasty of Ur, ~2112–2004 BCE) administrative tablets tracked
    labor, animals, grain, and other commodities for the centralized palace economy.
    This class represents the type of accounting entry such tablets typically encode.
    """
    date_formula:   str   # Ur III regnal year + month + day (e.g., "year Amar-Sin 2, month 1, day 15")
    commodity:      str   # what is being transacted (grain, animals, textiles, labor days)
    quantity:       str   # amount in Sumerian units (e.g., '3 gur', '10 sheep')
    transaction:    str   # verb: ba-zi (disbursed), mu-kux (delivered), etc.
    responsible:    str   # personal name of responsible official
    witnessed_by:   str = ""   # seal owner or witness

@dataclass
class TabletCorpus:
    """
    Small publication of previously unpublished tablets.
    Paper's purpose: make contents available to the Sumerological community. (§ Abstract)
    """
    tablets:   list[CuneiformTablet] = field(default_factory=list)
    published_in: str = ""   # journal / volume reference

    def tablets_from(self, origin: TabletOrigin) -> list[CuneiformTablet]:
        return [t for t in self.tablets if t.origin == origin]

# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_corpus_origin_split() -> None:
    # Paper: 3 from Umma, 1 from Drehem
    corpus = TabletCorpus(tablets=[
        CuneiformTablet("T1", TabletOrigin.UMMA,   TabletType.ADMINISTRATIVE),
        CuneiformTablet("T2", TabletOrigin.UMMA,   TabletType.ADMINISTRATIVE),
        CuneiformTablet("T3", TabletOrigin.UMMA,   TabletType.ADMINISTRATIVE),
        CuneiformTablet("T4", TabletOrigin.DREHEM, TabletType.ADMINISTRATIVE),
    ])
    assert len(corpus.tablets_from(TabletOrigin.UMMA))   == 3
    assert len(corpus.tablets_from(TabletOrigin.DREHEM)) == 1

def test_example_provisional_readings() -> None:
    # All four tablets carry provisional status because transliterations were
    # made from photographs, not from physical inspection.
    t = CuneiformTablet("T1", TabletOrigin.UMMA, TabletType.ADMINISTRATIVE, provisional=True)
    assert t.provisional is True

def test_example_provenance_chain() -> None:
    # Documents Carroll acquisition chain from inter-war Middle East to Winnipeg
    chain = ProvenanceChain(
        acquisitions=["anonymous Middle East (inter-war)", "Dr. Wallace M. Foster (Detroit)",
                      "Dr. Francis Carroll (Winnipeg)"],
        notes="chain partially clouded; tablets in private collection since ~1950s",
    )
    assert len(chain.acquisitions) == 3

def test_example_admin_record() -> None:
    # Typical Ur III entry structure (generic; paper's actual entries are in transliteration)
    rec = Ur3AdminRecord(
        date_formula="year Amar-Sin 2, month 1, day 15",
        commodity="sheep",
        quantity="10",
        transaction="ba-zi",       # Sumerian: disbursed
        responsible="Lu-dingir-ra",
    )
    assert rec.transaction == "ba-zi"

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: actual sign-level transliterations — paper's core content; cuneiform sign sequences not representable without a full sign table
# uncovered: Sumerian grammar (ergative case marking, verbal chains) — requires linguistic formalism beyond this sketch
# uncovered: CAD abbreviation expansion — reference dictionary lookup; not a computational concept
# uncovered: seal iconography — physical evidence; not modeled in code
