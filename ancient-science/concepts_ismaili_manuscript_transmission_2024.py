"""
Momin, ed. (2022/2024) — "Texts, Scribes and Transmission: Manuscript Cultures
of the Ismaili Communities and Beyond"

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

# ── Core taxonomy ─────────────────────────────────────────────────────────────

class IsmailiCommunity(Enum):
    FATIMID       = "fatimid"         # caliphate 297–567 AH; Arabic literary apex
    TAYYIBI       = "tayyibi"         # Musta'lian branch, Yemen → India (Bohras)
    NIZARI        = "nizari"          # Alamut branch → Badakhshan, Iran, Central Asia
    SATPANTHI     = "satpanthi"       # South Asian Khoja Ismailis; Ginān literature


class Script(Enum):
    ARABIC        = "arabic"
    PERSIAN       = "persian"
    KHOJKI        = "khojki"          # §11: communal script of Sindhi/Khoja origin
    GUJARATI      = "gujarati"
    LISAN_AL_DAWAT = "lisan_al_dawat" # esoteric Bohra script; used to guard secrets


class TransmissionMode(Enum):
    MANUSCRIPT_COPY  = "manuscript_copy"   # handwritten reproduction by scribe
    DICTATION        = "dictation"         # §3 n.21: occasional oral-to-written path
    LITHOGRAPH       = "lithograph"        # §intro: scribal practices mechanically reproduced
    PRINT_EDITION    = "print_edition"     # 19th–20th c.; often derived from manuscript
    ORAL_CIRCULATION = "oral_circulation"  # ginān devotional tradition; Satpanth


# ── Manuscript object ──────────────────────────────────────────────────────────

@dataclass
class ManuscriptCopy:
    """A single physical copy of a text; the atomic unit of transmission study."""

    shelfmark:    str                        # e.g. "IIS MS 1040"
    date_ah:      Optional[int]              # AH year from colophon, if dated
    date_ce:      Optional[int]              # corresponding CE year
    language:     str                        # "Arabic", "Persian", etc.
    script:       Script
    folio_count:  Optional[int]
    scribe_known: bool                       # colophon names scribe → ✓
    provenance:   list[str] = field(default_factory=list)   # chain of custody

    # Paratextual elements (Introduction, §§3–7, 17–18)
    colophons:    list["Colophon"]     = field(default_factory=list)
    marginalia:   list["Marginalium"]  = field(default_factory=list)
    annotations:  list[str]            = field(default_factory=list)  # glosses, corrections
    ownership_seals: list[str]         = field(default_factory=list)  # waqf/ownership marks


@dataclass
class Colophon:
    """End-of-copy statement; primary evidence for date, scribe, place (§4)."""

    text:        str
    date_ah:     Optional[int]
    date_ce:     Optional[int]
    scribe_name: Optional[str]
    place:       Optional[str]
    ink_color:   str = "black"          # §4: IIS MS 1040 colophon note written in red


@dataclass
class Marginalium:
    """Annotation in the margin; may be scribal or by later readers (§§3, 6, 17)."""

    location:  str           # e.g. "inner margin f.417v"
    content:   str
    function:  str           # "correction", "gloss", "addition", "ownership"
    ink_color: str = "black"


# ── Textual variant ────────────────────────────────────────────────────────────

@dataclass
class TextualVariant:
    """
    A reading in one manuscript that differs from another or from a printed edition.
    The raw material of manuscript collation (§§3–5, 7).
    """

    locus:         str           # epistle + folio, or chapter reference
    reading_base:  str           # reading in the manuscript under analysis
    reading_other: str           # reading in comparator (edition, other MS)
    variant_type:  str           # "omission", "addition", "transposition", "orthographic"
    significance:  str           # "substantive" | "accidental"


# ── Collation ─────────────────────────────────────────────────────────────────

@dataclass
class CollationRecord:
    """
    Systematic comparison of manuscript readings across witnesses (§§3–5).
    The instrument for establishing a text's transmission history.
    """

    base_witness:   ManuscriptCopy
    comparators:    list[ManuscriptCopy]
    variants:       list[TextualVariant]

    def shared_errors(self) -> list[TextualVariant]:
        """
        Variants where two or more witnesses agree against the base.
        Shared errors imply a common exemplar (paper: 'siblings'; §5, Conclusion).
        """
        return []  # implementation: group variants by shared readings


def stemma_from_shared_errors(
    collation: CollationRecord,
) -> dict[str, list[str]]:
    """
    Infer a rough stemmatic tree from shared-error groupings.
    Paper uses this logic to challenge 'siblings' label for IIS Kit āb al-Z īna MSS (§5).
    Returns: parent → [child witnesses].
    """
    return {}  # placeholder: full implementation would cluster by shared-error sets


# ── Paratextual analysis ───────────────────────────────────────────────────────

@dataclass
class ParatextualFeature:
    """
    Any textual element outside the main text body that carries social/historical
    information: colophons, marginalia, ownership seals, chapter headings (§§6, 17, 18).
    Paper: 'paratextual elements like marginalia, annotations and colophons' (Introduction).
    """

    feature_type: str          # "colophon" | "marginalium" | "ownership_seal" | "rubric"
    carrier_ms:   ManuscriptCopy
    content:      str
    historical_inference: str  # what this reveals about transmission/social context


# ── Holograph / autograph distinction ─────────────────────────────────────────

class AuthorshipRole(Enum):
    HOLOGRAPH  = "holograph"   # written entirely in the author's own hand
    AUTOGRAPH  = "autograph"   # copy signed or certified by the author
    SCRIBAL    = "scribal"     # copied by a professional or community scribe
    COMPOSITE  = "composite"   # multiple hands in one codex (§4: MS 1040 possibly)


@dataclass
class AuthorshipAssessment:
    """
    Chapter 18 (Ghali): assessing whether a manuscript is holograph or autograph
    using internal and paratextual evidence. Arabic and Western terminology diverge.
    """

    manuscript:        ManuscriptCopy
    role:              AuthorshipRole
    evidence:          list[str]      # features supporting the classification
    arabic_term:       str            # e.g. 'bi-khatt al-mu'allif' (in the author's hand)
    western_term:      str            # "holograph" / "autograph"


# ── Scribal network ────────────────────────────────────────────────────────────

@dataclass
class Scribe:
    """
    A named or inferred copyist. Scribes are social actors embedded in literary
    networks; their craft, ideology, and access shape what survives (§§6, 12, Introduction).
    """

    name:          Optional[str]
    community:     IsmailiCommunity
    period_ce:     tuple[int, int]           # (start, end) approximate active years
    known_copies:  list[ManuscriptCopy] = field(default_factory=list)
    social_role:   str = ""                  # "seminary student", "literate merchant", etc.


@dataclass
class LiteraryNetwork:
    """
    The transregional web of scribes, scholars, and communities that circulated
    texts. Central explanatory concept in the Introduction and §§1–2, 12.
    Key routes: Yemen ↔ India, Iran ↔ Central Asia, Bombay as 20th-c. hub.
    """

    nodes: list[str]           # cities, communities, institutions
    edges: list[tuple[str, str, str]]  # (from, to, relationship) e.g. ("Yemen", "Bombay", "manuscript_transfer")
    active_period: str


# ── Esoteric secrecy as transmission mechanism ─────────────────────────────────

@dataclass
class EsotericAccessControl:
    """
    Ismaili communities guarded texts as 'al-khizāna al-maknūna' (the guarded treasure).
    Secrecy shaped WHO could copy, WHO could read, and HOW texts spread (§§1, Introduction).
    Paper: limiting printing was 'one way of ensuring reduced or controlled dissemination'.
    """

    community:         IsmailiCommunity
    corpus_name:       str            # e.g. "al-khizāna al-maknūna" (Tayyibī)
    initiation_levels: list[str]      # hierarchical access tiers (zāhir / bāṭin)
    concealment_scripts: list[Script] # §intro n.17: 'secret scripts' used by Tayyibī scribes
    print_restriction:   bool         # True = community actively limited printing


# ── Discovery / recovery arc ──────────────────────────────────────────────────

class ScholarshipPhase(Enum):
    """Chapter 1 (Daftary): four phases of modern Ismaili studies."""
    ORIENTALIST       = "1810-1930"   # based on hostile Sunni sources; Assassin legends
    COMMENCEMENT      = "1931-1945"   # Ivanow's Bombay period; 700-title catalogue 1933
    CONSOLIDATION     = "1946-1977"   # institutional support; Ismaili Society → IIS
    CONTINUING        = "1977-present"  # IIS London; 1300+ titles; critical editions


@dataclass
class ManuscriptDiscovery:
    """
    The moment a previously unknown text enters scholarly awareness.
    Ivanow's 1920s Lucknow find is the emblematic example (Introduction).
    """

    discoverer:    str
    location:      str
    year_ce:       int
    text_found:    str            # title of the work
    initial_state: str            # physical condition; e.g. "bundle of disjointed leaves"
    significance:  str            # scholarly import after identification


@dataclass
class Fihrist:
    """
    A bibliographic catalogue of texts in a community's literary tradition.
    Al-Majdū'ī's Fahrasat (d. ca. 1183/1769) was the game-changer found by Ivanow.
    Ivanow transformed it into A Guide to Ismaili Literature (1933).
    """

    compiler:      str
    date_ah:       int
    title:         str
    titles_listed: int            # number of works catalogued
    community:     IsmailiCommunity


# ── Textual version / redaction ───────────────────────────────────────────────

@dataclass
class TextRedaction:
    """
    A distinct version of a text arising from scribal intervention, authorial
    revision, or community adaptation. Chapter 15 (Beben): Ẓaẓīfat al-nāẓirīn
    may exist in two redactions by different (or identical?) authors.
    """

    text_title:   str
    redaction_id: str            # "A", "B", or descriptive label
    attributed_to: str
    evidence:     list[str]      # manuscript witnesses, hagiographic sources, etc.
    relationship_to_other: str   # "earlier", "later", "conflated", "uncertain"


# ── Edition genealogy ──────────────────────────────────────────────────────────

@dataclass
class PrintEdition:
    """
    A published text, which may derive from a manuscript (§4 tracks this for Rasā'il).
    Zirikl ī 's 1928/1957 'Beirut edition' plagiarised Jīwā Khān's 1887–1889 Bombay print.
    """

    title:       str
    editor:      str
    year_ce:     int
    city:        str
    base_witness: Optional[str]      # manuscript(s) used, if stated
    derived_from: Optional[str]      # earlier print this plagiarised or reproduced
    completeness: str                # "complete" | "partial (Part One only)"


# ── Manuscript survival under suppression ─────────────────────────────────────

@dataclass
class SurvivalCondition:
    """
    External pressures that shaped what survived: library destruction, Soviet policy,
    confiscation, fire, CDL-equivalent historical hoarding (Introduction, §§1, 8–10).
    """

    community:    IsmailiCommunity
    period_ce:    str
    threat:       str        # "Mongol conquest of Alamut 1256", "Soviet policy", "1837 Surat fire"
    outcome:      str        # "library destroyed", "texts continued circulating in MS form"
    coping_mechanism: str    # "dispersal to private libraries", "manuscript copying continued"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_iis_ms1040_placement() -> None:
    """
    Illustrates placing MS 1040 in the dated-manuscript table for Rasā'il
    Ikhwān al-Ṣafā'. Chapter 4 (Alí-de-Unzaga): MS 1040 is the 10th oldest
    of 24 complete dated copies, 1546 CE, overlooked because judged against
    a print edition rather than against other manuscripts.
    """
    ms_1040 = ManuscriptCopy(
        shelfmark    = "IIS MS 1040",
        date_ah      = 953,
        date_ce      = 1546,
        language     = "Arabic",
        script       = Script.ARABIC,
        folio_count  = 737,
        scribe_known = True,
        provenance   = ["unknown origin", "Institute of Ismaili Studies London"],
        colophons    = [
            Colophon(
                text        = "ākhir Sha'bān 953 AH",
                date_ah     = 953,
                date_ce     = 1546,
                scribe_name = None,    # colophon names scribe; identity not reproduced here
                place       = None,
                ink_color   = "red",
            )
        ],
    )
    # MS 1040 has the most affinity with Jīwā Khān's Bombay 1887-1889 edition —
    # the source of virtually all 20th-century reprints.
    jiwakhan_edition = PrintEdition(
        title        = "Rasā'il Ikhwān al-Ṣafā'",
        editor       = "Nūr al-Dīn b. Jīwā Khān",
        year_ce      = 1888,
        city         = "Bombay",
        base_witness = "nuskha qad īma ṣaḥ īḥa (unidentified ancient copy)",
        derived_from = None,
        completeness = "complete",
    )
    zirkli_edition = PrintEdition(
        title        = "Rasā'il Ikhwān al-Ṣafā'",
        editor       = "Khayr al-Dīn al-Ziriklī",
        year_ce      = 1928,
        city         = "Cairo",
        base_witness = None,
        derived_from = jiwakhan_edition.editor,  # plagiarised Bombay + partial Cairo MS
        completeness = "complete",
    )
    assert ms_1040.date_ce == 1546
    assert zirkli_edition.derived_from is not None


def test_example_scribal_intervention_in_rasa_il() -> None:
    """
    Chapter 4: scribes did not passively copy — they added, rearranged, and
    introduced new material during the transmission of the Rasā'il Ikhwān al-Ṣafā'.
    A 'fluid world of manuscripts' (Introduction).
    """
    variant_addition = TextualVariant(
        locus         = "Epistle on Logic, f.417v inner margin",
        reading_base  = "mūjiba kādhiba, wa-kull ẓā'ir nāṭiq",  # MS 1040 adds in margin
        reading_other = "(absent in base edition)",
        variant_type  = "addition",
        significance  = "substantive",
    )
    variant_omission = TextualVariant(
        locus         = "same passage",
        reading_base  = "(omitted)",
        reading_other = "nāṭiq, mūjiba kādhiba ... mūjiba kādhiba, wa-kull ẓā'ir",
        variant_type  = "omission",
        significance  = "substantive",
    )
    # Active scribal engagement: part of the corpus rearranged with new material (§4 conclusion)
    assert variant_addition.variant_type == "addition"
    assert variant_omission.variant_type == "omission"


def test_example_esoteric_control_tayyibi() -> None:
    """
    The Tayyibī 'guarded treasure' (al-khizāna al-maknūna) was held in private
    libraries, partially kept in manuscript to restrict dissemination, and
    protected by esoteric initiation hierarchies (§§intro, 1, 6).
    """
    tayyibi_corpus = EsotericAccessControl(
        community          = IsmailiCommunity.TAYYIBI,
        corpus_name        = "al-khizāna al-maknūna",        # 'the guarded treasure'
        initiation_levels  = ["ẓāhir (exoteric)", "bāṭin (esoteric)"],
        concealment_scripts= [Script.LISAN_AL_DAWAT],        # §intro n.17
        print_restriction  = True,
    )
    # Consequence: handwritten copying persisted into the 20th century
    # even after print was available and affordable elsewhere
    assert tayyibi_corpus.print_restriction is True


def test_example_ivanow_lucknow_discovery() -> None:
    """
    Introduction: Wladimir Ivanow's chance find of the Fihrist al-Majdū'ī in
    Lucknow in the late 1920s; transformed it into A Guide to Ismaili Literature
    (1933) — the founding document of modern Ismaili studies.
    """
    fihrist = Fihrist(
        compiler      = "Ismā'īl b. 'Abd al-Rasūl al-Majdū'ī",
        date_ah       = 1183,   # d. ca. 1183/1769
        title         = "Fahrasat al-kutub wa'l-rasā'il",
        titles_listed = 700,    # §1: Ivanow's Guide cited ~700 titles
        community     = IsmailiCommunity.TAYYIBI,
    )
    discovery = ManuscriptDiscovery(
        discoverer    = "Wladimir Ivanow",
        location      = "Lucknow, India",
        year_ce       = 1927,   # from Daftary ed., Fifty Years in the East, pp.155-158
        text_found    = fihrist.title,
        initial_state = "bundle of disjointed leaves, torn and worm-eaten",
        significance  = "revealed 700 Ismaili titles previously unknown to scholarship",
    )
    assert discovery.initial_state.startswith("bundle")
    assert fihrist.titles_listed == 700


def test_example_scholarship_phases() -> None:
    """
    Chapter 1 (Daftary): four phases of modern Ismaili studies driven by
    manuscript recovery. Each phase expanded the known corpus radically.
    """
    phases = list(ScholarshipPhase)
    assert ScholarshipPhase.ORIENTALIST in phases
    # Phase II began when Ivanow's 1933 Guide first provided a scientific framework
    assert ScholarshipPhase.COMMENCEMENT.value == "1931-1945"


def test_example_sargudhasht_badakhshan_redaction() -> None:
    """
    Chapter 8 (Sárközy): Badakhshān manuscripts of Sargudhasht-i Sayyidnā add
    legendary links between Ḥasan-i Ṣabbāḥ and Nāṣir-i Khusraw — an ideological
    adaptation for Central Asian communities during Qāsim-Shāhī rejuvenation.
    Illustrates how textual transmission encodes community identity.
    """
    alamut_version = TextRedaction(
        text_title     = "Sargudhasht-i Sayyidnā",
        redaction_id   = "A_alamut",
        attributed_to  = "Ḥasan-i Ṣabbāḥ (biographical account)",
        evidence       = ["Persian chronicles", "previously known manuscripts"],
        relationship_to_other = "earlier / simpler",
    )
    badakhshan_version = TextRedaction(
        text_title     = "Sargudhasht-i Sayyidnā",
        redaction_id   = "B_badakhshan",
        attributed_to  = "Ḥasan-i Ṣabbāḥ (with Nāṣir-i Khusraw legendary additions)",
        evidence       = ["Badakhshān regional manuscripts"],
        relationship_to_other = "later; doctrinally elaborated for Central Asian milieu",
    )
    assert alamut_version.redaction_id != badakhshan_version.redaction_id


def test_example_literary_network_bombay_hub() -> None:
    """
    Introduction: Bombay functioned as a 20th-century nexus for Ismaili manuscript
    collection and study. Scribes from distributed communities converged there,
    bringing and copying texts. Network explanation for corpus assembly at IIS.
    """
    network = LiteraryNetwork(
        nodes = ["Yemen", "Gujarat", "Bombay", "Iran", "Badakhshan", "London"],
        edges = [
            ("Yemen",      "Bombay",    "manuscript_migration_post_16c"),
            ("Badakhshan", "Bombay",    "scholarly_visit_and_sharing"),
            ("Bombay",     "London",    "IIS_collection_transfer_1980s"),
            ("Bombay",     "Paris",     "Ivanow_handwritten_copies_for_Corbin"),
        ],
        active_period = "1931–1977 (peak Bombay era)",
    )
    assert ("Bombay", "London", "IIS_collection_transfer_1980s") in network.edges


def test_example_satpanth_scribal_elite() -> None:
    """
    Chapter 12 (Momin): Khojas are remembered as merchants, but manuscript
    evidence reveals a scribal and literate elite who cultivated Satpanth texts.
    Colonial records and Satpanth historiography systematically missed this group.
    Illustrates: the scribes who transmitted knowledge remain hidden unless
    manuscripts are read as social documents.
    """
    scribe_khoja = Scribe(
        name          = None,           # collectively 'forgotten voice' (ch. 12 title)
        community     = IsmailiCommunity.SATPANTHI,
        period_ce     = (1600, 1900),
        social_role   = "literate merchant / scribal elite; 'Satpanth manuscript cultivator'",
    )
    # Khojkī script used for ginān devotional literature (ch. 11, Virani)
    ginans_copy = ManuscriptCopy(
        shelfmark     = "IIS Khojkī MS (exemplary)",
        date_ah       = None,
        date_ce       = None,
        language      = "Gujarati / Sindhi / Hindustani",
        script        = Script.KHOJKI,
        folio_count   = None,
        scribe_known  = False,
    )
    assert ginans_copy.script == Script.KHOJKI


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Ismaili-Sufi textual overlap (ch. 13, Mir-Kasimov) — requires
#   modelling doctrinal convergence, which is qualitative interpretation rather
#   than a data structure; left as prose in paper
# uncovered: Qur'ānic manuscript marginalia analysis (ch. 17, Hilali) — shifts
#   from transmission-of-a-single-text to annotation-as-text; would duplicate
#   ManuscriptCopy.marginalia without adding a new concept
# uncovered: Haft Bāb / Dīwān-i Qā'imiyyāt discovery (ch. 10) — same discovery
#   arc as ManuscriptDiscovery; no new structural concept
# uncovered: transliteration convention variation across communities — documented
#   in book's preface but is a presentational concern, not a conceptual one
# uncovered: hijrī ↔ CE calendar conversion arithmetic — mechanical; adds no
#   insight into transmission concepts
# uncovered: critical-edition apparatus (apparatus criticus, lemmata) — standard
#   philological tool; not the paper's novel contribution
