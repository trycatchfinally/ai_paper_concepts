"""
Goody & Watt (1963) — "The Consequences of Literacy"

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


# ── §I  Writing system typology ───────────────────────────────────────────────

class ScriptType(Enum):
    PICTOGRAPHIC    = auto()   # picture-of-object; most concrete
    LOGOGRAPHIC     = auto()   # one sign → one word/morpheme; e.g. Chinese, Egyptian hieroglyphs
    WORD_SYLLABIC   = auto()   # logogram + phonetic supplement; paper: "proto-literate" or "oligoliterate"
    SYLLABARY       = auto()   # sign-per-syllable; e.g. Linear B, Japanese kana
    CONSONANTAL     = auto()   # Semitic consonants only; lacks vowels (→ ambiguity: "Ravens"/"Arabs")
    ALPHABETIC      = auto()   # independent consonant + vowel signs (IC+IV); paper: "democratic script"


@dataclass
class WritingSystem:
    script_type:     ScriptType
    sign_count:      int          # rough minimum to read; lower → wider literacy
    social_access:   str          # "elite", "scribal class", "broad citizenry"
    reifies_objects: bool         # §II: logographic systems "reify the natural and social order"
    phoneme_mapped:  bool         # True only for full alphabets

    @property
    def literacy_barrier(self) -> str:
        """
        Paper's §II claim: sign count drives whether literacy stays elite.
        Egyptian hieroglyphs ~600 signs; Assyrian cuneiform ~600; Chinese 3000–50000.
        Greek alphabet ~24.
        """
        if self.sign_count <= 30:
            return "low"
        if self.sign_count <= 300:
            return "medium"
        return "high — restricts literacy to specialists"


GREEK_ALPHABET = WritingSystem(
    script_type    = ScriptType.ALPHABETIC,
    sign_count     = 24,
    social_access  = "broad citizenry",      # §II: "democratic script" (Diringer)
    reifies_objects= False,                  # phonetic → can express verbs, abstractions
    phoneme_mapped = True,
)

EGYPTIAN_HIEROGLYPHS = WritingSystem(
    script_type    = ScriptType.LOGOGRAPHIC,
    sign_count     = 600,
    social_access  = "scribal-priestly elite",
    reifies_objects= True,   # §II: "register, record, make permanent the existing social order"
    phoneme_mapped = False,
)


# ── §I  Homeostatic oral tradition ────────────────────────────────────────────

class ChangeKind(Enum):
    GENERATIONAL    = auto()   # normal turnover of persons  (§I)
    ORGANISATIONAL  = auto()   # groups migrate, split, merge (§I: Gonja chiefdoms)
    STRUCTURAL      = auto()   # rules of the social system shift (§I)


@dataclass
class OralTradition:
    """
    §I: cultural heritage stored only in human memory, transmitted face-to-face.
    The paper's key claim: this storage medium is *homeostatic* — it adapts continuously
    to the present without leaving a legible residue of past states.
    """
    genealogy: list[str]         # ordered ancestor list; paper: Tiv, Gonja, Biblical examples
    pantheon:  list[str]         # deities; can be silently dropped when irrelevant
    myth_pool: list[str]         # sacred stories; adjusted by reciter to fit audience

    def structural_amnesia(self, change: ChangeKind) -> None:
        """
        Barnes's term (§I).  When social structure shifts, the genealogy telescopes:
        names of now-irrelevant ancestors are forgotten, or two ancestors collapse into one.
        The Gonja founding myth lost two of Jakpa's seven sons when two chiefdoms disappeared.
        No contradiction is perceived because no fixed record exists.
        """
        if change == ChangeKind.ORGANISATIONAL:
            # silently remove ancestors whose lineages have merged or vanished
            self.genealogy = self.genealogy[:-2]   # illustrative pruning

    def semantic_ratification(self, word: str, context: str) -> str:
        """
        §I: in oral culture meaning is ratified in 'a succession of concrete situations,
        accompanied by vocal inflexions and physical gestures'. No dictionary definition.
        Returns a context-bound gloss — always tied to immediate social reality.
        """
        return f"{word!r} as used in [{context}]"


# ── §I  Literate record vs. oral charter ──────────────────────────────────────

class RecordKind(Enum):
    ORAL_CHARTER   = auto()   # genealogy as mnemonic of present social relations (Malinowski §I)
    WRITTEN_RECORD = auto()   # fixed historical document; resists adaptation


@dataclass
class Genealogy:
    entries:    list[str]
    kind:       RecordKind
    depth_gens: int          # how many generations back it claims to reach

    def can_adapt_to_present(self) -> bool:
        """
        §I central contrast: oral charters auto-adjust; written records cannot.
        The Tiv genealogies written down by British administrators 'gave rise to
        many disagreements' forty years later — the written form had frozen a
        snapshot that the Tiv had since restructurally amended in their oral version.
        """
        return self.kind == RecordKind.ORAL_CHARTER


# ── §II  Diffusion threshold — literacy spread ────────────────────────────────

class LiteracySpread(Enum):
    OLIGOLITERATE    = auto()   # paper's coinage: writing exists but confined to small elite
    CONDITIONAL      = auto()   # Dow's "stunted" or "special" literacy; limited purposes
    POPULAR          = auto()   # majority can read/write; paper's threshold for social change


def assess_literacy_spread(system: WritingSystem, pct_population: float) -> LiteracySpread:
    """
    §II: the *social distribution* of writing matters as much as its intrinsic design.
    Semitic and cuneiform systems could be phonetic in principle yet stayed oligoliterate
    because sign counts kept learning expensive.
    """
    if system.sign_count > 200 or pct_population < 0.10:
        return LiteracySpread.OLIGOLITERATE
    if pct_population < 0.40:
        return LiteracySpread.CONDITIONAL
    return LiteracySpread.POPULAR


# ── §III  The myth-history transition ─────────────────────────────────────────

class NarrativeMode(Enum):
    MYTH          = auto()   # oral; past adapted to serve present; cyclic; no sharp time-boundary
    LOGOGRAPHY    = auto()   # early written; recording oral material without critique (Hecataeus)
    CRITICAL_HIST = auto()   # Thucydidean: excludes unverified claims; treats past as fixed object


@dataclass
class CulturalRecord:
    mode:       NarrativeMode
    fixed:      bool   # True once written; oral records are never truly fixed

    def perceives_past_as_distinct(self) -> bool:
        """
        §III–a: 'the pastness of the past depends upon a historical sensibility
        which can hardly begin to operate without permanent written records.'
        Oral societies: myth and history merge; the individual has 'little perception
        of the past except in terms of the present.'
        """
        return self.fixed and self.mode == NarrativeMode.CRITICAL_HIST


# ── §III-b  Plato's critique of writing ───────────────────────────────────────

class TransmissionMedium(Enum):
    ORAL_DIALECTIC = auto()   # Plato's preferred mode; question-answer; speaker adapts to learner
    WRITTEN_TEXT   = auto()   # "goes on telling you just the same thing for ever" (Phaedrus 275d)


@dataclass
class KnowledgeClaim:
    """
    §III-b: Plato (Phaedrus, Seventh Letter) distinguishes episteme (true knowledge,
    kindled by personal contact) from the mere semblance writing can convey.
    """
    content:   str
    medium:    TransmissionMedium
    depth:     str   # "shallow" or "deep" — paper's vocabulary

    def is_genuine_wisdom(self) -> bool:
        """
        Plato: writing offers 'a recipe not for memory, but for reminder'.
        True knowledge requires oral dialectic and long personal relationship with a guide.
        """
        return self.medium == TransmissionMedium.ORAL_DIALECTIC


# ── §III-c  Logic and abstract categories ─────────────────────────────────────

class CognitiveTool(NamedTuple):
    name:          str
    literate_only: bool    # paper's claim: available only after widespread alphabetic culture
    greek_origin:  bool


SYLLOGISM = CognitiveTool(
    name          = "Aristotelian syllogism",
    literate_only = True,   # §III-c: letters of alphabet used to symbolise term manipulation
    greek_origin  = True,
)

TAXONOMY = CognitiveTool(
    name          = "disciplinary taxonomy (theology, physics, biology...)",
    literate_only = True,   # §III-c: Aristotle's school establishes autonomous knowledge domains
    greek_origin  = True,
)

EPISTEME_DOXA = CognitiveTool(
    name          = "episteme / doxa distinction",
    literate_only = True,   # §III-c: written word gives words autonomous existence → can be examined
    greek_origin  = True,
)


def word_becomes_object(word: str, written: bool) -> str:
    """
    §III-c: in oral culture words like 'God', 'Justice', 'Soul' 'may hardly be
    conceived of as separate entities, divorced from... social context.'
    Once written, 'they take on a life of their own'; Greek philosophy is largely
    an attempt to explain their meaning and relate it to logos.
    """
    if written:
        return f"<abstract object: {word!r}>"
    return f"<contextual usage of {word!r}>"


# ── §IV  Literate culture — general consequences ──────────────────────────────

@dataclass
class CulturalRepertoire:
    """
    §IV: the total accumulated content of a cultural tradition.
    Key asymmetry: oral repertoires are homeostatic (size is bounded by collective memory);
    literate repertoires grow without bound — no structural amnesia mechanism.
    """
    items:        list[str]
    medium:       TransmissionMedium
    can_grow:     bool

    def individual_coverage_fraction(self) -> float:
        """
        §IV: 'the proportion of the whole which any one individual knows must be
        infinitesimal in comparison with what obtains in oral culture.'
        Returns a rough fractional estimate.
        """
        if self.medium == TransmissionMedium.ORAL_DIALECTIC:
            return 1.0           # in small oral society individual can know near-complete tradition
        return 1.0 / max(1, len(self.items))   # grows inversely with repertoire size

    @property
    def structural_amnesia(self) -> bool:
        """Oral repertoires have it; literate ones do not (§IV)."""
        return self.medium == TransmissionMedium.ORAL_DIALECTIC


class CultureConflict(Enum):
    """
    §IV: tensions Goody & Watt identify as intrinsic to literate society.
    None of these arise in purely oral society.
    """
    LITERATE_VS_ORAL_PRIMARY_GROUP    = auto()   # school vs. family/peer-group values
    HIGH_LITERATE_VS_ILLITERATE       = auto()   # division oral society cannot have
    PAST_VS_PRESENT_ORIENTATION       = auto()   # individual as "palimpsest of historical layers"
    SPECIALIST_VS_COMMON_EXPERIENCE   = auto()   # Aristotelian categories ≠ everyday life


@dataclass
class SocialStratification:
    """
    §IV: alphabetic literacy initially breaks the scribe-vs-layman barrier of proto-literate
    societies, but then immediately creates new, finer distinctions based on *what* people
    have read and how far they have penetrated the literate tradition.
    """
    literacy_spread:  LiteracySpread
    specializations:  list[str]   # professional sub-traditions (e.g. law, medicine, philosophy)

    def barrier_character(self) -> str:
        if self.literacy_spread == LiteracySpread.OLIGOLITERATE:
            return "hard: scribe vs. illiterate mass"
        return f"graduated: {len(self.specializations)} literate sub-traditions, mutually opaque"


# ── §IV  Individualism as literate by-product ─────────────────────────────────

@dataclass
class PersonalIdentity:
    """
    §IV: writing encourages private thought and self-objectification (diary, confession).
    In oral culture identity is largely constituted by social role (Durkheim: 'mechanical
    solidarity'); in literate culture, the individual selects from the large repertoire and
    constructs a personal coherence.
    """
    literacy_level: str           # "non-literate", "partially literate", "literate specialist"
    diary_possible: bool          # proxy for 'objectifying one's own experience'

    def coherence_source(self) -> str:
        if not self.diary_possible:
            return "collective oral tradition — shared, ready-made"
        return "personal selection and adjustment from differentiated repertoire"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_structural_amnesia() -> None:
    """Tiv genealogy telescopes when chiefdoms merge or dissolve."""
    tiv = OralTradition(
        genealogy = ["Tiv", "Ichongo", "Ikurav", "Iharev", "Igba", "Iyon", "Nongo", "Ipusu",
                     "Ibiav", "Ukan", "Utange", "Utarshia"],
        pantheon  = [],
        myth_pool = ["founding ancestor myth"],
    )
    original_depth = len(tiv.genealogy)
    tiv.structural_amnesia(ChangeKind.ORGANISATIONAL)
    assert len(tiv.genealogy) < original_depth


def test_example_gonja_myth_revision() -> None:
    """Gonja founding myth silently reduces Jakpa's sons from 7 to 5."""
    # oral versions: both valid within their era — no fixed record to contradict either
    early_oral = Genealogy(
        entries    = ["Jakpa", "son1", "son2", "son3", "son4", "son5", "son6", "son7"],
        kind       = RecordKind.ORAL_CHARTER,
        depth_gens = 2,
    )
    later_oral = Genealogy(
        entries    = ["Jakpa", "son1", "son2", "son3", "son4", "son5"],
        kind       = RecordKind.ORAL_CHARTER,
        depth_gens = 2,
    )
    # written snapshot taken by British administrators — cannot silently adapt
    british_record = Genealogy(
        entries    = ["Jakpa", "son1", "son2", "son3", "son4", "son5", "son6", "son7"],
        kind       = RecordKind.WRITTEN_RECORD,
        depth_gens = 2,
    )
    # both oral versions are internally consistent; discrepancy only visible against the fixed record
    assert len(early_oral.entries) != len(later_oral.entries)
    assert early_oral.can_adapt_to_present()
    assert later_oral.can_adapt_to_present()
    assert not british_record.can_adapt_to_present()


def test_example_writing_system_access() -> None:
    """Greek alphabet has a low literacy barrier; Egyptian hieroglyphs do not."""
    assert GREEK_ALPHABET.literacy_barrier == "low"
    assert "restricts" in EGYPTIAN_HIEROGLYPHS.literacy_barrier
    assert GREEK_ALPHABET.phoneme_mapped
    assert not EGYPTIAN_HIEROGLYPHS.phoneme_mapped


def test_example_diffusion_threshold() -> None:
    """Greek 5th-century Athens tips into 'popular' literacy; Babylonian empire stays oligoliterate."""
    greek_5c   = assess_literacy_spread(GREEK_ALPHABET,      pct_population=0.50)
    babylonian = assess_literacy_spread(EGYPTIAN_HIEROGLYPHS, pct_population=0.03)
    assert greek_5c   == LiteracySpread.POPULAR
    assert babylonian == LiteracySpread.OLIGOLITERATE


def test_example_myth_history_transition() -> None:
    """Thucydides' method marks the emergence of critical-historical consciousness."""
    herodotus   = CulturalRecord(mode=NarrativeMode.LOGOGRAPHY,    fixed=True)
    thucydides  = CulturalRecord(mode=NarrativeMode.CRITICAL_HIST,  fixed=True)
    oral_tiv    = CulturalRecord(mode=NarrativeMode.MYTH,           fixed=False)

    assert not oral_tiv.perceives_past_as_distinct()
    assert not herodotus.perceives_past_as_distinct()
    assert thucydides.perceives_past_as_distinct()


def test_example_plato_writing_critique() -> None:
    """Plato's Phaedrus: reading gives semblance of knowledge, not episteme."""
    book_knowledge = KnowledgeClaim(
        content = "justice is the advantage of the stronger",
        medium  = TransmissionMedium.WRITTEN_TEXT,
        depth   = "shallow",
    )
    dialectic_knowledge = KnowledgeClaim(
        content = "justice is the advantage of the stronger",
        medium  = TransmissionMedium.ORAL_DIALECTIC,
        depth   = "deep",
    )
    assert not book_knowledge.is_genuine_wisdom()
    assert dialectic_knowledge.is_genuine_wisdom()


def test_example_word_as_object() -> None:
    """Writing reifies abstract words; oral culture keeps them context-bound."""
    oral   = word_becomes_object("Justice", written=False)
    literate = word_becomes_object("Justice", written=True)
    assert "contextual" in oral
    assert "abstract object" in literate


def test_example_repertoire_coverage() -> None:
    """Individual coverage fraction collapses as the literate repertoire grows."""
    oral_society = CulturalRepertoire(
        items   = ["myth_a", "myth_b", "myth_c"],
        medium  = TransmissionMedium.ORAL_DIALECTIC,
        can_grow= False,
    )
    literate_modern = CulturalRepertoire(
        items   = [f"text_{i}" for i in range(142_000)],  # Webster's New World entry count (§IV)
        medium  = TransmissionMedium.WRITTEN_TEXT,
        can_grow= True,
    )
    assert oral_society.individual_coverage_fraction() == 1.0
    assert literate_modern.individual_coverage_fraction() < 0.0001
    assert oral_society.structural_amnesia
    assert not literate_modern.structural_amnesia


def test_example_social_stratification() -> None:
    """Proto-literate society has one hard barrier; alphabetic literacy multiplies them."""
    proto  = SocialStratification(LiteracySpread.OLIGOLITERATE, specializations=[])
    modern = SocialStratification(LiteracySpread.POPULAR,
                                  specializations=["law", "medicine", "philosophy",
                                                   "theology", "natural science"])
    assert "hard" in proto.barrier_character()
    assert str(len(modern.specializations)) in modern.barrier_character()


def test_example_individual_coherence() -> None:
    """In literate society coherence is constructed personally, not given by tradition."""
    peasant = PersonalIdentity(literacy_level="non-literate", diary_possible=False)
    pierre  = PersonalIdentity(literacy_level="literate specialist", diary_possible=True)
    assert "collective" in peasant.coherence_source()
    assert "personal selection" in pierre.coherence_source()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Levy-Bruhl / 'prelogical mentality' debate — contextual scholarly dispute;
#            modeling it in code adds no structural insight beyond what the typology captures
# uncovered: specific Greek social/economic preconditions (iron age trade, papyrus, city-state
#            structure) — contingent historical factors; not the paper's primary analytical claim
# uncovered: Whorf / Hopi vs. SAE contrast (end of §IV) — appears only briefly as corroboration;
#            full linguistic-relativity model would require a separate treatment
# uncovered: radio/cinema/television as 'neo-oral' media (§IV final para) — speculative coda;
#            no formal model offered by the authors, so code would be pure invention
# uncovered: Aristotle's library / institutional consequences (end of §III-c) —
#            historically significant but not analytically distinct from the literacy-spread model
