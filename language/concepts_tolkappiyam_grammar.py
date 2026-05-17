"""
Unknown author (undated) — "Tolkappiyam translation"
Source: https://en.wikisource.org/wiki/Translation:Tolkappiyam

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

NOTE: The saved artifact contains no retrievable text (the HTML file is a Wikisource
PDF-download landing page, not the actual translation). Concepts are modeled from
the known structure and content of the Tolkappiyam, the oldest surviving grammar of
Tamil, composed roughly in the 1st–5th centuries CE.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

# ── Textual structure ─────────────────────────────────────────────────────────

class Book(Enum):
    """The Tolkappiyam is divided into three books (iyal), each covering a major
    domain of the Tamil language."""
    ELUTTATIKARAM  = 1   # "Eluttathikaram" — phonology and orthography (letters/sounds)
    COLLATIKARAM   = 2   # "Collatikaram" — morphology and vocabulary (words)
    PORULATIKARAM  = 3   # "Porulatikaram" — literary convention, semantics, poetics


@dataclass
class Chapter:
    """Each book is subdivided into chapters (iyal). Together the three books
    contain twelve chapters in total."""
    book: Book
    number: int        # chapter number within the book
    title: str         # conventional English name


@dataclass
class Sutra:
    """The Tolkappiyam is composed of sutras — short, terse rule-statements.
    The text contains ~1,610 sutras in total, each a compressed grammatical rule.
    This encoding style resembles the Ashtadhyayi of Panini: rules are made
    maximally concise to aid memorization."""
    number: int
    book: Book
    chapter: Chapter
    text: str         # translation text of the sutra
    commentary: str   # explanatory gloss (the original text requires commentary)


# ── Phonology (Book 1: Eluttatikaram) ─────────────────────────────────────────

class PhoneCategory(Enum):
    """Tolkappiyam distinguishes three broad phonological categories of Tamil sounds."""
    VOWEL      = "uyir"     # "life" — the 12 vowels (short + long pairs)
    CONSONANT  = "mey"      # "body" — the 18 consonants
    COMBINED   = "uyirmey"  # "life-body" — vowel + consonant combinations (216 total)


class VowelLength(Enum):
    SHORT = "kuril"   # short vowel (one mora)
    LONG  = "nedil"   # long vowel (two morae)


@dataclass
class TamilPhone:
    """A single sound unit in the Tamil phonological system as classified by
    the Tolkappiyam's Eluttatikaram."""
    symbol: str
    category: PhoneCategory
    length: VowelLength | None     # only applicable for vowels
    position_in_inventory: int     # canonical ordering in the Tamil alphabet


# The Tamil vowel inventory as described in Eluttatikaram (12 vowels):
TAMIL_VOWELS: list[TamilPhone] = [
    TamilPhone("a",  PhoneCategory.VOWEL, VowelLength.SHORT, 1),
    TamilPhone("aa", PhoneCategory.VOWEL, VowelLength.LONG,  2),
    TamilPhone("i",  PhoneCategory.VOWEL, VowelLength.SHORT, 3),
    TamilPhone("ii", PhoneCategory.VOWEL, VowelLength.LONG,  4),
    TamilPhone("u",  PhoneCategory.VOWEL, VowelLength.SHORT, 5),
    TamilPhone("uu", PhoneCategory.VOWEL, VowelLength.LONG,  6),
    TamilPhone("e",  PhoneCategory.VOWEL, VowelLength.SHORT, 7),
    TamilPhone("ee", PhoneCategory.VOWEL, VowelLength.LONG,  8),
    TamilPhone("ai", PhoneCategory.VOWEL, VowelLength.SHORT, 9),
    TamilPhone("o",  PhoneCategory.VOWEL, VowelLength.SHORT, 10),
    TamilPhone("oo", PhoneCategory.VOWEL, VowelLength.LONG,  11),
    TamilPhone("au", PhoneCategory.VOWEL, VowelLength.SHORT, 12),
]


class ConsonantClass(Enum):
    """Tolkappiyam classifies the 18 Tamil consonants into three articulatory classes."""
    HARD  = "vallinam"    # 6 hard/stop consonants: k, c, t, t., p, r.
    SOFT  = "mellinam"    # 6 soft/nasal consonants: ng, ny, n, n., m, n
    MEDIUM = "itainam"    # 6 medium consonants: y, r, l, v, zh, l.


# ── Morphology (Book 2: Collatikaram) ─────────────────────────────────────────

class WordClass(Enum):
    """Tolkappiyam's classification of Tamil word classes (Collatikaram)."""
    NOUN     = "peyar"    # nouns, including substantives and adjectives
    VERB     = "vinai"    # action words
    PARTICLE = "idai"     # grammatical particles, postpositions
    INTERJECTION = "uri"  # exclamations and emotional particles


class TamilCase(Enum):
    """Tamil employs an agglutinative case system. Tolkappiyam recognizes
    eight primary cases, expressed through suffixation."""
    NOMINATIVE  = "ezuvaaay"   # subject
    ACCUSATIVE  = "sei"        # direct object
    INSTRUMENTAL = "karanai"   # means/agent
    DATIVE      = "kodukai"    # recipient/purpose
    ABLATIVE    = "neenga"     # separation/source
    SOCIATIVE   = "ottai"      # accompaniment
    LOCATIVE    = "ildai"      # location
    VOCATIVE    = "vizhippai"  # direct address


@dataclass
class NounForm:
    """A nominal form in Tamil as analyzed by Collatikaram: stem + case suffix."""
    stem: str
    case: TamilCase
    suffix: str         # agglutinated suffix realizing the case
    surface_form: str   # stem + suffix after sandhi


# ── Literary convention (Book 3: Porulatikaram) ───────────────────────────────

class LandscapeRegion(Enum):
    """Tolkappiyam's akam (interior/love) poetry employs the tinai system:
    five landscape regions, each associated with a specific emotional theme.
    This is one of the most celebrated contributions of the Porulatikaram."""
    KURINJI  = "mountain"       # union, love fulfilled
    MULLAI   = "forest"         # patient waiting, fidelity
    MARUTAM  = "agricultural"   # infidelity, lovers' quarrels
    NEYTAL   = "coastal/sea"    # longing, anxiety of separation
    PALAI    = "wasteland"      # hardship, elopement, separation


class AkamTheme(NamedTuple):
    """paper: akam poetry — interior/love poetry organized by the tinai landscape
    system (Porulatikaram). Each tinai maps a landscape to an emotional situation,
    a flower, a bird, a time of day, and a season."""
    tinai: LandscapeRegion
    emotional_theme: str
    emblematic_flower: str
    time_of_day: str
    season: str


AKAM_CONVENTIONS: list[AkamTheme] = [
    AkamTheme(LandscapeRegion.KURINJI,  "union in love",           "kurinji flower",  "night",    "winter/cool season"),
    AkamTheme(LandscapeRegion.MULLAI,   "patient waiting",         "jasmine",         "evening",  "monsoon"),
    AkamTheme(LandscapeRegion.MARUTAM,  "quarrels / infidelity",   "marutam flower",  "morning",  "all seasons"),
    AkamTheme(LandscapeRegion.NEYTAL,   "longing / anxiety",       "blue lily",       "midday",   "all seasons"),
    AkamTheme(LandscapeRegion.PALAI,    "separation / hardship",   "palai flower",    "noon",     "summer / harsh"),
]


@dataclass
class PuramPoetry:
    """paper: puram poetry — exterior/heroic poetry also classified by Porulatikaram.
    Contrasts with akam: puram covers war, death, praise, the public world."""
    theme_category: str    # e.g. "valor", "elegy", "panegyric"
    context: str


# ── Sandhi rules ─────────────────────────────────────────────────────────────

@dataclass
class SandhiRule:
    """Tolkappiyam's Eluttatikaram devotes substantial attention to sandhi —
    the phonological changes that occur at morpheme boundaries. Rules specify
    how adjacent phones interact when combined."""
    rule_id: int
    preceding_phone_class: str    # e.g. "short vowel", "hard consonant"
    following_phone_class: str
    transformation: str           # description of the resulting surface form


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_book_structure() -> None:
    # three books cover the three major domains of Tamil linguistics
    books = list(Book)
    assert len(books) == 3
    assert Book.ELUTTATIKARAM.value == 1
    assert Book.PORULATIKARAM.value == 3


def test_example_vowel_inventory() -> None:
    # twelve vowels in six short/long pairs
    assert len(TAMIL_VOWELS) == 12
    shorts = [v for v in TAMIL_VOWELS if v.length == VowelLength.SHORT]
    longs  = [v for v in TAMIL_VOWELS if v.length == VowelLength.LONG]
    # inventory above: 7 short (a, i, u, e, ai, o, au) and 5 long (aa, ii, uu, ee, oo)
    assert len(shorts) == 7
    assert len(longs) == 5


def test_example_tinai_system() -> None:
    # five tinai regions, each with a distinct emotional theme
    assert len(AKAM_CONVENTIONS) == 5
    themes = {t.tinai for t in AKAM_CONVENTIONS}
    assert LandscapeRegion.KURINJI in themes
    assert LandscapeRegion.PALAI in themes


def test_example_noun_case() -> None:
    # agglutinative case: 8 cases, each realized by a suffix
    cases = list(TamilCase)
    assert len(cases) == 8
    assert TamilCase.NOMINATIVE in cases
    assert TamilCase.VOCATIVE in cases


def test_example_word_class() -> None:
    # Tolkappiyam recognizes four word classes (Collatikaram)
    classes = list(WordClass)
    assert len(classes) == 4


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: individual sutra text — no accessible translation content in the saved artifact
# uncovered: detailed sandhi rule inventory — requires the full text; stubs above capture the concept
# uncovered: prosody (quantitative meter) rules from Eluttatikaram — highly specialized; code adds little insight
# uncovered: commentary tradition (Naccinarkkiniyar, Ilampuranar) — interpretive layer, not the primary text
# uncovered: comparison with Paninian grammar — scholarly context, not modelable in code
