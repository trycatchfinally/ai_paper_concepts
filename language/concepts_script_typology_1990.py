"""
Daniels (1990) — "Writing Systems"
NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""
from __future__ import annotations
# fmt: off

from enum import Enum, auto
from dataclasses import dataclass, field
from typing import NamedTuple


# ── §intro: Daniels's six-type typology ──────────────────────────────────────
# Gelb's older tripartite model (logography → syllabary → alphabet) forced
# every script into three buckets and treated the alphabet as the telos of
# writing evolution.  Daniels replaces it with six types ordered by their
# historical emergence.  The key move is splitting Gelb's "syllabary" into
# syllabary vs. abugida and naming the Semitic consonantal script "abjad".

class ScriptType(Enum):
    LOGOSYLLABARY = auto()   # morphosyllabary: sign = morpheme-or-syllable (Sumerian cuneiform, Chinese, Maya)
    SYLLABARY     = auto()   # sign = syllable (Linear B, Cherokee, kana)
    ABJAD         = auto()   # sign = consonant; vowels absent or optional (Phoenician, Arabic, Hebrew)
    ALPHABET      = auto()   # sign = consonant or vowel (Greek, Latin, Cyrillic)
    ABUGIDA       = auto()   # sign = consonant + inherent /a/; other vowels as diacritics (Devanagari, Ethiopic)
    FEATURAL      = auto()   # sign shape encodes phonetic features (Korean hangul)


@dataclass
class Script:
    name: str
    script_type: ScriptType
    attested_bce: int | None   # earliest attestation in BCE (positive = BCE, negative = CE)
    direction: str             # "LTR", "RTL", "TTB", "boustrophedon"
    notes: str = ""


# Representative scripts in order of first attestation — §1 historical survey
SCRIPTS: list[Script] = [
    Script("Sumerian cuneiform",   ScriptType.LOGOSYLLABARY, 3200,  "RTL→LTR", "clay + reed stylus; wedge impressions"),
    Script("Egyptian hieroglyphic",ScriptType.ABJAD,         3100,  "RTL",     "consonants only from the start; logographic + determinatives"),
    Script("Chinese",              ScriptType.LOGOSYLLABARY,  1200,  "TTB",     "semantic + phonetic compound characters; ~5,000 in common use"),
    Script("Ugaritic abjad",       ScriptType.ABJAD,          1400,  "LTR",     "27-letter cuneiform abjad; unrelated to Mesopotamian cuneiform"),
    Script("Phoenician",           ScriptType.ABJAD,          1000,  "RTL",     "22-letter ancestor of most Western scripts"),
    Script("Linear B",             ScriptType.SYLLABARY,      1500,  "LTR",     "Mycenaean Greek; deciphered by Ventris"),
    Script("Brahmi",               ScriptType.ABUGIDA,         300,  "LTR",     "ancestor of all South/SE Asian abugidas; inherent vowel /a/"),
    Script("Greek",                ScriptType.ALPHABET,        800,  "LTR",     "accident of adaptation: Semitic laryngeals heard as vowels"),
    Script("Ethiopic (Ge'ez)",     ScriptType.ABUGIDA,        -350,  "LTR",     "first Semitic script to add obligatory vowel notation; ~350 CE"),
    Script("Arabic",               ScriptType.ABJAD,          -600,  "RTL",     "dotted letters distinguish merged shapes from Nabatean prehistory"),
    Script("Korean hangul",        ScriptType.FEATURAL,      -1443,  "LTR",     "featural + alphabetic + syllabic; commissioned by King Sejong 1443"),
    Script("Cherokee syllabary",   ScriptType.SYLLABARY,     -1821,  "LTR",     "invented by Sequoyah; modern independent invention"),
]


# ── §2.origin: the rebus principle and the primacy of the syllable ────────────
# Daniels's central claim: writing emerged where morphemes were monosyllabic,
# because each pictograph then also stood for a unique syllable.  The rebus
# principle (using a sign for its sound, not its meaning) was the key step.

def rebus_example() -> dict[str, str]:
    """Sumerian: sign for ti 'arrow' reused for ti 'life' — §2 Origin of writing."""
    return {
        "ti_arrow": "pictograph of arrow",
        "ti_life":  "same pictograph, sound borrowed (rebus)",
        "principle": "homophones permit phonetic reuse of logograms",
    }


# ── §intro/§2: why the abjad is the true intellectual breakthrough ─────────────
# Not the alphabet, but the abjad, required recognizing that syllable-initial
# and syllable-final consonants are the same phonological unit — a feat of
# abstraction.  The alphabet arose accidentally when Semitic laryngeals (sounds
# absent in Greek) were heard as vowels by Greek speakers.

class WritingBreakthrough(NamedTuple):
    name: str
    description: str
    script_type: ScriptType

BREAKTHROUGHS: list[WritingBreakthrough] = [
    WritingBreakthrough(
        "Rebus principle",
        "Pictograph recycled for its sound; unlocks syllabic writing from logographic",
        ScriptType.LOGOSYLLABARY,
    ),
    WritingBreakthrough(
        "Consonant abstraction (abjad)",
        "Recognition that syllable-initial and syllable-final C's are the same unit",
        ScriptType.ABJAD,
    ),
    WritingBreakthrough(
        "Accidental alphabet",
        "Greek adaptation of Phoenician: laryngeals without Greek equivalents reinterpreted as vowel letters",
        ScriptType.ALPHABET,
    ),
    WritingBreakthrough(
        "Abugida diacritics",
        "Vowels as appendages to a base consonant sign; invented when Indo-European vocalism demanded notation",
        ScriptType.ABUGIDA,
    ),
    WritingBreakthrough(
        "Featural shapes",
        "Letter shapes encode articulatory features (place/manner); Korean hangul only full example",
        ScriptType.FEATURAL,
    ),
]


# ── §2.writing-language: writing vs. language — five contrasts ────────────────
# Daniels argues writing is NOT a subsystem of language.  It was consciously
# invented, does not evolve the way language does, and resists '-eme' analysis.

WRITING_VS_LANGUAGE: list[tuple[str, str]] = [
    # (property, explanation)
    ("Type variation",    "Different script types encode speech at different levels; language is always the same system"),
    ("No grapheme",       "'Grapheme' has no coherent definition that fits all scripts; the term is pre-theoretic"),
    ("Conservative drift","Script efficiency is maximal at invention and deteriorates; language maintains overall efficiency"),
    ("Fiat change",       "Scripts can be changed by decree (Atatürk 1928); spoken language cannot"),
    ("No innate faculty", "Writing requires explicit instruction; spoken language is acquired automatically"),
]


def grapheme_problem() -> dict[str, str]:
    """
    §2: Three incompatible definitions of 'grapheme', each reasonable for
    some script but none universal — Daniels concludes the term is pre-theoretic.
    """
    return {
        "phoneme_analog":  "one of the set of elements in the system — but then are <A> and <a> one or two?",
        "tagmeme_analog":  "correlation of sound + symbol — then <ea>, <ee>, <e-e> are each a grapheme of English",
        "morpheme_analog": "minimal meaningful extent — then cuneiform sub-signs sharing a wedge pattern are one grapheme",
        "verdict":         "no single definition fits all scripts; 'grapheme' should leave technical discourse",
    }


# ── §2.transmission: gentle vs. brusque script transfer ───────────────────────
# "Gentle" transfer preserves script type and direction.  "Brusque" transfer
# (across language families with very different phonology) forces innovation.
# Greek and Brahmi are the canonical brusque cases.

@dataclass
class ScriptTransfer:
    source: str
    target: str
    transfer_type: str        # "gentle" or "brusque"
    new_feature: str | None   # innovation produced by the transfer, if any


TRANSFERS: list[ScriptTransfer] = [
    ScriptTransfer("Aramaic", "Sogdian → Mongolian → Manchu", "gentle",  None),
    ScriptTransfer("Phoenician abjad", "Greek alphabet",      "brusque", "vowel letters from reinterpreted laryngeals"),
    ScriptTransfer("Aramaic abjad",    "Brahmi abugida",      "brusque", "vowel diacritics; informed by Panini's grammatical tradition"),
    # Tibetan is "gentle" in direction and shape but adds the syllable-boundary dot
    # because Tibetan's isolating morphology (unlike inflecting Indic languages) needs
    # explicit morpheme separation.  Paper §2.3 treats this as grammar-driven, not brusque.
    ScriptTransfer("Brahmi abugida",   "Tibetan",             "gentle",  "syllable-boundary dot (grammar-driven, not brusque)"),
    ScriptTransfer("Tibetan + hPags-pa", "Korean hangul",     "brusque", "featural letter shapes; consonants iconic of vocal tract position"),
]


def transfer_innovations_by_type(transfers: list[ScriptTransfer]) -> dict[str, list[str | None]]:
    """
    Separate innovations by transfer type.
    Gentle transfers may still produce grammar-driven innovations (Tibetan dot);
    brusque transfers always do — §2.3.
    """
    result: dict[str, list[str | None]] = {"gentle": [], "brusque": []}
    for t in transfers:
        result[t.transfer_type].append(t.new_feature)
    return result


# ── §2.direction: script direction as a cultural fossil ───────────────────────
# Direction is set at invention and changes only at brusque transfer.
# Sinistrograde (RTL) Semitic scripts may reflect a left-handed inventor — §2.2.

def direction_stability_demo(transfers: list[ScriptTransfer]) -> dict[str, list[str]]:
    """Return gentle vs. brusque transfers as evidence for direction-stability hypothesis."""
    gentle  = [t.source for t in transfers if t.transfer_type == "gentle"]
    brusque = [t.source for t in transfers if t.transfer_type == "brusque"]
    return {"direction_preserved": gentle, "direction_may_change": brusque}


# ── §1.2: abugida mechanics — inherent vowel + diacritic appendages ────────────
# Each consonant letter carries inherent /a/.  Other vowels are written as
# positional appendages (left, right, above, below the base letter).
# A vowel-killer mark removes the inherent vowel for consonant clusters.

@dataclass
class AbugidaCell:
    consonant: str
    vowel: str          # "" = inherent /a/, "∅" = vowel-killer (virāma)
    position: str       # "base" | "above" | "below" | "left" | "right" | "killed"

def devanagari_demo() -> list[AbugidaCell]:
    """Simplified illustration of Devanagari vowel attachment — §1.2, Table 3.8."""
    return [
        AbugidaCell("k", "a",  "base"),    # ka — inherent, no mark needed
        AbugidaCell("k", "i",  "above"),   # ki — short /i/ diacritic above
        AbugidaCell("k", "u",  "below"),   # ku — short /u/ diacritic below
        AbugidaCell("k", "e",  "right"),   # ke — /e/ diacritic to the right
        AbugidaCell("k", "∅",  "killed"),  # k  — virāma removes inherent /a/
    ]


# ── §3.2: decipherment method — the Barthélemy–Champollion template ───────────
# Every successful decipherment shares the same moves.  The "virtual bilingual"
# (Grotefend's insight) shows a bilingual partner is not strictly required.

@dataclass
class DeciphermentStep:
    order: int
    action: str
    example: str

DECIPHERMENT_TEMPLATE: list[DeciphermentStep] = [
    DeciphermentStep(1, "Obtain accurate reproductions",      "Napoleon's scholars; Rawlinson's Behistun copy"),
    DeciphermentStep(2, "Identify bilingual or virtual bilingual", "Rosetta Stone (Egyptian+Greek); Behistun (Old Persian+Akkadian+Elamite)"),
    DeciphermentStep(3, "Locate proper names",                "Ptolemy, Cleopatra in cartouches; Persian royal names"),
    DeciphermentStep(4, "Compare with known scripts",         "Barthélemy compared Palmyrene to Phoenician"),
    DeciphermentStep(5, "Guess language family",              "Grotefend assumed Persian from Sassanian parallel"),
    DeciphermentStep(6, "Determine script type from sign count", "few dozen signs → syllabary or alphabet; thousands → logosyllabary"),
    DeciphermentStep(7, "Assign phonetic values from names",  "Champollion: r b (Coptic 'sun') + unknown → Ramses"),
    DeciphermentStep(8, "Extend through grammatical patterning", "Hincks: Semitic root-affix patterns in Akkadian"),
]


# ── §2: definition of writing ─────────────────────────────────────────────────
# Daniels's explicit definition (§2): writing is phonologically grounded.
# Semasiographic systems (knotted strings, tally marks, pictograms whose
# reading cannot be uniquely recovered) are excluded.

def is_writing(system_description: str, phonologically_based: bool, recoverable_without_utterer: bool) -> bool:
    """
    Daniels's criterion: a system counts as writing iff it is phonologically
    based AND the exact utterance can be recovered without the utterer present.
    Excludes: Inca quipu (debated), pictographic tallies, proto-cuneiform tokens.
    """
    return phonologically_based and recoverable_without_utterer


# ── §2.4: letter order — arbitrary vs. motivated ──────────────────────────────
# Indic scripts follow a phonetically motivated order (place of articulation,
# voicing, aspiration).  The Semitic abgad order is ancient and unexplained;
# it predates dedicated numeral symbols and served as an ordinal system.

INDIC_CONSONANT_ORDER: list[tuple[str, str]] = [
    # (class, description) — §2.4, Table 3.7
    ("velar stops",    "k kh g gh ṅ — back of mouth, voiceless→voiced→nasal, plain→aspirate"),
    ("palatal stops",  "c ch j jh ñ"),
    ("retroflex stops","ṭ ṭh ḍ ḍh ṇ"),
    ("dental stops",   "t th d dh n"),
    ("labial stops",   "p ph b bh m"),
    ("continuants",    "y r l v ś ṣ s h"),
]


# ── test functions ─────────────────────────────────────────────────────────────

def test_example_six_type_typology() -> None:
    """All six ScriptType values exist and cover the historical cases."""
    types_seen: set[ScriptType] = {s.script_type for s in SCRIPTS}
    assert ScriptType.ABJAD      in types_seen
    assert ScriptType.ABUGIDA    in types_seen
    assert ScriptType.ALPHABET   in types_seen
    assert ScriptType.SYLLABARY  in types_seen
    assert ScriptType.LOGOSYLLABARY in types_seen
    assert ScriptType.FEATURAL   in types_seen


def test_example_korean_is_featural() -> None:
    """Korean hangul is the only featural script in the sample."""
    featural = [s for s in SCRIPTS if s.script_type == ScriptType.FEATURAL]
    assert len(featural) == 1
    assert featural[0].name == "Korean hangul"


def test_example_brusque_transfers_produce_innovations() -> None:
    """
    Brusque transfers always introduce a new feature.
    Gentle transfers may also produce grammar-driven innovations (Tibetan
    syllable-boundary dot) without being brusque — §2.3.
    """
    by_type = transfer_innovations_by_type(TRANSFERS)
    # every brusque transfer has a non-None new_feature
    assert all(f is not None for f in by_type["brusque"]), "every brusque transfer must have a new_feature"
    # at least one gentle transfer has no innovation (e.g. Aramaic → Sogdian chain)
    assert any(f is None for f in by_type["gentle"]), "some gentle transfers should have no new_feature"


def test_example_writing_definition() -> None:
    """Phonologically-based + recoverable ↔ writing; either missing → not writing."""
    assert is_writing("Greek alphabet", True, True)   is True
    assert is_writing("Inca quipu", False, False)     is False
    assert is_writing("proto-tokens", True, False)    is False


def test_example_abugida_demo_has_vowel_killer() -> None:
    """Devanagari demo includes a virāma (vowel-killer) cell."""
    cells = devanagari_demo()
    killers = [c for c in cells if c.vowel == "∅"]
    assert len(killers) == 1
    assert killers[0].position == "killed"


def test_example_decipherment_template_ordered() -> None:
    """Decipherment steps are numbered consecutively starting at 1."""
    orders = [s.order for s in DECIPHERMENT_TEMPLATE]
    assert orders == list(range(1, len(DECIPHERMENT_TEMPLATE) + 1))


def test_example_grapheme_problem_keys() -> None:
    """grapheme_problem returns the three incompatible definitions plus a verdict."""
    result = grapheme_problem()
    assert "phoneme_analog"  in result
    assert "tagmeme_analog"  in result
    assert "morpheme_analog" in result
    assert "verdict"         in result


def test_example_direction_stability() -> None:
    """Gentle transfers appear in direction-preserved list."""
    result = direction_stability_demo(TRANSFERS)
    assert len(result["direction_preserved"]) > 0
    assert len(result["direction_may_change"]) > 0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: matres lectionis — gradual vowel notation in Aramaic/Hebrew through repurposed consonant letters; requires diachronic string model
# uncovered: determinatives — semantic classifiers in cuneiform and hieroglyphic; complement to phonetic signs, not easy to separate in a flat type model
# uncovered: writing materials and ductus — how stylus-on-clay vs. brush-on-papyrus vs. stylus-on-leaf shaped letterforms; needs a physical simulation layer
# uncovered: logoconsonantal Pahlavi — words pronounced Iranian but written in Aramaic spellings; heterogram system not captured by the six types
# uncovered: letter names and acrophony — naming letters by the objects their shapes once depicted; requires pictographic-to-phonetic mapping
# uncovered: printing and literacy diffusion — Gutenberg's techniques as convergence of goldsmith/vintner/chemist skills; beyond scope of script typology
