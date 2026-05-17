"""
Das, Halder & Saha (2020) — "Automatic Extraction of Bengali Root Verbs using Paninian Grammar"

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


# ── Problem statement (§II) ───────────────────────────────────────────────────

# Formal statement: root µ appears in surface form as αµβ, where:
#   α = prefix morpheme(s)
#   µ = root verb
#   β = suffix (vibhakti) morpheme(s)
# The task: recover µ from αµβ, conditioned on tense + person classification.

@dataclass
class InflectedVerb:
    """Surface-level form of a Bengali verb: αµβ (§II problem statement)."""
    surface: str        # the full inflected form, e.g. "khelchhe" (খেলছে)
    script:  str = "Bengali"


@dataclass
class RootVerb:
    """The extracted root µ, e.g. "khela" (খেলা)."""
    root: str           # root form in Bengali script or romanization


# ── Tense classification (§VII) ───────────────────────────────────────────────

class Tense(Enum):
    """Ten major tense classes; each encoded as a 4-bit pattern (0000–1001) (§VII)."""
    SIMPLE_PRESENT           = 0b0000
    PRESENT_CONTINUOUS       = 0b0001
    PRESENT_PERFECT          = 0b0010
    SIMPLE_PAST              = 0b0011
    PAST_CONTINUOUS          = 0b0100
    PAST_PERFECT             = 0b0101
    SIMPLE_FUTURE            = 0b0110
    FUTURE_CONTINUOUS        = 0b0111
    FUTURE_PERFECT           = 0b1000
    CONDITIONAL              = 0b1001


class Person(Enum):
    """Three persons; encoded as 2-bit patterns (§VII)."""
    FIRST  = 0b01   # speaker
    SECOND = 0b10   # addressee
    THIRD  = 0b11   # referent


@dataclass
class VerbClass:
    """A group of inflected verbs sharing the same tense + person (§VII).

    Classification is done by longest-matching suffix (vibhakti) against suffix table 1.
    """
    tense:        Tense
    person:       Person
    tense_code:   int   # 4-bit tense pattern
    person_code:  int   # 2-bit person pattern


# ── Suffix / Vibhakti table (§VII, Table 1) ───────────────────────────────────

@dataclass
class Vibhakti:
    """A Bengali verbal suffix (vibhakti) that marks tense and person.

    The system applies longest-match: if a verb ends in a longer suffix, it takes
    precedence over shorter ones sharing the same ending.
    """
    suffix:       str         # suffix string in romanization or Bengali
    tense:        Tense
    person:       Person

    def matches(self, surface: str) -> bool:
        """True when the surface form ends with this suffix."""
        return surface.endswith(self.suffix)


# Representative subset of suffixes from §VII (Table 1)
VIBHAKTI_TABLE: list[Vibhakti] = [
    Vibhakti("chhhi",  Tense.PRESENT_CONTINUOUS, Person.FIRST),
    Vibhakti("chhhe",  Tense.PRESENT_CONTINUOUS, Person.THIRD),
    Vibhakti("chhhilo", Tense.PAST_CONTINUOUS,    Person.THIRD),
    Vibhakti("be",     Tense.SIMPLE_FUTURE,       Person.THIRD),
    Vibhakti("ba",     Tense.SIMPLE_FUTURE,       Person.FIRST),
    Vibhakti("la",     Tense.SIMPLE_PAST,         Person.THIRD),
    Vibhakti("li",     Tense.SIMPLE_PAST,         Person.SECOND),
]


def classify_verb(surface: str, table: list[Vibhakti]) -> Optional[VerbClass]:
    """Match surface form against vibhakti table using longest-match heuristic (§VII)."""
    # sort by suffix length descending — longest match wins
    sorted_table = sorted(table, key=lambda v: len(v.suffix), reverse=True)
    for vibhakti in sorted_table:
        if vibhakti.matches(surface):
            return VerbClass(
                tense=vibhakti.tense,
                person=vibhakti.person,
                tense_code=vibhakti.tense.value,
                person_code=vibhakti.person.value,
            )
    return None


# ── Paninian rules (§IV, §VII) ────────────────────────────────────────────────

@dataclass
class PaninianRule:
    """One sūtra-derived rule from the Aṣṭādhyāyī adapted for Bengali (§IV).

    Pāṇini's rules for Sanskrit verb forms are adapted here because Bengali is
    derived from Sanskrit; a small modification is applied to fit Bengali morphology.
    Applied rules include: ṛ-tva niyama, ṣa-tva niyama, various sandhi rules.
    """
    name:        str           # rule name in Sanskrit / Bengali transliteration
    applies_to:  list[str]     # verb classes or phonetic environments where rule fires
    transform:   str           # description of the morphophonological operation


# Representative rules referenced in §IV
PANINIAN_RULES: list[PaninianRule] = [
    PaninianRule(
        name="ṛ-tva niyama",          # ṛ-conversion rule
        applies_to=["roots with -ra-"],
        transform="Certain occurrences of 'ra' change according to ṛ-tva constraints",
    ),
    PaninianRule(
        name="ṣa-tva niyama",         # ṣa-conversion rule (retroflexion)
        applies_to=["roots with dental sibilant"],
        transform="Dental /s/ becomes retroflex /ṣ/ in specific phonological environments",
    ),
    PaninianRule(
        name="sandhi (vowel junction)",
        applies_to=["morpheme boundaries"],
        transform="Vowel-final stem + vowel-initial suffix undergoes sandhi contraction",
    ),
]


def apply_paninian_rules(
    stripped: str,
    verb_class: VerbClass,
    rules: list[PaninianRule],
) -> str:
    """Stub: apply the matching Pāṇinian rules to the suffix-stripped form to recover µ.

    Real application requires phonological context analysis; this stub captures the
    pipeline position: rules are applied after tense/person classification.
    """
    return stripped  # placeholder: return stripped form unmodified


# ── Two-phase algorithm (§VII) ────────────────────────────────────────────────

@dataclass
class ExtractionResult:
    """Output for one inflected verb: recovered root + classification metadata."""
    input_verb:  InflectedVerb
    verb_class:  Optional[VerbClass]
    root:        Optional[RootVerb]
    rule_applied: Optional[PaninianRule]


def extract_root(verb: InflectedVerb, table: list[Vibhakti], rules: list[PaninianRule]) -> ExtractionResult:
    """Two-phase extraction algorithm from §VII.

    Phase 1: classify inflected verb by tense + person (longest-match vibhakti)
    Phase 2: apply Pāṇinian sūtras for the matched class to strip affixes and recover µ
    """
    # Phase 1
    verb_class = classify_verb(verb.surface, table)
    if verb_class is None:
        return ExtractionResult(verb, None, None, None)

    # Phase 2 (stubbed: real implementation strips suffix and applies phonological rules)
    stripped = verb.surface  # placeholder — real stripping uses vibhakti suffix length
    root_str = apply_paninian_rules(stripped, verb_class, rules)
    root = RootVerb(root=root_str) if root_str else None

    return ExtractionResult(verb, verb_class, root, None)


# ── Bengali language variants (§IX performance analysis) ──────────────────────

class BengaliVariant(Enum):
    """Morphological variants of Bengali, each with distinct inflection patterns (§IX)."""
    CHALIT       = "Chalit"      # colloquial; modern standard; 92% accuracy
    SADHU        = "Sadhu"       # literary/chaste; older prose; 88% accuracy
    BANGAL       = "Bangal"      # Bangladesh colloquial; 85% accuracy
    RADH         = "Radh"        # western West Bengal dialects; 72% accuracy
    MIXED        = "Mixed"       # Bengali mixed with Hindi/English; 61% accuracy


@dataclass
class PerformanceResult:
    """Accuracy per morphological variant on 10,000-verb test set (§IX)."""
    variant:  BengaliVariant
    accuracy: float   # 0.0–1.0

PERFORMANCE_RESULTS: list[PerformanceResult] = [
    PerformanceResult(BengaliVariant.CHALIT, 0.92),
    PerformanceResult(BengaliVariant.SADHU,  0.88),
    PerformanceResult(BengaliVariant.BANGAL, 0.85),
    PerformanceResult(BengaliVariant.RADH,   0.72),
    PerformanceResult(BengaliVariant.MIXED,  0.61),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_problem_statement() -> None:
    # illustrates the αµβ structure: "khelchhe" = "" + "khela" + "chhhe"
    verb = InflectedVerb(surface="khelchhhe")
    expected_root = RootVerb(root="khela")
    assert expected_root.root == "khela"


def test_example_tense_encoding() -> None:
    # illustrates 4-bit tense codes and 2-bit person codes
    assert Tense.SIMPLE_PRESENT.value == 0b0000
    assert Tense.CONDITIONAL.value    == 0b1001
    assert Person.FIRST.value         == 0b01
    assert Person.THIRD.value         == 0b11


def test_example_vibhakti_longest_match() -> None:
    # illustrates longest-match suffix classification
    result = classify_verb("khelchhhe", VIBHAKTI_TABLE)
    # "chhhe" present in table → Present Continuous, Third Person
    if result is not None:
        assert result.tense == Tense.PRESENT_CONTINUOUS


def test_example_paninian_rules() -> None:
    # illustrates that Pāṇinian sūtras are adapted from Sanskrit grammar
    assert len(PANINIAN_RULES) == 3
    rule_names = [r.name for r in PANINIAN_RULES]
    assert "ṛ-tva niyama" in rule_names


def test_example_performance_ordering() -> None:
    # standard Bengali (Chalit) achieves highest accuracy; mixed-language lowest
    accs = [r.accuracy for r in PERFORMANCE_RESULTS]
    assert accs[0] > accs[-1]   # Chalit > Mixed


def test_example_extraction_pipeline() -> None:
    # smoke test: pipeline returns ExtractionResult for any input
    verb = InflectedVerb("khelbe")
    result = extract_root(verb, VIBHAKTI_TABLE, PANINIAN_RULES)
    assert result.input_verb.surface == "khelbe"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full vibhakti suffix table (Table 1) — complete enumeration;
#            the representative subset above captures the structural pattern
# uncovered: LTRC Shallow Parser integration (§VI) — external tool call;
#            not an algorithmic contribution of the paper
# uncovered: text normalization steps in detail (§V) — preprocessing pipeline;
#            no data structure to model beyond the InflectedVerb input
# uncovered: geographical morphological variation analysis — qualitative observation;
#            captured in BengaliVariant enum above
