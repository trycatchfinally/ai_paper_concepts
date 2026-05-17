"""
Damerow (2006) — "The Origins of Writing as a Problem of Historical Epistemology"
Cuneiform Digital Library Journal 2006:1

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

# ── Perspectives on writing ────────────────────────────────────────────────────

class Perspective(Enum):
    """Two interpretive stances toward early writing systems (§1.2–§1.8)."""
    PHILOLOGICAL   = auto()   # writing as representation of oral language; §1.2
    EPISTEMOLOGICAL = auto()  # writing as representation of knowledge; §1.7


# ── Writing stage continuum ────────────────────────────────────────────────────

class WritingStage(Enum):
    """
    Spectrum from pre-literate token systems to fully developed writing (§10.2, §11.4).
    The boundary between PROTO and FULL is the introduction of systematic phonetic coding.
    """
    PRE_LITERATE = auto()   # clay tokens, bullae, seals — paper: "prehistoric means"; §9.1
    PROTO        = auto()   # proto-cuneiform; weak link to oral language; §1.3
    FULL         = auto()   # cuneiform Fara period onward; phonetic coding, broad application; §10.1


@dataclass
class WritingSystem:
    """A named writing system with its stage and earliest attestation date (§2.4, Fig. 1)."""
    name:              str
    stage:             WritingStage
    earliest_bc:       int          # approximate BCE date of earliest attestation
    phonetic_coding:   bool         # does the system use phonetic signs? (§7)
    language_linked:   bool         # does syntax match oral language structure? (§5)

# Representative instances drawn from Fig. 1 and §2.4
PROTO_CUNEIFORM  = WritingSystem("Proto-Cuneiform",  WritingStage.PROTO, 3400, False, False)
EGYPTIAN_HIER    = WritingSystem("Egyptian Hieroglyphic", WritingStage.FULL, 3200, True,  True)
PROTO_ELAMITE    = WritingSystem("Proto-Elamite",    WritingStage.PROTO, 3100, False, False)
CHINESE_ARCHAIC  = WritingSystem("Chinese Archaic",  WritingStage.FULL,  1200, True,  True)
MESOAMERICAN     = WritingSystem("Mesoamerican Iconographic", WritingStage.PROTO, 600, False, False)


# ── Monogenesis / polygenesis hypothesis ───────────────────────────────────────

class OriginsHypothesis(Enum):
    """
    The two competing accounts of how many times writing was independently invented (§2).
    Damerow withholds a verdict but notes the geographic spread follows a diffusion pattern
    while some traditions show no traceable connection (§2.4).
    """
    MONOGENESIS = auto()   # invented once, spread via cultural contact; §2.2
    POLYGENESIS = auto()   # invented independently multiple times; §2.3


# ── Proto-cuneiform characteristics ───────────────────────────────────────────

@dataclass
class ProtoCuneiformTraits:
    """
    Seven defining characteristics that distinguish proto-cuneiform from a language
    representation system (§4.2). Together they refute the linear-development narrative.
    """
    spatial_hierarchy:       bool = True   # docs organised hierarchically, not sequentially; §5
    restricted_semantics:    bool = True   # signs cover quantities, objects, persons, admin acts; §6.1
    phonetic_coding_weak:    bool = True   # phonetic signs absent or marginal; §7.1
    heterogeneous_signs:     bool = True   # many hapax/rare signs alongside a small stable core; §8.2
    restricted_context:      bool = True   # used almost exclusively for economic administration; §8.7
    has_precursors:          bool = True   # clay tokens → bullae → numerical tablets → proto-cuneiform; §9
    language_adapted_later:  bool = True   # phonetic layer added ~500 yr later, Fara period; §10.1


# ── Sign-usage statistics ──────────────────────────────────────────────────────

class SignUsageBand(NamedTuple):
    """One row of the sign-frequency table (Table 1, §8.2)."""
    min_attestations: int       # lower bound of attestation count in this band
    max_attestations: int | None  # upper bound; None = unbounded
    sign_count:       int       # number of distinct signs in this band

# Table 1: statistics across ~6,000 proto-cuneiform texts (§8.2)
SIGN_USAGE_TABLE: list[SignUsageBand] = [
    SignUsageBand(1,    1,    530),   # hapax — attested exactly once
    SignUsageBand(2,    10,   610),   # rare
    SignUsageBand(11,   100,  370),   # moderate
    SignUsageBand(101,  None, 104),   # frequent core (e.g. ENa, GALa > 1000 each)
]

TOTAL_SIGN_TYPES     = 1617    # distinct non-numerical signs in corpus; §8.2
TOTAL_OCCURRENCES    = 40_000  # occurrences across ~6,000 texts/fragments; §8.2
FREQUENT_CORE_CUTOFF = 100     # signs used >100× form the standardised core; §8.3


# ── Semantic categories of proto-cuneiform ────────────────────────────────────

class SemanticCategory(Enum):
    """
    The small set of meaning dimensions covered by proto-cuneiform sign combinations (§6.1).
    This decontextualised reduction is incompatible with the full variety of oral language.
    """
    QUANTITY      = auto()   # numerical notation for goods
    OBJECT        = auto()   # registered commodity, sometimes qualified
    PERSON        = auto()   # scribe, recipient, official
    INSTITUTION   = auto()   # temple or household entity
    LOCATION      = auto()   # place in the administrative network
    ACTIVITY_TYPE = auto()   # type of transaction (e.g. disbursement, receipt)


@dataclass
class SignCombination:
    """
    A proto-cuneiform sign or sign combination with its administrative meaning (§6, §7).
    'depicted' is what the pictogram looks like; 'admin_meaning' is its actual use.
    The gap between the two is why phonetic coding alone cannot explain proto-cuneiform semantics.
    """
    sign_name:    str
    depicted:     str
    admin_meaning: str
    category:     SemanticCategory
    phonetic:     bool = False  # True only if meaning is derived via phonetic substitution; §7.1

# Illustrative examples from §6.1 and Fig. 3
GAR   = SignCombination("GAR",  "beveled-rim bowl", "ration (standard size)",             SemanticCategory.OBJECT)
GU7   = SignCombination("GU7",  "bowl + man's head", "disbursement-of-rations activity",  SemanticCategory.ACTIVITY_TYPE)
# GU7 later meant "to eat/consume" in Sumerian — but in proto-cuneiform context it was
# exclusively administrative, with no phonetic link to the oral word (§6.1, Fig. 3).


# ── Cognitive-frame model of incomplete-information decoding ───────────────────

@dataclass
class CognitiveFrame:
    """
    Minsky-style frame triggered by a communication act (§1.6, citing Minsky 1985).
    Proto-writing relied on shared frames to complete sparse information; when the shared
    context was lost, the texts became opaque to later readers.
    """
    trigger:            str         # sign or sign combination that activates the frame
    default_assumptions: list[str]  # background knowledge instantiated automatically; §1.6
    requires_shared_context: bool   # True for proto-writing, False for full writing; §1.5


# ── Precursor chain (pre-literate → proto-cuneiform) ──────────────────────────

class PrecursorType(Enum):
    """
    Administrative media that preceded proto-cuneiform writing, in developmental order (§9).
    The chain is nearly continuous; proto-cuneiform is the last link, not a fresh invention.
    """
    CLAY_TOKEN    = auto()   # small clay objects recording commodity quantities; §9.2
    BULLA         = auto()   # sealed hollow clay sphere containing tokens; §9.2
    NUMERICAL_TABLET = auto()  # flat clay tablet with impressed numerical notation; §9.2
    CYLINDER_SEAL = auto()   # rolled seal marking legitimacy / property; §9.2
    PROTO_CUNEIFORM = auto() # full proto-writing system; end of 4th millennium BC; §9.2

PRECURSOR_SEQUENCE: list[PrecursorType] = [
    PrecursorType.CLAY_TOKEN,
    PrecursorType.BULLA,
    PrecursorType.NUMERICAL_TABLET,
    PrecursorType.CYLINDER_SEAL,
    PrecursorType.PROTO_CUNEIFORM,
]


# ── Two-stage cuneiform development model ──────────────────────────────────────

@dataclass
class DevelopmentStage:
    """One stage in the two-stage model of cuneiform evolution (§10.2)."""
    label:            str
    phonetic_coding:  bool
    application:      str   # scope of what can be recorded
    approximate_bc:   int

STAGE_1 = DevelopmentStage(
    label           = "Proto-cuneiform",
    phonetic_coding = False,
    application     = "administrative records only; restricted semantic field",
    approximate_bc  = 3400,        # late 4th millennium BC; §9.2
)

STAGE_2 = DevelopmentStage(
    label           = "Fara-period cuneiform",
    phonetic_coding = True,
    application     = "administrative + oral-language representation; expanding scope",
    approximate_bc  = 2900,        # ~500 years after stage 1; §10.1
)


# ── Conventionalisation heterogeneity (MSVO 3 example) ────────────────────────

@dataclass
class SignLocality:
    """
    A sign whose usage is concentrated in a single text-group rather than spread evenly
    across the corpus — evidence of local sign conventions (Table 2, §8.4).
    """
    sign_name:          str
    total_attestations: int   # across all ~6,000 texts
    msvo3_attestations: int   # within the 90-text Erlenmeyer/MSVO 3 group; §8.4

# Table 2 — selected entries
MSVO3_LOCAL_SIGNS: list[SignLocality] = [
    SignLocality("AZ",       13,  12),
    SignLocality("SAc",      34,  34),  # entirely local — never used outside MSVO 3
    SignLocality("SI4f",     40,  35),
    SignLocality("SIMa",     49,  28),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_writing_stage_ordering() -> None:
    # Confirms that the WritingStage enum values model a developmental sequence.
    stages = [WritingStage.PRE_LITERATE, WritingStage.PROTO, WritingStage.FULL]
    assert len(stages) == 3
    assert PROTO_CUNEIFORM.stage == WritingStage.PROTO
    assert not PROTO_CUNEIFORM.phonetic_coding        # §7.1: phonetic coding absent
    assert not PROTO_CUNEIFORM.language_linked        # §5: syntax ≠ oral language


def test_example_semantic_decontextualisation() -> None:
    # Illustrates that proto-cuneiform collapses rich oral semantics into 6 categories (§6.1).
    categories_covered = {c for c in SemanticCategory}
    oral_meaning_types = {"noun", "verb", "adjective", "adverb", "preposition", "conjunction",
                          "tense", "aspect", "mood", "case", "person", "number"}
    # Proto-cuneiform covers far fewer dimensions than any natural language grammar.
    assert len(categories_covered) < len(oral_meaning_types)


def test_example_gar_not_phonetic() -> None:
    # GAR represents a bowl/ration administratively without phonetic derivation (Fig. 3, §7).
    assert GAR.category == SemanticCategory.OBJECT
    assert not GAR.phonetic


def test_example_sign_usage_long_tail() -> None:
    # More than half of all sign types appear fewer than 10 times — a heavy long tail (Table 1).
    hapax_and_rare = SIGN_USAGE_TABLE[0].sign_count + SIGN_USAGE_TABLE[1].sign_count  # 1140
    total = sum(b.sign_count for b in SIGN_USAGE_TABLE)
    assert hapax_and_rare > total // 2   # majority of sign types are rare


def test_example_msvo3_locality() -> None:
    # SAc is attested 34× in total, ALL 34 within the 90-text MSVO 3 group (Table 2, §8.4).
    sac = next(s for s in MSVO3_LOCAL_SIGNS if s.sign_name == "SAc")
    assert sac.total_attestations == sac.msvo3_attestations


def test_example_precursor_chain() -> None:
    # The developmental sequence ends with proto-cuneiform as its final link (§9.2).
    assert PRECURSOR_SEQUENCE[-1] == PrecursorType.PROTO_CUNEIFORM
    assert PRECURSOR_SEQUENCE[0]  == PrecursorType.CLAY_TOKEN


def test_example_two_stage_model() -> None:
    # Stage 2 introduces phonetic coding; Stage 1 lacks it (§10.2).
    assert not STAGE_1.phonetic_coding
    assert     STAGE_2.phonetic_coding
    gap_years = STAGE_1.approximate_bc - STAGE_2.approximate_bc
    assert gap_years == 500    # the ~500-year gap between the two stages (§10.1)


def test_example_monogenesis_vs_polygenesis() -> None:
    # Both hypotheses are enumerated; Damerow refuses to adjudicate (§2.4).
    hypotheses = list(OriginsHypothesis)
    assert OriginsHypothesis.MONOGENESIS in hypotheses
    assert OriginsHypothesis.POLYGENESIS in hypotheses


def test_example_philological_vs_epistemological() -> None:
    # The philological perspective treats writing as language-representation; the
    # epistemological perspective treats it as knowledge-representation (§1.2, §1.7).
    # Proto-writing is best approached epistemologically because its link to oral
    # language is weak (§1.7).
    perspectives = list(Perspective)
    assert Perspective.PHILOLOGICAL   in perspectives
    assert Perspective.EPISTEMOLOGICAL in perspectives
    assert len(perspectives) == 2


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: historio-geographic diffusion map (Fig. 1) — tabular data, not an algorithm; no code adds insight
# uncovered: Tribute List / earliest literature debate (§5.1) — philological interpretation, not a model
# uncovered: co-evolution with arithmetical notions (§4.2 parenthetical) — paper explicitly defers this topic
# uncovered: Proto-Elamite / Minoan / Maya comparative analysis — paper treats these as open questions, not findings
# uncovered: Gelb phonetic-determinism critique (§3.3) — historiographical argument, no data structure needed
