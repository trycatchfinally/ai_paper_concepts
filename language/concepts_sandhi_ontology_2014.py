"""
Raja, Rajitha & Lakshmanan (2014) — "An Ontology for Comprehensive Tutoring of
Euphonic Conjunctions of Sanskrit Grammar"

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


# ── Sanskrit phoneme inventory (§2.1) ─────────────────────────────────────────

class VowelLength(Enum):
    HRASVA  = "short"   # hrasva: one matra (unit of time) — a, i, u, ṛ, ḷ
    DIRGHA  = "long"    # dīrgha: two matras — ā, ī, ū, ṝ, e, ai, o, au
    PLUTA   = "pluta"   # three matras; rare; denoted ā3, ī3, …


class ConsonantClass(Enum):
    GUTTURAL   = "guttural"    # kaṇṭhya: k, kh, g, gh, ṅ
    PALATAL    = "palatal"     # tālavya: c, ch, j, jh, ñ
    CEREBRAL   = "cerebral"    # mūrdhanya: ṭ, ṭh, ḍ, ḍh, ṇ
    DENTAL     = "dental"      # dantya: t, th, d, dh, n
    LABIAL     = "labial"      # oṣṭhya: p, ph, b, bh, m
    SEMIVOWEL  = "semivowel"   # antasthā: y, r, l, v
    SIBILANT   = "sibilant"    # ūṣman: ś, ṣ, s
    ASPIRATE   = "aspirate"    # ūṣman: h
    NASAL      = "nasal"       # anunāsika: ṅ, ñ, ṇ, n, m (overlap with mute classes)
    ANUSVARA   = "anusvara"    # ṁ — special phoneme
    VISARGA    = "visarga"     # ḥ — special phoneme


# Māheśvara-sūtras: 14 aphorisms that list phonemes in a non-trivial order (§2.1)
# The ordering underpins all of Pāṇini's rule indexing in the Aṣṭādhyāyī.
MAHESHVARA_SUTRAS: list[str] = [
    "a-i-u-ṇ",       # 1: short a, i, u
    "ṛ-ḷ-k",         # 2: short ṛ, ḷ
    "e-o-ṅ",         # 3: long e, o
    "ai-au-c",       # 4: diphthongs
    "ha-ya-va-ra-ṭ", # 5: h, y, v, r
    "la-ṇ",          # 6: l
    "ña-ma-ṅa-ṇa-na-m",  # 7: nasals
    "jha-bha-ñ",     # 8
    "gha-ḍha-dha-ṣ", # 9
    "ja-ba-ga-ḍa-da-ś",  # 10
    "kha-pha-cha-ṭha-tha-ca-ṭa-ta-v",  # 11
    "ka-pa-y",       # 12
    "śa-ṣa-sa-r",    # 13
    "ha-l",          # 14
    # terminal letter in each sūtra is an anubandha (placeholder), not a phoneme
]


# ── Sandhi transformation types (§2.2) ────────────────────────────────────────

class TransformationType(Enum):
    SUBSTITUTION = "ādeśaḥ"      # x or y (or both) replaced by another phoneme
    DELETION     = "lopaḥ"       # x or y deleted
    ADDITION     = "āgamaḥ"      # new phoneme z inserted, or x/y duplicated
    NO_CHANGE    = "prakṛtibhāvaḥ"  # words left unchanged (e.g. dual forms ending in ī)


@dataclass
class SandhiTransformation:
    """One possible outcome when phonemes x and y are adjacent across a word boundary."""
    x:            str                   # preceding phoneme
    y:            str                   # following phoneme
    kind:         TransformationType
    result:       str                   # surface form after transformation
    example_in:   str = ""              # e.g. "ramā iva"
    example_out:  str = ""              # e.g. "rameva"


# ── Sūtra and ordering (§4, §4.2) ─────────────────────────────────────────────

@dataclass
class Sutra:
    """A Pāṇinian aphorism (sūtra) governing a sandhi rule.

    The Aṣṭādhyāyī contains ~4000 sūtras total; ~104 are relevant to sandhi (§3).
    The paper's core contribution is an ordering function λ: Θ → ℕ that differs
    from the Aṣṭādhyāyī's own ordering to make precedence transparent for learners.
    """
    original_number: str   # Aṣṭādhyāyī chapter.quarter.index notation, e.g. "8.4.40"
    text:            str   # terse Sanskrit aphorism
    lambda_order:    int   # paper's pedagogical ordering index, 1 ≤ λ ≤ 104 (§4)
    category:        str   # one of the six broad sandhi categories (§4)


class SandhiCategory(Enum):
    """Six broad categories used to structure the ontology modules (§4)."""
    PRAKRITIBHAVA = "α"  # no change — pragṛhya words and pluta exceptions
    VOWEL         = "β"  # x and y are both vowels (or vowel + semivowel)
    CONSONANT     = "γ"  # at least one of x, y is a consonant
    RUTVA         = "δ"  # one of x, y is the intermediate form 'ru' (#)
    VISARGA       = "ε"  # x is visarga or transforms into visarga
    ANUSVARA      = "η"  # x is anusvara or transforms into anusvara


# ── Ontology modules (§4.1) ───────────────────────────────────────────────────

@dataclass
class OntologyModule:
    """One of 13 core modules M_i plus 3 preliminary modules (§4.1).

    Each module groups sūtras so that: (a) they are cohesive, (b) knowledge from
    M_1…M_{i-1} suffices to understand M_i, and (c) no module exceeds 14 sūtras.
    """
    index:       int            # i in M_i; 0 = preliminary
    label:       str            # descriptive name for the module
    categories:  list[str]      # Greek-letter subsets assigned to this module
    sutras:      list[Sutra] = field(default_factory=list)
    max_size:    int = 14       # design constraint from paper


@dataclass
class SandhiOntology:
    """Top-level ontology Θ = {M, ω, λ : ω ∈ Ω} from §4.

    λ is a bijection λ: Θ → {1…104} defining the unique pedagogical ordering.
    The cardinality |Ω| = 104 sūtras are distributed across modules.
    """
    modules:     list[OntologyModule] = field(default_factory=list)

    def ordering_function(self, sutra: Sutra) -> int:
        """λ(ω) = n — returns the pedagogical index of a sūtra."""
        return sutra.lambda_order

    def sutra_by_order(self, n: int) -> Optional[Sutra]:
        """Look up a sūtra by its λ-index."""
        for module in self.modules:
            for s in module.sutras:
                if s.lambda_order == n:
                    return s
        return None


# ── Sandhi processor (simplified from [4] cited in paper) ─────────────────────

def apply_sandhi(x: str, y: str, sutra: Sutra) -> str:
    """Stub: apply one sūtra to phoneme pair (x, y) and return the surface result.

    Real implementation requires the full ordered sūtra set and precedence rules;
    this stub captures the function signature the paper's processor exposes.
    """
    return x + y  # placeholder: no transformation


def generate_all_sandhis(word_a: str, word_b: str, ontology: SandhiOntology) -> list[str]:
    """Stub: enumerate all permissible euphonic conjunctions for a word boundary.

    The paper's tutor implements this by iterating sūtras in λ-order and collecting
    all applicable transformations.
    """
    results: list[str] = []
    # for each sūtra in λ-order: check applicability, collect results
    return results


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_maheshvara_sutras() -> None:
    # illustrates the 14-aphorism phoneme inventory underlying all Pāṇinian rules
    assert len(MAHESHVARA_SUTRAS) == 14
    assert MAHESHVARA_SUTRAS[0] == "a-i-u-ṇ"


def test_example_transformation_types() -> None:
    # illustrates the four sandhi transformation types (§2.2)
    substitution = SandhiTransformation(
        x="ā", y="i",
        kind=TransformationType.SUBSTITUTION,
        result="e",   # savarṇadīrgha or guṇa depending on context
        example_in="ramā iva", example_out="rameva",
    )
    no_change = SandhiTransformation(
        x="ī", y="e",
        kind=TransformationType.NO_CHANGE,
        result="ī e",
        example_in="harī etau", example_out="harī etau",
    )
    assert substitution.kind == TransformationType.SUBSTITUTION
    assert no_change.kind == TransformationType.NO_CHANGE


def test_example_sutra_ordering() -> None:
    # illustrates the λ bijection — each sūtra has a unique pedagogical index
    s1 = Sutra(original_number="6.1.77", text="iko yaṇaci", lambda_order=42, category="β")
    s2 = Sutra(original_number="8.3.15", text="...", lambda_order=43, category="η")
    ontology = SandhiOntology()
    assert ontology.ordering_function(s1) < ontology.ordering_function(s2)


def test_example_ontology_module_constraint() -> None:
    # illustrates the design constraint: no module exceeds 14 sūtras
    m3 = OntologyModule(index=3, label="M3: vowel sandhi part 1", categories=["β1"])
    for i in range(14):
        m3.sutras.append(Sutra(f"6.1.{i}", "...", i + 1, "β"))
    assert len(m3.sutras) <= m3.max_size


def test_example_six_categories() -> None:
    # illustrates the six-category partition of the 104 sandhi sūtras
    categories = list(SandhiCategory)
    assert len(categories) == 6
    assert SandhiCategory.CONSONANT.value == "γ"   # largest subset: 37 sūtras


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full 104-sūtra listing — enumeration without structural novelty
# uncovered: sapādasaptādhyāyī vs. tripādī precedence difference — nuanced
#            rule-application detail; the key concept (ordered λ) is already modeled
# uncovered: multimedia tutor interface — UI/voice component; no data structure to model
# uncovered: user study and validation methodology — empirical evaluation; not algorithmic
# uncovered: Siddhānta-kaumudī vs. Kāśikā commentary comparison — historiographic
#            detail; captured in prose comments above
