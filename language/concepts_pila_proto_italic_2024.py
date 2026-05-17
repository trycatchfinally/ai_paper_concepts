"""
Bothwell, DuSell, Chiang, Krostenko (2024) — "PILA: A Historical-Linguistic Dataset of Proto-Italic and Latin"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

# ── Core linguistic units ──────────────────────────────────────────────────────

# paper: "phone" — a single phonetic segment in IPA transcription (§ Overview)
Phone = str

# paper: "form" — a tokenized sequence of phones representing one word
Form = list[Phone]


class EtymonReflex(NamedTuple):
    """paper: "etymon–reflex pair" — the fundamental unit in PILA (§ Introduction).

    An etymon is the ancestral word form; a reflex is the descendant form.
    PILA pairs Proto-Italic (etymon) with Ciceronian Latin (reflex), ~3,000 pairs."""
    etymon_id: str      # identifier linking to forms.csv
    reflex_id: str
    proto_italic: Form  # paper: "Pre-Latin Proto-Italic" time-slice (§ Overview)
    latin: Form         # paper: "Ciceronian Latin" time-slice (§ Overview)
    cognate_set_id: int # paper: cognates.csv — links forms sharing a common ancestor


# ── Sound change patterns ──────────────────────────────────────────────────────

class SoundChangePattern(NamedTuple):
    """paper: Table 1 — illustrative sound change patterns present in PILA."""
    name: str
    example_etymon: str    # Proto-Italic form (orange in paper)
    example_reflex: str    # Latin form (purple in paper)
    gloss: str

# Examples from Table 1 (§ Introduction):
VOWEL_WEAKENING  = SoundChangePattern("Vowel weakening",  "*fragelos",  "fragilis",   "brittle")
CLUSTER_REDUCTION = SoundChangePattern("Cluster reduction", "*takslos",  "taːlus",     "ankle")
SYNCOPE          = SoundChangePattern("Syncope",          "*aːzideːjoː", "aːrdeoː",   "I burn")
METATHESIS       = SoundChangePattern("Metathesis",       "*pauros",    "parvus",     "few")


# ── Irregularity annotation ───────────────────────────────────────────────────

class IrregularityTag(NamedTuple):
    """paper: "glosses.csv" — per-entry annotation of non-phonological changes
    such as analogy, borrowing, or irregular morphology (Table: irregularity-table).
    These help models distinguish regular sound change from irregular phenomena."""
    entry_id: str
    category: str          # e.g. "analogy", "borrowing", "learned form"
    note: str


# ── Morphological augmentation ────────────────────────────────────────────────

@dataclass
class Lemma:
    """paper: "lemmata.csv" — the dictionary headword to which inflected Latin forms
    are morphologically related (§ Overview, item 4).
    Only Latin forms currently have lemmata."""
    lemma_id: str
    citation_form: str     # the base dictionary entry


@dataclass
class MorphologicalTag:
    """paper: "tags.csv" — morphological feature bundle for a Latin form (§ Augmentation).
    Allows phonological studies to control for morphological influence."""
    form_id: str
    number: str            # "singular" | "plural"
    person: str            # "1st" | "2nd" | "3rd" (verbs)
    tense: str             # e.g. "present" | "perfect"
    case: str              # e.g. "nominative" | "genitive" | "accusative"
    mood: str              # e.g. "indicative" | "imperative"
    voice: str             # "active" | "passive"


# ── CLDF dataset structure ────────────────────────────────────────────────────

@dataclass
class PILADataset:
    """paper: PILA stored in CLDF (Cross-Linguistic Data Format) Wordlist module (§ Overview).

    Seven CSV tables constitute the dataset (§ Overview, numbered list):
      1. languages.csv
      2. forms.csv          — phonetic sequences and tokenized phones
      3. cognates.csv       — numeric cognate-set identifiers
      4. lemmata.csv        — Latin lemma references
      5. glosses.csv        — irregularity annotations
      6. tags.csv           — morphological feature bundles
      7. overlaps.csv       — cross-dataset compatibility links"""
    pairs: list[EtymonReflex]
    lemmata: list[Lemma]
    tags: list[MorphologicalTag]
    irregularities: list[IrregularityTag]
    overlap_links: list["DatasetOverlap"]

    @property
    def n_proto_italic_forms(self) -> int:
        """paper: 2,916 Proto-Italic forms (Table 3)."""
        return len({p.etymon_id for p in self.pairs})

    @property
    def n_latin_forms(self) -> int:
        """paper: 2,860 Latin forms (Table 3) — fewer due to partial filtering."""
        return len({p.reflex_id for p in self.pairs})


# ── Partial vs. full reconstructions ─────────────────────────────────────────

@dataclass
class ReconstructionTrimStatus:
    """paper: "full" vs. "partial" reconstructions (§ pila-trimming, referenced in §Overview).

    PILA is the first dataset to provide full (not partial) reconstructions of
    Proto-Italic etyma (§ Introduction, first bullet).

    A partial reconstruction omits some phones where evidence is insufficient;
    a full reconstruction proposes a complete form even where uncertain."""
    form_id: str
    is_full: bool         # True = complete reconstruction; False = trimmed/partial
    trimmed_positions: list[int]   # column indices where reconstruction was left underspecified


# ── Scraping and normalization pipeline ───────────────────────────────────────

@dataclass
class WiktionaryScrapeRecord:
    """paper: "Scraping" step (§ pila-scraping) — raw data extracted from Wiktionary.
    Scraping targeted pages tagged 'Latin terms derived from Proto-Italic'."""
    latin_headword: str
    proto_italic_raw: str    # paper: forms tagged with lang="itc-pro"
    etymology_index: int     # multiple etymologies possible for the same spelling

    def is_affix(self) -> bool:
        """paper: affix headwords are filtered out as they do not occur in natural speech."""
        return self.latin_headword.startswith("-") or self.latin_headword.endswith("-")


class PhoneInventory(NamedTuple):
    """paper: phone inventory statistics (Table 3):
    Latin: 33 phone types; Proto-Italic: 41 phone types; combined: 48."""
    language: str
    n_forms: int
    n_phones: int           # total phone tokens
    n_phone_types: int      # distinct phone types
    avg_form_length: float
    std_form_length: float


# paper dataset statistics from Table 3:
LATIN_INVENTORY      = PhoneInventory("Ciceronian Latin",       2860, 15974, 33, 5.6, 1.4)
PROTO_ITALIC_INVENTORY = PhoneInventory("Pre-Latin Proto-Italic", 2916, 18779, 41, 6.4, 1.8)


# ── Dataset compatibility / overlap ───────────────────────────────────────────

@dataclass
class DatasetOverlap:
    """paper: "overlaps.csv" (§ dataset-compatibility) — links between PILA forms
    and forms in other published historical-linguistics datasets.
    Enables cross-dataset compatibility studies and multi-dataset training."""
    pila_form_id: str
    other_dataset: str     # e.g. "IELEX", "Jambu", "IE-CoR"
    other_form_id: str


# ── Baseline tasks ────────────────────────────────────────────────────────────

class CognateReflexPrediction(NamedTuple):
    """paper: first baseline task — given a Proto-Italic form, predict its Latin reflex.
    Standard task in computational historical linguistics (§ Applications)."""
    input_proto_italic: Form
    target_latin: Form


class ProtoformReconstruction(NamedTuple):
    """paper: second baseline task — given a Latin reflex, reconstruct the Proto-Italic
    etymon (backwards reconstruction) (§ Applications)."""
    input_latin: Form
    target_proto_italic: Form


def character_error_rate(predicted: Form, reference: Form) -> float:
    """paper: CER (Character Error Rate) — standard evaluation metric for both tasks.
    Computed as edit distance divided by reference length."""
    if not reference:
        return 0.0 if not predicted else 1.0
    m, n = len(predicted), len(reference)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if predicted[i - 1] == reference[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n] / n


# ── Italic language family tree ───────────────────────────────────────────────

# paper: Fig. 1 — partial language family tree (§ Background)
#
#   Indo-European
#   └── Italic  (dashed = reconstructed)
#       └── Latino-Faliscan
#           ├── [Pre-Latin Proto-Italic]   ← PILA etymon time-slice
#           ├── Latin (Ciceronian)         ← PILA reflex time-slice
#           │   └── Romance (Spanish, French, Italian, …)
#           └── Faliscan
#       └── Osco-Umbrian

ITALIC_BRANCH_NOTE = (
    "Proto-Italic is the parent of Latino-Faliscan (Latin, Faliscan) "
    "and Osco-Umbrian (Oscan, Umbrian). Latin later supplanted the others "
    "as Rome became an international power (§ Background)."
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_etymon_reflex_pair() -> None:
    # vowel weakening: Proto-Italic *fragelos → Latin fragilis (Table 1)
    pair = EtymonReflex(
        etymon_id="1",
        reflex_id="1",
        proto_italic=["f", "r", "a", "g", "e", "l", "i", "s"],
        latin=["f", "r", "a", "g", "i", "l", "i", "s"],
        cognate_set_id=42,
    )
    assert pair.proto_italic[4] == "e"   # the phone that weakens to "i" in Latin
    assert pair.latin[4] == "i"


def test_example_character_error_rate() -> None:
    # identical sequences → CER = 0
    assert character_error_rate(["p", "a", "t"], ["p", "a", "t"]) == 0.0
    # single substitution in length-3 reference → CER = 1/3
    assert abs(character_error_rate(["p", "i", "t"], ["p", "a", "t"]) - 1/3) < 1e-9


def test_example_phone_inventory_stats() -> None:
    # paper Table 3: Proto-Italic has more phone types than Latin (41 vs 33)
    assert PROTO_ITALIC_INVENTORY.n_phone_types > LATIN_INVENTORY.n_phone_types
    # Proto-Italic forms are longer on average (6.4 vs 5.6)
    assert PROTO_ITALIC_INVENTORY.avg_form_length > LATIN_INVENTORY.avg_form_length


def test_example_sound_change_patterns() -> None:
    # PILA documents four main pattern types illustrated in Table 1
    patterns = [VOWEL_WEAKENING, CLUSTER_REDUCTION, SYNCOPE, METATHESIS]
    assert len(patterns) == 4
    assert all(p.name for p in patterns)


def test_example_affix_filter() -> None:
    # affixes are filtered during scraping (§ pila-scraping)
    prefix = WiktionaryScrapeRecord("-re", "*re-", 0)
    suffix = WiktionaryScrapeRecord("tion-", "*tionem", 0)
    assert prefix.is_affix()
    assert suffix.is_affix()
    word = WiktionaryScrapeRecord("fragilis", "*fragelos", 0)
    assert not word.is_affix()


def test_example_dataset_size() -> None:
    # PILA is one of the largest proto-language datasets: ~2,916 pairs (Table 2)
    assert PROTO_ITALIC_INVENTORY.n_forms == 2916
    assert LATIN_INVENTORY.n_forms == 2860


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: CLDF JSON schema and Bib-TeX structure — infrastructure; not algorithmic
# uncovered: Wiktionary scraping implementation — web scraping utility, not contribution
# uncovered: specific normalization rules for IPA transcription (§ pila-normalization) — domain transcription rules
# uncovered: inflection augmentation algorithm (§ augmentation-inflections) — data augmentation detail
# uncovered: statistical significance of baseline results — empirical results, not structural
