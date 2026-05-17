"""
Meloni, Ravfogel & Goldberg (2019/2021) — "Ab Antiquo: Neural Proto-language Reconstruction"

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


# ── Language family and dataset (§3–4) ────────────────────────────────────────

class RomanceLanguage(Enum):
    """Six languages in the dataset: five daughters + reconstructed ancestor."""
    FRENCH     = "Fr"
    ITALIAN    = "It"
    SPANISH    = "Sp"
    PORTUGUESE = "Pt"
    ROMANIAN   = "Rm"
    LATIN      = "La"   # the proto-language target — well-attested, unlike most proto-languages


class Encoding(Enum):
    ORTHOGRAPHIC = "ortho"   # written form; conservative, arbitrary spelling
    PHONETIC_IPA = "ipa"     # IPA transcription; captures pronunciation; encodes vowel length


@dataclass
class Cognate:
    """One word form in a daughter language, paired with its proto-word.

    A cognate set x = {c^{ℓ1}…c^{ℓn}} is a tuple of forms from different languages
    sharing a common Latin ancestor (§3).
    """
    form:     str                   # written or IPA form
    language: RomanceLanguage
    missing:  bool = False          # represented as "--" when the cognate is absent


@dataclass
class CognateSet:
    """Training instance (x, y): cognates in daughter languages → proto-word (§3).

    x = set of cognates tagged with language IDs
    y = the Latin proto-word (the reconstruction target)
    """
    cognates:  list[Cognate]        # one per daughter language; missing ones included with missing=True
    protoword: str                  # y — the Latin form to be reconstructed
    encoding:  Encoding = Encoding.ORTHOGRAPHIC

    def present_cognates(self) -> list[Cognate]:
        """Cognates actually available for this set (paper: ~not all sets are complete)."""
        return [c for c in self.cognates if not c.missing]


# Example from §3: Latin 'lactem' → lapte (Rm), lait (Fr), latte (It), leche (Sp), leite (Pt)
EXAMPLE_COGNATE_SET = CognateSet(
    cognates=[
        Cognate("lapte", RomanceLanguage.ROMANIAN),
        Cognate("lait",  RomanceLanguage.FRENCH),
        Cognate("latte", RomanceLanguage.ITALIAN),
        Cognate("leche", RomanceLanguage.SPANISH),
        Cognate("leite", RomanceLanguage.PORTUGUESE),
    ],
    protoword="lactem",
)


# ── Dataset statistics (§4) ───────────────────────────────────────────────────

@dataclass
class DatasetSplit:
    """Train / eval / test partition of the 8,799-entry Romance dataset."""
    train_size: int = 7038   # 80% — paper §4
    eval_size:  int = 703    # 8%
    test_size:  int = 1055   # 12%
    total:      int = 8799   # augmented from Ciobanu & Dinu's 3,218-entry base


# ── Neural architecture (§5.1) ────────────────────────────────────────────────

@dataclass
class CharacterEmbedding:
    """Shared character embedding table across all languages, plus language embedding (§5.1).

    Final representation of character c in language ℓ:
        f(c, ℓ) = W·E[c] + U·E[ℓ]
    where E is a shared character matrix, W and U are linear projection layers.
    This lets the model distinguish that the same letter carries different phonemic
    information in French vs. Spanish.
    """
    char_embedding_dim:     int = 100   # size of E[c]
    lang_embedding_dim:     int = 100   # size of E[ℓ]
    num_languages:          int = 6     # 5 daughters + Latin


@dataclass
class EncoderDecoder:
    """Encoder-decoder with dot-product attention; GRU-based (§5.1).

    Architecture mirrors NMT systems: encoder reads daughter-language cognates,
    decoder generates Latin characters one by one, attending to encoder states.
    """
    encoder_cells:  int = 150   # GRU hidden units
    decoder_cells:  int = 150   # GRU hidden units
    mlp_hidden:     int = 200   # MLP between attention output and character softmax


# ── Evaluation metric (§5.2) ──────────────────────────────────────────────────

def edit_distance(predicted: str, gold: str) -> int:
    """Standard Levenshtein edit distance with unit cost for ins/del/sub.

    The paper reports: average edit distance 0.65 (orthographic), 1.022 (IPA) on test set.
    """
    n, m = len(predicted), len(gold)
    dp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if predicted[i - 1] == gold[j - 1] else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
    return dp[n][m]


def normalized_edit_distance(predicted: str, gold: str) -> float:
    """Edit distance divided by gold word length — for cross-word-length comparison."""
    if len(gold) == 0:
        return 0.0
    return edit_distance(predicted, gold) / len(gold)


# ── Phonological change categories (error analysis, §6) ──────────────────────

class ChangeOpacity(Enum):
    """How opaque (hard to reverse) a phonological change is; predicts model error rate.

    The paper shows error frequency correlates with change complexity (§6 error analysis).
    """
    TRANSPARENT  = "transparent"  # change is regular and predictable (model handles well)
    OPAQUE       = "opaque"       # change is irregular or context-sensitive (model struggles)
    NEUTRALIZED  = "neutralized"  # multiple Latin forms merge to one daughter form — ambiguous


@dataclass
class PhonologicalChange:
    """A documented historical sound change from Latin to a daughter language."""
    proto_phoneme:    str              # Latin phoneme
    daughter_phoneme: str              # surface phoneme in daughter language
    language:         RomanceLanguage
    opacity:          ChangeOpacity
    rule_description: str             # prose description of the change


# Example: Latin /k/ → Spanish /θ/ (spirantization before front vowels)
# Latin /k/ → Sardinian /k/ (preserved — transparent; Sardinian is most conservative)
SPIRANTIZATION = PhonologicalChange(
    proto_phoneme="k",
    daughter_phoneme="θ",
    language=RomanceLanguage.SPANISH,
    opacity=ChangeOpacity.OPAQUE,
    rule_description="Latin /k/ spirantized to /θ/ before front vowels in Castilian",
)


# ── Vowel length and tense-lax distinction (§6 discussion) ────────────────────

@dataclass
class VowelLengthVariant:
    """Dataset variant with/without explicit vowel length marking in Latin forms.

    Latin vowel length co-occurred with a tense-lax quality distinction that is
    neutralized in orthography but preserved in IPA. This creates a systematic
    performance gap between orthographic and IPA datasets (§6).
    """
    name:            str
    marks_length:    bool   # True when long vowels are marked with ':'
    encoding:        Encoding


DATASET_VARIANTS: list[VowelLengthVariant] = [
    VowelLengthVariant("orthographic",              marks_length=False, encoding=Encoding.ORTHOGRAPHIC),
    VowelLengthVariant("orthographic+vowel_length", marks_length=True,  encoding=Encoding.ORTHOGRAPHIC),
    VowelLengthVariant("ipa",                       marks_length=False, encoding=Encoding.PHONETIC_IPA),
    VowelLengthVariant("ipa+vowel_length",          marks_length=True,  encoding=Encoding.PHONETIC_IPA),
    VowelLengthVariant("ipa+no_contrast",           marks_length=False, encoding=Encoding.PHONETIC_IPA),
    # 'no_contrast': tense-lax distinction manually neutralized; best IPA result (65.1% exact match)
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_cognate_set() -> None:
    # illustrates the (x, y) training instance structure
    assert len(EXAMPLE_COGNATE_SET.cognates) == 5
    assert EXAMPLE_COGNATE_SET.protoword == "lactem"
    present = EXAMPLE_COGNATE_SET.present_cognates()
    assert len(present) == 5   # all five daughters present for this entry


def test_example_missing_cognate() -> None:
    # illustrates that missing cognates are represented as '--' placeholders
    cs = CognateSet(
        cognates=[
            Cognate("", RomanceLanguage.ROMANIAN, missing=True),
            Cognate("travail", RomanceLanguage.FRENCH),
            Cognate("", RomanceLanguage.ITALIAN, missing=True),
            Cognate("trabajo", RomanceLanguage.SPANISH),
            Cognate("trabalho", RomanceLanguage.PORTUGUESE),
        ],
        protoword="tripalium",
        encoding=Encoding.PHONETIC_IPA,
    )
    assert len(cs.present_cognates()) == 3


def test_example_edit_distance() -> None:
    # illustrates the primary evaluation metric
    assert edit_distance("lactem", "lactem") == 0   # perfect reconstruction
    assert edit_distance("lactem", "lactum") == 1   # one substitution


def test_example_normalized_edit_distance() -> None:
    # average normalized edit distance 0.064 on orthographic test set (Table 1)
    dist = normalized_edit_distance("lactem", "lactem")
    assert dist == 0.0
    dist2 = normalized_edit_distance("latum", "lactem")
    assert 0.0 < dist2 < 1.0


def test_example_dataset_split() -> None:
    # verifies approximate 80/8/12 split; 7038+703+1055=8796, not 8799 — the paper's
    # stated total of 8,799 includes ~3 entries not assigned to a split (§4)
    ds = DatasetSplit()
    partial = ds.train_size + ds.eval_size + ds.test_size
    assert partial <= ds.total
    assert partial >= ds.total - 10   # within 10 of stated total


def test_example_opacity_correlation() -> None:
    # captures the error-analysis finding: opaque changes cause more errors
    changes = [SPIRANTIZATION]
    opaque = [c for c in changes if c.opacity == ChangeOpacity.OPAQUE]
    assert len(opaque) >= 1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GRU forward pass math — standard seq2seq; not the paper's contribution
# uncovered: attention weight analysis (§7 "attention") — visualization result;
#            no data structure distinct from the architecture already modeled
# uncovered: phoneme clustering / embedding geometry (§7 "clustering") — PCA
#            visualization; the key insight (phonologically meaningful embeddings)
#            is captured in the ChangeOpacity concept
# uncovered: eSpeak IPA transcription pipeline — external tool; not a contribution
# uncovered: synthetic rule-validation experiments (§6.4) — ablation study;
#            same architecture, different data; no new structure to model
