"""
Weaver (1949) — "Translation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Sequence

# ── Core Thesis: Translation as Decipherment ───────────────────────────────
# Weaver's central analogy (§3): looking at Russian text and saying
# "This is really written in English, but coded in strange symbols."
# A foreign text is treated as an enciphered version of an underlying universal.

@dataclass
class TranslationAsDecryption:
    """Weaver's framing: translation = decoding from a shared deep structure."""
    source_text: str
    source_language: str
    # paper: "language invariants" — statistical properties common across languages
    assumed_deep_structure: str = "universal"

# ── Context Window for Word Sense Disambiguation ──────────────────────────
# §5 "Meaning and Context": Weaver proposes resolving polysemy by examining
# a window of N words on each side of the target word.
# The "opaque mask" metaphor: a hole one word wide vs. a longer slit.

@dataclass
class ContextWindow:
    tokens: list[str]
    target_index: int
    n: int  # paper: "N" — half-width of the context window

    def window(self) -> list[str]:
        """Return the 2N+1 token window centred on the target."""
        lo = max(0, self.target_index - self.n)
        hi = min(len(self.tokens), self.target_index + self.n + 1)
        return self.tokens[lo:hi]

    def target_token(self) -> str:
        return self.tokens[self.target_index]


def resolve_ambiguity(window: ContextWindow) -> str:
    """Stub: pick a sense for the target word given its context window."""
    # paper: "minimum value of N" that yields correct choice of meaning
    # in "a tolerable fraction of cases" (§5). Real implementation would
    # consult a statistical semantic model.
    _ = window.window()
    return "sense_unresolved"


# ── Language Universals Hypothesis ────────────────────────────────────────
# §2 "Language Invariants": Weaver hypothesises that despite surface differences
# all human languages share deep logical/structural properties — "tree-ness."
# Reichenbach independently observed the same: "basic logical structures have
# important common features."

@dataclass
class LanguageUniversals:
    """Claim: statistical invariants exist across all natural languages."""
    languages_examined: list[str]
    # paper: invariant properties — frequency patterns, letter combinations,
    # logical structures shared across languages regardless of surface form
    shared_properties: list[str] = field(default_factory=list)


# ── Mechanised Dictionary with Morphological Fallback ─────────────────────
# §3 describes Booth & Richens' approach: look up a word exactly; if not found,
# strip the last letter and retry; recurse until a root form is matched,
# then consult a "grammatical annex" for the discarded suffix.

def dictionary_lookup(word: str, lexicon: dict[str, str]) -> str | None:
    """
    Greedy suffix-stripping lookup (Booth & Richens method, §3).
    Returns the target-language translation of the longest known prefix.
    """
    stem = word
    while stem:
        if stem in lexicon:
            return lexicon[stem]
        stem = stem[:-1]      # discard last letter, try again
    return None


# ── Four Levels of Attack ─────────────────────────────────────────────────
# §4 "The Future of Computer Translation": Weaver sketches four strategies
# in order of increasing sophistication.

TRANSLATION_LEVELS: list[tuple[int, str]] = [
    (1, "context window for word-sense disambiguation"),      # §5
    (2, "logical deep structure shared across languages"),    # §6
    (3, "polyglot interlingua as pivot language"),            # §7
    (4, "cryptographic statistical decoding"),                # §8
]


# ── Statistical Character of Language ─────────────────────────────────────
# Weaver ties everything to Shannon's information theory:
# letter/word frequencies and co-occurrence patterns as the signal.

@dataclass
class LanguageStatistics:
    language: str
    unigram_freq: dict[str, float]   # letter or word frequencies
    bigram_freq:  dict[tuple[str, str], float]  # co-occurrence counts
    # paper: "statistical semantic character of language" (§5)


# ── Interlingua / Pivot Language ──────────────────────────────────────────
# §7: the idea of a common intermediate representation — a proto-language
# from which all natural languages can be derived.

@dataclass
class Interlingua:
    """
    A universal pivot representation. Each source sentence maps to an
    interlingua form; each target language maps from that form.
    Weaver credits the idea to a hypothesis about common logical structure.
    """
    representation: str   # the universal deep form


def translate_via_interlingua(
    source: str,
    to_interlingua: dict[str, str],
    from_interlingua: dict[str, str],
) -> str:
    """Two-stage translation: source → interlingua → target."""
    pivot = to_interlingua.get(source, source)
    return from_interlingua.get(pivot, pivot)


# ── Examples ──────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number
# of illustrated examples per paper can be counted and audited.

def test_example_context_window() -> None:
    # illustrates the sliding-window sense-disambiguation idea (§5)
    tokens = ["the", "bank", "is", "steep"]
    w = ContextWindow(tokens=tokens, target_index=1, n=2)
    assert w.target_token() == "bank"
    assert "the" in w.window()


def test_example_dictionary_lookup() -> None:
    # illustrates Booth & Richens suffix-stripping (§3)
    lexicon = {"run": "laufen", "runn": "laufen"}
    assert dictionary_lookup("running", lexicon) == "laufen"
    assert dictionary_lookup("xyz", lexicon) is None


def test_example_translate_via_interlingua() -> None:
    # illustrates the pivot/interlingua concept (§7)
    to_pivot   = {"chat": "CAT"}
    from_pivot = {"CAT": "Katze"}
    result = translate_via_interlingua("chat", to_pivot, from_pivot)
    assert result == "Katze"


def test_example_translation_levels() -> None:
    # four levels are enumerable
    assert len(TRANSLATION_LEVELS) == 4
    assert TRANSLATION_LEVELS[0][0] == 1


# ── Uncovered ─────────────────────────────────────────────────────────────
# uncovered: cryptographic decoding algorithm — Weaver mentions wartime
#   frequency-based decipherment but gives no formal algorithm; code doesn't add insight
# uncovered: statistical proof of language universals — speculative claim in §2;
#   no algorithm is presented, only an analogy to botany ("tree-ness")
# uncovered: Wiener correspondence — historical narrative (§3), not a model
