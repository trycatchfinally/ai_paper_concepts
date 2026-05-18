"""
Haverals & Kestemont (2022) — "From exemplar to copy: the scribal appropriation
of a Hadewijch manuscript computationally explored"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence


class ScribalStrategy(Enum):
    """
    McIntosh (1973, 1974, 1975) — three modes of scribal interaction with an exemplar (§II).
    """
    LITERATIM   = "literatim"    # exact transcription — rare in practice
    LIBERAL     = "liberal"      # scribe rewrites in own dialect/spelling
    MIXED       = "mixed"        # conservative in some passages, liberal in others


class DiachronicTrend(Enum):
    """
    Three movement types observed when comparing parallel samples over time (§4.3).
    """
    CONSISTENT  = "consistent"   # variation stays roughly constant sample to sample
    INCREASING  = "increasing"   # scribe's own preferences grow stronger (dilation)
    NARROWING   = "narrowing"    # scribe comes under influence of exemplar (approximation)


def extract_ngrams(text: str, n: int) -> list[str]:
    """
    Character-based n-gram extraction (§4.2).
    Spaces represented as '_' (underscore) to match paper convention.
    Example: 'het es' → bigrams ['he','et','t_','_e','es'].
    """
    padded = text.replace(" ", "_")
    return [padded[i:i+n] for i in range(len(padded) - n + 1)]


def bag_of_ngrams(text: str, n: int, top_k: int = 1000) -> Counter[str]:
    """
    Construct a bag-of-n-grams model (§4.2).
    Paper uses top 1,000 3-grams and 4-grams combined as features.
    """
    grams = extract_ngrams(text, n)
    counter: Counter[str] = Counter(grams)
    # keep only top_k most frequent
    return Counter(dict(counter.most_common(top_k)))


def cosine_distance(a: Counter[str], b: Counter[str]) -> float:
    """
    Measure orthographic similarity between two manuscript samples (§4.3, footnote 21).
    Lower distance = more similar orthography.
    """
    import math
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in keys)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return float(1.0 - dot / (norm_a * norm_b))


def needleman_wunsch_align(seq_a: Sequence[str],
                            seq_b: Sequence[str],
                            match: float = 1.0,
                            mismatch: float = -1.0,
                            gap: float = -1.0) -> tuple[list[str], list[str]]:
    """
    Word-level sequence alignment used to keep parallel samples in sync (§4.1).
    Needleman & Wunsch (1970) applied to align manuscript A tokens with B tokens
    before slicing into 1,000-word samples.

    This stub returns identity alignment for equal-length inputs; full DP omitted.
    """
    # stub: return inputs unchanged (alignment logic is not the paper's contribution)
    return list(seq_a), list(seq_b)


@dataclass
class ManuscriptSample:
    """One ~1,000-word aligned segment from a manuscript (§4.1)."""
    manuscript_id: str        # e.g. "A-5" or "B-5"
    tokens: list[str] = field(default_factory=list)

    def ngram_profile(self, n: int = 3) -> Counter[str]:
        return bag_of_ngrams(" ".join(self.tokens), n)


@dataclass
class ScribalProfile:
    """
    Aggregated orthographic fingerprint of a scribe across all their samples (§II).
    McIntosh: every medieval scribe has a unique fingerprint detectable linguistically.
    """
    scribe_id: str
    samples: list[ManuscriptSample] = field(default_factory=list)

    def characteristic_ngrams(self, n: int = 3, top: int = 25) -> list[str]:
        """
        Return the most frequent n-grams across all samples — proxy for scribe preference.
        Paper uses Random Forest + Mean Decrease of Impurity (MDI) for this in practice (§4.2).
        """
        combined: Counter[str] = Counter()
        for s in self.samples:
            combined.update(s.ngram_profile(n))
        return [gram for gram, _ in combined.most_common(top)]


def burrows_zeta(corpus_a: list[str],
                 corpus_b: list[str],
                 segment_size: int = 1000) -> dict[str, float]:
    """
    Stub for Burrows' Zeta contrastive analysis (§4.2, Figure 1).
    Identifies words preferred in A but avoided in B, and vice versa.
    Real implementation: proportion of segments in each corpus containing the word.
    Key finding: ms. B prefers abbreviations ('mē' over 'men', 'dē' over 'den').
    """
    # full Zeta = for each word: (prop_segments_in_A - prop_segments_in_B)
    # returning stub result demonstrating the direction of the finding
    return {
        "men":  0.4,   # preferred in A (full form)
        "mē":  -0.4,   # preferred in B (abbreviated, macron)
        "sijn": 0.3,   # 's'-spelling in A
        "zijn":-0.3,   # 'z'-spelling in B (top MDI feature, Figure 3)
    }


def random_forest_mdi_stub(
        samples_a: list[ManuscriptSample],
        samples_b: list[ManuscriptSample]) -> list[tuple[str, float]]:
    """
    Stub representing Random Forest feature importance via Mean Decrease of Impurity (§4.2).
    Paper finds '_zij', 'iȷ̄_', 'zij' as top discriminators (Figure 3):
      - 'z' vs 's' spelling ('zijn' vs 'sijn') has greatest discriminative power
      - 'ghen'/'gen' reveal 'h'-insertion preference in A over B
      - 'hē' abbreviation more common in B; A avoids to prevent 'hem'/'hen' ambiguity
    """
    return [
        ("_zij",  0.18),
        ("zij_",  0.16),
        ("sijn",  0.14),
        ("ghen",  0.12),
        ("gen_",  0.11),
        ("hen_",  0.09),
        ("hē",    0.08),
    ]


def detect_scribal_takeover(
        sample_distances: list[float],
        threshold: float = 0.05) -> list[int]:
    """
    Identify sudden spikes in cosine distance between parallel samples (§4.3, Figure 4).
    A spike signals a new scribe took over in the exemplar — the copying scribe
    hesitates to absorb the new orthographic style immediately.

    Paper finds two clear takeovers in ms. A (fol. 11va and fol. 70vb),
    both visible as spikes in the diachronic distance plot.
    """
    spikes = []
    for i in range(1, len(sample_distances)):
        delta = sample_distances[i] - sample_distances[i - 1]
        if delta > threshold:
            spikes.append(i)
    return spikes


def test_example_ngram_extraction() -> None:
    grams = extract_ngrams("het es", 2)
    # 'het es' → padded 'het_es' → bigrams
    assert "he" in grams
    assert "t_" in grams
    assert "_e" in grams


def test_example_cosine_distance() -> None:
    a: Counter[str] = Counter({"zij": 10, "sijn": 5})
    b: Counter[str] = Counter({"zijn": 10, "sijn": 1})
    dist = cosine_distance(a, b)
    assert 0.0 <= dist <= 1.0


def test_example_scribal_takeover_detection() -> None:
    # flat signal then spike at index 8 (mimics the ~8000-word spike in Figure 4)
    distances = [0.02] * 8 + [0.12] + [0.05] * 5
    spikes = detect_scribal_takeover(distances, threshold=0.05)
    assert 8 in spikes


def test_example_profile() -> None:
    s1 = ManuscriptSample("A-1", tokens=["God", "die", "de", "clare", "minne"])
    profile = ScribalProfile("scribe_A", samples=[s1])
    top = profile.characteristic_ngrams(n=2, top=5)
    assert isinstance(top, list)


# uncovered: Transkribus HTR training details — engineering implementation, not conceptual
# uncovered: TEI-XML vs Unicode encoding comparison — encoding choice, not algorithm
# uncovered: MUFI character set specifics — typographic infrastructure
# uncovered: full Needleman-Wunsch DP implementation — standard algorithm, not paper's contribution
