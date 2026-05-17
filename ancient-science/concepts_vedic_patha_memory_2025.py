"""
Besra (2025) — "Memory Techniques in the Vedic Oral Tradition and Their Application in Education"
NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""
from __future__ import annotations
# fmt: off

from dataclasses import dataclass, field
from typing import NamedTuple


# ── Core data types ───────────────────────────────────────────────────────────

class Word(NamedTuple):
    pos: int          # 1-based position within a verse (ric)
    text: str         # transliterated Sanskrit token


@dataclass
class Verse:
    """A ric (hymn line) from a sukta (hymn). §4.2"""
    words: list[Word]

    def samhita(self) -> list[Word]:
        """Samhita-patha: continuous natural reading, no sandhi breaks. §4.2"""
        return list(self.words)


# ── Prakriti (natural-order) recitation modes ─────────────────────────────────

def pada_patha(verse: Verse) -> list[tuple[Word]]:
    """
    Word-by-word recitation. §4.2.1
    Breaks sandhi (euphonic joins) so every word is heard in isolation.
    Clarifies boundaries; first line of error detection.
    Pattern: 1, 2, 3, 4, …
    """
    return [(w,) for w in verse.words]


def krama_patha(verse: Verse) -> list[tuple[Word, Word]]:
    """
    Sequential pairing. §4.2.2
    Overlapping bigrams create redundancy: omitting word N is detectable
    because both pair (N-1, N) and pair (N, N+1) would be wrong.
    Pattern: 1-2, 2-3, 3-4, …
    """
    ws = verse.words
    return [(ws[i], ws[i + 1]) for i in range(len(ws) - 1)]


# ── Vikriti (twisted/crooked) recitation modes ───────────────────────────────
# Eight vikriti forms named in Vikrtivalli 1.5: jata, mala, sikha, rekha,
# dhvaja, danda, ratha, ghana. §4.2 preamble.
# Only the two most distinctive are modelled here.

def jata_patha(verse: Verse) -> list[tuple[Word, Word, Word, Word, Word, Word]]:
    """
    Braided (jata = braid/dreadlock) recitation. §4.2.3
    Crisscross pattern forces deeper cognitive engagement.
    Pattern per bigram pivot: A-B-B-A-A-B  (then advance pivot by one)
    e.g. for words [1,2,3]: 1-2-2-1-1-2, 2-3-3-2-2-3
    """
    ws = verse.words
    result = []
    for i in range(len(ws) - 1):
        a, b = ws[i], ws[i + 1]
        result.append((a, b, b, a, a, b))
    return result


def ghana_patha(verse: Verse) -> list[tuple[Word, ...]]:
    """
    Dense recitation — highest-difficulty vikriti. §4.2.3 (second)
    Expands braiding to trigrams with forward-backward-forward structure.
    Pattern: A-B-B-A-A-B-C, C-B-A-A-B-C  (advance by one word each step)
    Engages working memory (live trigram) + long-term memory (full sequence).
    """
    ws = verse.words
    result: list[tuple[Word, ...]] = []
    for i in range(len(ws) - 2):
        a, b, c = ws[i], ws[i + 1], ws[i + 2]
        # forward-reverse-forward across the trigram
        result.append((a, b, b, a, a, b, c))
        result.append((c, b, a, a, b, c))
    return result


# ── Error-correction analogy ──────────────────────────────────────────────────

def redundancy_factor(verse: Verse) -> dict[str, float]:
    """
    Ratio of recited tokens to verse length for each patha mode.
    Higher ratios = more redundant coverage = stronger error detection. §4.2

    The paper explicitly compares patha methods to error-correction codes:
    'multiple overlapping checks ensure that even if part of the memory
    degrades, the original can be reconstructed without corruption.'
    """
    n = len(verse.words)
    if n < 2:
        return {}
    pada_tokens   = n                                # one token per word
    krama_tokens  = 2 * (n - 1)                     # two tokens per pair
    jata_tokens   = 6 * (n - 1)                     # six tokens per pair
    ghana_tokens  = 14 * (n - 2) if n >= 3 else 0   # 7+7 per trigram step
    return {
        "pada":  pada_tokens  / n,
        "krama": krama_tokens / n,
        "jata":  jata_tokens  / n,
        "ghana": ghana_tokens / n,
    }


# ── Chandas (meter) as temporal chunking scaffold ─────────────────────────────

@dataclass
class Chandas:
    """
    Vedic metrical form. §4.3 (Rhythmic Meter)
    Fixed syllable counts create a 'temporal method-of-loci' — the rhythm
    itself acts as a retrieval cue, much like song melody aids lyric recall.
    """
    name: str
    lines: int       # number of padas (quarter-verses)
    syllables_per_line: int

    def total_syllables(self) -> int:
        return self.lines * self.syllables_per_line


GAYATRI    = Chandas("gayatri",   lines=3, syllables_per_line=8)   # 24 syllables
ANUSTUBH   = Chandas("anustubh",  lines=4, syllables_per_line=8)   # 32 syllables — most common
TRISTUBH   = Chandas("tristubh",  lines=4, syllables_per_line=11)  # 44 syllables
JAGATI     = Chandas("jagati",    lines=4, syllables_per_line=12)  # 48 syllables


# ── Cognitive-science mapping ─────────────────────────────────────────────────

@dataclass
class EncodingLayer:
    """
    One sensory/cognitive modality recruited during Vedic recitation. §5.1
    The paper argues the Vedic system encodes across four orthogonal layers,
    explaining its durability over millennia.
    """
    modality: str
    mechanism: str
    modern_analog: str


ENCODING_LAYERS: list[EncodingLayer] = [
    EncodingLayer(
        modality="auditory",
        mechanism="listening + recitation activates auditory cortex",
        modern_analog="phonological loop in Baddeley's working memory model",
    ),
    EncodingLayer(
        modality="kinesthetic",
        mechanism="breath, articulatory muscles, vocal-fold control → motor memory",
        modern_analog="procedural / implicit memory; muscle memory",
    ),
    EncodingLayer(
        modality="semantic",
        mechanism="mythopoeic meaning of hymns → associative networks",
        modern_analog="elaborative encoding / levels-of-processing (Craik & Lockhart 1972)",
    ),
    EncodingLayer(
        modality="rhythmic-metric",
        mechanism="chandas provides temporal structure as retrieval scaffold",
        modern_analog="temporal method-of-loci; song-lyric superiority effect",
    ),
]


# ── Decentralised redundancy (sakha system) ───────────────────────────────────

@dataclass
class Shakha:
    """
    A branch/recension of one Veda, maintained by a distinct lineage. §3.2
    Multiple shakhas of the same Veda diverge slightly in phonology but
    overlap enough that cross-checking detects corruption — a decentralised
    archival strategy with no single point of failure.
    """
    name: str
    veda: str
    region: str  # geographic distribution of the lineage

RIGVEDA_SHAKHAS: list[Shakha] = [
    Shakha("Sakala",      veda="Rigveda", region="northern India"),
    Shakha("Baskala",     veda="Rigveda", region="western India"),
    Shakha("Asvalayana",  veda="Rigveda", region="mixed"),
    Shakha("Sankhyana",   veda="Rigveda", region="Punjab"),
    Shakha("Mandukyana",  veda="Rigveda", region="eastern India"),
]

def cross_check_coverage(shakhas: list[Shakha]) -> float:
    """
    Fraction of lineages that must agree for a reading to be canonical.
    With N independent shakhas, a single corrupt lineage is outvoted.
    Analogy: majority-vote error correction over N replicas.
    """
    n = len(shakhas)
    if n == 0:
        return 0.0
    majority = (n // 2) + 1
    return majority / n


# ── Spaced overlearning model ─────────────────────────────────────────────────

@dataclass
class RecitationSession:
    """One daily practice session in the gurukul. §5.2"""
    day: int
    patha_used: str   # e.g. "pada", "krama", "jata", "ghana"
    verses_covered: int


def simulate_overlearning(total_days: int) -> list[RecitationSession]:
    """
    Simplified model of gurukul recitation schedule.
    Vedic pedagogy rotates patha modes — the paper frames this as 'interleaved
    practice', which cognitive science shows beats massed repetition. §5.2, §6.2
    """
    modes = ["pada", "krama", "jata", "ghana"]
    return [
        RecitationSession(
            day=d,
            patha_used=modes[d % len(modes)],
            verses_covered=10,
        )
        for d in range(1, total_days + 1)
    ]


# ── Peer verification (collaborative error correction) ────────────────────────

@dataclass
class PeerSession:
    """
    Group recitation + mutual correction. §4.6, §5.3
    One student recites; peers listen for deviations in accent (svara),
    phoneme articulation, or word order. Immediate feedback sharpens
    encoding — equivalent to the 'testing effect' in memory research.
    """
    reciter: str
    listeners: list[str]
    errors_caught: list[str] = field(default_factory=list)

    def error_rate(self) -> float:
        if not self.listeners:
            return 0.0
        return len(self.errors_caught) / len(self.listeners)


# ── Tests ─────────────────────────────────────────────────────────────────────

RV_1_1_1 = Verse(words=[
    Word(1, "agnim"),
    Word(2, "ile"),
    Word(3, "purohitam"),
    Word(4, "yajnasya"),
    Word(5, "devam"),
    Word(6, "rtvijam"),
    Word(7, "hotaram"),
    Word(8, "ratnadhatamam"),
])  # RV 1.1.1 — first verse of the Rigveda; used as running example in §4.2


def test_example_samhita_length() -> None:
    # Samhita-patha returns all words unmodified
    assert len(RV_1_1_1.samhita()) == 8


def test_example_pada_patha() -> None:
    pairs = pada_patha(RV_1_1_1)
    # Each element is a singleton tuple
    assert all(len(p) == 1 for p in pairs)
    assert len(pairs) == 8
    assert pairs[0][0].text == "agnim"


def test_example_krama_patha() -> None:
    pairs = krama_patha(RV_1_1_1)
    # Overlapping bigrams: n-1 pairs for n words
    assert len(pairs) == 7
    # Consecutive pairs share one word (the overlap)
    assert pairs[0][1].pos == pairs[1][0].pos


def test_example_jata_patha_pattern() -> None:
    chunks = jata_patha(RV_1_1_1)
    # Each chunk is a 6-element tuple: A-B-B-A-A-B
    assert len(chunks) == 7  # n-1 pivots
    a, b, b2, a2, a3, b3 = chunks[0]
    assert a.pos == a2.pos == a3.pos   # positions 1,4,5 are word A
    assert b.pos == b2.pos == b3.pos   # positions 2,3,6 are word B


def test_example_ghana_patha_pattern() -> None:
    chunks = ghana_patha(RV_1_1_1)
    # Two sub-chunks per trigram step, n-2 steps for 8-word verse
    assert len(chunks) == (8 - 2) * 2   # 12
    # First sub-chunk: A-B-B-A-A-B-C (7 elements)
    assert len(chunks[0]) == 7
    # Second sub-chunk: C-B-A-A-B-C (6 elements)
    assert len(chunks[1]) == 6


def test_example_redundancy_increases_with_complexity() -> None:
    rf = redundancy_factor(RV_1_1_1)
    assert rf["pada"] < rf["krama"] < rf["jata"] < rf["ghana"]


def test_example_chandas_syllables() -> None:
    assert GAYATRI.total_syllables()  == 24
    assert ANUSTUBH.total_syllables() == 32
    assert TRISTUBH.total_syllables() == 44
    assert JAGATI.total_syllables()   == 48


def test_example_shakha_majority_vote() -> None:
    coverage = cross_check_coverage(RIGVEDA_SHAKHAS)
    # With 5 shakhas, majority = 3; 3/5 = 0.6
    assert coverage == 3 / 5


def test_example_overlearning_rotation() -> None:
    sessions = simulate_overlearning(8)
    used_modes = {s.patha_used for s in sessions}
    # All four modes appear within one full cycle
    assert used_modes == {"pada", "krama", "jata", "ghana"}


def test_example_peer_session_error_rate() -> None:
    session = PeerSession(
        reciter="student_a",
        listeners=["student_b", "student_c", "student_d"],
        errors_caught=["svara_deviation_word3"],
    )
    assert abs(session.error_rate() - 1 / 3) < 1e-9


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: mala, sikha, rekha, dhvaja, danda, ratha vikritis — paper names all eight vikriti forms (§4.2) but only describes pada, krama, jata, ghana in detail; the other four have no formal definitions in the text
# uncovered: svara (pitch accent) system — udatta/anudatta/svarita distinctions are central to Siksa (§4.1) but require Sanskrit phonology machinery beyond stdlib+numpy
# uncovered: pranayama breath-recitation coupling — §4.4 describes breath synchronisation with mantra rhythm; modelling requires a time-series or signal representation not worth the complexity here
# uncovered: neuroplasticity metrics — §5.5 cites MRI studies on anterior cingulate and dorsolateral prefrontal cortex; no quantitative model in the paper, only qualitative references
# uncovered: AR/game-based technology integration — §6.5 proposes digital re-implementations but provides no formal specification to model
