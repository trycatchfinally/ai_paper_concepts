"""
Yadav, Joglekar, Rao, Vahia, Mahadevan & Adhikari (2009) —
"Statistical analysis of the Indus script using n-grams"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

# ── Corpus facts ───────────────────────────────────────────────────────────────

TOTAL_UNIQUE_SIGNS  = 417   # in Mahadevan's M77 concordance; §2 (corpus)
TOTAL_TEXTS_M77     = 2906  # texts recorded in M77; §2
TOTAL_LINES_M77     = 3573  # lines in M77; §2
MAX_TEXT_LENGTH     = 14    # maximum signs in a single line of text; §2

# EBUDS = Extended Basic Unique Data Set; §2
# Constructed from M77 by removing: damaged/illegible/multi-line texts, duplicates.
EBUDS_TEXT_COUNT    = 1548  # texts remaining after pruning; §2
EBUDS_SIGN_COUNT    = 377   # 417 - 40 signs that never appear in EBUDS; §2

START_TOKEN  = "<s>"    # beginning-of-text token; §3 (n-gram analysis)
END_TOKEN    = "</s>"   # end-of-text token; §3


# ── Sign frequency and Zipf-Mandelbrot ────────────────────────────────────────

@dataclass
class SignFrequency:
    """
    Frequency distribution of individual signs in EBUDS; §2.
    Sign 342 (fish-like glyph) is the single most frequent sign, accounting for
    ~10% of the corpus. ~69 signs account for 80% of all occurrences.
    """
    sign_id:    int       # M77 serial number
    count:      int       # occurrences in EBUDS
    rank:       int       # 1 = most frequent

MOST_FREQUENT_SIGNS: list[SignFrequency] = [
    SignFrequency(342, 0, 1),   # ~10% of EBUDS; §2 (counts withheld — relative info only)
    SignFrequency(99,  0, 2),
    SignFrequency(267, 0, 3),
    SignFrequency(59,  0, 4),
]


def zipf_mandelbrot_log_freq(rank: int, a: float, b: float, c: float) -> float:
    """
    log f_r = a - b * log(r + c)
    Fitted to EBUDS: a=15.39, b=2.59, c=44.47; §2 (Zipf-Mandelbrot subsection).
    Compare English (Brown Corpus): a=12.43, b=1.15, c=100.
    Fit quality indicates the Indus sign distribution resembles word frequency in
    natural language (though this does not establish linguistic status).
    """
    return a - b * math.log(rank + c)

EBUDS_ZM_PARAMS = (15.39, 2.59, 44.47)   # a, b, c fitted for EBUDS; §2
ENGLISH_ZM_PARAMS = (12.43, 1.15, 100.0) # Brown Corpus reference; §2


# ── Text-beginner and text-ender asymmetry ────────────────────────────────────

@dataclass
class DirectionalityStats:
    """
    §2 (cumulative distribution): asymmetry between text beginners and text enders
    is evidence of directionality in the sign system.
    Only 23 text-ender signs account for 80% of all text enders,
    but 82 text-beginner signs are needed to account for the same share.
    """
    signs_for_80pct_enders:   int = 23   # highly concentrated; §2
    signs_for_80pct_beginners: int = 82  # more diffuse; §2
    directionality_implied:   bool = True


# ── Bernoulli scheme baseline ─────────────────────────────────────────────────

@dataclass
class BernoulliScheme:
    """
    Null model: each sign is drawn independently from its unigram distribution.
    P(S_N) = P(s1)*P(s2)*…*P(sN); §2 (probability of sequences).
    This is a first-order Markov chain with no memory — equivalent to repeated
    die-throwing with 417 outcomes. The paper shows this model is *inadequate*
    for the Indus corpus: real sign order shows significant correlations.
    """
    vocab_size: int = 417


def bernoulli_text_probability(unigram_probs: list[float]) -> float:
    """
    Joint probability of a text under the Bernoulli (independent) assumption.
    Product of individual sign probabilities; §2 eq. (3).
    """
    result = 1.0
    for p in unigram_probs:
        result *= p
    return result


# ── n-gram model ──────────────────────────────────────────────────────────────

@dataclass
class NgramModel:
    """
    n-gram as an (n-1)th-order Markov chain over sign vocabulary; §3.
    P(s_N | s_1…s_{N-1}) ≈ P(s_N | s_{N-1}…s_{N-n+1})  [Markov assumption].
    Bigrams (n=2) capture the bulk of structure; trigrams add modest improvement;
    quadrigrams and above saturate; §3, Table (Perplexity).
    """
    n:    int          # order: 2 = bigram, 3 = trigram, etc.
    smoothing: str = "Witten-Bell"  # handles unseen n-grams; §3
    backoff:   str = "Katz"         # falls back to (n-1)-gram for unseen n-grams; §3

OPTIMAL_ORDER = 2   # bigram is optimal for EBUDS; perplexity saturates at n=4; §3


# ── Witten-Bell smoothing ──────────────────────────────────────────────────────

def witten_bell_adjusted_prob(
    count_ab: int,
    count_a: int,
    types_after_a: int,
    vocab_size: int,
) -> float:
    """
    Witten-Bell smoothing redistributes probability mass from seen bigrams to
    unseen ones, ensuring an ergodic Markov chain (every state reachable); §3.
    count_ab: how often sign b follows sign a
    count_a:  total occurrences of sign a
    types_after_a: number of distinct signs that follow a at least once
    Exact formula from Chen & Goodman; §3 references Witten-Bell.
    This simplified form is illustrative; the paper uses the SRILM toolkit.
    """
    if count_a == 0:
        return 1.0 / vocab_size
    denom = count_a + types_after_a
    if count_ab > 0:
        return count_ab / denom
    else:
        return types_after_a / (denom * (vocab_size - types_after_a))


# ── Perplexity ────────────────────────────────────────────────────────────────

class PerplexityRow(NamedTuple):
    n:           int
    perplexity:  float
    cross_entropy: float   # H_n(Q, P) in bits; §3 Table

# Perplexity table from §3 Table (Perplexity):
PERPLEXITY_TABLE: list[PerplexityRow] = [
    PerplexityRow(1, 68.82, 6.10),
    PerplexityRow(2, 26.69, 4.74),
    PerplexityRow(3, 26.09, 4.71),
    PerplexityRow(4, 25.26, 4.66),
    PerplexityRow(5, 25.26, 4.66),
]


# ── Information-theoretic measures ────────────────────────────────────────────

@dataclass
class EntropyStats:
    """
    From §3 Table (Entropy): EBUDS corpus entropy is intermediate between a fully
    random sequence and a fully deterministic one, consistent with a formal language.
    Mutual information > 0 confirms correlations between consecutive signs.
    """
    random_entropy:  float = 8.7039  # bits; log2(417) for equiprobable signs
    ebuds_entropy:   float = 6.6811  # bits; lower because signs are not equiprobable
    random_mi:       float = 0.0     # no correlations by definition
    ebuds_mi:        float = 2.236   # bits; non-zero indicates structure/correlations


# ── Log-likelihood significance test ──────────────────────────────────────────

class SignPair(NamedTuple):
    sign_a:     int
    sign_b:     int
    frequency:  int
    ll_value:   float   # log-likelihood measure of association; §3

# Top significant sign pairs (Table: Significance), selected:
TOP_SIGNIFICANT_PAIRS: list[SignPair] = [
    SignPair(267, 99,  168, 792.40),
    SignPair(336, 89,   75, 522.03),
    SignPair(342,  1,   48, 286.46),
    SignPair( 51, 130,  27, 252.02),
    SignPair(342, 176,  59, 210.24),
]
# Note: most frequent ≠ most significant; §3 Table (Significance)


# ── Missing sign prediction ────────────────────────────────────────────────────

def predict_missing_sign(
    context_sign: int,
    bigram_probs: dict[tuple[int, int], float],
    vocab: list[int],
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """
    §4: The bigram model ranks candidate replacements for damaged/illegible signs.
    Returns the top_k signs most likely to follow context_sign, ranked by P(b|a).
    """
    candidates = [
        (b, bigram_probs.get((context_sign, b), 0.0))
        for b in vocab
    ]
    return sorted(candidates, key=lambda x: x[1], reverse=True)[:top_k]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_zipf_mandelbrot_decreases_with_rank() -> None:
    # log frequency should decrease as rank increases
    a, b, c = EBUDS_ZM_PARAMS
    f1 = zipf_mandelbrot_log_freq(1,  a, b, c)
    f10 = zipf_mandelbrot_log_freq(10, a, b, c)
    assert f1 > f10


def test_example_directionality_asymmetry() -> None:
    stats = DirectionalityStats()
    assert stats.signs_for_80pct_enders < stats.signs_for_80pct_beginners


def test_example_perplexity_saturates() -> None:
    # perplexity should not improve from n=4 to n=5
    p4 = PERPLEXITY_TABLE[3].perplexity
    p5 = PERPLEXITY_TABLE[4].perplexity
    assert p4 == p5


def test_example_mutual_information_positive() -> None:
    stats = EntropyStats()
    assert stats.ebuds_mi > 0
    assert stats.ebuds_entropy < stats.random_entropy


def test_example_bernoulli_product() -> None:
    # independent signs: P(ABC) = P(A)*P(B)*P(C)
    probs = [0.1, 0.05, 0.02]
    result = bernoulli_text_probability(probs)
    assert abs(result - 0.1 * 0.05 * 0.02) < 1e-12


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Katz backoff algorithm internals — smoothing implementation detail;
#            the dataclass notes its use; §3
# uncovered: cross-validation split and evaluation procedure — standard ML pipeline;
#            not the paper's conceptual contribution
# uncovered: full bigram probability matrix (417×417) — the SignPair and predict_missing_sign
#            structures capture the concept; the matrix itself is data, not idea
# uncovered: generated text examples (Table: Generated Texts) — illustrative output;
#            the bigram generation concept is implicit in the NgramModel dataclass
# uncovered: SRILM / NSP toolkit invocation — implementation tool, not a concept; §3
