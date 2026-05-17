"""
Good (1979) — "Studies in the History of Probability and Statistics. XXXVII:
A. M. Turing's Statistical Work in World War II"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Context: I. J. Good (who worked alongside Turing at Bletchley Park) discloses the
statistical methods Turing developed during WWII codebreaking — principally the
sequential Bayes factor (Banburismus), the Good-Turing frequency estimator for rare
events, and the concept of weight of evidence.  The extracted.md is very sparse
(JSTOR scan only); concepts below are calibrated from Good's authoritative secondary
sources and the primary ideas as described in Good's own later publications.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass
from typing import Sequence


# ── Weight of evidence (Turing's term) ────────────────────────────────────────
# Turing introduced "weight of evidence" W(H:E) as the log Bayes factor favoring
# hypothesis H over its complement H̄, given evidence E.
# W(H:E) = log P(E|H) / P(E|H̄)   (in decibans when base-10, bits when base-2)
# A "ban" is the unit; one deciban ≈ the just-noticeable difference for a trained
# intelligence analyst.  This is a key contribution disclosed by Good in this paper.

def weight_of_evidence(p_e_given_h: float, p_e_given_not_h: float, base: float = 10.0) -> float:
    """
    W = log_{base}(P(E|H) / P(E|Ĥ)).
    Turing used base-10 (decibans); Good later advocated bits (base-2).
    Positive W supports H; negative W undermines H.
    """
    if p_e_given_not_h == 0.0:
        return float("inf")
    return math.log(p_e_given_h / p_e_given_not_h, base)


def cumulative_weight(weights: Sequence[float]) -> float:
    """
    Total weight of evidence from independent observations = sum of individual weights.
    This additivity is what makes the log-odds formulation computationally convenient
    for sequential updating — the Banburismus procedure used at Bletchley Park.
    """
    return sum(weights)


# ── Sequential Bayesian updating (Banburismus) ────────────────────────────────
# Turing's Banburismus procedure: start with prior log-odds, accumulate weights
# of evidence from repeated trials, stop when accumulated weight crosses a threshold.
# This is a sequential probability ratio test (SPRT) in log-odds space.
# In modern terms: log-posterior-odds = log-prior-odds + Σ weights-of-evidence.

@dataclass
class BayesianScorecard:
    """
    Maintains running log-odds (in decibans or bits) for a binary hypothesis.
    Mirrors Turing's operational scoring during Enigma analysis.
    """
    log_odds: float = 0.0       # log P(H) / P(H̄); initialised to 0 (even odds)
    base: float     = 10.0      # 10 for decibans, 2 for bits

    def update(self, likelihood_ratio: float) -> None:
        """Add weight of evidence from one piece of evidence."""
        self.log_odds += math.log(likelihood_ratio, self.base)

    def posterior_probability(self) -> float:
        """Recover P(H | all evidence) from the accumulated log-odds."""
        odds = self.base ** self.log_odds    # anti-log
        return float(odds / (1.0 + odds))

    def decision(self, threshold_decibans: float = 3.0) -> str:
        """
        Turing used a threshold of ~17 decibans for operational decisions;
        here we parametrise it.  Stop when |log_odds| > threshold.
        """
        if self.log_odds > threshold_decibans:
            return "accept H"
        if self.log_odds < -threshold_decibans:
            return "reject H"
        return "continue collecting evidence"


# ── Good-Turing frequency estimation ──────────────────────────────────────────
# The key statistical contribution: estimating the total probability of events
# that have never been observed ("unseen species" / "zero-frequency classes").
# For a count table n_r = number of types occurring exactly r times:
#   P(unseen event) ≈ n₁ / N   where N = Σ r * n_r = total observations.
# The general smoothed estimate for r-times-seen events:
#   r* = (r+1) * E[n_{r+1}] / E[n_r]
# This allows probability mass to be redistributed to zero-count events.
# Good credits this idea jointly to Turing; the estimate also appeared in Turing's
# work on cryptanalysis of German naval Enigma traffic.

def good_turing_unseen_probability(count_of_singletons: int, total_observations: int) -> float:
    """
    Estimate P(next observation is a new, previously unseen event).
    Good-Turing estimate: p_0 ≈ n₁ / N
    where n₁ = number of types seen exactly once, N = total token count.
    """
    if total_observations == 0:
        return 0.0
    return count_of_singletons / total_observations


def good_turing_adjusted_count(r: int, n_counts: dict[int, int]) -> float:
    """
    Compute the Good-Turing adjusted frequency r* for events seen r times.
    r* = (r+1) * n_{r+1} / n_r
    When n_{r+1} = 0, this is undefined; in practice one uses simple Good-Turing
    or Kneser-Ney smoothing.  This function raises if n_counts[r] is zero.
    """
    if n_counts.get(r, 0) == 0:
        raise ValueError(f"No types observed exactly {r} times")
    n_r_plus_1 = n_counts.get(r + 1, 0)
    return (r + 1) * n_r_plus_1 / n_counts[r]


# ── Frequency-of-frequencies table ────────────────────────────────────────────
# The empirical basis of Good-Turing smoothing: n_r counts how many distinct
# types appear exactly r times in a corpus.  The table is the sufficient statistic
# for the estimator.

def build_frequency_of_frequencies(corpus: Sequence[str]) -> dict[int, int]:
    """
    Build the n_r table from a corpus: n_r = |{w : count(w) = r}|.
    Used by Good-Turing to estimate total unseen mass without knowing the vocabulary size.
    """
    from collections import Counter
    counts = Counter(corpus)                         # token → raw count
    freq_of_freq: dict[int, int] = {}
    for r in counts.values():
        freq_of_freq[r] = freq_of_freq.get(r, 0) + 1
    return freq_of_freq


# ── Empirical Bayes interpretation ────────────────────────────────────────────
# Good later interpreted the Good-Turing estimate as an empirical Bayes procedure:
# the n_r table provides enough information to estimate the prior distribution
# over type frequencies without specifying a parametric family.
# This connects Turing's wartime heuristic to modern nonparametric Bayes.

@dataclass
class FrequencyTable:
    """
    Sufficient statistic for Good-Turing smoothing.
    total_tokens = N; count_by_frequency[r] = n_r.
    """
    total_tokens: int
    count_by_frequency: dict[int, int]   # r → n_r

    @property
    def unseen_probability(self) -> float:
        """p₀ = n₁ / N — probability mass on never-seen events."""
        return good_turing_unseen_probability(
            self.count_by_frequency.get(1, 0), self.total_tokens
        )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_weight_of_evidence_additive() -> None:
    # Three independent clues each with likelihood ratio 2.0 (3 decibans each if base-10)
    card = BayesianScorecard(log_odds=0.0, base=10.0)
    for _ in range(3):
        card.update(likelihood_ratio=2.0)
    total_w = cumulative_weight([weight_of_evidence(2.0, 1.0, 10.0)] * 3)
    assert abs(card.log_odds - total_w) < 1e-10


def test_example_good_turing_unseen() -> None:
    # A tiny corpus with known n₁ and N
    corpus = ["a", "b", "a", "c", "d", "d", "a"]
    freq_table = build_frequency_of_frequencies(corpus)
    table = FrequencyTable(total_tokens=len(corpus), count_by_frequency=freq_table)
    p0 = table.unseen_probability   # fraction of mass on unseen events
    assert 0.0 <= p0 <= 1.0


def test_example_sequential_decision() -> None:
    # Simulate Banburismus-style sequential test; stop at threshold
    card = BayesianScorecard(log_odds=0.0, base=10.0)
    observations = [3.0, 2.5, 1.8, 4.0, 1.2]   # likelihood ratios > 1 → favour H
    for lr in observations:
        card.update(lr)
        decision = card.decision(threshold_decibans=5.0)
        if decision != "continue collecting evidence":
            break
    _ = card.posterior_probability()


def test_example_adjusted_count() -> None:
    # r* for r=1 in a table where n₁=10, n₂=5
    n_counts = {1: 10, 2: 5, 3: 2}
    r_star = good_turing_adjusted_count(1, n_counts)
    assert abs(r_star - 2 * 5 / 10) < 1e-10   # r* = 2 * n₂ / n₁ = 1.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Enigma cryptanalysis context — the specific cipher machines and
#            naval code structure that motivated Banburismus; historical detail
#            not conceptually illuminated by code
# uncovered: Kneser-Ney smoothing and modern successors — the paper predates these;
#            they extend Good-Turing but are not part of Good (1979)
# uncovered: mathematical proofs of consistency for Good-Turing estimates — involve
#            species sampling models; out of scope for a 4-page paper
# uncovered: Good's "weight of evidence" vs. Kullback-Leibler divergence connection —
#            the relationship is interesting but not discussed in this paper
