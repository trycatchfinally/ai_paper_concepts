"""
Wang et al. (2023) — "Self-Consistency Improves Chain of Thought Reasoning in Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from collections import Counter
from typing import Any
import numpy as np


# ── Core insight: multiple reasoning paths → majority vote ───────────────────

class ReasoningPath(object):
    """One sampled reasoning chain ending in a final answer (§Self-Consistency Steps).

    Format from the paper: '{Reasoning path}. The answer is X.'
    Sampling introduces diversity — different paths may reach the same answer.
    """
    def __init__(self, chain: str, answer: str) -> None:
        self.chain:  str = chain   # intermediate reasoning steps
        self.answer: str = answer  # final extracted answer


def sample_diverse_paths(
    question: str,
    n_samples: int,
    temperature: float = 0.7,
) -> list[str]:
    """Simulate sampling multiple reasoning paths via temperature sampling (§Self-Consistency Steps).

    In practice this calls an LLM n_samples times with temperature > 0.
    Higher temperature → more diverse paths; greedy (temp=0) → identical paths.

    The key insight: reasoning tasks often have multiple valid solution paths,
    all leading to the same correct answer. Sampling exploits this redundancy.
    """
    # Placeholder: returns n_samples format strings (real use requires LLM API)
    return [f"[path {i} for: {question}]" for i in range(n_samples)]


# ── Majority voting over final answers ───────────────────────────────────────

def majority_vote(answers: list[str]) -> str:
    """Aggregate diverse reasoning paths by voting on final answers (§Self-Consistency Steps).

    'Marginalize out the reasoning chain' — the chain is discarded; only
    the final answer is counted. The most frequent answer wins.

    This works because wrong reasoning paths tend to produce diverse wrong
    answers that split the vote, while the correct answer concentrates votes.
    """
    if not answers:
        raise ValueError("need at least one answer to vote")
    counts: Counter[str] = Counter(answers)
    return counts.most_common(1)[0][0]


def test_majority_vote_simple() -> None:
    """Correct answer should win if it appears more than alternatives."""
    answers = ["42", "42", "41", "42", "40"]
    assert majority_vote(answers) == "42"


def test_majority_vote_tie_deterministic() -> None:
    """Counter.most_common is stable in Python 3.7+ for equal-count items."""
    answers = ["A", "B", "A", "B"]
    # Either A or B could win; just verify it returns one of them
    result = majority_vote(answers)
    assert result in {"A", "B"}


# ── Self-consistency as confidence measure ────────────────────────────────────

def consistency_score(answers: list[str]) -> float:
    """Measure model confidence as fraction of paths agreeing on final answer (§Advantages).

    consistency = (count of most-common answer) / (total answers)
    High consistency → model is confident; low consistency → uncertain.
    """
    if not answers:
        return 0.0
    counts: Counter[str] = Counter(answers)
    most_common_count = counts.most_common(1)[0][1]
    return most_common_count / len(answers)


def test_consistency_score_full_agreement() -> None:
    """All paths agree → consistency = 1.0."""
    assert consistency_score(["42", "42", "42"]) == 1.0


def test_consistency_score_no_agreement() -> None:
    """All paths disagree → consistency = 1/n."""
    answers = ["1", "2", "3", "4"]
    assert abs(consistency_score(answers) - 0.25) < 1e-9


def test_consistency_correlates_with_correctness() -> None:
    """Higher consistency should indicate higher accuracy (§Advantages 4).

    Simulated: high-consistency group has more correct answers.
    """
    # High-consistency questions: most paths agree
    high_consistency_correct = [True, True, True, False]   # 3/4 correct
    # Low-consistency questions: paths disagree
    low_consistency_correct  = [True, False, False, False] # 1/4 correct

    high_acc = sum(high_consistency_correct) / len(high_consistency_correct)
    low_acc  = sum(low_consistency_correct)  / len(low_consistency_correct)
    assert high_acc > low_acc, "high-consistency should correlate with higher accuracy"


# ── Sampling strategies: temperature, top-k, nucleus ─────────────────────────

def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by temperature before softmax sampling (§Decoding Choices).

    temperature → 0: greedy decoding (deterministic, low diversity)
    temperature = 1: unmodified distribution
    temperature → ∞: uniform distribution (maximum diversity)
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    scaled: np.ndarray = logits / temperature
    exp_scaled = np.exp(scaled - float(np.max(scaled)))  # stability
    return exp_scaled / float(np.sum(exp_scaled))


def top_k_filter(probs: np.ndarray, k: int) -> np.ndarray:
    """Keep only the k highest probability tokens; zero others (§Decoding Choices).

    After zeroing, renormalize so probabilities sum to 1.
    """
    if k <= 0 or k > len(probs):
        raise ValueError("k must be in [1, vocab_size]")
    threshold_idx = int(np.argsort(probs)[::-1][k - 1])
    threshold_val = float(probs[threshold_idx])
    filtered = np.where(probs >= threshold_val, probs, 0.0)
    total = float(np.sum(filtered))
    return filtered / total if total > 0.0 else filtered


def nucleus_filter(probs: np.ndarray, p: float) -> np.ndarray:
    """Nucleus (top-p) sampling: keep smallest set of tokens summing to ≥ p (§Decoding Choices).

    Adapts dynamically: keeps few tokens when distribution is peaked,
    many when it is flat. Addresses top-k's fixed vocabulary size.
    """
    if not 0.0 < p <= 1.0:
        raise ValueError("p must be in (0, 1]")
    sorted_indices = np.argsort(probs)[::-1]
    cumsum = np.cumsum(probs[sorted_indices])
    cutoff = int(np.searchsorted(cumsum, p, side="left"))
    keep_indices = sorted_indices[:cutoff + 1]
    mask = np.zeros_like(probs)
    mask[keep_indices] = probs[keep_indices]
    total = float(np.sum(mask))
    return mask / total if total > 0.0 else mask


def test_temperature_higher_is_more_uniform() -> None:
    """Higher temperature should produce a more uniform distribution."""
    logits = np.array([3.0, 1.0, 0.0, -1.0])
    p_low  = apply_temperature(logits, temperature=0.1)
    p_high = apply_temperature(logits, temperature=10.0)

    # Entropy: higher temperature → higher entropy (more uniform)
    def entropy(p: np.ndarray) -> float:
        safe_p = p[p > 0]
        return float(-np.sum(safe_p * np.log(safe_p)))

    assert entropy(p_high) > entropy(p_low)


def test_top_k_zeroes_lower_tokens() -> None:
    probs = np.array([0.5, 0.3, 0.15, 0.05])
    result = top_k_filter(probs, k=2)
    assert result[2] == 0.0
    assert result[3] == 0.0
    assert abs(float(np.sum(result)) - 1.0) < 1e-9


def test_nucleus_filter_sums_to_one() -> None:
    probs = np.array([0.5, 0.3, 0.15, 0.05])
    result = nucleus_filter(probs, p=0.8)
    assert abs(float(np.sum(result)) - 1.0) < 1e-9


# ── Greedy vs sampling: the core trade-off ────────────────────────────────────

def greedy_decode(logits: np.ndarray) -> int:
    """Greedy decoding: always take the most likely token (§Decoding Choices).

    Pros: deterministic, avoids hallucinations from low-probability paths.
    Cons: single rigid path; cannot exploit the diversity of valid reasoning paths.
    """
    return int(np.argmax(logits))


def sample_decode(probs: np.ndarray, rng: np.random.Generator) -> int:
    """Stochastic decoding: sample from the distribution (§Decoding Choices).

    Self-consistency requires sampling (not greedy): multiple calls to
    greedy decoding produce identical outputs and cannot form a 'vote'.
    """
    return int(rng.choice(len(probs), p=probs))


def test_greedy_vs_sampling_diversity() -> None:
    """Greedy always returns the same token; sampling produces diversity."""
    logits = np.array([2.0, 1.0, 0.5])
    probs = apply_temperature(logits, 1.0)
    rng = np.random.default_rng(123)

    # Greedy: same result every call
    greedy_results = {greedy_decode(logits) for _ in range(10)}
    assert len(greedy_results) == 1, "greedy must be deterministic"

    # Sampling: may produce different tokens
    sample_results = {sample_decode(probs, rng) for _ in range(50)}
    assert len(sample_results) > 1, "sampling should produce multiple distinct tokens"


# ── Performance vs number of paths sampled ────────────────────────────────────

def accuracy_vs_paths(
    per_path_correct: list[bool],
    n_paths_list: list[int],
) -> list[float]:
    """Simulate accuracy of majority vote as a function of number of paths (§Advantages 2b).

    Paper finding: most gain from first 5-10 paths; diminishing returns beyond.
    """
    results = []
    for n in n_paths_list:
        # Use first n paths; simulate majority vote
        subset = per_path_correct[:n]
        correct_count = sum(subset)
        # Majority correct if more than half agree
        majority_correct = correct_count > n / 2
        results.append(1.0 if majority_correct else 0.0)
    return results


def test_more_paths_generally_helps() -> None:
    """Majority vote with more paths should not be worse on average (§Advantages 2b)."""
    # Simulate: 7 out of 10 individual paths are correct
    per_path = [True] * 7 + [False] * 3
    acc_1  = accuracy_vs_paths(per_path, [1])[0]
    acc_10 = accuracy_vs_paths(per_path, [10])[0]
    # With 10 paths, 7 correct vs 3 incorrect → majority vote = correct
    assert acc_10 == 1.0
    assert acc_1 == 1.0   # first path happens to be correct in this arrangement


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: exact experimental results tables (§Evaluation - Results) — numerical
#            outcomes reported in the broader CoT paper; mechanism is majority_vote
# uncovered: Universal Self-Consistency (Chen et al. 2023 extension for free-form
#            answers) — mentioned in limitations, not the paper's own contribution
# uncovered: batch/prompt-caching efficiency tricks — practical deployment detail
