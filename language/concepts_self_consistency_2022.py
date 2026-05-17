"""
Wang et al. (2022) — "Self-Consistency Improves Chain of Thought Reasoning in Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from collections import Counter


# ── Core Insight ──────────────────────────────────────────────────────────────
# §2: complex reasoning problems typically admit multiple distinct reasoning paths
# that all converge on the same unique correct answer. Incorrect paths are
# individually less likely to coincide on a single wrong answer.
# Self-consistency exploits this by aggregating across diverse sampled paths.


# ── Reasoning Path ────────────────────────────────────────────────────────────
# §2: a reasoning path is a sequence of natural-language reasoning steps (r_i)
# followed by a final answer (a_i). Paper notation: (r_i, a_i) pair.

@dataclass
class ReasoningPath:
    steps:        list[str]   # chain-of-thought sentences; r_i in paper notation
    final_answer: str         # parsed final answer token; a_i in paper notation
    log_prob:     float       # model's unnormalized joint log probability of the full output


# ── Decoding Strategies Compared ─────────────────────────────────────────────
# §2 / Table 1: four aggregation strategies evaluated.
# The paper shows "unweighted majority vote" is nearly as good as weighted methods
# because the model's normalized probabilities are nearly uniform across outputs.

def greedy_decode_answer(paths: list[ReasoningPath]) -> str:
    """
    Baseline: take the single highest-probability path (§1 / §2).
    paper: standard CoT uses greedy decoding.
    """
    return max(paths, key=lambda p: p.log_prob).final_answer


def majority_vote(paths: list[ReasoningPath]) -> str:
    """
    Self-consistency decoding: unweighted majority vote over final answers (§2).
    Paper Table 1: unweighted sum ≈ normalized weighted sum in accuracy.
    Notation: argmax_a sum_{i=1}^{m} [a_i == a]
    """
    counts: Counter[str] = Counter(p.final_answer for p in paths)
    return counts.most_common(1)[0][0]


def normalized_weighted_vote(paths: list[ReasoningPath]) -> str:
    """
    §2: weight each answer by the normalized conditional probability of its path.
    P_norm(r_i, a_i | prompt) = exp(log_prob) / len(tokens) — length normalization.
    In practice this performs similarly to majority vote (Table 1).
    """
    import math
    scores: dict[str, float] = {}
    for p in paths:
        # length normalization approximated by dividing by number of steps
        n_tokens = max(len(p.steps) + 1, 1)
        weight   = math.exp(p.log_prob / n_tokens)
        scores[p.final_answer] = scores.get(p.final_answer, 0.0) + weight
    return max(scores, key=lambda a: scores[a])


# ── Sample-and-Marginalize Procedure ─────────────────────────────────────────
# §2 (the method, 3 steps):
# Step 1: prompt LM with CoT exemplars.
# Step 2: sample m diverse reasoning paths (not greedy; use temperature/top-k/nucleus).
# Step 3: marginalize out paths; take majority vote over final answers.

@dataclass
class SamplingConfig:
    temperature:  float        # §3.1: PaLM uses T=0.7; LaMDA/UL2 use T=0.5
    top_k:        int | None   # §3.1: k=40 for most models; None for GPT-3
    n_samples:    int          # m in paper; typically 40 for main experiments


def self_consistency_decode(
    sampled_paths:  list[ReasoningPath],
    config:         SamplingConfig,
    use_weighted:   bool = False,
) -> str:
    """
    §2: the complete self-consistency decoding procedure.
    By default uses majority vote (unweighted), which matches paper's main results.
    """
    if use_weighted:
        return normalized_weighted_vote(sampled_paths)
    return majority_vote(sampled_paths)


# ── Answer Parser ─────────────────────────────────────────────────────────────
# §2 footnote 1: parser is task-dependent.
# Arithmetic: parse first numeric token after "The answer is".
# Commonsense: parse full string after "The answer is".
# Most outputs follow "{reasoning}. The answer is X." format.

def parse_arithmetic_answer(generation: str, marker: str = "the answer is") -> str | None:
    """Extract a numeric answer from an arithmetic reasoning chain (§2 footnote 1)."""
    lower = generation.lower()
    idx   = lower.rfind(marker)
    if idx == -1:
        return None
    tail = generation[idx + len(marker):].strip()
    # grab first token that looks numeric
    for token in tail.split():
        cleaned = token.strip(".,!?$")
        if cleaned.lstrip("-").replace(".", "", 1).isdigit():
            return cleaned
    return None


def parse_commonsense_answer(generation: str, marker: str = "the answer is") -> str | None:
    """Extract a free-string answer from a commonsense reasoning chain (§2 footnote 1)."""
    lower = generation.lower()
    idx   = lower.rfind(marker)
    if idx == -1:
        return None
    return generation[idx + len(marker):].strip().split(".")[0].strip()


# ── CoT Exemplar Format ───────────────────────────────────────────────────────
# §3.1: same 8 manually written exemplars as Wei et al. (2022) are used for
# arithmetic tasks; 4-7 exemplars per commonsense task.

@dataclass
class CoTExemplar:
    question:       str
    chain_of_thought: list[str]   # intermediate sentences
    final_answer:   str


def build_cot_prompt(exemplars: list[CoTExemplar], question: str) -> str:
    """
    Build a few-shot CoT prompt following the paper's format (§3.1).
    Output: concatenated Q/A pairs with chain of thought, then the new question.
    """
    lines: list[str] = []
    for ex in exemplars:
        lines.append(f"Q: {ex.question}")
        cot = " ".join(ex.chain_of_thought)
        lines.append(f"A: {cot} The answer is {ex.final_answer}.")
    lines.append(f"Q: {question}")
    lines.append("A:")
    return "\n\n".join(lines)


# ── Key Empirical Results ──────────────────────────────────────────────────────
# §3: self-consistency boosts CoT performance across all models and benchmarks.
# GSM8K: +17.9% with PaLM 540B; SVAMP: +11.0%; AQuA: +12.2%; StrategyQA: +6.4%

ABSOLUTE_GAINS: dict[str, float] = {
    "GSM8K":       17.9,   # §3.2
    "SVAMP":       11.0,   # §3.2
    "AQuA":        12.2,   # §3.2
    "StrategyQA":   6.4,   # §3.3
    "ARC_challenge": 3.9,  # §3.3
}


# ── Robustness Properties ─────────────────────────────────────────────────────
# §3.5 (ablation): self-consistency is robust to:
# - imperfect prompts (poorly written exemplars)
# - sampling strategy (temperature / top-k / nucleus)
# - number of sampled paths (performance improves and then plateaus with m)
# §3.6: self-consistency works even when CoT hurts standard prompting performance
#        (it can recover from CoT's occasional negative effect on easier tasks).

def accuracy_improves_with_samples(
    accuracies_by_m: list[float],   # accuracy at m=1,2,...,n samples
) -> bool:
    """
    §3.5: self-consistency accuracy should increase then plateau as m grows.
    Returns True if accuracy is non-decreasing overall.
    """
    if len(accuracies_by_m) < 2:
        return True
    return all(
        accuracies_by_m[i + 1] >= accuracies_by_m[i] - 0.01   # small tolerance for noise
        for i in range(len(accuracies_by_m) - 1)
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_majority_vote() -> None:
    # §2: three paths; two converge on 18, one produces 26
    paths = [
        ReasoningPath(["she has 16-3=13 left", "13-4=9", "9*2=18"], "18", -1.2),
        ReasoningPath(["she sells 16-4-3=9", "9*2=18"],             "18", -1.4),
        ReasoningPath(["she sells remainder for 2*9=26"],            "26", -1.8),
    ]
    answer = majority_vote(paths)
    assert answer == "18"   # correct answer wins by 2 votes


def test_example_greedy_vs_consistency() -> None:
    # §2: greedy takes the single highest-prob path; consistency takes majority
    paths = [
        ReasoningPath(["wrong logic A"],    "wrong", -0.5),   # highest prob; greedy picks this
        ReasoningPath(["correct logic B"],  "right", -1.2),
        ReasoningPath(["correct logic C"],  "right", -1.4),
    ]
    greedy  = greedy_decode_answer(paths)
    consist = majority_vote(paths)
    assert greedy  == "wrong"
    assert consist == "right"   # majority wins despite lower individual probability


def test_example_answer_parsing() -> None:
    # §2 footnote 1: arithmetic and commonsense parsers
    arithmetic = "She has 9 * 2 = $18 total. The answer is 18."
    common     = "The dog is friendly. The answer is friendly"
    assert parse_arithmetic_answer(arithmetic) == "18"
    assert parse_commonsense_answer(common)    == "friendly"


def test_example_prompt_construction() -> None:
    # §3.1: build a 2-exemplar CoT prompt for an arithmetic task
    exs = [
        CoTExemplar(
            question        = "3 + 2 = ?",
            chain_of_thought = ["Start with 3.", "Add 2 to get 5."],
            final_answer    = "5",
        ),
    ]
    prompt = build_cot_prompt(exs, question="7 + 8 = ?")
    assert "The answer is 5." in prompt
    assert "7 + 8 = ?" in prompt


def test_example_sample_count_robustness() -> None:
    # §3.5: accuracy should be non-decreasing as m grows (with some noise)
    accuracies = [0.60, 0.68, 0.72, 0.75, 0.76, 0.76]   # saturates
    assert accuracy_improves_with_samples(accuracies)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: beam search and ensemble comparisons (§3.5) — compared as baselines
#            to show self-consistency outperforms them; the comparison is empirical
# uncovered: per-model prompt details (§3.1 + Appendix A.3) — specific prompt text
#            for each of 4 models and many tasks; data, not code
# uncovered: UL2-20B encoder-decoder specifics — architecture detail of one model;
#            self-consistency is model-agnostic
# uncovered: extension to open-ended generation (§2 last paragraph) — paper notes
#            consistency could be defined for non-fixed-answer tasks if a metric exists;
#            this is left as future work and there is no concrete algorithm to model
