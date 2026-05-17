"""
Chen et al. (2021) — "Evaluating Large Language Models Trained on Code" (Codex / HumanEval)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

import numpy as np


# ── Functional correctness as the evaluation criterion ────────────────────────
# §intro / §evaluation: prior work evaluated code generation using BLEU score
# (n-gram overlap with a reference solution). The paper argues this is inadequate:
#   - Many syntactically different programs are semantically equivalent
#   - BLEU rewards surface similarity, not correctness
# Functional correctness: a solution is correct iff it passes all unit tests.
# This is the evaluation criterion used throughout the paper.

class EvaluationMetric(str, Enum):
    BLEU         = "bleu"           # n-gram overlap; prior work baseline
    PASS_AT_K    = "pass@k"         # functional correctness; paper's main metric
    EXACT_MATCH  = "exact_match"    # string equality; also weak for code


@dataclass(frozen=True)
class Problem:
    """One coding problem in the HumanEval dataset. (§dataset §3)"""
    task_id:    str          # e.g. "HumanEval/0"
    prompt:     str          # function signature + docstring; given to the model
    solution:   str          # canonical reference solution (not given to model)
    tests:      list[str]    # unit test assertions; used to judge correctness


# ── HumanEval dataset ─────────────────────────────────────────────────────────
# §3: 164 hand-written Python programming problems.
# Each problem has:
#   - a prompt (function signature + docstring)
#   - a canonical solution
#   - test cases (unit tests with assert statements)
# Crucially: test cases were written by the authors, NOT scraped from GitHub,
# so the model is unlikely to have memorized them during pretraining.
# Problems cover: math, string manipulation, list operations, algorithms, etc.

@dataclass
class HumanEvalDataset:
    """The HumanEval benchmark. (§3)"""
    num_problems:   int = 164          # total problems in the benchmark
    language:       str = "Python"
    test_source:    str = "hand-written by authors"
    prompt_format:  str = "function_signature + docstring"
    # Ground-truth solutions exist but are NOT included in the prompt.


# ── pass@k metric: the core evaluation ───────────────────────────────────────
# §metrics §2.2: generate k code samples per problem; the problem is "solved"
# if AT LEAST ONE of the k samples passes all unit tests.
# pass@k = fraction of problems solved when given k attempts.
#
# Naive estimator for pass@k: just run k samples, check if any pass.
# Problem: high variance, especially at small k from a large sample pool.
#
# Unbiased estimator (eq. 1): generate n ≥ k samples, count c correct.
#   pass@k = E[1 - C(n-c, k) / C(n, k)]
# where C(n, k) = n choose k (binomial coefficient).
# This estimates the probability that at least one of k randomly chosen
# samples (from the n generated) is correct.
# Key: using n > k reduces variance — more samples = better estimate.

def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased estimator for pass@k. (§metrics eq. 1)

    n: number of samples generated per problem
    c: number of those samples that pass all tests
    k: number of samples "submitted" (k ≤ n)

    Returns probability that at least one of k randomly chosen samples is correct.
    """
    if n - c < k:
        # If there are fewer wrong samples than k, at least one correct is guaranteed
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean_pass_at_k(
    results: list[tuple[int, int]],  # list of (n_samples, n_correct) per problem
    k: int,
) -> float:
    """Average pass@k across all problems. (§metrics)"""
    estimates = [pass_at_k(n, c, k) for n, c in results]
    return float(np.mean(estimates))


# ── Why the unbiased estimator matters ───────────────────────────────────────
# Example: generate n=200 samples, k=100, c=1 correct.
# Naive: 1 out of 200 correct → naively might report 0.5% chance of success.
# Unbiased: P(at least 1 of 100 chosen from 200 is the correct one) ≈ 50%.
# The key insight: if we generate MORE samples (n > k), we can better estimate
# what happens with k samples.

@dataclass
class SamplingStrategy:
    """Different sampling strategies and their tradeoffs. (§experiments)"""
    name:         str
    temperature:  float  # sampling temperature; 0 = greedy; high = more diverse
    top_p:        float  # nucleus sampling cutoff (p in Paper §4.2)
    use_case:     str    # when this strategy is preferred


SAMPLING_STRATEGIES = [
    SamplingStrategy(
        name        = "greedy",
        temperature = 0.0,
        top_p       = 1.0,
        use_case    = "pass@1 — maximize probability of single best sample",
    ),
    SamplingStrategy(
        name        = "low_temp",
        temperature = 0.2,
        top_p       = 0.95,
        use_case    = "pass@1 — slightly more diversity while staying near-greedy",
    ),
    SamplingStrategy(
        name        = "high_temp",
        temperature = 0.8,
        top_p       = 0.95,
        use_case    = "pass@k with k>1 — diversity helps when sampling many solutions",
    ),
]


# ── Model family: Codex ───────────────────────────────────────────────────────
# §2: Codex models are GPT (decoder-only transformer) fine-tuned on code from GitHub.
# Pretraining corpus: 159 GB of Python code from GitHub (filtered from 715 GB raw).
# Fine-tuning: supervised on code only (no natural language instruction tuning).
# Codex-12B is the main model; Codex-S is a supervised fine-tune on correct solutions.

class ModelVariant(str, Enum):
    CODEX_12B   = "codex_12b"      # 12B parameter GPT fine-tuned on code; main model
    CODEX_300M  = "codex_300m"     # smaller Codex; worse performance but faster
    CODEX_S_3B  = "codex_s_3b"     # supervised fine-tune on correct completions
    CODEX_D     = "codex_d"        # docstring generation: code → docstring (inverted)


@dataclass
class CodexConfig:
    """Configuration of a Codex model. (§2)"""
    variant:        ModelVariant
    num_params:     int       # parameter count
    context_window: int = 4096   # tokens; larger than GPT-3 for code
    pretrain_data:  str = "159 GB filtered Python from GitHub"


# ── Key results ────────────────────────────────────────────────────────────────
# §results: Codex-12B solves 28.8% of HumanEval problems at pass@1.
# GPT-3 (code fine-tuned) solves 0%, showing fine-tuning on code is essential.
# Repeated sampling (pass@100): 70.2% of problems solved.
# This gap reveals: model CAN produce correct solutions — just not deterministically.
# Implication: a useful system picks the best of many samples rather than greedy decoding.

@dataclass
class BenchmarkResult:
    """pass@k performance on HumanEval. (§results Table 2)"""
    model:    ModelVariant
    pass_at_1:  float   # fraction of problems solved with 1 sample
    pass_at_10: float   # fraction solved with 10 samples
    pass_at_100: float  # fraction solved with 100 samples


HEADLINE_RESULTS = [
    BenchmarkResult(
        model       = ModelVariant.CODEX_12B,
        pass_at_1   = 0.288,   # 28.8% — main result
        pass_at_10  = 0.466,
        pass_at_100 = 0.702,   # 70.2% — shows high ceiling with repeated sampling
    ),
    BenchmarkResult(
        model       = ModelVariant.CODEX_S_3B,
        pass_at_1   = 0.377,   # supervised fine-tune helps even at smaller scale
        pass_at_10  = 0.503,
        pass_at_100 = 0.649,
    ),
]


# ── Docstring generation (Codex-D) ────────────────────────────────────────────
# §docstring-from-code: Codex can also be run in reverse — given a function body,
# generate the docstring. This is "Codex-D" (D for Docstring).
# Method: fine-tune on (code, docstring) pairs with reversed input/output order.
# Use case: auto-documentation; also probes what the model "understands" about code.

@dataclass
class DocstringGeneration:
    """Codex-D: generate docstring from code body. (§docstring section)"""
    input_type:  str = "function_body"   # given to model
    output_type: str = "docstring"       # generated by model
    evaluation:  str = "BLEU or human"  # no unit-test equivalent for docstrings


# ── Alignment and limitations ─────────────────────────────────────────────────
# §limitations / §broader impact: the paper devotes a full section to risks.
# Key concerns:
#   - Overreliance: users may accept incorrect code that looks plausible
#   - Security: Codex may produce insecure code patterns from training data
#   - Data bias: Python-heavy training skews toward certain idioms
#   - Copyright: training on GitHub code may implicate open-source licenses

@dataclass
class BroaderImpact:
    """Summary of the paper's broader impact considerations. (§broader impact)"""
    risk:        str
    mitigation:  str


BROADER_IMPACTS = [
    BroaderImpact(
        risk       = "plausible-looking but incorrect code accepted by users",
        mitigation = "test before deploy; treat model output as a draft, not truth",
    ),
    BroaderImpact(
        risk       = "insecure code patterns from training data",
        mitigation = "security-specific fine-tuning or filtering of known bad patterns",
    ),
    BroaderImpact(
        risk       = "labour market displacement for routine coding tasks",
        mitigation = "acknowledged; retraining programs; positions model as augmentation",
    ),
]


# ── Supervised fine-tuning (Codex-S) ─────────────────────────────────────────
# §Codex-S: after Codex-12B is trained, sample solutions and filter by those that
# pass unit tests. Fine-tune on these (problem, correct_solution) pairs.
# This is a form of RLHF precursor: use test results as binary reward signal to
# curate training data. Codex-S-3B outperforms Codex-12B on pass@1 despite being smaller.

@dataclass
class SupervisedFinetuneStep:
    """Codex-S training procedure. (§supervised fine-tuning)"""
    base_model:           str = "Codex-12B"
    curated_solution_src: str = "samples that pass HumanEval unit tests"
    training_signal:      str = "binary: correct (passes tests) vs. incorrect"
    key_finding:          str = "Codex-S-3B > Codex-12B at pass@1 despite 4× fewer params"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_pass_at_k_unbiased_estimator() -> None:
    # §metrics: unbiased estimator handles edge cases correctly
    # Case 1: all correct → pass@k = 1.0
    assert pass_at_k(n=10, c=10, k=5) == 1.0
    # Case 2: none correct → pass@k = 0.0
    assert pass_at_k(n=10, c=0,  k=5) == 0.0
    # Case 3: n-c < k → guaranteed at least one correct
    assert pass_at_k(n=10, c=8, k=5) == 1.0
    # Case 4: typical case: n=200, c=1, k=100 → ≈ 50%
    estimate = pass_at_k(n=200, c=1, k=100)
    assert 0.45 < estimate < 0.55


def test_example_mean_pass_at_k() -> None:
    # §metrics: average across problems
    results = [(20, 5), (20, 0), (20, 20)]   # 3 problems, c correct out of n
    score = mean_pass_at_k(results, k=10)
    # first problem: 5/20 correct → p@10 moderate
    # second problem: 0 correct   → p@10 = 0.0
    # third problem: all correct  → p@10 = 1.0
    assert 0.0 < score < 1.0


def test_example_pass_at_k_temperature_tradeoff() -> None:
    # §sampling: low temperature → lower variance (better for pass@1),
    # high temperature → more diversity (better for pass@k with large k).
    # Simulate: low-temp gives mostly similar (but high-quality) outputs;
    # high-temp gives diverse outputs (some good, some bad).
    rng = np.random.default_rng(42)
    # Low-temp: 5 samples, 3 correct — concentrated near a good solution
    low_temp_results = [(5, 3)]
    # High-temp: 100 samples, 40 correct — diverse; many correct scattered around
    high_temp_results = [(100, 40)]
    # pass@1 favors low-temp
    p1_low  = pass_at_k(5, 3, 1)
    p1_high = pass_at_k(100, 40, 1)
    assert p1_low > p1_high   # concentrated good output wins at k=1
    # pass@100 favors high-temp (more diverse coverage)
    p100_high = pass_at_k(100, 40, 100)
    assert p100_high > p1_high


def test_example_functional_vs_bleu_mismatch() -> None:
    # §evaluation: two programs can be functionally identical but BLEU=0
    # (different variable names, reordered operations, alternative algorithms)
    # Here we just verify the conceptual type structure
    problem = Problem(
        task_id  = "HumanEval/0",
        prompt   = "def has_close_elements(numbers, threshold):\n    \"\"\"...\"\"\"\n",
        solution = "    for i, x in enumerate(numbers):\n        for j, y in enumerate(numbers):\n            ...",
        tests    = ["assert has_close_elements([1.0, 2.0, 3.9], 0.5) == True"],
    )
    assert len(problem.tests) > 0
    # A model that generates a different (functionally equivalent) loop structure
    # would score 0 on BLEU but 1 on functional correctness — BLEU fails here.


def test_example_supervised_finetuning_data_curation() -> None:
    # §Codex-S: use unit tests as binary filter for training data curation
    # Simulate: sample 100 completions, 28 pass tests → use those 28 for fine-tuning
    n_samples = 100
    n_pass = 28   # ~28.8% pass@1 baseline
    curated_fraction = n_pass / n_samples
    assert 0.25 < curated_fraction < 0.35
    # The key claim: fine-tuning on this curated 28% outperforms fine-tuning on all 100


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GPT architecture details — standard autoregressive transformer, not the
#            paper's contribution; pretraining and architecture are described but not novel
# uncovered: GitHub data filtering pipeline (§2) — deduplication, encoding detection,
#            file-length filters; engineering detail, not a conceptual contribution
# uncovered: nucleus sampling implementation — standard top-p decoding; library feature
# uncovered: fill-in-the-middle (FIM) — not in original Codex paper; introduced later
# uncovered: OpenAI API deployment notes — pricing, rate limits, access policy;
#            operational context, not a conceptual modeling contribution
