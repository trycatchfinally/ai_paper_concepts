"""
Li et al. (2022) — "Competition-Level Code Generation with AlphaCode"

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


# ── Problem setup: competitive programming ────────────────────────────────────
# §problem: competitive programming requires three skills that distinguish it
# from simple code generation (e.g. HumanEval):
#   (1) Understanding long, complex natural language problem descriptions
#   (2) Reasoning about novel algorithms and data structures
#   (3) Implementing efficient code that satisfies hidden time/memory constraints
# Evaluation: hidden test cases; competitors get only example tests and binary pass/fail.
# AlphaCode targets this harder setting; prior work solved 1-5% of such problems.

@dataclass(frozen=True)
class CompetitiveProblem:
    """One competitive programming problem. (§problem setup)"""
    problem_id:       str          # e.g. Codeforces problem ID
    description:      str          # natural language; includes background + I/O format
    example_tests:    list[str]    # public test cases in the problem statement
    hidden_tests:     list[str]    # not given to model; used to judge final submission
    difficulty_rating: int         # Codeforces problem rating (800–3500)
    tags:             list[str]    # algorithm tags e.g. ["greedy", "dp"]; hidden at test time


# ── n@k metric: the main evaluation criterion ─────────────────────────────────
# §evaluation: AlphaCode uses n@k ("n submissions from k samples").
# Generate k samples per problem; submit at most n ≤ k to hidden tests.
# Problem is solved if any submitted solution passes all hidden tests.
# The n ≤ k constraint models real competition limits (penalties for wrong submissions).
#
# Key relationship:
#   pass@k = k@k (all k samples submitted; upper bound)
#   10@k   = 10 submissions from k samples; models competition constraints
#
# AlphaCode reports 10@k as the primary metric:
#   10@1000 solves 34.2% of CodeContests held-out problems
#   Compared to prior work: ~1-5% solve rates on existing (noisier) datasets.

def n_at_k(
    solve_flags: list[bool],  # solve_flags[i] = True if sample i passes hidden tests
    n:           int,         # max submissions allowed
    k:           int,         # total samples generated
) -> float:
    """
    Compute n@k for one problem given oracle solve flags. (§evaluation)

    Returns 1.0 if at least one of the n best (selected) samples is correct,
    0.0 otherwise. In practice, selection is based on example tests + clustering,
    not on hidden test outcomes (that would be cheating).
    """
    # In practice, you don't know which samples are correct — you must select.
    # Here we assume oracle selection for conceptual illustration only.
    assert n <= k
    return 1.0 if any(solve_flags[:n]) else 0.0


def mean_n_at_k_bootstrapped(
    per_problem_samples: list[list[bool]],  # outer: problems; inner: K samples (K ≫ k)
    n: int,
    k: int,
    num_bootstrap: int = 100,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Bootstrap estimate of n@k over many problems. (§evaluation + Appendix eval metrics)

    Generates K ≫ k samples per problem; repeatedly subsamples k to estimate expectation.
    This reduces variance compared to a single k-sample run — important because
    validation/test sets are small and single-run variance is high.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    problem_scores = []
    for flags in per_problem_samples:
        K = len(flags)
        assert k <= K
        trial_results = []
        for _ in range(num_bootstrap):
            chosen_indices = rng.choice(K, size=k, replace=False)
            chosen_flags   = [flags[i] for i in chosen_indices]
            trial_results.append(n_at_k(chosen_flags, n=n, k=k))
        problem_scores.append(float(np.mean(trial_results)))
    return float(np.mean(problem_scores))


# ── Model architecture: encoder-decoder transformer ───────────────────────────
# §architecture: unlike Codex (decoder-only GPT), AlphaCode uses encoder-decoder.
# Motivation:
#   - Bidirectional encoder: tokens at start of description attend to end (and vice versa)
#   - Asymmetric: encoder context = 1536 tokens, decoder context = 768 tokens
#     (problem descriptions are ~2× longer than their solutions on average)
#   - Shallow encoder + deep decoder: efficient training without hurting solve rate
# Multi-query attention (Shazeer 2019): full query heads but shared key-value heads per
# shard → large batch sizes, faster sampling (sampling is the main bottleneck).

@dataclass
class AlphaCodeArchitecture:
    """Encoder-decoder transformer hyperparameters. (§architecture Table)"""
    name:              str    # "1B", "3B", "9B", "41B"
    n_params:          int    # total parameter count
    d_model:           int    # hidden dimension
    encoder_layers:    int    # number of transformer blocks in encoder (shallow)
    decoder_layers:    int    # number of transformer blocks in decoder (deep)
    encoder_ctx:       int = 1536   # max tokens for problem description
    decoder_ctx:       int = 768    # max tokens for solution
    vocab_size:        int = 8000   # SentencePiece tokenizer vocabulary


ALPHACODE_ARCHITECTURES = [
    AlphaCodeArchitecture("1B",  n_params=1_000_000_000,  d_model=1536,  encoder_layers=8,  decoder_layers=56),
    AlphaCodeArchitecture("9B",  n_params=9_000_000_000,  d_model=4096,  encoder_layers=8,  decoder_layers=56),
    AlphaCodeArchitecture("41B", n_params=41_000_000_000, d_model=6144,  encoder_layers=8,  decoder_layers=64),
]


# ── Training pipeline: pre-train then fine-tune ───────────────────────────────
# §training: two-stage training:
# Stage 1 — Pre-train on GitHub code (715 GB, 12 languages):
#   - Decoder: standard next-token prediction (cross-entropy)
#   - Encoder: masked language modeling (BERT-style; essential for encoder representations)
#   - Data split: pivot files at random position; content before pivot → encoder input;
#     content after pivot → decoder target
# Stage 2 — Fine-tune on CodeContests dataset:
#   - Encoder input: natural language problem description
#   - Decoder target: solution code (C++, Python, or Java)
#   - Additional objectives: GOLD, value conditioning, tempering, metadata conditioning

class TrainingObjective(str, Enum):
    NEXT_TOKEN_PREDICTION  = "ntp"    # standard LM loss; applied to decoder
    MASKED_LANGUAGE_MODEL  = "mlm"    # BERT-style; applied to encoder (essential)
    GOLD                   = "gold"   # generation-optimized learning from demonstrations
    VALUE_CONDITIONING     = "vc"     # predict whether a sample will be correct


@dataclass
class FinetuningExtension:
    """Fine-tuning modifications beyond standard next-token prediction. (§fine-tuning)"""
    name:        str
    description: str
    benefit:     str


FINETUNING_EXTENSIONS = [
    FinetuningExtension(
        name        = "GOLD",
        description = "generation-optimized learning from demonstrations with tempering",
        benefit     = "improves performance in the small-data competitive programming domain",
    ),
    FinetuningExtension(
        name        = "value_conditioning_and_prediction",
        description = "condition decoder on whether the sample is expected to be correct",
        benefit     = "guides generation toward correct solutions; also used in filtering",
    ),
    FinetuningExtension(
        name        = "metadata_conditioning",
        description = "condition on problem difficulty rating and algorithm tags at train time",
        benefit     = "allows controllable sampling; tags are hidden at test time",
    ),
]


# ── Dataset: CodeContests ─────────────────────────────────────────────────────
# §dataset: CodeContests — a new dataset released with the paper.
# Sources: Codeforces (primary), Description2Code, CodeNet.
# Strict temporal split:
#   - Train: all data published before 2021-07-14 (GitHub snapshot date)
#   - Validation: Codeforces problems from 2021-07-15 to 2021-09-20
#   - Test: Codeforces problems after 2021-09-21
# False positive problem: existing datasets (APPS, HumanEval) have 30-60% FP rates
# because test cases are sparse. CodeContests reduces this to 4% by:
#   (a) using all hidden Codeforces tests (not just example tests)
#   (b) generating additional test cases by mutating existing inputs and cross-validating
#       with 30 correct solutions

@dataclass
class CodeContestsDataset:
    """The CodeContests dataset. (§dataset)"""
    n_train_problems:    int
    n_val_problems:      int
    n_test_problems:     int
    false_positive_rate: float   # fraction of "passing" solutions that are actually wrong
    temporal_split:      bool    # True — train strictly predates val/test
    languages:           list[str]


CODECONTESTS = CodeContestsDataset(
    n_train_problems    = 13328,   # approximate; mostly Codeforces
    n_val_problems      = 117,
    n_test_problems     = 165,
    false_positive_rate = 0.04,   # 4% after generated test augmentation
    temporal_split      = True,
    languages           = ["C++", "Python", "Java"],
)


# ── False positive mitigation: generated tests ────────────────────────────────
# §dataset §false-positives: prior datasets have 30-60% FP rates — a sample passes
# all available tests but is semantically wrong. This undermines metrics.
# Mitigation:
#   1. Use ALL hidden Codeforces test cases (not just example tests in the statement)
#   2. Generate synthetic tests by mutating real inputs:
#      - bit-flip binary inputs, ±1 integer values, swap/change characters in strings
#   3. Validate synthetic tests with 30 known-correct solutions (all must agree on output)
#   4. Filter problems with < 5 hidden/generated tests or < 2 distinct output values
# Result: 62% FP rate (raw) → 4% FP rate (final).

@dataclass
class SyntheticTestGenMethod:
    """Approach to synthetic test case generation. (§dataset §false-positives)"""
    mutation_type:   str    # "bit_flip", "integer_perturb", "char_swap"
    validation:      str    # "30 correct human solutions must agree on output"
    budget_per_prob: str    # "200 tests or 10 CPU hours, whichever comes first"


TEST_GENERATION_METHODS = [
    SyntheticTestGenMethod("bit_flip",       "30 correct solutions",  "200 tests / 10 CPU hours"),
    SyntheticTestGenMethod("integer_perturb","30 correct solutions",  "200 tests / 10 CPU hours"),
    SyntheticTestGenMethod("char_swap",      "30 correct solutions",  "200 tests / 10 CPU hours"),
]


# ── Sampling and filtering pipeline ──────────────────────────────────────────
# §approach: three-step pipeline for each problem at test time:
#   Step 1 — Large-scale sampling: generate K ≫ 10 samples (up to 1M in ablations)
#   Step 2 — Filter: keep only samples that pass the example tests in the problem
#             (the public input/output pairs). This alone eliminates most wrong samples.
#   Step 3 — Cluster: cluster surviving samples by behavior on example tests, then
#             pick one representative from each cluster → at most 10 final submissions.
# The clustering step prevents submitting many similar wrong solutions; ensures diversity
# among the n submissions actually evaluated on hidden tests.

@dataclass
class SamplingPipelineStep:
    """One step of AlphaCode's test-time pipeline. (§approach overview)"""
    name:        str
    input_count: str   # approximate number of items entering this step
    output_count: str  # approximate number exiting
    criterion:   str   # how items are selected/reduced


SAMPLING_PIPELINE = [
    SamplingPipelineStep(
        name         = "large_scale_sampling",
        input_count  = "1 problem description",
        output_count = "K samples (up to 1,000,000)",
        criterion    = "sample autoregressively from fine-tuned model",
    ),
    SamplingPipelineStep(
        name         = "example_test_filtering",
        input_count  = "K samples",
        output_count = "~1000–10000 passing samples",
        criterion    = "must produce correct output on all public example tests",
    ),
    SamplingPipelineStep(
        name         = "clustering_and_selection",
        input_count  = "filtered samples",
        output_count = "≤ 10 candidate submissions",
        criterion    = "cluster by output behavior; one representative per cluster",
    ),
]


def filter_by_example_tests(
    samples:       list[str],         # generated code strings
    example_inputs: list[str],        # public test inputs
    expected_outputs: list[str],      # public test expected outputs
) -> list[str]:
    """
    Keep only samples whose output matches example tests. (§approach Step 2)

    In practice: run each sample, capture stdout, compare to expected.
    Stub: returns a filtered subset for illustration.
    """
    # Stub: in reality, run each code in a sandbox and compare outputs.
    # A sample is kept iff it passes ALL example tests.
    return [s for s in samples if len(s) > 0]   # placeholder filter


class ClusteringMethod(str, Enum):
    OUTPUT_BEHAVIOR = "output_behavior"   # cluster by outputs on test inputs


def cluster_samples(
    samples:         list[str],      # code samples that passed example tests
    example_inputs:  list[str],      # used to run each sample for behavior signature
) -> list[list[str]]:
    """
    Cluster samples by output behavior on example inputs. (§approach Step 3)

    Two samples are in the same cluster if they produce identical outputs on all
    example inputs. This ensures submitted solutions are behaviorally diverse.
    """
    # Stub: in practice, run each sample to get its output vector, then group identical.
    # Each cluster → one representative; select top-n clusters.
    return [[s] for s in samples[:10]]   # placeholder: each sample is its own cluster


# ── Key results ───────────────────────────────────────────────────────────────
# §results: AlphaCode achieves top 54.3% on Codeforces (simulated; 10 recent contests,
# >5000 participants each). Estimated Codeforces rating of 1238 (top 28% of active users).
# CodeContests: 34.2% solve rate at 10@1000.
# Strong ablation result: without filtering+clustering, solve rate drops significantly.

@dataclass
class HeadlineResult:
    """AlphaCode performance metrics. (§results)"""
    benchmark:   str
    metric:      str    # "n@k" notation
    solve_rate:  float  # fraction of problems solved
    note:        str


HEADLINE_RESULTS = [
    HeadlineResult(
        benchmark  = "CodeContests (held-out)",
        metric     = "10@1000",
        solve_rate = 0.342,    # 34.2%
        note       = "10 submissions from 1000 samples; best model (41B)",
    ),
    HeadlineResult(
        benchmark  = "Codeforces (simulated)",
        metric     = "top %",
        solve_rate = 0.543,    # top 54.3%; i.e. beats 54.3% of contest participants
        note       = "average over 10 recent contests with >5000 participants",
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_n_at_k_metric() -> None:
    # §evaluation: n@k = 1.0 if any of first n samples is correct
    # If n=10 and first 10 of 1000 samples include at least one correct → solved
    flags_with_one_correct = [False] * 9 + [True] + [False] * 990  # 10th is correct
    assert n_at_k(flags_with_one_correct, n=10, k=1000) == 1.0
    # If all first n are wrong → 0.0
    flags_all_wrong = [False] * 1000
    assert n_at_k(flags_all_wrong, n=10, k=1000) == 0.0


def test_example_pass_at_k_equals_k_at_k() -> None:
    # §evaluation: pass@k = k@k — submit all k samples
    # With 10 samples, if we submit all 10, it equals pass@10
    flags = [False, False, True, False, False, False, False, False, False, False]
    result = n_at_k(flags, n=10, k=10)
    assert result == 1.0   # found correct at index 2


def test_example_bootstrapped_variance_reduction() -> None:
    # §evaluation: bootstrapping over K≫k samples reduces variance
    rng = np.random.default_rng(42)
    # Simulate a problem where 30% of samples are correct (solve rate ≈ 0.30)
    K = 10000
    flags = [rng.random() < 0.30 for _ in range(K)]
    score_10_at_1000 = mean_n_at_k_bootstrapped(
        per_problem_samples = [flags],
        n = 10,
        k = 1000,
        num_bootstrap = 50,
        rng = rng,
    )
    # With 30% correct rate, 10@1000 should be very high (many chances to find correct)
    assert score_10_at_1000 > 0.95


def test_example_false_positive_rate_reduction() -> None:
    # §dataset: synthetic test generation reduces FP rate from 62% to 4%
    raw_fp_rate    = 0.62
    final_fp_rate  = 0.04
    reduction      = 1.0 - final_fp_rate / raw_fp_rate
    assert reduction > 0.90   # >90% reduction in false positives


def test_example_pipeline_structure() -> None:
    # §approach: sampling pipeline reduces K samples to ≤10 submissions
    assert len(SAMPLING_PIPELINE) == 3
    pipeline_names = [step.name for step in SAMPLING_PIPELINE]
    assert "large_scale_sampling"    in pipeline_names
    assert "example_test_filtering"  in pipeline_names
    assert "clustering_and_selection" in pipeline_names
    # Output count is monotonically decreasing
    # (represented as strings; conceptually: K → ~thousands → ≤10)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GOLD training objective (Pang & He 2021 with tempering) — a specialized
#            fine-tuning loss for the small-data competitive programming domain;
#            an external contribution adapted for this setting, not a novel mechanism
# uncovered: multi-query attention (Shazeer 2019) — shared key-value heads for sampling
#            efficiency; adopted but not invented here; key implementation detail
# uncovered: value conditioning and prediction details — condition on expected correctness;
#            the mechanism is described but the exact implementation (as an extra head)
#            is engineering, not a conceptual contribution unique to this paper
# uncovered: metadata conditioning (difficulty rating, algorithm tags) — conditioning trick
#            at training time only; tags hidden at test time; improves solve rate marginally
# uncovered: Codeforces Elo rating system — used to estimate competitive level (1238 Elo,
#            top 28%); the rating system is Codeforces infrastructure, not a paper contribution
