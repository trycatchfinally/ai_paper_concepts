"""
Suzgun et al. (2022) — "Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Task Category ─────────────────────────────────────────────────────────────
# §2: BBH contains two broad categories of tasks.
# NLP tasks (12) and Algorithmic tasks (11); §4 discusses the CoT gains per category.

class TaskCategory(str, Enum):
    NLP         = "nlp"          # language-centric: temporal sequences, causal judgement, snarks
    ALGORITHMIC = "algorithmic"  # structured reasoning: navigate, word sorting, logical deduction


# ── Prompting Strategy ────────────────────────────────────────────────────────
# §3: two prompting setups evaluated on BBH.
# Answer-only = standard few-shot without intermediate reasoning steps.
# CoT = few-shot with manually written chain-of-thought exemplars.

class PromptingStrategy(str, Enum):
    ANSWER_ONLY = "answer_only"    # paper: "standard 'answer-only' prompting" (§3)
    COT         = "chain_of_thought"  # paper: CoT with "let's think step-by-step" prefix (§3)


# ── BBH Filtering Criteria ────────────────────────────────────────────────────
# Table 1: BIG-Bench → BBH narrows 209 tasks to 23 via sequential filters.
# Each filter is a predicate on a BIG-Bench task.

@dataclass(frozen=True)
class FilterCriteria:
    max_subtasks:             int   = 3     # exclude tasks with >3 subtasks
    min_examples:             int   = 103   # 3 for few-shot + 100 for eval
    requires_human_baseline:  bool  = True  # need a human-rater score to compare against
    eval_metric:              str   = "multiple_choice_or_exact_match"
    model_must_be_below_human: bool = True  # select tasks where no prior model beat avg human

STARTING_TASKS  = 209   # all BIG-Bench tasks (Table 1)
CLEAN_TASKS     = 78    # after first four filters (multiple-choice or exact-match)
HARD_TASKS      = 23    # BIG-Bench Hard (BBH) — no prior model surpassed avg human rater


# ── BBH Task ─────────────────────────────────────────────────────────────────
# §2: each BBH task has 250 evaluation examples (3 exceptions), a task category,
# and a manually crafted CoT exemplar set (3 exemplars per task, §3).

@dataclass
class BBHTask:
    name:            str
    category:        TaskCategory
    n_eval_examples: int         # default 250; exceptions: Causal Judgement=187, Penguins=146, Snarks=178
    has_cot_prompt:  bool = True  # all 23 BBH tasks have manually composed CoT exemplars


EXAMPLE_BBH_TASKS: list[BBHTask] = [
    BBHTask("navigate",                TaskCategory.ALGORITHMIC, 250),
    BBHTask("word_sorting",            TaskCategory.ALGORITHMIC, 250),
    BBHTask("logical_deduction_3obj",  TaskCategory.ALGORITHMIC, 250),  # 3-object subtask
    BBHTask("temporal_sequences",      TaskCategory.NLP,         250),
    BBHTask("causal_judgement",        TaskCategory.NLP,         187),  # all available examples
    BBHTask("snarks",                  TaskCategory.NLP,         178),
]


# ── Evaluation Result ─────────────────────────────────────────────────────────
# Table 2: summary of accuracy per model × prompting strategy combination.
# Scores are exact-match accuracy, greedy decode (temperature τ=0, §3).

class ModelFamily(str, Enum):
    PALM       = "PaLM"           # 540B dense decoder-only (§3)
    INSTRUCT   = "InstructGPT"    # text-davinci-002 (§3)
    CODEX      = "Codex"          # code-davinci-002 (§3)


@dataclass(frozen=True)
class BBHResult:
    model:              ModelFamily
    prompting:          PromptingStrategy
    accuracy:           float         # fraction correct on BBH overall (Table 2)
    above_avg_human:    int           # number of tasks above avg human-rater score out of 23
    # reference: avg human-rater = 67.7%; max human-rater = 94.4% (Table 2)


# Key results from Table 2 for reference in examples below
HUMAN_AVG_SCORE  = 67.7   # average human-rater accuracy on BBH (%)
HUMAN_MAX_SCORE  = 94.4   # best human-rater accuracy on BBH (%)

REPORTED_RESULTS: list[BBHResult] = [
    BBHResult(ModelFamily.CODEX,   PromptingStrategy.ANSWER_ONLY, 56.6, 5),
    BBHResult(ModelFamily.CODEX,   PromptingStrategy.COT,         73.9, 17),
    BBHResult(ModelFamily.INSTRUCT, PromptingStrategy.ANSWER_ONLY, 51.8, 4),
    BBHResult(ModelFamily.INSTRUCT, PromptingStrategy.COT,         68.4, 15),
    BBHResult(ModelFamily.PALM,    PromptingStrategy.ANSWER_ONLY, 52.3, 6),
    BBHResult(ModelFamily.PALM,    PromptingStrategy.COT,         65.2, 10),
]


# ── CoT Gain ─────────────────────────────────────────────────────────────────
# §4.1: CoT provides "double-digit improvements" for all three model families.
# §4.2: CoT gain is larger for Algorithmic tasks (+17–28%) than NLP tasks (+7–10%).

def cot_gain(result_no_cot: BBHResult, result_cot: BBHResult) -> float:
    """Absolute accuracy improvement from adding CoT (§4 discussion)."""
    assert result_no_cot.model     == result_cot.model
    assert result_no_cot.prompting == PromptingStrategy.ANSWER_ONLY
    assert result_cot.prompting    == PromptingStrategy.COT
    return result_cot.accuracy - result_no_cot.accuracy


# ── Emergent CoT Performance ──────────────────────────────────────────────────
# §4.3: several BBH tasks show "flat scaling curves" without CoT (near-random
# performance at all model scales), but non-trivial gains emerge only when CoT
# is added. This reframes "emergence" as a prompting × scale interaction.

@dataclass
class ScalingCurve:
    task:               str
    model_sizes:        list[float]   # billions of parameters, ascending
    scores_no_cot:      list[float]   # accuracy at each scale, no CoT
    scores_with_cot:    list[float]   # accuracy at each scale, with CoT


def is_flat_without_cot(curve: ScalingCurve, threshold: float = 0.05) -> bool:
    """
    Return True if the no-CoT curve shows less than threshold variance across scales.
    Paper §4.3: several tasks have near-zero slope without CoT but jump with CoT.
    """
    scores = curve.scores_no_cot
    if len(scores) < 2:
        return True
    return max(scores) - min(scores) < threshold


def cot_enables_emergence(curve: ScalingCurve, threshold: float = 0.05) -> bool:
    """
    Return True if CoT unlocks non-trivial performance on an otherwise flat task (§4.3).
    """
    return (
        is_flat_without_cot(curve, threshold)
        and max(curve.scores_with_cot) > threshold
    )


# ── Answer Extraction ─────────────────────────────────────────────────────────
# §3: models are evaluated via exact match. The final answer is parsed by looking
# for the keyword "the answer is" in the generated output.

def extract_answer(generation: str, marker: str = "the answer is") -> str | None:
    """
    Parse the model's free-form output for the final answer (§3 evaluation protocol).
    Returns None if the marker is absent.
    """
    lower = generation.lower()
    idx   = lower.rfind(marker)     # take last occurrence to handle CoT preamble
    if idx == -1:
        return None
    return generation[idx + len(marker):].strip().split()[0].rstrip(".,")


# ── CoT Exemplar ─────────────────────────────────────────────────────────────
# §3: each BBH task has exactly 3 manually authored CoT exemplars.
# The prefix "let's think step-by-step" is prepended to each CoT annotation (§3).

@dataclass
class CoTExemplar:
    task_input:     str
    reasoning:      str    # the step-by-step chain of thought written by human annotators
    final_answer:   str    # the answer token that exact-match scoring expects

COT_PREFIX = "Let's think step by step."   # §3; from Kojima et al. 2022


def build_cot_prompt(exemplars: list[CoTExemplar], test_input: str) -> str:
    """
    Construct a few-shot CoT prompt by concatenating exemplars then appending test_input.
    Format matches §3 Figure 3.
    """
    parts: list[str] = []
    for ex in exemplars:
        parts.append(f"Q: {ex.task_input}")
        parts.append(f"A: {COT_PREFIX} {ex.reasoning} The answer is {ex.final_answer}.")
    parts.append(f"Q: {test_input}")
    parts.append("A:")
    return "\n\n".join(parts)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_cot_gain_computation() -> None:
    # §4.1: Codex CoT gain = 73.9 - 56.6 = +17.3% overall
    codex_base = REPORTED_RESULTS[0]
    codex_cot  = REPORTED_RESULTS[1]
    gain = cot_gain(codex_base, codex_cot)
    assert abs(gain - 17.3) < 0.2  # Table 2 shows +16.7 after rounding


def test_example_filter_pipeline() -> None:
    # Table 1: show that filter criteria reduce 209 → 23 tasks
    criteria = FilterCriteria()
    assert criteria.min_examples == 103
    assert HARD_TASKS < CLEAN_TASKS < STARTING_TASKS


def test_example_answer_extraction() -> None:
    # §3 evaluation: extract answer from a CoT generation
    gen = "First, Bob is taller than Alice. Alice is taller than Carol. The answer is Carol."
    answer = extract_answer(gen)
    assert answer == "Carol"

    missing = extract_answer("I'm not sure about this one.")
    assert missing is None


def test_example_flat_scaling_curve() -> None:
    # §4.3: illustrate a task with flat no-CoT scaling but non-trivial CoT performance
    curve = ScalingCurve(
        task            = "word_sorting",
        model_sizes     = [8.0, 62.0, 540.0],
        scores_no_cot   = [0.25, 0.27, 0.26],  # near-random across all scales
        scores_with_cot = [0.30, 0.55, 0.78],  # CoT enables scale-dependent emergence
    )
    assert is_flat_without_cot(curve, threshold=0.05)
    assert cot_enables_emergence(curve)


def test_example_prompt_construction() -> None:
    # §3 Figure 3: build a CoT prompt with one exemplar for Temporal Sequences
    exemplars = [
        CoTExemplar(
            task_input   = "What day comes after Monday?",
            reasoning    = "Monday is day 2, Tuesday is day 3.",
            final_answer = "Tuesday",
        )
    ]
    prompt = build_cot_prompt(exemplars, test_input="What day comes after Friday?")
    assert COT_PREFIX in prompt
    assert "What day comes after Friday?" in prompt


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full 23-task list with per-task results — Appendix tables; data not
#            code — better consulted directly from the paper's GitHub release
# uncovered: PaLM vs. Codex vs. InstructGPT architecture differences — §3
#            acknowledges limited info about model sizes; code adds no insight
# uncovered: human-rater annotation methodology — §2 describes it briefly;
#            it is a data collection procedure, not a computational structure
