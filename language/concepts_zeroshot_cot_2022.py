"""
Kojima et al. (2022) — "Large Language Models are Zero-Shot Reasoners"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum


# ── Prompting Taxonomy ────────────────────────────────────────────────────────
# §Background + §Zero-shot Chain of Thought:
# Few-shot: examples with input/output pairs prepended to the query.
# Zero-shot: template-only; no examples. Previous zero-shot work used format hints.
# Few-shot-CoT (Wei et al. 2022): few-shot examples include intermediate reasoning steps.
# Zero-shot-CoT (this paper): no examples; single universal trigger phrase added.

class PromptingMode(str, Enum):
    ZERO_SHOT         = "zero_shot"        # standard; "The answer is" suffix only
    FEW_SHOT          = "few_shot"         # examples without reasoning steps
    FEW_SHOT_COT      = "few_shot_cot"     # examples WITH step-by-step reasoning (Wei et al.)
    ZERO_SHOT_COT     = "zero_shot_cot"    # this paper: no examples, one trigger phrase


# ── The Zero-shot-CoT Trigger ─────────────────────────────────────────────────
# §Zero-shot Chain of Thought: the key contribution is a single, task-agnostic
# trigger sentence that elicits multi-step reasoning without any examples.
# "Let's think step by step." is the primary trigger; §Experiment ablates alternatives.

TRIGGER_PHRASE: str = "Let's think step by step."   # paper's primary trigger; §Zero-shot CoT

ALTERNATIVE_TRIGGERS: list[str] = [
    "Let's think about this logically.",
    "Let's solve this problem by splitting it into steps.",
    "Let's be objective and logical.",
    "First, let's think about what we're trying to find.",
    "Let's think step by step.",
]


# ── Two-Stage Prompting ───────────────────────────────────────────────────────
# §Zero-shot Chain of Thought — Two-stage prompting:
# Stage 1 (Reasoning Extraction): append trigger to question → generate reasoning chain Z.
# Stage 2 (Answer Extraction): append Z + answer-extraction trigger → extract final answer.
# This is necessary because zero-shot generation does not enforce a fixed output format.

@dataclass
class ZeroShotCoTResult:
    question:          str
    reasoning_chain:   str   # Z: the generated step-by-step reasoning (Stage 1 output)
    final_answer:      str   # parsed from Stage 2 generation


def stage1_prompt(question: str, trigger: str = TRIGGER_PHRASE) -> str:
    """
    §Zero-shot CoT — Stage 1: reasoning extraction prompt.
    Format: "Q: <question>. A: <trigger>"
    """
    return f"Q: {question}\nA: {trigger}"


def stage2_prompt(
    stage1_prompt_text:  str,
    reasoning_chain:     str,
    answer_trigger:      str,
) -> str:
    """
    §Zero-shot CoT — Stage 2: answer extraction prompt.
    Format: [X'] [Z] [answer_trigger]
    answer_trigger varies by task: "Therefore, the answer (arabic numerals) is" for math,
    "Therefore, among A through E, the answer is" for multiple-choice.
    """
    return f"{stage1_prompt_text}\n{reasoning_chain}\n{answer_trigger}"


# ── Answer Triggers by Task Type ──────────────────────────────────────────────
# §Experiment / Appendix: different answer extraction triggers depending on output format.

class TaskFormat(str, Enum):
    ARITHMETIC_ARABIC  = "arithmetic_arabic"    # numeric answer
    MULTIPLE_CHOICE    = "multiple_choice"       # A/B/C/D/E
    FREE_FORM          = "free_form"             # open text


ANSWER_TRIGGERS: dict[TaskFormat, str] = {
    TaskFormat.ARITHMETIC_ARABIC: "Therefore, the answer (arabic numerals) is",
    TaskFormat.MULTIPLE_CHOICE:   "Therefore, among A through E, the answer is",
    TaskFormat.FREE_FORM:         "Therefore, the answer is",
}


# ── Task Categories ───────────────────────────────────────────────────────────
# §Experiment: the paper evaluates on 12 datasets from 4 reasoning categories.

class ReasoningCategory(str, Enum):
    ARITHMETIC     = "arithmetic"       # MultiArith, GSM8K, AQUA-RAT, SVAMP
    COMMONSENSE    = "commonsense"       # CommonsenseQA, StrategyQA
    SYMBOLIC       = "symbolic"          # Last Letter, Coin Flip
    LOGICAL_OTHER  = "logical_other"     # Date Understanding, Tracking Shuffled Objects


EVALUATED_DATASETS: dict[ReasoningCategory, list[str]] = {
    ReasoningCategory.ARITHMETIC:    ["MultiArith", "GSM8K", "AQUA-RAT", "SVAMP"],
    ReasoningCategory.COMMONSENSE:   ["CommonsenseQA", "StrategyQA"],
    ReasoningCategory.SYMBOLIC:      ["Last Letter", "Coin Flip"],
    ReasoningCategory.LOGICAL_OTHER: ["Date Understanding", "Tracking Shuffled Objects"],
}


# ── Key Results ───────────────────────────────────────────────────────────────
# §Experiment (§Zero-shot CoT performance): headline numbers with InstructGPT (text-davinci-002).
# Zero-shot baseline vs. Zero-shot-CoT — paper §table results.

ZERO_SHOT_BASELINE: dict[str, float] = {
    "MultiArith": 0.177,
    "GSM8K":      0.104,
}

ZERO_SHOT_COT: dict[str, float] = {
    "MultiArith": 0.787,   # +60 percentage points vs. zero-shot baseline
    "GSM8K":      0.407,   # +30 percentage points vs. zero-shot baseline
}


def accuracy_gain(dataset: str) -> float:
    """Absolute accuracy improvement from adding 'Let's think step by step.' (§Experiment)."""
    if dataset not in ZERO_SHOT_BASELINE or dataset not in ZERO_SHOT_COT:
        raise KeyError(f"Unknown dataset: {dataset}")
    return ZERO_SHOT_COT[dataset] - ZERO_SHOT_BASELINE[dataset]


# ── Versatility: Single Prompt, Multiple Tasks ────────────────────────────────
# §Introduction: the defining property of Zero-shot-CoT is task-agnosticism.
# The same trigger phrase works across arithmetic, symbolic, commonsense, and logical tasks.
# This is in contrast to Few-shot-CoT, which requires hand-crafted examples per task.

def is_task_agnostic(
    accuracy_per_task: dict[str, float],
    single_prompt_used: bool,
    baseline: float = 0.0,
) -> bool:
    """
    A prompt strategy is task-agnostic if one prompt improves accuracy above baseline
    across all task types without per-task engineering.
    """
    return single_prompt_used and all(v > baseline for v in accuracy_per_task.values())


# ── Sensitivity: Few-shot-CoT vs. Zero-shot-CoT ───────────────────────────────
# §Experiment: the paper shows Few-shot-CoT performance drops when prompt examples
# are from a *different* task type than the question (type mismatch).
# Zero-shot-CoT is robust to this because it uses no examples at all.

@dataclass
class PromptSensitivityResult:
    strategy:     PromptingMode
    task:         str
    matched_acc:  float   # accuracy with matching task-type examples
    mismatched_acc: float  # accuracy with different task-type examples


def sensitivity_ratio(result: PromptSensitivityResult) -> float:
    """
    Ratio of mismatched to matched accuracy.
    Closer to 1.0 = less sensitive to prompt type.
    Zero-shot-CoT has ratio = 1.0 (no examples → no mismatch).
    """
    if result.matched_acc == 0.0:
        return 0.0
    return result.mismatched_acc / result.matched_acc


# ── Answer Cleansing ─────────────────────────────────────────────────────────
# §Experiment / Appendix: the paper uses a simple rule-based parser ("answer cleansing")
# to extract the final numeric or token answer from Stage 2 generation.

def cleanse_arithmetic_answer(raw: str) -> str | None:
    """
    Extract a numeric answer from Stage 2 generation (§Answer Cleansing in paper Appendix).
    Parses the first numeric token after the last occurrence of the answer trigger.
    """
    tokens = raw.strip().split()
    for token in reversed(tokens):
        cleaned = token.strip(".,!?$%")
        if cleaned.lstrip("-").replace(".", "", 1).isdigit():
            return cleaned
    return None


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_two_stage_prompting() -> None:
    # §Zero-shot CoT: illustrate the two-stage zero-shot-CoT prompting flow
    q = "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars?"
    s1 = stage1_prompt(q)
    assert TRIGGER_PHRASE in s1
    # Stage 2 appends the generated reasoning chain + answer trigger
    reasoning = "There are 3 cars already. 2 more arrive. Now there are 3 + 2 = 5 cars."
    s2 = stage2_prompt(s1, reasoning, ANSWER_TRIGGERS[TaskFormat.ARITHMETIC_ARABIC])
    assert "arabic numerals" in s2
    assert reasoning in s2


def test_example_accuracy_gain() -> None:
    # §Experiment: MultiArith jumps from 17.7% to 78.7% with the trigger phrase
    gain = accuracy_gain("MultiArith")
    assert abs(gain - (0.787 - 0.177)) < 0.001


def test_example_task_agnosticism() -> None:
    # §Introduction: one trigger phrase improves performance across all 4 task categories
    per_task = {"MultiArith": 0.787, "CommonsenseQA": 0.65, "Coin Flip": 0.91}
    assert is_task_agnostic(per_task, single_prompt_used=True, baseline=0.3)


def test_example_prompt_sensitivity() -> None:
    # §Experiment: few-shot-CoT drops sharply when prompt examples don't match task type
    few_shot_cot = PromptSensitivityResult(
        strategy       = PromptingMode.FEW_SHOT_COT,
        task           = "GSM8K",
        matched_acc    = 0.581,
        mismatched_acc = 0.200,   # much worse when arithmetic examples used for symbolic task
    )
    zero_shot_cot = PromptSensitivityResult(
        strategy       = PromptingMode.ZERO_SHOT_COT,
        task           = "GSM8K",
        matched_acc    = 0.407,
        mismatched_acc = 0.407,   # no examples → no mismatch possible → ratio = 1.0
    )
    assert sensitivity_ratio(few_shot_cot) < sensitivity_ratio(zero_shot_cot)


def test_example_answer_cleansing() -> None:
    # §Answer Cleansing: extract 5 from "So the total is 3 + 2 = 5 cars."
    raw = "There are 5 cars in the parking lot."
    answer = cleanse_arithmetic_answer(raw)
    assert answer == "5"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: template study (§Experiment Table 3) — systematic comparison of
#            alternative trigger phrases; empirical data table, not a new algorithm
# uncovered: PaLM 540B results — the same Zero-shot-CoT method applied to PaLM;
#            confirms the finding but does not introduce new concepts
# uncovered: symbol-manipulation task details (Last Letter, Coin Flip) — task
#            definitions are from prior work; the paper's contribution is showing
#            Zero-shot-CoT works on them without task-specific engineering
