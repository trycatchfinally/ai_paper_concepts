"""
Hendrycks et al. (2020) — "Measuring Massive Multitask Language Understanding"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence


# ── Motivation: Benchmark Saturation ─────────────────────────────────────────
# §1: NLP models reach human-level performance on GLUE (2018) and SuperGLUE within
# ~1 year of each benchmark's release — suggesting the benchmarks don't capture what
# they purport to measure.  Models pretrained on Wikipedia, books, and web text absorb
# domain knowledge that existing benchmarks never probe.

@dataclass
class BenchmarkSaturationEvent:
    """Records when a benchmark was surpassed by NLP models (§1)."""
    benchmark_name: str
    released_year:  int
    surpassed_year: int   # when top model reached/exceeded human-level

    @property
    def lifespan_years(self) -> int:
        return self.surpassed_year - self.released_year


SATURATION_HISTORY: list[BenchmarkSaturationEvent] = [
    BenchmarkSaturationEvent("GLUE",     released_year=2018, surpassed_year=2019),
    BenchmarkSaturationEvent("SuperGLUE", released_year=2019, surpassed_year=2020),
]


# ── MMLU Test Structure ───────────────────────────────────────────────────────
# §3: 57 tasks covering STEM, humanities, social sciences, and professional domains.
# Format: multiple-choice questions with 4 answer choices (A/B/C/D).
# Evaluated in zero-shot and few-shot settings only — no task-specific fine-tuning.
# This probes knowledge acquired during pretraining.

NUM_TASKS: int = 57   # §3: "also the number of Atari games"
NUM_CHOICES: int = 4   # multiple-choice with 4 options

class DomainArea(str, Enum):
    STEM            = "STEM"            # mathematics, physics, chemistry, etc.
    HUMANITIES      = "humanities"      # history, philosophy, law, ethics
    SOCIAL_SCIENCES = "social_sciences" # economics, psychology, geography
    OTHER           = "other"           # professional law, medicine, etc.


class DifficultyLevel(str, Enum):
    ELEMENTARY    = "elementary"   # basic concepts
    HIGH_SCHOOL   = "high_school"  # AP-level
    COLLEGE       = "college"      # undergraduate
    PROFESSIONAL  = "professional" # bar exam, USMLE, etc.


@dataclass
class MMLUTask:
    """
    One of the 57 MMLU tasks (§3).
    Questions were manually collected by students from freely available sources
    (GRE, USMLE, AP exams, OUP textbook questions, etc.).
    """
    name:       str             # e.g. "professional_law", "high_school_physics"
    domain:     DomainArea
    difficulty: DifficultyLevel
    num_examples: int           # number of test questions


@dataclass
class MMLUQuestion:
    """
    A single multiple-choice question from the MMLU benchmark (§3).
    Paper: questions require extensive world knowledge AND problem-solving ability.
    """
    task:     MMLUTask
    question: str
    choices:  list[str]   # exactly 4 choices: A, B, C, D
    correct:  str         # "A", "B", "C", or "D"

    def __post_init__(self) -> None:
        assert len(self.choices) == NUM_CHOICES
        assert self.correct in ("A", "B", "C", "D")


# ── Zero-Shot and Few-Shot Evaluation ─────────────────────────────────────────
# §1: the benchmark is evaluated exclusively in zero-shot and few-shot settings.
# This is more similar to how humans are evaluated — no training on the specific task.

@dataclass
class PromptConfig:
    """Configuration for how questions are presented to the model (§1, §3)."""
    num_shots: int  # number of in-context examples (0 for zero-shot, typically 5 for few-shot)
    format:    str  # "multiple_choice" — only format used


def format_question(
    question: MMLUQuestion,
    few_shot_examples: list[MMLUQuestion],
) -> str:
    """
    Format a question as a text prompt for zero/few-shot evaluation (§3).
    Model assigns conditional log-probabilities to each answer choice token.
    """
    prompt_parts: list[str] = []
    for ex in few_shot_examples:
        prompt_parts.append(ex.question)
        for i, choice in enumerate(ex.choices):
            prompt_parts.append(f"{'ABCD'[i]}. {choice}")
        prompt_parts.append(f"Answer: {ex.correct}")
        prompt_parts.append("")
    prompt_parts.append(question.question)
    for i, choice in enumerate(question.choices):
        prompt_parts.append(f"{'ABCD'[i]}. {choice}")
    prompt_parts.append("Answer:")
    return "\n".join(prompt_parts)


# ── Model Evaluation and Key Findings ────────────────────────────────────────
# §1: main results for GPT-3 175B — the largest model at time of publication.
# Random chance accuracy for 4-choice questions = 25%.
# GPT-3 175B average: ~43.9% — ~19pp above chance.
# No model surpasses 70% on any single task; human expert performance ~89%.

RANDOM_CHANCE_ACCURACY: float = 1.0 / NUM_CHOICES   # 0.25 for 4-choice questions

@dataclass
class ModelResult:
    """
    §1: evaluation result for one model on the MMLU benchmark.
    Paper: even GPT-3 175B achieves near-random accuracy on socially important
    subjects (morality, law) and calculation-heavy subjects (physics, math).
    """
    model_name:          str
    num_params:          int           # model size
    average_accuracy:    float         # across all 57 tasks
    best_task_accuracy:  float         # top-performing task
    worst_task_accuracy: float         # near-random on some tasks

    @property
    def above_chance(self) -> float:
        """Percentage points above random chance (§1)."""
        return self.average_accuracy - RANDOM_CHANCE_ACCURACY

    def excels_at_nothing(self) -> bool:
        """
        §1 finding: "GPT-3 does not excel at any single subject."
        Models have lopsided performance but no human-expert-level mastery.
        """
        EXPERT_THRESHOLD = 0.80
        return self.best_task_accuracy < EXPERT_THRESHOLD


REPORTED_RESULTS: list[ModelResult] = [
    ModelResult(
        model_name="GPT-3 175B",
        num_params=175_000_000_000,
        average_accuracy=0.439,
        best_task_accuracy=0.699,
        worst_task_accuracy=0.25,   # near random on several tasks
    ),
]


# ── Calibration Analysis ──────────────────────────────────────────────────────
# §1: "models frequently do not know when they are wrong."
# GPT-3's average confidence can be up to 24 percentage points off from actual accuracy.
# Models are poorly calibrated — confidence ≠ accuracy.

@dataclass
class CalibrationError:
    """
    Measures the gap between a model's stated confidence and its actual accuracy (§1).
    Paper: calibration is a critical safety concern — overconfident wrong answers
    are harder to detect and correct.
    """
    model_name:          str
    average_confidence:  float   # mean probability assigned to predicted answer
    actual_accuracy:     float   # fraction of questions answered correctly
    max_gap:             float   # maximum observed |confidence - accuracy|

    @property
    def expected_calibration_error(self) -> float:
        """Naive estimate of average calibration error (not bucketed ECE)."""
        return abs(self.average_confidence - self.actual_accuracy)


# ── Task Categories and Blind Spots ──────────────────────────────────────────
# §1: two categories of poor performance that are particularly concerning.

@dataclass
class BlindSpotAnalysis:
    """§1: categories where model performance is near random despite large scale."""
    model_name:         str
    calculation_heavy:  list[str]   # e.g. ["elementary_mathematics", "high_school_physics"]
    social_important:   list[str]   # e.g. ["moral_scenarios", "jurisprudence"]
    note:               str = ""    # "near-random accuracy on morality and law"


# ── Expert Human Baseline ─────────────────────────────────────────────────────
# §1, §3: the paper was collected by graduate and undergraduate students from freely
# available sources — the questions are at expert professional level.
# Human expert performance on professional subjects: ~89% average accuracy.

HUMAN_EXPERT_AVERAGE_ACCURACY: float = 0.89  # approximate across subject matter experts


def model_vs_human_gap(model: ModelResult) -> float:
    """
    §1: gap between model and human expert performance.
    Paper's implicit message: even the largest available model at publication time
    falls dramatically short of expert-level knowledge on this benchmark.
    """
    return HUMAN_EXPERT_AVERAGE_ACCURACY - model.average_accuracy


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_question_format() -> None:
    # §3: format a few-shot question as it would be presented to the model
    task = MMLUTask(
        name="high_school_chemistry",
        domain=DomainArea.STEM,
        difficulty=DifficultyLevel.HIGH_SCHOOL,
        num_examples=100,
    )
    q = MMLUQuestion(
        task=task,
        question="What is the atomic number of carbon?",
        choices=["4", "6", "8", "12"],
        correct="B",
    )
    prompt = format_question(q, few_shot_examples=[])
    assert "Answer:" in prompt
    assert "B." in prompt


def test_example_above_chance() -> None:
    # §1: GPT-3 175B is ~19pp above random chance but far below expert level
    gpt3 = REPORTED_RESULTS[0]
    assert abs(gpt3.above_chance - 0.189) < 0.01
    assert gpt3.excels_at_nothing()   # no single task at expert level


def test_example_calibration_error() -> None:
    # §1: model confidence can be up to 24pp off from actual accuracy
    cal = CalibrationError(
        model_name="GPT-3 175B",
        average_confidence=0.67,
        actual_accuracy=0.439,
        max_gap=0.24,
    )
    assert cal.max_gap <= 0.25   # paper: "up to 24 percentage points off"


def test_example_benchmark_saturation() -> None:
    # §1: SuperGLUE saturated within ~1 year, motivating need for harder benchmarks
    superglue = SATURATION_HISTORY[1]
    assert superglue.lifespan_years <= 2
    assert superglue.benchmark_name == "SuperGLUE"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: data collection procedure (§3) — graduate students manually collected
#            questions from freely available sources; reproducibility detail, not a
#            novel algorithmic contribution
# uncovered: subject-by-subject accuracy tables — empirical results; reading the
#            paper's figures directly is clearer than modeling them in code
# uncovered: few-shot vs zero-shot comparison — shows few-shot helps for larger models;
#            prompting engineering not the paper's novel contribution
# uncovered: model selection (UnifiedQA, GPT-2, GPT-3 sizes) — empirical survey
#            of models available at publication; the method is model-agnostic
