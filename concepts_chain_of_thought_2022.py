"""
Wei et al. (2022) — "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

# ── Core Representation ────────────────────────────────────────────────────────

class Exemplar(NamedTuple):
    """One in-context demonstration shown to the model before the test question."""
    question:       str           # paper: "input" in the ⟨input, chain of thought, output⟩ triple (§2)
    chain_of_thought: str         # paper: "chain of thought" — series of intermediate reasoning steps (§2)
    answer:         str           # paper: "output" — the final answer token(s) (§2)


@dataclass
class StandardPrompt:
    """Baseline: few-shot prompting WITHOUT intermediate steps (§2, §3.1).

    The model receives ⟨question, answer⟩ pairs only; no rationale is shown.
    This is the Brown et al. (2020) GPT-3 style few-shot prompt.
    """
    exemplars: list[tuple[str, str]]  # (question, answer) pairs; no chain of thought
    test_question: str


@dataclass
class ChainOfThoughtPrompt:
    """Few-shot prompt augmented with reasoning chains (§2).

    Each exemplar is an Exemplar triple: ⟨question, chain_of_thought, answer⟩.
    At inference the model generates its own chain of thought before producing
    the final answer, allocating more compute to harder steps.
    """
    exemplars:     list[Exemplar]  # paper: "chain-of-thought demonstrations as exemplars" (§2)
    test_question: str             # the unseen question appended after the demos


# ── Reasoning Task Types ───────────────────────────────────────────────────────

class TaskType:
    """Three families of reasoning tasks studied in §3–§5."""
    ARITHMETIC  = "arithmetic"    # §3: GSM8K, SVAMP, ASDiv, AQuA, MAWPS
    COMMONSENSE = "commonsense"   # §4: CommonsenseQA, StrategyQA, BIG-bench (date, sports)
    SYMBOLIC    = "symbolic"      # §5: last-letter concatenation, coin flip


@dataclass
class ReasoningBenchmark:
    """A benchmark task used to evaluate chain-of-thought gains (§3.1, §4.1, §5.1)."""
    name:      str        # e.g. "GSM8K", "CommonsenseQA"
    task_type: str        # one of TaskType constants
    metric:    str        # typically "solve rate (%)" or "accuracy (%)"


# ── Emergence and Scaling ──────────────────────────────────────────────────────

@dataclass
class ScalingResult:
    """CoT gains are only observed above a threshold model scale (§6, Figure 4).

    Below ~100B parameters, chain-of-thought prompting can hurt performance
    (the model produces a plausible-sounding but wrong rationale).
    Above the threshold, gains are often striking.
    """
    model_name:          str
    param_count_billions: float
    standard_accuracy:   float   # accuracy with standard few-shot prompt
    cot_accuracy:        float   # accuracy with chain-of-thought prompt

    def cot_gain(self) -> float:
        return self.cot_accuracy - self.standard_accuracy


# ── Prompt Engineering Details ─────────────────────────────────────────────────

@dataclass
class AnnotationProtocol:
    """How the eight GSM8K chain-of-thought exemplars were written (§3.1, Appendix).

    A human annotator wrote solutions in natural language for 8 training questions.
    The same 8 exemplars were reused across all test questions (no per-question
    exemplar selection). This demonstrates the method's low annotation cost.
    """
    num_exemplars:    int = 8          # eight CoT demos were sufficient for GSM8K
    annotation_style: str = "natural language solution"
    exemplar_source:  str = "training set"
    # Note: much cheaper than finetuning because no large labeled dataset is needed


# ── Failure Modes ─────────────────────────────────────────────────────────────

@dataclass
class CoTFailureMode:
    """Qualitative failure patterns observed in chain-of-thought outputs (§3.3)."""
    name:        str
    description: str


FAILURE_MODES: list[CoTFailureMode] = [
    CoTFailureMode(
        "semantic understanding",
        "Model misinterprets the question despite producing fluent reasoning steps.",
    ),
    CoTFailureMode(
        "one-step missing",
        "Chain omits one arithmetic step, causing an incorrect final answer.",
    ),
    CoTFailureMode(
        "small model hallucination",
        "Sub-threshold models generate confident but wrong intermediate steps.",
    ),
]


# ── Ablations ─────────────────────────────────────────────────────────────────

class PromptVariant:
    """Ablation conditions tested to isolate what makes CoT prompting work (§6)."""
    EQUATION_ONLY    = "equation_only"     # intermediate math symbols, no NL text
    VARIABLE_COMPUTE = "variable_compute"  # dots (...) to match token length of CoT
    AFTER_ANSWER     = "after_answer"      # chain placed AFTER the answer (§6 Fig.5)
    FULL_COT         = "full_cot"          # baseline CoT condition

    # Key result: only full_cot improves performance; length alone does not.


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_cot_exemplar() -> None:
    # illustrates ⟨input, chain of thought, output⟩ triple for arithmetic (§2, Fig.1)
    ex = Exemplar(
        question        = "Roger has 5 tennis balls. He buys 2 more cans of 3 balls each. "
                          "How many tennis balls does he have now?",
        chain_of_thought = "Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 "
                           "tennis balls. 5 + 6 = 11.",
        answer          = "11",
    )
    assert ex.question.startswith("Roger")
    assert "11" in ex.chain_of_thought
    assert ex.answer == "11"


def test_example_standard_vs_cot_prompt() -> None:
    # illustrates the difference between standard and CoT prompting inputs (§3.1)
    standard = StandardPrompt(
        exemplars     = [("What is 5 + 6?", "11")],
        test_question = "A juggler can juggle 16 balls. Half of the balls are golf balls, "
                        "and half of the golf balls are blue. How many blue golf balls are there?",
    )
    cot = ChainOfThoughtPrompt(
        exemplars = [
            Exemplar("What is 5 + 6?", "5 + 6 = 11.", "11"),
        ],
        test_question = standard.test_question,
    )
    # same test question; only the exemplar format differs
    assert standard.test_question == cot.test_question


def test_example_scaling_result() -> None:
    # illustrates the emergence finding: CoT only helps large models (§6, Fig.4)
    small = ScalingResult("GPT-3", param_count_billions=6.7,  standard_accuracy=12.0, cot_accuracy=9.0)
    large = ScalingResult("PaLM", param_count_billions=540.0, standard_accuracy=18.0, cot_accuracy=57.0)
    assert small.cot_gain() < 0   # hurts for small models
    assert large.cot_gain() > 0   # helps for large models


def test_example_benchmark_coverage() -> None:
    # illustrates the three task categories and their benchmarks (§3–§5)
    benchmarks = [
        ReasoningBenchmark("GSM8K",         TaskType.ARITHMETIC,  "solve rate (%)"),
        ReasoningBenchmark("CommonsenseQA",  TaskType.COMMONSENSE, "accuracy (%)"),
        ReasoningBenchmark("last-letter",    TaskType.SYMBOLIC,    "accuracy (%)"),
    ]
    assert len({b.task_type for b in benchmarks}) == 3


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: exact per-benchmark numbers (Table 1–3) — tabular data, no code insight
# uncovered: self-consistency decoding — introduced in a follow-up paper, not §2
# uncovered: full GSM8K prompts (Appendix) — illustrative text, not a data structure
# uncovered: neuro-symbolic baselines (§1) — separate line of work, not this paper's contribution
