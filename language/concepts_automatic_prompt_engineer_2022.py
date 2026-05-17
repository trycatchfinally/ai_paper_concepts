"""
Zhou et al. (2022) — "Large Language Models Are Human-Level Prompt Engineers" (APE)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import numpy as np
from typing import NamedTuple


# ── Problem framing: natural language program synthesis ──────────────────────

class Demonstration(NamedTuple):
    """A single input/output pair from D_train (§3).

    These are provided to the LLM to describe the task without naming it.
    """
    question: str    # Q — input
    answer:   str    # A — desired output


class InstructionCandidate(NamedTuple):
    """A candidate instruction (prompt) with its evaluated score (§3.2).

    The 'program' in natural language program synthesis (§3).
    """
    text:  str     # ρ — the instruction text
    score: float   # f(ρ, D_test) — execution accuracy on held-out examples


def score_instruction(
    instruction: str,
    demos: list[Demonstration],
    correct_outputs: list[str],
) -> float:
    """Compute execution accuracy f_exec for a candidate instruction (§3.2).

    Execution accuracy = fraction of demos where model output equals target.
    This is the primary scoring function: f(ρ, Q, A) = 1[M([ρ; Q]) = A].

    Here we simulate scoring with exact-match against known correct outputs
    (in a real setting, this would call an LLM API).
    """
    if not demos:
        return 0.0
    correct = sum(
        1 for demo, out in zip(demos, correct_outputs)
        if out == demo.answer                          # 0-1 loss per sample
    )
    return correct / len(demos)


def test_score_instruction_perfect() -> None:
    """Perfect instruction should score 1.0."""
    demos = [Demonstration("cat", "cats"), Demonstration("dog", "dogs")]
    outputs = ["cats", "dogs"]
    assert score_instruction("pluralize", demos, outputs) == 1.0


def test_score_instruction_partial() -> None:
    """Half-correct instruction should score 0.5."""
    demos = [Demonstration("cat", "cats"), Demonstration("dog", "dogs")]
    outputs = ["cats", "wrong"]
    assert score_instruction("pluralize", demos, outputs) == 0.5


# ── Log-probability scoring function ─────────────────────────────────────────

def log_prob_score(
    token_log_probs: list[float],
) -> float:
    """Softer score: log P(A | [ρ; Q]) summed over answer tokens (§3.2).

    Provides finer-grained signal than 0-1 execution accuracy when
    instructions are low quality (many near-misses).
    """
    return sum(token_log_probs)                        # sum over answer token log probs


def test_log_prob_score_additivity() -> None:
    """Log prob score should sum constituent token log probabilities."""
    lps = [-0.3, -0.5, -0.2]
    assert abs(log_prob_score(lps) - (-1.0)) < 1e-9


# ── Adaptive filtering: multi-stage score estimation ─────────────────────────

def adaptive_filter(
    candidates: list[InstructionCandidate],
    threshold: float,
    keep_top_n: int,
) -> list[InstructionCandidate]:
    """Filter candidates by threshold, keep only top-n (§3.2, Algorithm 1).

    Multi-stage filtering: expensive full evaluation only for survivors.
    Candidates below threshold are pruned early, saving computation.
    """
    above_threshold = [c for c in candidates if c.score >= threshold]
    above_threshold.sort(key=lambda c: c.score, reverse=True)
    return above_threshold[:keep_top_n]


def test_adaptive_filter_removes_low_scorers() -> None:
    candidates = [
        InstructionCandidate("good", 0.85),
        InstructionCandidate("mediocre", 0.50),
        InstructionCandidate("poor", 0.20),
    ]
    result = adaptive_filter(candidates, threshold=0.6, keep_top_n=5)
    assert len(result) == 1
    assert result[0].text == "good"


def test_adaptive_filter_honors_top_n() -> None:
    candidates = [InstructionCandidate(str(i), float(i) / 10) for i in range(10)]
    result = adaptive_filter(candidates, threshold=0.0, keep_top_n=3)
    assert len(result) == 3
    assert result[0].score == 0.9  # best first


# ── APE main algorithm: propose → score → select ─────────────────────────────

class APEConfig(NamedTuple):
    """Configuration for the APE algorithm (§3, Algorithm 1).

    Controls proposal size and filtering parameters.
    Paper default: 50 initial candidates, diminishing returns beyond 64 (§5.2).
    """
    n_candidates: int    # |U| — number of instruction candidates to generate
    threshold:    float  # minimum score for multi-stage promotion
    top_k:        int    # final number of candidates to return


def run_ape(
    candidates: list[InstructionCandidate],
    config: APEConfig,
) -> InstructionCandidate:
    """Select the best instruction from pre-scored candidates (§3, Algorithm 1).

    In practice, the 'propose' step calls an LLM; here we start from scored candidates.
    """
    filtered = adaptive_filter(candidates, config.threshold, config.top_k)
    if not filtered:
        raise ValueError("no candidates survive filtering")
    return filtered[0]                                 # highest-scored instruction


def test_ape_selects_best_instruction() -> None:
    candidates = [
        InstructionCandidate("Write the plural of the word.", 0.91),
        InstructionCandidate("Add 's' to the end.", 0.70),
        InstructionCandidate("Do something.", 0.10),
    ]
    config = APEConfig(n_candidates=3, threshold=0.5, top_k=5)
    best = run_ape(candidates, config)
    assert best.text == "Write the plural of the word."


# ── Forward vs reverse generation modes ──────────────────────────────────────

def forward_generation_template(demos: list[Demonstration]) -> str:
    """Prompt for 'forward' mode: LLM infers the instruction from I/O pairs (§3.1).

    Appends 'The instruction was <COMPLETE>' after showing examples.
    The instruction is predicted at the END of the context.
    Limitation: requires the instruction to follow the examples in sequence.
    """
    lines = ["I gave a friend an instruction and five inputs."]
    lines.append("The friend read the instruction and wrote an output for every one of the inputs.")
    lines.append("Here are the input-output pairs:")
    for d in demos:
        lines.append(f"Input: {d.question}")
        lines.append(f"Output: {d.answer}")
    lines.append("The instruction was <COMPLETE>")
    return "\n".join(lines)


def reverse_generation_template(demos: list[Demonstration]) -> str:
    """Prompt for 'reverse' mode: instruction fills in a blank mid-context (§3.1).

    Uses infilling-capable models (T5, GLM, InsertGPT).
    The instruction can appear anywhere — more flexible placement.
    """
    lines = [f"I instructed my friend to <INSERT>."]
    lines.append("The friend read the instruction and wrote an output for every one of the inputs.")
    lines.append("Here are the input-output pairs:")
    for d in demos:
        lines.append(f"Input: {d.question}")
        lines.append(f"Output: {d.answer}")
    return "\n".join(lines)


def test_forward_template_ends_with_complete() -> None:
    demos = [Demonstration("cat", "cats"), Demonstration("dog", "dogs")]
    tmpl = forward_generation_template(demos)
    assert tmpl.strip().endswith("<COMPLETE>")


def test_reverse_template_has_insert() -> None:
    demos = [Demonstration("cat", "cats")]
    tmpl = reverse_generation_template(demos)
    assert "<INSERT>" in tmpl


# ── Iterative Monte Carlo search ─────────────────────────────────────────────

def iterative_ape_round(
    current_best: list[InstructionCandidate],
    new_proposals: list[InstructionCandidate],
    keep_top_n: int,
) -> list[InstructionCandidate]:
    """One round of iterative APE (§3.3): merge current best with new proposals.

    At each stage, the LLM generates variants similar to the current best.
    Paper finding: iterative search improves proposal quality but diminishing
    returns after ~3 rounds; highest-scoring instruction usually stable (§5.3).
    """
    pool = current_best + new_proposals
    pool.sort(key=lambda c: c.score, reverse=True)
    return pool[:keep_top_n]


def test_iterative_ape_keeps_best() -> None:
    current = [InstructionCandidate("best so far", 0.88)]
    new_proposals = [
        InstructionCandidate("new variant A", 0.92),
        InstructionCandidate("new variant B", 0.60),
    ]
    result = iterative_ape_round(current, new_proposals, keep_top_n=2)
    assert len(result) == 2
    assert result[0].text == "new variant A"   # new best
    assert result[1].text == "best so far"     # previous best retained


# ── Zero-shot CoT prompt discovery ───────────────────────────────────────────

ZERO_SHOT_COT_CANDIDATES: list[tuple[str, float]] = [
    # APE-discovered vs human-designed, on MultiArith (§4.3)
    ("Let's think step by step.", 78.7),                              # Kojima et al.
    ("Let's work this out in a step by step way to be sure we have the right answer.", 82.0),  # APE
]


def find_best_cot_prompt(candidates: list[tuple[str, float]]) -> str:
    """Select the CoT trigger with highest accuracy (§4.3)."""
    return max(candidates, key=lambda x: x[1])[0]


def test_ape_improves_cot_prompt() -> None:
    """APE-generated prompt should beat the human 'Let's think step by step' (§4.3)."""
    best = find_best_cot_prompt(ZERO_SHOT_COT_CANDIDATES)
    # APE found 82.0 > 78.7
    assert "work this out" in best


# ── Sample-size / model-size trade-off ───────────────────────────────────────

def survival_fraction(
    scores: list[float],
    threshold: float,
) -> float:
    """Fraction of candidates with score above threshold (§5.1, 'survival function').

    Larger and instruction-tuned models produce better proposal distributions —
    a higher fraction of candidates survive any given threshold (§5.1, Fig. 6).
    """
    if not scores:
        return 0.0
    return sum(1 for s in scores if s >= threshold) / len(scores)


def test_survival_fraction() -> None:
    scores = [0.8, 0.6, 0.4, 0.9, 0.3]
    assert survival_fraction(scores, 0.5) == 0.6    # 3/5 above 0.5
    assert survival_fraction(scores, 0.0) == 1.0    # all above 0.0
    assert survival_fraction(scores, 1.0) == 0.0    # none at or above 1.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: TruthfulQA truthfulness/informativeness trade-off (§4.4) — application
#            of APE to a specific benchmark; mechanism fully covered above
# uncovered: BIG-Bench Instruction Induction (BBII) task list (§4.2, Appendix B) —
#            evaluation taxonomy, no new algorithmic concepts
# uncovered: cost analysis (Appendix D) — empirical study; finding is that
#            larger models are more cost-effective per best instruction found
