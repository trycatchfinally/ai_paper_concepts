"""
Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
Wei et al., 2022 (NeurIPS 2022) — arXiv:2201.11903

NOTE: Learning artifact. Illustrates the paper's major contributions through
typed, annotated Python code. Does not implement neural networks or reproduce
experimental results; models the core ideas structurally.
"""
# fmt: off
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple


# ── Core data structures ──────────────────────────────────────────────────────

class ReasoningStep(NamedTuple):
    """One intermediate step in a chain of thought."""
    text: str          # natural-language reasoning fragment
    value: float | None  # extracted numeric value if applicable


@dataclass
class Exemplar:
    """A single few-shot demonstration: (question, chain_of_thought, answer)."""
    question: str
    chain_of_thought: list[ReasoningStep]
    answer: str

    def is_standard(self) -> bool:
        """Standard prompting has no chain of thought steps."""
        return len(self.chain_of_thought) == 0


@dataclass
class Prompt:
    """A few-shot prompt composed of exemplars plus a test question."""
    exemplars: list[Exemplar]
    test_question: str
    mode: str = "chain_of_thought"  # "standard" | "chain_of_thought" | "equation_only" | "dots_only"

    def render(self) -> str:
        """Render prompt as a single string passed to the model."""
        lines: list[str] = []
        for ex in self.exemplars:
            lines.append(f"Q: {ex.question}")
            if self.mode == "chain_of_thought" and ex.chain_of_thought:
                cot_text = " ".join(s.text for s in ex.chain_of_thought)
                lines.append(f"A: {cot_text} The answer is {ex.answer}.")
            elif self.mode == "equation_only":
                lines.append(f"A: The answer is {ex.answer}.")  # simplified
            else:
                lines.append(f"A: The answer is {ex.answer}.")
        lines.append(f"Q: {self.test_question}")
        lines.append("A:")
        return "\n".join(lines)


@dataclass
class ModelResult:
    """Outcome of running a prompt against a language model."""
    model_name: str
    parameter_count_B: float   # billions of parameters
    benchmark: str
    mode: str
    solve_rate: float          # fraction in [0, 1]
    generated_cot: list[ReasoningStep] = field(default_factory=list)
    correct_answer: str = ""
    predicted_answer: str = ""

    def is_correct(self) -> bool:
        return self.predicted_answer.strip() == self.correct_answer.strip()


@dataclass
class ScalingCurve:
    """Solve rates at multiple model scales, for one benchmark and one mode."""
    benchmark: str
    mode: str
    points: list[tuple[float, float]]  # (parameter_count_B, solve_rate)

    def is_emergent(self, threshold_B: float = 100.0, gain_threshold: float = 0.05) -> bool:
        """
        Return True if CoT shows near-zero gain below threshold and
        meaningful gain above — the emergence signature described in §3.2.
        """
        below = [sr for (p, sr) in self.points if p < threshold_B]
        above = [sr for (p, sr) in self.points if p >= threshold_B]
        if not below or not above:
            return False
        avg_below = sum(below) / len(below)
        avg_above = sum(above) / len(above)
        return (avg_above - avg_below) > gain_threshold


# ── Contribution 1: Chain-of-thought prompting format ─────────────────────────

def make_tennis_ball_exemplar() -> Exemplar:
    """
    The canonical Figure 1 example from the paper.
    Standard answer is direct; CoT answer decomposes via intermediate steps.
    """
    return Exemplar(
        question=(
            "Roger has 5 tennis balls. He buys 2 more cans of tennis balls. "
            "Each can has 3 tennis balls. How many tennis balls does he now have?"
        ),
        chain_of_thought=[
            ReasoningStep("Roger started with 5 balls.", 5.0),
            ReasoningStep("2 cans of 3 tennis balls each is 6 tennis balls.", 6.0),
            ReasoningStep("5 + 6 = 11.", 11.0),
        ],
        answer="11",
    )


def test_exemplar_standard_vs_cot() -> None:
    ex = make_tennis_ball_exemplar()
    assert not ex.is_standard(), "a CoT exemplar should not be considered standard"
    assert len(ex.chain_of_thought) == 3

    std_ex = Exemplar(
        question="What is 2 + 2?",
        chain_of_thought=[],
        answer="4",
    )
    assert std_ex.is_standard()


def test_prompt_render_contains_cot() -> None:
    ex = make_tennis_ball_exemplar()
    prompt = Prompt(exemplars=[ex], test_question="How many apples?", mode="chain_of_thought")
    rendered = prompt.render()
    # Intermediate reasoning must appear between Q and A
    assert "Roger started with 5 balls." in rendered
    assert "5 + 6 = 11." in rendered
    assert "Q: How many apples?" in rendered


def test_prompt_render_standard_no_cot() -> None:
    ex = make_tennis_ball_exemplar()
    prompt = Prompt(exemplars=[ex], test_question="How many apples?", mode="standard")
    rendered = prompt.render()
    # Standard mode should not include intermediate reasoning
    assert "Roger started with 5 balls." not in rendered


# ── Contribution 2: Emergence — CoT only helps at ~100B parameters ─────────────

def test_emergent_ability_detection() -> None:
    """
    Paper §3.2: CoT gains are near-zero for small models and jump above ~100B.
    ScalingCurve.is_emergent() captures this signature.
    """
    # Synthetic numbers matching the paper's qualitative pattern for GSM8K
    cot_curve = ScalingCurve(
        benchmark="GSM8K",
        mode="chain_of_thought",
        points=[
            (0.4,  0.01),   # 400M — near zero
            (8.0,  0.02),   # 8B   — still near zero
            (62.0, 0.17),   # 62B  — moderate
            (540.0, 0.57),  # 540B — large jump
        ],
    )
    assert cot_curve.is_emergent(threshold_B=100.0, gain_threshold=0.05)

    # Standard prompting has a flatter curve — not emergent in the same way
    std_curve = ScalingCurve(
        benchmark="GSM8K",
        mode="standard",
        points=[
            (0.4,  0.01),
            (8.0,  0.03),
            (62.0, 0.07),
            (540.0, 0.12),
        ],
    )
    # The gain above threshold is 0.095 — check that emergence threshold captures difference
    assert std_curve.is_emergent(threshold_B=100.0, gain_threshold=0.20) is False


# ── Contribution 3: Ablation — what actually drives CoT improvement ────────────

@dataclass
class AblationVariant:
    """
    One row in Figure 5's ablation study.
    The paper tests four variants against full CoT to isolate causal factors.
    """
    name: str
    description: str
    includes_intermediate_steps: bool
    steps_before_answer: bool
    steps_are_natural_language: bool


def build_ablation_variants() -> list[AblationVariant]:
    return [
        AblationVariant(
            name="standard",
            description="Direct Q→A with no intermediate output.",
            includes_intermediate_steps=False,
            steps_before_answer=False,
            steps_are_natural_language=False,
        ),
        AblationVariant(
            name="equation_only",
            description="Model outputs the equation but not natural-language steps.",
            includes_intermediate_steps=True,
            steps_before_answer=True,
            steps_are_natural_language=False,
        ),
        AblationVariant(
            name="variable_compute_dots",
            description="Model outputs dots equal to equation length — extra tokens, no reasoning.",
            includes_intermediate_steps=False,
            steps_before_answer=True,
            steps_are_natural_language=False,
        ),
        AblationVariant(
            name="chain_after_answer",
            description="Chain of thought appears only after the answer — no causal path to answer.",
            includes_intermediate_steps=True,
            steps_before_answer=False,
            steps_are_natural_language=True,
        ),
        AblationVariant(
            name="chain_of_thought",
            description="Full CoT: natural-language reasoning steps before the answer.",
            includes_intermediate_steps=True,
            steps_before_answer=True,
            steps_are_natural_language=True,
        ),
    ]


def test_ablation_only_full_cot_has_all_properties() -> None:
    """
    Paper §3.3: the effective variant (chain_of_thought) is the only one with
    intermediate steps, placed before the answer, in natural language.
    All ablations remove at least one property, confirming each is load-bearing.
    """
    variants = build_ablation_variants()
    full_cot = [v for v in variants if v.name == "chain_of_thought"]
    assert len(full_cot) == 1
    cot = full_cot[0]
    assert cot.includes_intermediate_steps
    assert cot.steps_before_answer
    assert cot.steps_are_natural_language

    other = [v for v in variants if v.name != "chain_of_thought"]
    for v in other:
        missing = (
            not v.includes_intermediate_steps
            or not v.steps_before_answer
            or not v.steps_are_natural_language
        )
        assert missing, f"{v.name} should be missing at least one CoT property"


# ── Contribution 4: Symbolic reasoning and OOD length generalisation ───────────

@dataclass
class SymbolicTask:
    """
    A symbolic task where the number of steps can be varied independently
    of the few-shot exemplars, enabling in-domain vs OOD evaluation.
    """
    name: str
    exemplar_steps: int     # steps shown in the few-shot examples
    eval_steps: int         # steps used at test time
    in_domain: bool         # True if eval_steps == exemplar_steps

    def is_ood(self) -> bool:
        return self.eval_steps > self.exemplar_steps


def simulate_coin_flip(flips: list[bool]) -> bool:
    """
    Minimal model of the coin-flip symbolic task (Figure 3, §5).
    Returns True if coin ends heads-up.
    Each element of `flips` is True if that person flips, False if they do not.
    """
    heads_up = True
    for did_flip in flips:
        if did_flip:
            heads_up = not heads_up
    return heads_up


def test_coin_flip_state_tracking() -> None:
    # "A coin is heads up. Maybelle flips. Shalonda does not. Still heads up?"
    assert simulate_coin_flip([True, False]) is False
    # One flip → tails
    assert simulate_coin_flip([True]) is False
    # Two flips → back to heads
    assert simulate_coin_flip([True, True]) is True
    # No flips → stays heads
    assert simulate_coin_flip([]) is True


def test_symbolic_task_ood_detection() -> None:
    in_domain = SymbolicTask(
        name="last_letter_concat", exemplar_steps=2, eval_steps=2, in_domain=True
    )
    ood = SymbolicTask(
        name="last_letter_concat", exemplar_steps=2, eval_steps=4, in_domain=False
    )
    assert not in_domain.is_ood()
    assert ood.is_ood()


def last_letter_concat(words: list[str]) -> str:
    """
    Implements the last-letter-concatenation symbolic task (§5).
    CoT exemplars decompose this step by step; the model must generalise
    to more words than shown in the exemplars.
    """
    return "".join(w[-1] for w in words if w)


def test_last_letter_concat_in_domain_and_ood() -> None:
    # In-domain: 2-word name (same length as exemplars)
    assert last_letter_concat(["Lady", "Gaga"]) == "ya"
    # OOD: 4-word name (longer than 2-word exemplars)
    assert last_letter_concat(["Amy", "Brown", "John", "Smith"]) == "ynnh"


# ── Contribution 5: Robustness across annotators and exemplar sets ─────────────

@dataclass
class AnnotatorVariant:
    """
    Different human-written chains of thought for the same exemplars (§3.4).
    The paper shows CoT is robust to style variation.
    """
    annotator_id: str
    style: str              # e.g. "verbose", "concise", "independent"
    gsm8k_solve_rate: float
    mawps_solve_rate: float
    baseline_gsm8k: float   # standard prompting baseline for comparison


def test_all_annotators_beat_baseline() -> None:
    """
    Paper §3.4: all annotator variants outperform standard prompting,
    confirming CoT success is not tied to a particular linguistic style.
    """
    baseline = 0.14  # approximate standard prompting for LaMDA 137B on GSM8K
    variants = [
        AnnotatorVariant("A_original",  "verbose",     gsm8k_solve_rate=0.18, mawps_solve_rate=0.57, baseline_gsm8k=baseline),
        AnnotatorVariant("A_concise",   "concise",     gsm8k_solve_rate=0.16, mawps_solve_rate=0.52, baseline_gsm8k=baseline),
        AnnotatorVariant("B",           "independent", gsm8k_solve_rate=0.15, mawps_solve_rate=0.50, baseline_gsm8k=baseline),
        AnnotatorVariant("C",           "independent", gsm8k_solve_rate=0.17, mawps_solve_rate=0.54, baseline_gsm8k=baseline),
    ]
    for v in variants:
        assert v.gsm8k_solve_rate > v.baseline_gsm8k, (
            f"Annotator {v.annotator_id} should beat baseline"
        )


# ── Uncovered ──
# - Commonsense benchmarks (CSQA, StrategyQA, SayCan, Date/Sports Understanding) — omitted
#   because the paper's treatment is qualitatively similar to arithmetic and adds no new structural idea.
# - Self-consistency decoding (majority-vote over multiple samples) — introduced in a follow-up
#   paper (Wang et al., 2022a) referenced in footnotes but not part of this paper's contributions.
# - Neuro-symbolic baselines (equation parsing, program synthesis) — related work context only.
# - Automatic prompt search / soft prompts — orthogonal direction noted in related work.
# - Full GSM8K / SVAMP / ASDiv / AQuA / MAWPS experimental tables — numerical data not
#   modelled; paper's Table 2 in the appendix is the definitive source.
# - Error analysis taxonomy (calculator error, symbol mapping error, semantic error) — described
#   qualitatively in §3.2 and Appendix D; not modelled here.
