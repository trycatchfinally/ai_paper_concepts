"""
Schulhoff et al. (2024) — "The Prompt Report: A Systematic Survey of Prompting Techniques"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from enum import Enum
from typing import NamedTuple


# ── Core vocabulary: what is a prompt? ───────────────────────────────────────

class PromptComponent(Enum):
    """Named components that may appear in a prompt (§1.2.1).

    Not all components are required; the directive is the only essential one.
    """
    DIRECTIVE           = "directive"        # core intent / instruction or question
    EXAMPLES            = "examples"         # exemplars / shots showing the task
    OUTPUT_FORMATTING   = "output_format"    # CSV, markdown, JSON, etc.
    STYLE_INSTRUCTIONS  = "style"            # tone, register, persona cues
    ROLE                = "role"             # persona: "act as a travel writer"
    ADDITIONAL_INFO     = "context"          # background info to include in generation


class PromptTemplate(NamedTuple):
    """A prompt template with named slots (§1.2.1, §1.2.2).

    A template becomes a Prompt when all slot variables are filled.
    Example: "Classify the tweet as positive or negative: {TWEET}"
    """
    template:   str                         # string with {VARIABLE} placeholders
    components: list[PromptComponent]       # which components the template uses


def instantiate_template(template: str, **kwargs: str) -> str:
    """Fill in template slots to produce a concrete prompt (§1.2.1, Fig. 1.2)."""
    result = template
    for key, val in kwargs.items():
        result = result.replace(f"{{{key.upper()}}}", val)
    return result


def test_instantiate_template() -> None:
    tmpl = "Classify as positive or negative: {TWEET}"
    prompt = instantiate_template(tmpl, tweet="Great film!")
    assert prompt == "Classify as positive or negative: Great film!"


def test_template_with_missing_slot_unchanged() -> None:
    tmpl = "Translate {TEXT} to Spanish."
    result = instantiate_template(tmpl, other="irrelevant")
    assert "{TEXT}" in result, "unfilled slots should remain as-is"


# ── Taxonomy: 6 categories of text-based prompting ───────────────────────────

class PromptingCategory(Enum):
    """Top-level taxonomy from 58 identified text-based prompting techniques (§2.2).

    Paper covers: ICL, Zero-Shot, Thought Generation, Decomposition,
    Ensembling, and Self-Criticism.
    """
    IN_CONTEXT_LEARNING = "icl"
    ZERO_SHOT           = "zero_shot"
    THOUGHT_GENERATION  = "thought_generation"
    DECOMPOSITION       = "decomposition"
    ENSEMBLING          = "ensembling"
    SELF_CRITICISM      = "self_criticism"


class PromptingTechnique(NamedTuple):
    """One entry in the taxonomy (§2.2, Fig. 2.2).

    Each of the 58 text-based techniques has a name, category, and description.
    """
    name:        str
    category:    PromptingCategory
    description: str


# Representative subset of the 58 text-based techniques (§2.2)
TECHNIQUES: list[PromptingTechnique] = [
    # ── In-Context Learning ────────────────────────────────────────────────
    PromptingTechnique(
        "Few-Shot Prompting",
        PromptingCategory.IN_CONTEXT_LEARNING,
        "Provide k input-output exemplars in the prompt; no weight updates (§2.2.1)",
    ),
    PromptingTechnique(
        "KNN Selection",
        PromptingCategory.IN_CONTEXT_LEARNING,
        "Select exemplars nearest to test input by embedding similarity (§2.2.1.2)",
    ),
    PromptingTechnique(
        "Vote-K",
        PromptingCategory.IN_CONTEXT_LEARNING,
        "Propose unlabeled candidates, annotate them, use for few-shot prompting (§2.2.1.2)",
    ),
    # ── Zero-Shot ──────────────────────────────────────────────────────────
    PromptingTechnique(
        "Role Prompting",
        PromptingCategory.ZERO_SHOT,
        "Assign a specific persona to the GenAI (e.g., 'act as a travel writer') (§2.2.2)",
    ),
    PromptingTechnique(
        "Rephrase and Respond (RaR)",
        PromptingCategory.ZERO_SHOT,
        "Instruct LLM to rephrase and expand question before answering (§2.2.2)",
    ),
    PromptingTechnique(
        "Re-reading (RE2)",
        PromptingCategory.ZERO_SHOT,
        "Prepend 'Read the question again:' and repeat question in prompt (§2.2.2)",
    ),
    # ── Thought Generation ─────────────────────────────────────────────────
    PromptingTechnique(
        "Chain-of-Thought (CoT)",
        PromptingCategory.THOUGHT_GENERATION,
        "Include reasoning path in exemplar answers to elicit step-by-step thinking (§2.2.3)",
    ),
    PromptingTechnique(
        "Zero-Shot-CoT",
        PromptingCategory.THOUGHT_GENERATION,
        "Append 'Let's think step by step.' without any exemplars (§2.2.3.1)",
    ),
    PromptingTechnique(
        "Step-Back Prompting",
        PromptingCategory.THOUGHT_GENERATION,
        "First ask a generic high-level question before reasoning about specific one (§2.2.3.1)",
    ),
    PromptingTechnique(
        "Auto-CoT",
        PromptingCategory.THOUGHT_GENERATION,
        "Automatically generate chains of thought via Zero-Shot-CoT, use as few-shot (§2.2.3.2)",
    ),
    # ── Decomposition ──────────────────────────────────────────────────────
    PromptingTechnique(
        "Least-to-Most",
        PromptingCategory.DECOMPOSITION,
        "Break problem into sub-problems, solve sequentially appending each answer (§2.2.4)",
    ),
    PromptingTechnique(
        "Tree-of-Thought (ToT)",
        PromptingCategory.DECOMPOSITION,
        "Build tree of intermediate thoughts, evaluate and search over them (§2.2.4)",
    ),
    PromptingTechnique(
        "Skeleton-of-Thought",
        PromptingCategory.DECOMPOSITION,
        "Generate answer skeleton, then solve sub-problems in parallel (§2.2.4)",
    ),
    # ── Ensembling ─────────────────────────────────────────────────────────
    PromptingTechnique(
        "Self-Consistency",
        PromptingCategory.ENSEMBLING,
        "Sample multiple CoT paths with temperature > 0, majority vote (§2.2.5)",
    ),
    PromptingTechnique(
        "Mixture of Reasoning Experts (MoRE)",
        PromptingCategory.ENSEMBLING,
        "Use different specialized prompts per reasoning type, pick highest-agreement (§2.2.5)",
    ),
    # ── Self-Criticism ─────────────────────────────────────────────────────
    PromptingTechnique(
        "Self-Refine",
        PromptingCategory.SELF_CRITICISM,
        "LLM iteratively critiques and refines its own output (§2.2.6)",
    ),
]


def techniques_by_category(cat: PromptingCategory) -> list[PromptingTechnique]:
    """Return all techniques in a given category."""
    return [t for t in TECHNIQUES if t.category == cat]


def test_taxonomy_has_all_categories() -> None:
    """Every PromptingCategory should have at least one technique."""
    represented = {t.category for t in TECHNIQUES}
    for cat in PromptingCategory:
        assert cat in represented, f"no technique for category {cat}"


def test_techniques_by_category_filters() -> None:
    cot_techs = techniques_by_category(PromptingCategory.THOUGHT_GENERATION)
    assert len(cot_techs) >= 3
    names = {t.name for t in cot_techs}
    assert "Chain-of-Thought (CoT)" in names
    assert "Zero-Shot-CoT" in names


# ── Few-shot design decisions ─────────────────────────────────────────────────

class ExemplarDesign(NamedTuple):
    """The six design decisions for few-shot prompts (§2.2.1.1, Fig. 2.3).

    Each factor independently affects output quality.
    """
    quantity:    int     # number of exemplars; more generally helps (diminishing returns at ~20)
    ordering:    str     # "random" | "proximity" | "entropy" — can swing accuracy ±40%+
    label_dist:  str     # "balanced" | "skewed" — skewed biases toward majority class
    label_qual:  str     # "correct" | "noisy" — impact unclear, varies by model size
    fmt:         str     # e.g. "Q: A:" | "Input: Output:" — match training distribution
    similarity:  str     # "diverse" | "similar" — similar usually better, diverse sometimes


def validate_exemplar_design(design: ExemplarDesign) -> list[str]:
    """Return warnings for potentially problematic few-shot design choices (§2.2.1.1)."""
    warnings: list[str] = []
    if design.quantity > 20:
        warnings.append("quantity > 20: diminishing returns likely (Brown et al. 2020)")
    if design.ordering == "random":
        warnings.append("random ordering: up to ±40% accuracy swing; try entropy-sorted")
    if design.label_dist == "skewed":
        warnings.append("skewed label distribution: model may be biased toward majority class")
    return warnings


def test_validate_warns_on_random_ordering() -> None:
    design = ExemplarDesign(
        quantity=8, ordering="random", label_dist="balanced",
        label_qual="correct", fmt="Q: A:", similarity="similar",
    )
    warnings = validate_exemplar_design(design)
    assert any("ordering" in w for w in warnings)


def test_validate_no_warnings_on_good_design() -> None:
    design = ExemplarDesign(
        quantity=8, ordering="proximity", label_dist="balanced",
        label_qual="correct", fmt="Q: A:", similarity="similar",
    )
    warnings = validate_exemplar_design(design)
    assert len(warnings) == 0


# ── Prompt engineering: iterative refinement process ─────────────────────────

class PromptEngineeringStep(NamedTuple):
    """One iteration of the prompt engineering cycle (§1.2.2, Fig. 1.4).

    Cycle: infer on dataset → evaluate → modify prompt template.
    """
    iteration:   int
    template:    str
    score:       float    # evaluation metric on held-out set
    modification: str     # what was changed from previous iteration


def prompt_engineering_loop(
    initial_template: str,
    evaluations: list[tuple[str, float]],  # (modification, score) per step
) -> PromptEngineeringStep:
    """Simulate a prompt engineering loop, returning the best step (§1.2.2).

    In practice the loop calls a GenAI API and scores outputs on a dataset.
    """
    best_step = PromptEngineeringStep(
        iteration=0, template=initial_template, score=0.0, modification="initial"
    )
    template = initial_template
    for i, (mod, score) in enumerate(evaluations, 1):
        step = PromptEngineeringStep(
            iteration=i, template=template + f" [{mod}]",
            score=score, modification=mod,
        )
        if score > best_step.score:
            best_step = step
        template = step.template
    return best_step


def test_prompt_engineering_loop_returns_best() -> None:
    steps = [("added role", 0.70), ("added CoT", 0.85), ("simplified", 0.80)]
    best = prompt_engineering_loop("Classify: {TEXT}", steps)
    assert best.score == 0.85
    assert "added CoT" in best.modification


# ── Answer engineering: shape, space, extractor ──────────────────────────────

class AnswerShape(Enum):
    """Controls the format of the GenAI's output (§2.5.1)."""
    TOKEN         = "token"          # single token or short string
    SPAN          = "span"           # verbatim span extracted from input
    PROBABILITY   = "probability"    # numeric probability distribution
    FREE_FORM     = "free_form"      # unconstrained natural language


class AnswerExtractor(NamedTuple):
    """Parses the raw model output to a final answer (§2.5.3, Fig. 1.4).

    The extractor converts strings like "This phrase is positive" → "positive".
    """
    pattern: str       # regex or keyword to extract the answer
    default: str       # fallback if pattern not found


def extract_answer(raw_output: str, extractor: AnswerExtractor) -> str:
    """Apply extractor to model output to obtain the structured final answer (§2.5.3)."""
    import re
    match = re.search(extractor.pattern, raw_output, re.IGNORECASE)
    return match.group(0) if match else extractor.default


def test_extract_answer_found() -> None:
    ext = AnswerExtractor(pattern=r"\b(positive|negative)\b", default="unknown")
    assert extract_answer("This review is positive overall.", ext) == "positive"


def test_extract_answer_fallback() -> None:
    ext = AnswerExtractor(pattern=r"\b(yes|no)\b", default="unknown")
    assert extract_answer("The answer remains unclear.", ext) == "unknown"


# ── Security: prompt injection taxonomy ──────────────────────────────────────

class PromptHackType(Enum):
    """Types of prompt hacking attacks (§5.1.1).

    Prompt injection: insert malicious instructions into user-controlled input.
    Jailbreaking: bypass safety guidelines via creative prompt structures.
    Prompt leaking: extract the system prompt from the model's output.
    """
    PROMPT_INJECTION = "injection"    # attacker inserts instructions in user input
    JAILBREAKING     = "jailbreak"    # bypass safety restrictions
    PROMPT_LEAKING   = "leaking"      # extract confidential system prompt


class HardeningMeasure(NamedTuple):
    """A defence against prompt hacking attacks (§5.1.3)."""
    name:       str
    mitigates:  list[PromptHackType]
    description: str


HARDENING_MEASURES: list[HardeningMeasure] = [
    HardeningMeasure(
        "Input filtering",
        [PromptHackType.PROMPT_INJECTION],
        "Detect and reject inputs containing known injection patterns",
    ),
    HardeningMeasure(
        "Instruction hierarchy",
        [PromptHackType.JAILBREAKING, PromptHackType.PROMPT_INJECTION],
        "System prompt instructions take precedence over user instructions",
    ),
    HardeningMeasure(
        "Output sanitisation",
        [PromptHackType.PROMPT_LEAKING],
        "Post-process outputs to remove verbatim system prompt content",
    ),
]


def test_hardening_measure_injection_covered() -> None:
    """At least one measure should address prompt injection."""
    covered = {
        hack
        for measure in HARDENING_MEASURES
        for hack in measure.mitigates
    }
    assert PromptHackType.PROMPT_INJECTION in covered


def test_hardening_measure_all_attack_types_have_defence() -> None:
    """Every attack type should have at least one hardening measure."""
    covered = {
        hack
        for measure in HARDENING_MEASURES
        for hack in measure.mitigates
    }
    for hack_type in PromptHackType:
        assert hack_type in covered, f"no measure covers {hack_type}"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: multimodal prompting (§3.2) — image, audio, video, 3D prompt techniques;
#            text-only scope maintained in this file
# uncovered: multilingual prompting (§3.1) — cross-lingual ICL, translation prompting;
#            separate concern from core taxonomy
# uncovered: agent extensions (§4.1) — tool-use, RAG, code-generation agents;
#            require runtime infrastructure beyond prompt structure
# uncovered: MMLU benchmarking case study (§6.1) — empirical results, not taxonomy
# uncovered: entrapment prompting case study (§6.2) — domain-specific application
