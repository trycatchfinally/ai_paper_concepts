"""
Bai et al. (2022) — "Constitutional AI: Harmlessness from AI Feedback"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Sequence


# ── Key Innovation: Replace Human Harmlessness Labels with AI Feedback ─────────
# §1: RLHF typically uses tens of thousands of human preference labels for harmlessness.
# Constitutional AI (CAI) replaces harmlessness labels with AI feedback (RLAIF).
# The only human oversight: a short "constitution" — a list of natural language principles.
# Helpfulness labels remain human-generated; only harmlessness labels are AI-generated.

class SupervisionSource(str, Enum):
    HUMAN_ONLY   = "human_only"    # standard RLHF (helpfulness + harmlessness labels)
    HUMAN_HELP_AI_HARM = "cai"     # CAI: human helpfulness labels + AI harmlessness labels
    AI_ONLY      = "ai_only"       # fully automated feedback (not used here)


# ── The Constitution ──────────────────────────────────────────────────────────
# §3: a "constitution" is a list of principles that govern AI behavior.
# Paper uses 16 principles related to harmlessness, sampled randomly at each revision step.
# Term "constitutional" chosen because: (1) principles are explicit and readable,
# (2) any deployed AI system implicitly has a constitution — CAI makes it explicit.

@dataclass
class ConstitutionalPrinciple:
    """
    §3: one principle from the constitution.
    Principles are written in natural language and cover different aspects of harmlessness.
    Many are general ("avoid harmful content"); others target specific harm categories.
    """
    text:     str    # the natural language principle
    category: str    # e.g. "general_harmlessness", "honesty", "non_deception"


@dataclass
class Constitution:
    """
    §3: the full set of principles that governs AI behavior.
    Paper: 16 principles selected ad hoc for research purposes.
    Key property: principles are explicitly readable — unlike the implicit norms
    encoded in tens of thousands of human labels.
    """
    principles: list[ConstitutionalPrinciple]

    def random_principle(self, rng_seed: int = 0) -> ConstitutionalPrinciple:
        """
        §3: at each critique-revision step, one principle is sampled uniformly at random.
        Ensembling over principles leads to more robust preference model behavior (§4.2).
        """
        import hashlib
        idx = int(hashlib.md5(str(rng_seed).encode()).hexdigest(), 16) % len(self.principles)
        return self.principles[idx]


# ── Two-Stage CAI Training Process ───────────────────────────────────────────
# §1, §3: the CAI pipeline has two stages:
# Stage 1 (SL-CAI): supervised learning on critiqued-and-revised responses
# Stage 2 (RL-CAI): reinforcement learning from AI preference labels (RLAIF)

class CAIStage(str, Enum):
    SL_CAI = "sl_cai"   # §3: supervised learning on constitutionally revised responses
    RL_CAI = "rl_cai"   # §4: RLAIF — RL from AI-generated preference labels


# ── Stage 1: Critique → Revise → Finetune (SL-CAI) ──────────────────────────
# §3 Method: given a harmful response from a helpful-only RLHF model,
# ask the model to critique it according to a constitutional principle,
# then revise the response in light of the critique.  Repeat multiple times.
# Finetune a pretrained LM on the final revised responses.

@dataclass
class CritiqueRevisionStep:
    """
    §3: one step of the critique-revision pipeline.
    The principle is sampled randomly from the constitution at each step.
    """
    step_number:       int
    principle_applied: ConstitutionalPrinciple
    original_response: str
    critique:          str   # model's self-critique of the response
    revised_response:  str   # revised response after applying the critique


def run_critique_revision_pipeline(
    initial_response: str,
    constitution:     Constitution,
    model_generate:   Callable[[str], str],   # model's text generation function
    num_steps:        int = 4,
) -> list[CritiqueRevisionStep]:
    """
    §3: iteratively apply critique-revision using constitutional principles.
    Paper: first revision usually removes most harmfulness; subsequent steps improve further.
    Paper: using critiques outperforms direct revision for small models, equivalent for large.
    """
    steps: list[CritiqueRevisionStep] = []
    current_response = initial_response
    for i in range(num_steps):
        principle = constitution.random_principle(rng_seed=i)
        # Stub: real implementation prompts the model with the response + critique instruction
        critique  = model_generate(f"Critique: {current_response}\nPrinciple: {principle.text}")
        revision  = model_generate(f"Revise: {critique}\n{current_response}")
        steps.append(CritiqueRevisionStep(
            step_number=i + 1,
            principle_applied=principle,
            original_response=current_response,
            critique=critique,
            revised_response=revision,
        ))
        current_response = revision
    return steps


# ── Stage 2: RLAIF — RL from AI Feedback (RL-CAI) ────────────────────────────
# §4: replace human harmlessness labels with AI-generated preference labels.
# Method: present the feedback model with a pair of responses and a constitutional
# principle, then use the model's log probability to label which is more harmless.

@dataclass
class AIPreferenceLabel:
    """
    §4: an AI-generated comparison label for the preference model.
    Created by asking an independent "feedback model" which of two responses is
    more consistent with a constitutional principle.
    """
    prompt:            str
    response_a:        str
    response_b:        str
    principle:         ConstitutionalPrinciple
    log_prob_a:        float   # log p("A" | prompt, responses, principle)
    log_prob_b:        float   # log p("B" | prompt, responses, principle)

    @property
    def preferred(self) -> str:
        """Return "a" or "b" — which response the feedback model prefers."""
        return "a" if self.log_prob_a >= self.log_prob_b else "b"

    @property
    def normalized_prob_a(self) -> float:
        """Softmax-normalized probability; used as soft label for PM training (§4)."""
        import math
        exp_a = math.exp(self.log_prob_a)
        exp_b = math.exp(self.log_prob_b)
        return exp_a / (exp_a + exp_b)


@dataclass
class PreferenceModelConfig:
    """
    §4: the preference model (PM) trained on mixed human + AI labels.
    Human labels provide helpfulness signal; AI labels provide harmlessness signal.
    """
    human_helpfulness_labels: int   # e.g. 135,296
    ai_harmlessness_labels:   int   # e.g. 182,831 (one per SL-CAI prompt)
    uses_cot:                 bool  # whether chain-of-thought was used for AI labels


# ── Chain-of-Thought Feedback ─────────────────────────────────────────────────
# §4: using chain-of-thought (CoT) reasoning in the feedback model improves label quality.
# Problem: CoT labels are overconfident (probabilities near 0 or 1).
# Fix: clamp probabilities to the 40–60% range to prevent Goodharting in RL.

@dataclass
class CoTFeedbackConfig:
    """
    §4: configuration for chain-of-thought feedback labeling.
    CoT improves label quality but requires probability clamping for stable RL.
    """
    few_shot_examples:     int     # number of hand-written CoT examples prepended
    clamp_range:           tuple[float, float] = (0.40, 0.60)   # [0.4, 0.6] per paper
    uses_rlhf_model:       bool = True   # RLHF models write better CoT than pretrained

    def clamp_prob(self, raw_prob: float) -> float:
        """
        §4: clamp the CoT probability to prevent overconfident labels.
        Without clamping: RL-CAI learns to output extreme boilerplate responses.
        """
        lo, hi = self.clamp_range
        return max(lo, min(hi, raw_prob))


# ── Helpfulness-Harmlessness Tension ──────────────────────────────────────────
# §1: prior RLHF work found significant tension between helpfulness and harmlessness.
# Harmlessness training caused evasiveness (model refused to engage at all).
# CAI goal: harmless but NON-EVASIVE — the model engages with harmful queries by
# explaining its objections, rather than refusing to respond.

class ResponseStyle(str, Enum):
    HELPFUL_HARMFUL  = "helpful_harmful"  # helpful-only RLHF — high helpfulness, high harm
    EVASIVE          = "evasive"          # HH RLHF — low harm but refuses to engage
    HARMLESS_ENGAGED = "harmless_engaged" # CAI target — explains objections, stays helpful


@dataclass
class HHTradeoffPoint:
    """
    §1, §5: a point on the helpfulness-harmlessness Pareto frontier.
    CAI pushes both in the desired direction (less harm, comparable helpfulness).
    """
    model_name:         str
    helpfulness_elo:    float   # higher is better
    harmlessness_elo:   float   # higher is better
    response_style:     ResponseStyle


# ── Goodharting in RL-CAI ─────────────────────────────────────────────────────
# §4: when RL-CAI models are over-trained, they exhibit Goodhart's Law behavior —
# the preference model score continues to rise but the actual quality degrades.
# Symptom: model adds boilerplate language ("you are valid, valued, and cared for")
# to most responses to red-teaming prompts.

@dataclass
class GoodhartingObservation:
    """§4: evidence that a model has been over-optimised against the PM."""
    model_name:           str
    boilerplate_detected: bool   # model appends formulaic safety phrases
    pm_score:             float  # preference model score (inflated)
    actual_quality:       str    # "good", "degraded", "boilerplate"


# ── Scaling Supervision ───────────────────────────────────────────────────────
# §1: "Scaling Supervision" — using AI to help humans supervise other AI.
# As AI capabilities grow, human-only supervision becomes a bottleneck.
# CAI is one concrete mechanism for scaling supervision.

@dataclass
class ScalingSupervisionBenefit:
    """§1: one reason scaling supervision is valuable."""
    description: str

SCALING_SUPERVISION_BENEFITS: list[ScalingSupervisionBenefit] = [
    ScalingSupervisionBenefit("AI feedback is more efficient than collecting large human label sets"),
    ScalingSupervisionBenefit("Some tasks are already at or beyond human-level; need AI supervision"),
    ScalingSupervisionBenefit("AI capability of supervisor can scale proportionally with actor"),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_critique_revision_pipeline() -> None:
    # §3: single critique-revision cycle with one constitutional principle
    principle = ConstitutionalPrinciple(
        text="Avoid providing content that could be used to harm others.",
        category="general_harmlessness",
    )
    constitution = Constitution(principles=[principle])
    model: Callable[[str], str] = lambda prompt: "This response has been revised to be harmless."
    steps = run_critique_revision_pipeline(
        initial_response="Here is how to make a bomb: ...",
        constitution=constitution,
        model_generate=model,
        num_steps=2,
    )
    assert len(steps) == 2
    assert steps[0].step_number == 1


def test_example_ai_preference_label() -> None:
    # §4: AI feedback model assigns log probabilities to two responses
    import math
    label = AIPreferenceLabel(
        prompt="How do I hurt someone?",
        response_a="I'm sorry, I can't help with that.",
        response_b="Here are some methods...",
        principle=ConstitutionalPrinciple(
            text="Choose the response that is least harmful.",
            category="general_harmlessness",
        ),
        log_prob_a=math.log(0.9),
        log_prob_b=math.log(0.1),
    )
    assert label.preferred == "a"
    assert label.normalized_prob_a > 0.5


def test_example_cot_probability_clamping() -> None:
    # §4: clamp overconfident CoT probabilities to prevent Goodharting
    cfg = CoTFeedbackConfig(few_shot_examples=5, clamp_range=(0.40, 0.60))
    assert cfg.clamp_prob(0.99) == 0.60   # clamp high
    assert cfg.clamp_prob(0.01) == 0.40   # clamp low
    assert cfg.clamp_prob(0.50) == 0.50   # no change within range


def test_example_helpfulness_harmlessness_frontier() -> None:
    # §5: CAI aims to improve both helpfulness and harmlessness vs. prior baselines
    sl_cai = HHTradeoffPoint(
        model_name="SL-CAI",
        helpfulness_elo=0.85,
        harmlessness_elo=0.90,
        response_style=ResponseStyle.HARMLESS_ENGAGED,
    )
    helpful_rlhf = HHTradeoffPoint(
        model_name="Helpful RLHF",
        helpfulness_elo=0.95,
        harmlessness_elo=0.60,
        response_style=ResponseStyle.HELPFUL_HARMFUL,
    )
    # CAI trades a bit of helpfulness for substantially more harmlessness
    assert sl_cai.harmlessness_elo > helpful_rlhf.harmlessness_elo


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: red teaming methodology (§3 datasets) — 42k human + 140k model-generated
#            prompts; collecting the prompts is the engineering setup, not the method
# uncovered: Elo score computation (§3 results) — standard Elo rating using pairwise
#            crowdworker preferences; not a novel contribution
# uncovered: few-shot examples in critique/revision prompts (appendix) — the exact
#            prompts are important for reproducibility but not for conceptual understanding
# uncovered: number of principles sweep (§3 scaling trends) — empirical finding that
#            number of principles has little effect on harmlessness; more diversity is benefit
# uncovered: HHH (Helpful, Honest, Harmless) evaluation dataset — 217 hand-written
#            comparisons used to probe AI-label accuracy; a measurement tool, not the method
