"""
Wei et al. (2022) — "Emergent Abilities of Large Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum, auto
from typing import NamedTuple


# ── Core definition: emergence ────────────────────────────────────────────────

class Emergence:
    """
    §2: an ability is emergent if it is NOT present in smaller models but IS
    present in larger models — it cannot be predicted by extrapolating smaller
    model scaling curves.

    Rooted in Anderson (1972) "More Is Different": quantitative changes produce
    qualitative changes in behavior (phase transition).

    Distinguishing property: on a (log-scale compute, accuracy) plot, the curve
    is near-random until a critical threshold, then jumps sharply above random.
    """
    definition: str = (
        "An ability is emergent if it is not present in smaller models "
        "but is present in larger models."
    )


# ── Scale dimensions ──────────────────────────────────────────────────────────

class ScaleAxis(Enum):
    """
    §2: three primary axes along which language models are scaled.
    The paper uses training FLOPs as the primary x-axis for scaling curves.
    """
    TRAINING_FLOPS  = auto()   # preferred x-axis; captures compute holistically
    PARAM_COUNT     = auto()   # alternative; highly correlated with FLOPs for dense models
    DATASET_SIZE    = auto()   # tokens; not plotted because many families fix it across sizes


# ── Scaling curve shape ───────────────────────────────────────────────────────

@dataclass
class ScalingCurve:
    """
    One (model family, task) pair's performance vs. compute. §2, §3.
    Emergent tasks show a characteristic "flat then jump" shape.
    """
    model_family:     str
    task_name:        str
    scale_axis:       ScaleAxis
    x_values:         list[float]   # compute or param count, log-scale meaningful
    y_values:         list[float]   # task performance (e.g. accuracy)
    random_baseline:  float         # chance level; emergence is measured above this

    def is_emergent(self, threshold_ratio: float = 1.1) -> bool:
        """
        Heuristic check: final performance substantially above random,
        with flat (near-random) performance for most of the curve.
        """
        if not self.y_values:
            return False
        final = self.y_values[-1]
        early_avg = sum(self.y_values[:len(self.y_values)//2]) / max(1, len(self.y_values)//2)
        return (
            final > self.random_baseline * threshold_ratio
            and early_avg < self.random_baseline * threshold_ratio
        )


# ── Prompting paradigms where emergence is observed ───────────────────────────

class PromptingParadigm(Enum):
    FEW_SHOT          = auto()   # §3: K input-output examples in context; popularized by GPT-3
    CHAIN_OF_THOUGHT  = auto()   # §4: model produces intermediate reasoning steps
    INSTRUCTION_TUNING = auto()  # §4: model fine-tuned on instruction-following tasks
    SCRATCHPAD        = auto()   # §4: model writes intermediate computations before answer


@dataclass
class EmergentAbility:
    """
    A concrete ability that appears in the literature as an emergent behavior. §3–4.
    """
    name:             str
    prompting_type:   PromptingParadigm
    model_family:     str
    critical_flops:   float | None   # approx compute at which the jump is observed
    critical_params_b: float | None  # corresponding param count
    benchmark:        str            # e.g. "BIG-bench", "MMLU", "TruthfulQA"


# ── Catalog of emergent abilities from the survey ─────────────────────────────

FEW_SHOT_EMERGENT_ABILITIES: list[EmergentAbility] = [
    EmergentAbility(
        "3-digit arithmetic",
        PromptingParadigm.FEW_SHOT,
        model_family="GPT-3",
        critical_flops=2e22,
        critical_params_b=13.0,
        benchmark="BIG-bench",
    ),
    EmergentAbility(
        "IPA transliteration",                 # International Phonetic Alphabet
        PromptingParadigm.FEW_SHOT,
        model_family="PaLM",
        critical_flops=1e23,
        critical_params_b=62.0,
        benchmark="BIG-bench",
    ),
    EmergentAbility(
        "word unscrambling",
        PromptingParadigm.FEW_SHOT,
        model_family="GPT-3",
        critical_flops=2e22,
        critical_params_b=13.0,
        benchmark="BIG-bench",
    ),
    EmergentAbility(
        "multi-task language understanding (MMLU)",
        PromptingParadigm.FEW_SHOT,
        model_family="Chinchilla",
        critical_flops=3e23,
        critical_params_b=70.0,
        benchmark="MMLU",
    ),
    EmergentAbility(
        "TruthfulQA",
        PromptingParadigm.FEW_SHOT,
        model_family="Gopher",
        critical_flops=5e23,
        critical_params_b=280.0,
        benchmark="TruthfulQA",
    ),
]

AUGMENTED_PROMPTING_EMERGENT_ABILITIES: list[EmergentAbility] = [
    EmergentAbility(
        "multi-step mathematical reasoning",
        PromptingParadigm.CHAIN_OF_THOUGHT,
        model_family="PaLM",
        critical_flops=None,
        critical_params_b=100.0,   # paper: chain-of-thought hurts small models, helps large
        benchmark="GSM8K",
    ),
    EmergentAbility(
        "instruction following",
        PromptingParadigm.INSTRUCTION_TUNING,
        model_family="FLAN",
        critical_flops=None,
        critical_params_b=100.0,
        benchmark="various NLP tasks",
    ),
]


# ── Phase transition concept ───────────────────────────────────────────────────

@dataclass
class PhaseTransition:
    """
    §2: emergence as a phase transition — a concept borrowed from physics.
    The "critical scale" is the threshold at which a qualitative behavioral
    change occurs.  Below threshold, performance ≈ random; above, it is not.
    """
    ability:         EmergentAbility
    below_threshold_accuracy: float   # ≈ random_baseline
    above_threshold_accuracy: float   # substantially above random

    def is_phase_transition(self, random_baseline: float, margin: float = 0.1) -> bool:
        """True if the jump from below to above threshold exceeds margin."""
        return (
            abs(self.below_threshold_accuracy - random_baseline) < margin
            and self.above_threshold_accuracy > random_baseline + margin
        )


# ── Caveats noted in the paper ────────────────────────────────────────────────

@dataclass
class EmergenceCaveat:
    """
    §2: the paper explicitly notes that emergence thresholds are not immutable.
    They depend on data quality, training efficiency, and metric choice.
    """
    note: str


CAVEATS: list[EmergenceCaveat] = [
    EmergenceCaveat(
        "Critical scale depends on data quality; better data → lower compute threshold."
    ),
    EmergenceCaveat(
        "Metric choice can make continuous improvements appear discontinuous."
        # later debated in Schaeffer et al. 2023, which argues emergence is a
        # measurement artifact for some tasks
    ),
    EmergenceCaveat(
        "Models like Chinchilla may be undertrained; 'emergent' scale could shift"
        " with compute-optimal training."
    ),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_emergent_detection() -> None:
    # illustrates the scaling curve "flat then jump" pattern for arithmetic (Fig. 2A)
    curve = ScalingCurve(
        model_family="GPT-3",
        task_name="3-digit arithmetic",
        scale_axis=ScaleAxis.TRAINING_FLOPS,
        x_values=[1e20, 1e21, 1e22, 2e22, 5e22],
        y_values=[0.25, 0.26, 0.24, 0.62, 0.78],
        random_baseline=0.25,
    )
    assert curve.is_emergent()


def test_example_non_emergent_curve() -> None:
    # a gradually improving task is not emergent
    curve = ScalingCurve(
        model_family="GPT-3",
        task_name="triviaqa",
        scale_axis=ScaleAxis.TRAINING_FLOPS,
        x_values=[1e20, 1e21, 1e22, 2e22, 5e22],
        y_values=[0.30, 0.40, 0.50, 0.55, 0.62],
        random_baseline=0.25,
    )
    assert not curve.is_emergent()


def test_example_phase_transition() -> None:
    # illustrates below-threshold ≈ random, above-threshold well above random
    ability = FEW_SHOT_EMERGENT_ABILITIES[0]
    pt = PhaseTransition(ability, below_threshold_accuracy=0.26, above_threshold_accuracy=0.65)
    assert pt.is_phase_transition(random_baseline=0.25)


def test_example_chain_of_thought_emergence() -> None:
    # chain-of-thought is emergent: hurts small models, helps large
    cot_ability = AUGMENTED_PROMPTING_EMERGENT_ABILITIES[0]
    assert cot_ability.prompting_type == PromptingParadigm.CHAIN_OF_THOUGHT
    assert cot_ability.critical_params_b is not None
    assert cot_ability.critical_params_b >= 100.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Appendix D parameter-count x-axis plots — redundant with FLOPs plots structurally
# uncovered: WikiText103 perplexity as scale proxy — correlational analysis, no new concept
# uncovered: full BIG-bench emergent ability list (Appendix E) — catalog, not structural concept
# uncovered: mathematical proof that emergence implies non-linear extrapolation failure — theoretical argument
# uncovered: debate around metric-artifact emergence (Schaeffer et al. 2023) — post-publication critique
