"""
Min et al. (2022) — "Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum, auto
from typing import Sequence
import random


# ── Central Finding (§4) ──────────────────────────────────────────────────────

class DemonstrationVariant(Enum):
    """Experimental conditions used to ablate what drives ICL performance (§4, §5).

    Paper notation (from LaTeX macros):
        \\gold    = Demos w/ Gold Labels
        \\random  = Demos w/ Random Labels
        \\answer  = Demos w/ Constant (same label for all examples)
        \\noLabel = Demos w/ No-Labels
        \\noDemos = No Demonstrations at all
    """
    GOLD_LABELS    = auto()   # ground-truth (x_i, y_i) pairs; standard ICL
    RANDOM_LABELS  = auto()   # x_i paired with a randomly sampled label from C \ {y_i}
    CONSTANT_LABEL = auto()   # all examples use the same fixed label
    NO_LABELS      = auto()   # x_i shown without any label
    NO_DEMOS       = auto()   # zero-shot baseline


# ── Three Drivers of ICL Performance (§5) ─────────────────────────────────────

@dataclass
class DemonstrationSignal:
    """The three aspects of demonstrations that actually drive performance (§5).

    Paper's main claim: ground-truth input→label mapping contributes little.
    The real drivers are:
      1. label space    — showing *which labels* are valid
      2. input distribution — showing the style/domain of inputs
      3. format         — showing how input and label are laid out in the sequence
    """
    label_space:        frozenset[str]   # e.g. {"positive", "negative"} — paper §5.1
    input_distribution: str             # description of text domain/style — paper §5.2
    format_template:    str             # e.g. "{input}\n{label}\n\n" — paper §5.3

    # ground_truth_mapping: NOT included — paper shows it barely matters (§4)


# ── Demonstration Formation with Controllable Accuracy (Algorithm 1) ─────────

@dataclass
class ClassificationExample:
    text:  str
    label: str


def form_demonstrations(
    examples: list[ClassificationExample],
    label_space: list[str],
    accuracy: float,                     # paper: a% correct pairs in demonstrations
    rng: random.Random | None = None,
) -> list[tuple[str, str]]:
    """Algorithm 1 (paper Appendix): form k demonstrations at accuracy a%.

    For each example i:
      - with probability a/100: use the gold label y_i
      - otherwise:              sample uniformly from C minus {y_i}

    This is the key experiment showing random labels barely hurt performance.
    """
    if rng is None:
        rng = random.Random(0)

    k = len(examples)
    n_correct = round(k * accuracy)
    correct_indices = set(rng.sample(range(k), n_correct))

    result: list[tuple[str, str]] = []
    for i, ex in enumerate(examples):
        if i in correct_indices:
            result.append((ex.text, ex.label))          # paper: add correct pair
        else:
            wrong_labels = [l for l in label_space if l != ex.label]
            result.append((ex.text, rng.choice(wrong_labels)))  # paper: add incorrect pair
    return result


# ── ICL Prompt Structure ───────────────────────────────────────────────────────

@dataclass
class ICLPrompt:
    """A fully assembled in-context learning prompt (§3, Experimental Setup).

    demonstrations: k (input, label) pairs — the "shots"
    query_input:    the new input x' to be classified
    """
    demonstrations: list[tuple[str, str]]  # paper: k-shot examples
    query_input:    str                    # paper: x'
    separator:      str = "\n\n\n"         # paper §A (Appendix): format per model family

    def render(self) -> str:
        """Linearize demonstrations + query into a single string for the LM."""
        parts = [f"{x}\n{y}" for x, y in self.demonstrations]
        parts.append(self.query_input)
        return self.separator.join(parts)


# ── Evaluation Framework ───────────────────────────────────────────────────────

@dataclass
class ICLEvaluationResult:
    """Tracks performance across demonstration variants for a single dataset/model.

    The key comparison is gold_accuracy vs random_label_accuracy.  Paper's finding:
    the gap is small — typically less than a few percent — across 12 models including GPT-3.
    """
    model_name:          str
    dataset_name:        str
    gold_accuracy:       float   # DemonstrationVariant.GOLD_LABELS
    random_label_accuracy: float # DemonstrationVariant.RANDOM_LABELS
    no_demo_accuracy:    float   # DemonstrationVariant.NO_DEMOS (zero-shot baseline)

    @property
    def ground_truth_gap(self) -> float:
        """How much does having correct labels actually help?  Paper shows this is small."""
        return self.gold_accuracy - self.random_label_accuracy

    @property
    def icl_benefit(self) -> float:
        """Gain from any demonstrations over zero-shot; driven by format/space/distribution."""
        return self.gold_accuracy - self.no_demo_accuracy


# ── Label Space Coverage (§5.1) ───────────────────────────────────────────────

@dataclass
class LabelSpaceEffect:
    """§5.1: exposing the set of valid labels is one key ICL signal.

    Even with random labels, k demonstrations still reveal C = {y_1, …, y_k},
    which helps the model restrict its output distribution.
    """
    label_space: frozenset[str]     # C — the full set of valid output labels


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_form_demonstrations_all_correct() -> None:
    # Algorithm 1 at 100% accuracy → all gold labels
    exs = [ClassificationExample("text1", "pos"), ClassificationExample("text2", "neg")]
    demos = form_demonstrations(exs, ["pos", "neg"], accuracy=1.0)
    assert demos[0][1] == "pos"
    assert demos[1][1] == "neg"


def test_example_form_demonstrations_all_random() -> None:
    # Algorithm 1 at 0% accuracy → all labels are wrong
    exs = [ClassificationExample("text1", "pos"), ClassificationExample("text2", "neg")]
    demos = form_demonstrations(exs, ["pos", "neg"], accuracy=0.0, rng=random.Random(42))
    for _, label in demos:
        # each label must be one of the valid labels
        assert label in ("pos", "neg")


def test_example_prompt_rendering() -> None:
    # verifies the prompt assembles input + label pairs with separator
    demos = [("I loved it", "positive"), ("Terrible", "negative")]
    prompt = ICLPrompt(demonstrations=demos, query_input="Pretty good")
    rendered = prompt.render()
    assert "I loved it\npositive" in rendered
    assert "Pretty good" in rendered


def test_example_ground_truth_gap_is_small() -> None:
    # central finding: gold_accuracy and random_label_accuracy are close
    result = ICLEvaluationResult(
        model_name="GPT-3",
        dataset_name="SST-2",
        gold_accuracy=0.86,
        random_label_accuracy=0.83,
        no_demo_accuracy=0.70,
    )
    assert result.ground_truth_gap < 0.05   # paper: gap is typically small
    assert result.icl_benefit > 0.10        # demonstrations help a lot overall


def test_example_demonstration_signal() -> None:
    # three drivers of ICL performance per §5
    signal = DemonstrationSignal(
        label_space=frozenset({"positive", "negative"}),
        input_distribution="movie review",
        format_template="{input}\n{label}",
    )
    assert "positive" in signal.label_space


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: 26 benchmark datasets — evaluation breadth; no structural concepts to model
# uncovered: template comparison experiments (§A) — manual vs minimal templates; empirical result
# uncovered: silver demonstrations (§6, mentioned in limitations) — zero-shot via LM-generated pseudo-labels; not core claim
# uncovered: chain-of-thought counterfactuals (Madaan et al. cited in Limitations) — follow-up work, out of scope
