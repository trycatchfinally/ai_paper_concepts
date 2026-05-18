"""
Schick & Schütze (2020/2021) — "Exploiting Cloze Questions for Few Shot Text
Classification and Natural Language Inference"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Sequence
import numpy as np


# ---------------------------------------------------------------------------
# Section 3: Pattern-Verbalizer Pairs (PVPs)
# ---------------------------------------------------------------------------

Label = int   # element of L


@dataclass
class PatternVerbalizer:
    """A pattern-verbalizer pair (PVP) (P, v)  (Sec. 3).

    P: pattern function — maps input phrases to a cloze sentence (one [MASK]).
    v: verbalizer — injective map from each label to a single vocabulary token.
    """
    name:        str
    pattern:     Callable[[tuple[str, ...]], str]   # P(x) → cloze string
    verbalizer:  dict[Label, str]                   # v: L → V

    def apply(self, x: tuple[str, ...]) -> str:
        """Return the cloze-style phrase P(x) with one [MASK] slot."""
        return self.pattern(x)


# PVP examples from Sec. 4.1 (Yelp sentiment classification)
_YELP_PVPS = [
    PatternVerbalizer(
        name="P1",
        pattern=lambda x: f"It was [MASK]. {x[0]}",          # P1(a) = "It was [MASK]. a"
        verbalizer={1: "terrible", 2: "bad", 3: "okay", 4: "good", 5: "great"},
    ),
    PatternVerbalizer(
        name="P2",
        pattern=lambda x: f"Just [MASK]! {x[0]}",             # P2(a) = "Just [MASK]! a"
        verbalizer={1: "terrible", 2: "bad", 3: "okay", 4: "good", 5: "great"},
    ),
]

# PVP examples for natural language inference (MNLI, Sec. 4.1)
_MNLI_PVPS = [
    PatternVerbalizer(
        name="P1",
        pattern=lambda x: f'"{x[0]}"? [MASK], "{x[1]}"',     # P1(a,b) = "a"? [MASK], "b"
        verbalizer={0: "Wrong", 1: "Right", 2: "Maybe"},       # v1
    ),
    PatternVerbalizer(
        name="P2",
        pattern=lambda x: f"{x[0]}? [MASK], {x[1]}",          # P2(a,b) = a? [MASK], b
        verbalizer={0: "No", 1: "Yes", 2: "Maybe"},            # v2
    ),
]


# ---------------------------------------------------------------------------
# Section 3.1: PVP scoring and inference
# ---------------------------------------------------------------------------

class MaskedLM:
    """Stub for a pretrained masked language model M with vocabulary V (Sec. 3.1).

    In practice this is RoBERTa-large (Sec. 4).  Here we represent it as a
    callable returning unnormalized token scores at the [MASK] position.
    """
    def score(self, cloze_phrase: str, token: str) -> float:
        """M(w | z): unnormalized score for token w at the [MASK] position."""
        raise NotImplementedError


def pvp_label_scores(
    pvp: PatternVerbalizer,
    x: tuple[str, ...],
    lm: MaskedLM,
    labels: Sequence[Label],
) -> dict[Label, float]:
    """s_p(l | x) = M(v(l) | P(x))  (Sec. 3.1)."""
    cloze = pvp.apply(x)
    return {l: lm.score(cloze, pvp.verbalizer[l]) for l in labels}


def softmax_scores(raw: dict[Label, float]) -> dict[Label, float]:
    """q_p(l | x) = exp(s_p(l|x)) / Σ_{l'} exp(s_p(l'|x))  (Sec. 3.1)."""
    max_s = max(raw.values())                   # numerical stability
    exp_s = {l: math.exp(v - max_s) for l, v in raw.items()}
    total = sum(exp_s.values())
    return {l: v / total for l, v in exp_s.items()}


# ---------------------------------------------------------------------------
# Section 3.3: Combining PVPs — ensemble with optional weighting
# ---------------------------------------------------------------------------

def ensemble_scores(
    model_scores: Sequence[dict[Label, float]],
    weights: Sequence[float],
    labels: Sequence[Label],
    temperature: float = 2.0,
) -> dict[Label, float]:
    """s_M(l | x) = (1/Z) * Σ_p w(p) * s_p(l | x), then softmax at T (Sec. 3.3).

    temperature: T=2 produces suitably soft labels (Hinton et al. 2015 distillation).
    """
    Z = sum(weights)
    combined: dict[Label, float] = {l: 0.0 for l in labels}
    for ms, w in zip(model_scores, weights):
        for l in labels:
            combined[l] += (w / Z) * ms.get(l, 0.0)
    # Apply temperature scaling before softmax
    scaled = {l: v / temperature for l, v in combined.items()}
    return softmax_scores(scaled)


# ---------------------------------------------------------------------------
# Section 3.3: Knowledge distillation into final classifier C
# ---------------------------------------------------------------------------

@dataclass
class SoftLabeledExample:
    """(x, q) ∈ T_C  — soft-labeled training example (Sec. 3.3, step 3)."""
    input_phrases:  tuple[str, ...]
    soft_labels:    dict[Label, float]   # probability distribution from ensemble


def build_soft_labeled_dataset(
    unlabeled: Sequence[tuple[str, ...]],
    model_scores_per_example: Sequence[Sequence[dict[Label, float]]],
    weights: Sequence[float],
    labels: Sequence[Label],
) -> list[SoftLabeledExample]:
    """Annotate D with ensemble → T_C (Sec. 3.3, step 2-3)."""
    tc: list[SoftLabeledExample] = []
    for x, mscores in zip(unlabeled, model_scores_per_example):
        q = ensemble_scores(mscores, weights, labels)
        tc.append(SoftLabeledExample(input_phrases=x, soft_labels=q))
    return tc


# ---------------------------------------------------------------------------
# Section 3.4: Iterative PET (iPET)
# ---------------------------------------------------------------------------

@dataclass
class IPetGeneration:
    """One generation in the iPET loop (Sec. 3.4, Fig. 2).

    Each generation j multiplies the training set by factor d (default 5).
    Models in generation j are trained on Tij, which is T enlarged by
    examples labeled by a random subset of generation j-1 models.
    """
    generation: int            # j ∈ {0, 1, …, k}
    lambda_frac: float = 0.25  # λ: fraction of previous generation used to label new examples
    d: int = 5                 # dataset growth factor per generation


def ipet_dataset_size(
    initial_size: int,
    d: int,
    generation: int,
    n_labels: int,
) -> int:
    """c_j(l) = d * c_{j-1}(l)  ⟹  total size = n_labels * d^j * (initial/n_labels).

    Paper grows each label's count by d each generation (Sec. 3.4).
    """
    per_label_0: int = max(1, initial_size // n_labels)
    per_label_j: int = per_label_0 * int(d ** generation)
    return per_label_j * n_labels


# ---------------------------------------------------------------------------
# Section 5: Automatic Verbalizer Search (AVS)
# ---------------------------------------------------------------------------

def verbalizer_score(
    token: str,
    label: Label,
    training_examples: Sequence[tuple[tuple[str, ...], Label]],
    pvp: PatternVerbalizer,
    lm: MaskedLM,
) -> float:
    """s_l(t | p) = avg score on positive examples - avg score on negatives (App. E).

    High score ⟹ token t is a good verbalizer for label l.
    """
    pos = [(x, y) for x, y in training_examples if y == label]
    neg = [(x, y) for x, y in training_examples if y != label]
    if not pos:
        return 0.0

    def avg(examples: Sequence[tuple[tuple[str, ...], Label]]) -> float:
        if not examples:
            return 0.0
        total: float = 0.0
        for x, _ in examples:
            cloze = pvp.apply(x)
            total += lm.score(cloze, token)
        return total / len(examples)

    return avg(pos) - avg(neg)


# ---------------------------------------------------------------------------
# Section 3.2: Auxiliary language modeling loss
# ---------------------------------------------------------------------------

def combined_loss(
    lce: float,
    lmlm: float,
    alpha: float = 1e-4,
) -> float:
    """L = (1-α)·L_CE + α·L_MLM  (Sec. 3.2).

    alpha=1e-4 consistently performed well in preliminary experiments.
    Auxiliary LM task prevents catastrophic forgetting during fine-tuning.
    """
    return (1.0 - alpha) * lce + alpha * lmlm


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_pvp_pattern_application() -> None:
    pvp = _YELP_PVPS[0]
    result = pvp.apply(("Best pizza ever!",))
    assert "[MASK]" in result
    assert "Best pizza ever" in result


def test_example_softmax_sums_to_one() -> None:
    raw = {1: 2.0, 2: 1.0, 3: 0.5, 4: 1.5, 5: 3.0}
    q = softmax_scores(raw)
    assert math.isclose(sum(q.values()), 1.0, abs_tol=1e-9)
    assert q[5] > q[1] > q[3]   # highest raw score → highest probability


def test_example_ensemble_uniform_weights() -> None:
    labels = [0, 1, 2]
    # Two models agree on label 1
    scores = [
        {0: 0.1, 1: 0.8, 2: 0.1},
        {0: 0.2, 1: 0.6, 2: 0.2},
    ]
    q = ensemble_scores(scores, weights=[1.0, 1.0], labels=labels)
    assert q[1] > q[0]
    assert q[1] > q[2]
    assert math.isclose(sum(q.values()), 1.0, abs_tol=1e-9)


def test_example_combined_loss() -> None:
    loss = combined_loss(lce=2.0, lmlm=100.0, alpha=1e-4)
    # MLM loss much larger but alpha=1e-4 keeps it from dominating
    assert loss < 2.5


def test_example_ipet_size_growth() -> None:
    # 10 initial examples, 2 labels, factor d=5: generation 2 → 250 examples
    size = ipet_dataset_size(initial_size=10, d=5, generation=2, n_labels=2)
    assert size == 2 * (5 * (5 * 5))   # 2 * 5^2 * (10//2) = 250


def test_example_mnli_pvp_pattern() -> None:
    pvp = _MNLI_PVPS[0]
    result = pvp.apply(("Mia likes pie", "Mia hates pie"))
    assert "[MASK]" in result
    assert "Mia likes pie" in result


# uncovered: RoBERTa / XLM-R fine-tuning implementation — requires transformer library
# uncovered: x-stance multilingual results (Table 3) — application results, not new algorithm
# uncovered: AVS iterative re-sampling of ρ (App. E) — iterative refinement detail
# uncovered: gradient accumulation and batch size scheduling (App. B) — training engineering
