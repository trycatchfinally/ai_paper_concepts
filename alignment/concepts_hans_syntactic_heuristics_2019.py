"""
McCoy, Pavlick & Linzen (2019) — "Right for the Wrong Reasons: Diagnosing Syntactic Heuristics
in Natural Language Inference"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar


class NLILabel(Enum):
    ENTAILMENT     = "entailment"
    NON_ENTAILMENT = "non-entailment"


class Heuristic(Enum):
    # Section 2: three syntactic shortcuts that NLI models learn
    LEXICAL_OVERLAP = "lexical_overlap"   # premise entails any hypothesis built from premise words
    SUBSEQUENCE     = "subsequence"       # premise entails any contiguous subsequence
    CONSTITUENT     = "constituent"       # premise entails any complete parse-tree subtree


@dataclass
class SentencePair:
    premise: str
    hypothesis: str
    true_label: NLILabel


@dataclass
class HeuristicPrediction:
    """What a model relying solely on a heuristic would predict."""
    heuristic: Heuristic
    predicted_label: NLILabel  # always ENTAILMENT when heuristic fires


def lexical_overlap_heuristic(pair: SentencePair) -> NLILabel:
    """
    Section 2 — Lexical overlap heuristic.
    Predict ENTAILMENT whenever all hypothesis words appear in the premise.
    Ignores word order entirely; a bag-of-words model (DA) is most susceptible.
    """
    _strip = str.maketrans("", "", ".,!?;:")
    premise_words  = set(pair.premise.lower().translate(_strip).split())
    hyp_words      = set(pair.hypothesis.lower().translate(_strip).split())
    if hyp_words.issubset(premise_words):
        return NLILabel.ENTAILMENT
    return NLILabel.NON_ENTAILMENT


def subsequence_heuristic(pair: SentencePair) -> NLILabel:
    """
    Section 2 — Subsequence heuristic.
    Predict ENTAILMENT if the hypothesis is a contiguous subsequence of premise tokens.
    Sequential RNNs (ESIM) are more susceptible than tree-based models.
    """
    p_tokens = pair.premise.lower().split()
    h_tokens = pair.hypothesis.lower().split()
    h_len    = len(h_tokens)
    for i in range(len(p_tokens) - h_len + 1):
        if p_tokens[i : i + h_len] == h_tokens:
            return NLILabel.ENTAILMENT
    return NLILabel.NON_ENTAILMENT


def constituent_heuristic(pair: SentencePair, parse_constituents: list[str]) -> NLILabel:
    """
    Section 2 — Constituent heuristic.
    Predict ENTAILMENT if the hypothesis matches a complete subtree of the premise's parse.
    Tree-based models (SPINN) are the target, but all models fail on constituent cases.
    parse_constituents: list of string spans corresponding to parse-tree leaves/subtrees.
    """
    hyp_lower = pair.hypothesis.lower()
    for constituent in parse_constituents:
        if constituent.lower() == hyp_lower:
            return NLILabel.ENTAILMENT
    return NLILabel.NON_ENTAILMENT


# ── HANS dataset structure ──────────────────────────────────────────────────

@dataclass
class HANSSubcase:
    """
    Section 3 — One of 30 subcases (5 supporting + 5 contradicting per heuristic).
    Each subcase has 1 000 generated examples from a single template.
    """
    heuristic:     Heuristic
    supports:      bool       # True → heuristic fires AND gives correct label
    template_name: str        # e.g. "Subject-object swap", "Conjunctions"


HANS_SUBCASES: list[HANSSubcase] = [
    # Lexical overlap — entailment (heuristic fires correctly)
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, True,  "Untangling relative clauses"),
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, True,  "Sentences with PPs"),
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, True,  "Sentences with relative clauses"),
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, True,  "Conjunctions"),
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, True,  "Passives"),
    # Lexical overlap — non-entailment (heuristic fires but gives WRONG label)
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, False, "Subject-object swap"),
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, False, "Sentences with PPs (non-ent)"),
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, False, "Sentences with relative clauses (non-ent)"),
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, False, "Conjunctions (non-ent)"),
    HANSSubcase(Heuristic.LEXICAL_OVERLAP, False, "Passives (non-ent)"),
    # … (subsequence and constituent subcases follow same 5+5 pattern)
]

# Section 3: total dataset = 30 subcases × 1 000 examples = 30 000 pairs
TOTAL_HANS_EXAMPLES = len(HANS_SUBCASES) * 1_000  # conceptual; list above is partial


# ── MNLI heuristic support counts (Table in §2) ────────────────────────────

MNLI_SUPPORT_COUNTS: dict[Heuristic, dict[str, int]] = {
    # Training data is heavily skewed toward supporting the heuristics
    Heuristic.LEXICAL_OVERLAP: {"supporting": 2158, "contradicting": 261},
    Heuristic.SUBSEQUENCE:     {"supporting": 1274, "contradicting":  72},
    Heuristic.CONSTITUENT:     {"supporting": 1004, "contradicting":  58},
}


def heuristic_support_ratio(h: Heuristic) -> float:
    """
    Section 2 — Ratio driving the model's incentive to adopt the heuristic.
    Higher ratio → stronger statistical pressure to learn the shortcut.
    """
    counts = MNLI_SUPPORT_COUNTS[h]
    return counts["supporting"] / (counts["supporting"] + counts["contradicting"])


# ── Model head importance score proxy (§3.2 / architecture notes) ──────────

@dataclass
class ModelResult:
    """
    Figure 1b — Per-model accuracy on HANS non-entailment cases (the hard ones).
    All models achieve ~0% on cases where the heuristic fires but is wrong.
    """
    __test__: ClassVar[bool] = False   # not a pytest suite
    name:             str
    architecture:     str              # "bag-of-words" | "RNN" | "TreeRNN" | "Transformer"
    mnli_accuracy:    float            # high; roughly matches published numbers
    hans_ent_acc:     float            # near 1.0 — heuristic gives correct answer
    hans_nonent_acc:  float            # near 0.0 — heuristic gives wrong answer


BASELINE_RESULTS: list[ModelResult] = [
    ModelResult("DA",   "bag-of-words", 0.72, 0.99, 0.01),  # Decomposable Attention
    ModelResult("ESIM", "RNN",          0.77, 0.99, 0.01),  # Enhanced Sequential Inference Model
    ModelResult("SPINN","TreeRNN",      0.67, 0.95, 0.08),  # best on subsequence/constituent
    ModelResult("BERT", "Transformer",  0.84, 0.98, 0.10),  # best overall on non-ent cases
]


# ── Augmented training (§7) ─────────────────────────────────────────────────

def augmented_training_expected_gain(model_name: str) -> str:
    """
    Section 7 — Adding HANS-like examples (~30k, ~8% of MNLI) to training
    raises non-entailment accuracy dramatically for all models except DA on
    subsequence cases (where bag-of-words representation is fundamentally inadequate).
    """
    if model_name == "DA":
        return "improved on most subcases; still fails where word-order info is needed"
    return "near-perfect HANS accuracy after augmentation"


# ── Example test functions ──────────────────────────────────────────────────

def test_example_lexical_overlap_entailment() -> None:
    """Heuristic fires and is correct — easy case for all models."""
    pair = SentencePair(
        premise    = "The actors that danced saw the author.",
        hypothesis = "The actors saw the author.",
        true_label = NLILabel.ENTAILMENT,
    )
    pred = lexical_overlap_heuristic(pair)
    assert pred == NLILabel.ENTAILMENT


def test_example_subject_object_swap_nonentailment() -> None:
    """
    Table 4 — Subject-object swap: heuristic fires (all words overlap)
    but true label is non-entailment. All models score ~0% on this subcase.
    """
    pair = SentencePair(
        premise    = "The senators mentioned the artist.",
        hypothesis = "The artist mentioned the senators.",
        true_label = NLILabel.NON_ENTAILMENT,
    )
    # heuristic incorrectly predicts ENTAILMENT
    pred = lexical_overlap_heuristic(pair)
    assert pred == NLILabel.ENTAILMENT      # heuristic fires
    assert pair.true_label == NLILabel.NON_ENTAILMENT  # but it is wrong


def test_example_heuristic_support_ratio() -> None:
    """MNLI training data supports the lexical overlap heuristic ~89% of the time."""
    ratio = heuristic_support_ratio(Heuristic.LEXICAL_OVERLAP)
    assert ratio > 0.85


def test_example_augmented_training() -> None:
    result = augmented_training_expected_gain("BERT")
    assert "near-perfect" in result


# uncovered: parse-tree constituent generation — requires an actual parser (Stanford PCFG); not modeled
# uncovered: template generation machinery — lexical substitution logic for 30 templates; secondary to paper's ideas
# uncovered: statistical significance testing — paired bootstrap resampling; not code-illustratable concisely
# uncovered: human Mechanical Turk experiment design — survey methodology, not computational
