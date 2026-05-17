"""
Sakaguchi, Le Bras, Bhagavatula & Choi (2019) — "WinoGrande: An Adversarial Winograd Schema
Challenge at Scale"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum


# ── Winograd Schema Challenge (WSC) ──────────────────────────────────────────
# §1 Introduction: WSC (Levesque, Davis & Morgenstern 2011) is a commonsense
# reasoning benchmark proposed as an alternative to the Turing Test.
# Structural design (§1, Table 1):
#   - TWIN SENTENCES: a pair of nearly identical sentences (≥70% word overlap).
#   - TRIGGER WORD: a word (different in the two sentences) that flips the correct
#     pronoun resolution answer between the twins.
#   - ANSWER CHOICES: two noun phrases (the two entities in the sentence).
# Property: trivial for humans (~94%) but hard for machines that rely on
# selectional preferences or word associations.

@dataclass
class WinogradProblem:
    """
    A single WSC-style pronoun resolution problem (§1).
    sentence_a:  the first twin sentence.
    sentence_b:  the second twin sentence (shares ≥70% words with sentence_a).
    trigger_a:   the trigger word in sentence_a.
    trigger_b:   the trigger word in sentence_b (replaces trigger_a; flips answer).
    answer_a:    the correct answer (entity) for sentence_a.
    answer_b:    the correct answer (entity) for sentence_b.
    Both answer options are the same pair of nouns in both sentences; the trigger
    word changes which is correct.
    """
    sentence_a: str
    sentence_b: str
    trigger_a:  str   # the word that sets the correct answer for sentence_a
    trigger_b:  str   # different word; flips the correct answer in sentence_b
    answer_a:   str   # entity the pronoun refers to in sentence_a
    answer_b:   str   # entity the pronoun refers to in sentence_b
    # paper example: "trophy … too large" (answer: trophy) vs
    #                "trophy … too small" (answer: suitcase)

    def is_twin(self) -> bool:
        """
        Verify the twin structure: sentences differ only in the trigger word
        and have high lexical overlap (§1: 'nearly identical questions').
        Simplified check.
        """
        words_a = set(self.sentence_a.split())
        words_b = set(self.sentence_b.split())
        overlap = words_a & words_b
        total = words_a | words_b
        return len(overlap) / len(total) >= 0.7 if total else False


# ── Annotation Artifacts and Dataset Bias ────────────────────────────────────
# §1 Introduction: WSC is vulnerable to ANNOTATION ARTIFACTS — unintended
# statistical patterns introduced by problem authors who subconsciously
# repeat crafting strategies (Trichelair et al. 2018).
# Word association bias: the trigger word is more frequently associated with
# one answer in corpora, allowing models to solve the problem without reasoning.
# Example (§1, Table 1, example (4)): "predators" co-occurs more often with
# "lions" than "zebras" — models exploit this without understanding causation.

class BiasType(str, Enum):
    WORD_ASSOCIATION    = "word-association"    # trigger co-occurs with one answer
    STYLISTIC_PATTERN   = "stylistic-pattern"   # repeated question structure
    EMBEDDING_SHORTCUT  = "embedding-shortcut"  # machine-detectable via embeddings


@dataclass
class BiasInstance:
    """
    A WSC problem with a detected annotation artifact (§1 and §3).
    problem: the underlying WinogradProblem.
    bias:    the type of artifact that leaks the answer.
    bias_note: description of the specific shortcut.
    """
    problem:   WinogradProblem
    bias:      BiasType
    bias_note: str


# ── WinoGrande: Large-Scale Crowdsourcing ────────────────────────────────────
# §2: WinoGrande collects 77k twin problems via Amazon Mechanical Turk, of which
# 53k pass validation, resulting in 44k after AFLITE filtering.
# Key crowdsourcing design (§2):
#   - Workers primed with a random WikiHow anchor word to encourage topic diversity.
#   - Twin sentences must be 15–30 words; ≥70% word overlap.
#   - Validated by 3 independent workers: must agree on correct answer, unambiguity,
#     and that the question cannot be answered by word association alone.
#   - Two domains: (i) SOCIAL commonsense (two people with contrasting attributes)
#                  (ii) PHYSICAL commonsense (two objects with contrasting properties)

class CrowdsourcingDomain(str, Enum):
    SOCIAL   = "social-commonsense"    # two people, contrasting attributes/roles
    PHYSICAL = "physical-commonsense"  # two objects, contrasting properties/usage

@dataclass
class WinoGrandeProblem:
    """
    A crowdsourced WinoGrande twin sentence problem (§2).
    Inherits the WSC twin structure but generated at scale via crowdsourcing.
    """
    problem:    WinogradProblem
    domain:     CrowdsourcingDomain
    anchor_word: str   # randomly assigned WikiHow word used to prime creativity
    validated:  bool   # True if 3 workers agreed on answer and unambiguity


# ── AFLITE: Adversarial Filtering Algorithm ───────────────────────────────────
# §3: AFLITE (Adversarial FiLtering with Iterative TrEatment) generalizes the
# adversarial filtering (AF) algorithm of Zellers et al. (2018).
# Key improvement over AF:
#   - Does NOT require over-generation of new data instances (avoids distributional bias).
#   - Does NOT require retraining a model at each iteration (much lighter).
#   - Uses pre-computed NEURAL EMBEDDINGS (RoBERTa fine-tuned on 6k instances)
#     as instance representations — generalizes from word-level to embedding-level bias.
# Algorithm (§3, Algorithm 1):
#   Input: dataset D=(X,y), ensemble size n, training set size m, cutoff k, threshold τ
#   1. Partition D into (T_i, V_i) n times randomly (|T_i| = m).
#   2. Train a linear classifier (logistic regression) on each T_i.
#   3. Score each instance: score(e) = fraction of correct predictions across ensemble.
#   4. Remove the top-k instances with score ≥ τ (easily-classifiable = biased).
#   5. Repeat until convergence (fewer than k instances removed per round).
# Rationale: instances easily predicted by an ensemble of simple classifiers
# from dense embeddings have detectable dataset-specific shortcuts.

@dataclass
class AFLITEConfig:
    """
    Hyperparameters for the AFLITE algorithm (§3, Algorithm 1).
    Paper uses: n=64 classifiers, m=10,000 training instances, k=500 cutoff, τ=0.75.
    """
    n:    int   = 64      # ensemble size: number of linear classifiers
    m:    int   = 10_000  # training set size for each classifier in the ensemble
    k:    int   = 500     # cutoff: number of top instances removed per round
    tau:  float = 0.75    # filtering threshold: instances with score ≥ τ are removed

def aflite_score(
    correct_predictions: int,
    total_predictions:   int,
) -> float:
    """
    Score for one instance (§3, Algorithm 1, line 11).
    score(e) = |{p ∈ E(e) : p == y}| / |E(e)|
    High score → instance is easily predicted → likely biased → remove.
    """
    if total_predictions == 0:
        return 0.0
    return correct_predictions / total_predictions

def aflite_should_remove(score: float, tau: float = 0.75) -> bool:
    """
    Filtering decision (§3, Algorithm 1, line 12): remove if score ≥ threshold.
    Instances above threshold are detectable shortcuts; removing them reduces bias.
    """
    return score >= tau


# ── Three Bias Reduction Baselines ───────────────────────────────────────────
# §3 "Assessment of AFLITE": compared against two baselines.
# 1. Random reduction: randomly subsample to same size — no bias reduction.
# 2. PMI-based filtering: filter using pointwise mutual information between
#    trigger words and answers. PMI captures human-detectable word associations
#    but NOT embedding-level (machine-detectable) shortcuts.
# AFLITE outperforms both: it captures biases that PMI and humans miss.

class FilteringMethod(str, Enum):
    NONE             = "no-filtering"      # original crowdsourced data
    RANDOM_REDUCTION = "random-reduction"  # random subsample (baseline 1)
    PMI_FILTERING    = "pmi-filtering"     # pointwise mutual information (baseline 2)
    AFLITE           = "aflite"            # adversarial embedding-based filtering


# ── Performance Gap: Humans vs Models ────────────────────────────────────────
# §Abstract and §Experiments: WinoGrande difficulty comparison.
# Human accuracy: 94.0%
# RoBERTa (best model at time of publication):
#   - With 2% training data  (800 instances):  59.4%
#   - With 100% training data (41k instances): 79.1%
# Gap: 15–35 percentage points below human performance.
# Transfer: WinoGrande-trained models set new SOTA on five related benchmarks:
#   WSC → 90.1%, DPR → 93.1%, COPA → 90.6%, KnowRef → 85.6%, Winogender → 97.1%.
# Caveat (§Conclusion): transfer gains may reflect biases STILL in those benchmarks,
# not genuine commonsense acquisition — hence the concern about overestimation.

@dataclass
class PerformanceResult:
    """
    One evaluation result on WinoGrande or a related benchmark (§Experiments).
    model_name:    the system evaluated.
    benchmark:     the dataset evaluated on.
    accuracy:      fraction correct (0.0–1.0).
    training_frac: fraction of WinoGrande training data used (1.0 = 41k instances).
    """
    model_name:    str
    benchmark:     str
    accuracy:      float
    training_frac: float = 1.0


HUMAN_PERFORMANCE: PerformanceResult = PerformanceResult(
    model_name="human",
    benchmark="WinoGrande",
    accuracy=0.94,
    training_frac=1.0,
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_twin_sentence_structure() -> None:
    # §1 Table 1: canonical twin pair; trigger flips the correct answer
    prob = WinogradProblem(
        sentence_a="The trophy doesn't fit into the brown suitcase because it's too large.",
        sentence_b="The trophy doesn't fit into the brown suitcase because it's too small.",
        trigger_a="large",
        trigger_b="small",
        answer_a="trophy",    # too large → the trophy is large
        answer_b="suitcase",  # too small → the suitcase is small
    )
    assert prob.answer_a != prob.answer_b   # trigger flips the answer
    assert prob.is_twin()


def test_example_aflite_score_and_filter() -> None:
    # §3 Algorithm 1: high score → easily classifiable → should be removed
    score_biased   = aflite_score(correct_predictions=50, total_predictions=64)
    score_unbiased = aflite_score(correct_predictions=30, total_predictions=64)
    assert aflite_should_remove(score_biased, tau=0.75)    # 0.78 ≥ 0.75
    assert not aflite_should_remove(score_unbiased, tau=0.75)   # 0.47 < 0.75


def test_example_human_vs_roberta_gap() -> None:
    # §Abstract: human–machine accuracy gap of 15–35 percentage points
    roberta_2pct = PerformanceResult("RoBERTa", "WinoGrande", 0.594, training_frac=0.02)
    roberta_100pct = PerformanceResult("RoBERTa", "WinoGrande", 0.791, training_frac=1.0)
    gap_2pct   = HUMAN_PERFORMANCE.accuracy - roberta_2pct.accuracy
    gap_100pct = HUMAN_PERFORMANCE.accuracy - roberta_100pct.accuracy
    assert 0.30 <= gap_2pct   <= 0.36   # ~35% gap with minimal training
    assert 0.14 <= gap_100pct <= 0.16   # ~15% gap with full training


def test_example_biased_instance_detection() -> None:
    # §1 Table 1: "predators" word-association bias (example 4 in paper)
    biased_prob = WinogradProblem(
        sentence_a="The lions ate the zebras because they are predators.",
        sentence_b="The lions ate the zebras because they are meaty.",
        trigger_a="predators", trigger_b="meaty",
        answer_a="lions", answer_b="zebras",
    )
    artifact = BiasInstance(
        problem=biased_prob,
        bias=BiasType.WORD_ASSOCIATION,
        bias_note="'predators' co-occurs more with 'lions' than 'zebras' in corpora",
    )
    assert artifact.bias == BiasType.WORD_ASSOCIATION


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: PMI-based filtering baseline formula (§3) — f(t₁, t₂) = ΔPMI across
#            twin pair; mathematical measure, not a new concept
# uncovered: RoBERTa fine-tuning details (§Experiments) — hyperparameters, learning
#            rate schedule; empirical detail, not an architectural concept
# uncovered: transfer to WSC/DPR/COPA/KnowRef/Winogender (§Experiments) — SOTA
#            results on five benchmarks; the transfer mechanism is standard
#            fine-tuning, not a new concept introduced by this paper
# uncovered: crowdsourcing qualification criteria (§2) — 99% AMT approval rate,
#            5k approvals, $0.40 per twin; logistical detail, not a structural concept
