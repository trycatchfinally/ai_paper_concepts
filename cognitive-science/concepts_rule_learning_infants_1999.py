"""
Marcus et al. (1999) — "Rule Learning by Seven-Month-Old Infants"
Science, Vol. 283, No. 5398, pp. 77–80.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import ClassVar, NamedTuple

import numpy as np

# ── Core Grammar Types ────────────────────────────────────────────────────────

class GrammarType(Enum):
    """Structural pattern of a three-word sentence.

    Each grammar names slot positions by letter; repeated letters mean the
    corresponding words must be identical (§ experiment design).
    """
    ABA = auto()   # first word == third word; "ga ti ga"
    ABB = auto()   # second word == third word; "ga ti ti"
    AAB = auto()   # first word == second word; "ga ga ti"  (experiment 3)


@dataclass(frozen=True)
class Word:
    """A single synthetic word produced by a speech synthesiser (§ methods).

    In the paper, each word is a consonant-vowel-consonant syllable.
    Voicing of the initial consonant is the phonetic feature controlled
    in experiments 2 and 3.
    """
    syllable:       str         # e.g. "ga", "ti", "wo"
    voiced_initial: bool        # True if the initial consonant is voiced (+voiced)


@dataclass(frozen=True)
class Sentence:
    """Three-word stimulus sentence.

    paper: "three-word sentences constructed from an artificial language" (§1)
    """
    w1: Word
    w2: Word
    w3: Word

    def grammar(self) -> GrammarType | None:
        """Classify this sentence's structural pattern, if any."""
        if self.w1.syllable == self.w3.syllable and self.w1.syllable != self.w2.syllable:
            return GrammarType.ABA
        if self.w2.syllable == self.w3.syllable and self.w1.syllable != self.w2.syllable:
            return GrammarType.ABB
        if self.w1.syllable == self.w2.syllable and self.w1.syllable != self.w3.syllable:
            return GrammarType.AAB
        return None

    def has_immediate_reduplication(self) -> bool:
        """True iff consecutive words are identical (relevant to exp. 3 control).

        paper: "Strings from the ABB grammar contain immediately reduplicated
        elements … whereas strings from the ABA grammar do not." (§ discussion
        of experiment 3)
        """
        return self.w1.syllable == self.w2.syllable or self.w2.syllable == self.w3.syllable


# ── Transitional Probabilities ────────────────────────────────────────────────

class TransitionalProbabilityModel:
    """Bigram co-occurrence statistics over a training corpus.

    paper: "transitional probabilities, which are estimates of how likely one
    item is to follow another" (§ introduction, citing Saffran et al. 1996).

    The SRN (Simple Recurrent Network) referenced throughout the paper
    computes essentially this kind of associative, weight-based statistics
    over sequential inputs. The paper shows such statistics are insufficient
    for rule learning.
    """

    def __init__(self) -> None:
        self._counts:  dict[str, dict[str, int]] = {}   # counts[w_i][w_j] = n
        self._totals:  dict[str, int] = {}              # totals[w_i]

    def train(self, sentences: list[Sentence]) -> None:
        """Accumulate bigram counts from a habituation corpus."""
        for s in sentences:
            for prev, curr in [(s.w1, s.w2), (s.w2, s.w3)]:
                self._counts.setdefault(prev.syllable, {})
                self._counts[prev.syllable][curr.syllable] = (
                    self._counts[prev.syllable].get(curr.syllable, 0) + 1
                )
                self._totals[prev.syllable] = self._totals.get(prev.syllable, 0) + 1

    def tp(self, w1: str, w2: str) -> float:
        """Transitional probability P(w2 | w1) from the training corpus.

        Returns 0.0 for any pair that was not observed — this is the crucial
        failure mode for novel-word test sentences (all test TPs == 0.0).
        """
        if w1 not in self._counts or w2 not in self._counts[w1]:
            return 0.0
        return self._counts[w1][w2] / self._totals[w1]

    def can_distinguish_test(
        self,
        consistent: Sentence,
        inconsistent: Sentence,
    ) -> bool:
        """Return True iff the TP model predicts a looking-time difference.

        paper: "all the words in the test sentences are novel and, hence,
        their transitional probabilities … are all zero." (§ conclusion)
        So this always returns False for the paper's test sentences.
        """
        tp_consistent = (
            self.tp(consistent.w1.syllable, consistent.w2.syllable) +
            self.tp(consistent.w2.syllable, consistent.w3.syllable)
        )
        tp_inconsistent = (
            self.tp(inconsistent.w1.syllable, inconsistent.w2.syllable) +
            self.tp(inconsistent.w2.syllable, inconsistent.w3.syllable)
        )
        return abs(tp_consistent - tp_inconsistent) > 1e-9


# ── Algebraic Rule Representation ─────────────────────────────────────────────

class SlotLabel(Enum):
    """Abstract position labels used in an algebraic rule.

    paper: "open-ended abstract relationships for which we can substitute
    arbitrary items" — analogous to variables in y = x + 2 (§ introduction).
    """
    A = "A"
    B = "B"


@dataclass(frozen=True)
class AlgebraicRule:
    """A structural equality constraint over three abstract slots.

    paper: "the first item X is the same as the third item Y" (§ conclusion)
    or more generally "item I is the same as item J".

    This is what the paper argues infants acquire — a rule over *placeholders*
    (variables), not a table of observed transitions.
    """
    pattern: tuple[SlotLabel, SlotLabel, SlotLabel]  # e.g. (A, B, A) for ABA

    @classmethod
    def from_grammar(cls, g: GrammarType) -> "AlgebraicRule":
        A, B = SlotLabel.A, SlotLabel.B
        mapping = {
            GrammarType.ABA: (A, B, A),
            GrammarType.ABB: (A, B, B),
            GrammarType.AAB: (A, A, B),
        }
        return cls(pattern=mapping[g])

    def is_consistent(self, sentence: Sentence) -> bool:
        """Check whether a sentence (with any words) satisfies this rule.

        Crucially, this works for *novel* words — words never seen in training.
        This is the generalisation capacity that the paper argues infants have
        and that simple recurrent networks lack.
        """
        slots: dict[SlotLabel, str] = {}
        words = [sentence.w1, sentence.w2, sentence.w3]
        for label, word in zip(self.pattern, words):
            if label in slots:
                if slots[label] != word.syllable:
                    return False
            else:
                slots[label] = word.syllable
        return True


# ── Familiarisation / Habituation Paradigm ───────────────────────────────────

class LookingPreference(Enum):
    """Coding of infant looking behaviour during a test trial.

    paper: "the dependent measure was the total time that the infant spent
    looking at the light associated with the speaker" (§ methods, footnote 9)
    """
    CONSISTENT   = "consistent"    # infant looked longer at the consistent item
    INCONSISTENT = "inconsistent"  # infant looked longer at the inconsistent item
    NO_PREFERENCE = "no_preference"


@dataclass
class TestTrial:
    """One test trial: a consistent/inconsistent pair and the infant's response.

    paper: "12 sentences … Half the test trials were 'consistent sentences' …
    half … were 'inconsistent sentences'" (§ experiment 1)
    """
    __test__: ClassVar[bool] = False  # domain class; not a pytest test suite
    consistent:   Sentence
    inconsistent: Sentence
    looking_time_consistent_s:   float   # seconds
    looking_time_inconsistent_s: float   # seconds

    def preference(self, threshold_s: float = 0.1) -> LookingPreference:
        diff = self.looking_time_inconsistent_s - self.looking_time_consistent_s
        if diff > threshold_s:
            return LookingPreference.INCONSISTENT
        if diff < -threshold_s:
            return LookingPreference.CONSISTENT
        return LookingPreference.NO_PREFERENCE


class ExperimentResult(NamedTuple):
    """Aggregate statistics reported for each of the three experiments.

    paper: Table 1 — mean listening times and ANOVA results.
    """
    experiment:              int
    n_infants:               int
    mean_consistent_s:       float   # mean seconds on consistent side
    mean_inconsistent_s:     float   # mean seconds on inconsistent side
    se_consistent:           float   # standard error
    se_inconsistent:         float   # standard error
    f_statistic:             float   # repeated-measures ANOVA F(1, n-2)
    p_value:                 float
    n_preferred_inconsistent: int    # number of infants who looked longer at inconsistent


# Replication of Table 1 from the paper
REPORTED_RESULTS: list[ExperimentResult] = [
    ExperimentResult(1, 16, 6.3, 9.0, 0.65, 0.54, 25.7, 0.001, 15),
    ExperimentResult(2, 16, 5.6, 7.35, 0.47, 0.68, 25.6, 0.005, 15),
    ExperimentResult(3, 16, 6.4, 8.5, 0.38, 0.5,  40.3, 0.001, 16),
]


# ── Phonetic Control (Experiments 2 & 3) ─────────────────────────────────────

@dataclass(frozen=True)
class PhoneticFeatureSet:
    """The set of phonetic features that vary across test words.

    Experiment 2 design: the features that distinguish test words from each
    other (e.g. voicing) must *not* be features that varied in the habituation
    items. This rules out the explanation that infants learned sequences of
    phonetic features rather than abstract structural rules.

    paper: "the set of phonetic features that distinguished the test words from
    each other did not distinguish the words that appeared in the habituation
    sentences" (§ experiment 2)
    """
    features: frozenset[str]   # e.g. frozenset({"voicing"})


def is_phonetically_controlled(
    hab_feature_variation: PhoneticFeatureSet,
    test_feature_variation: PhoneticFeatureSet,
) -> bool:
    """Return True iff the habituation corpus provides no information about
    the phonetic dimensions that distinguish test items — the control criterion.
    """
    return hab_feature_variation.features.isdisjoint(test_feature_variation.features)


# ── Simple Recurrent Network (SRN) Failure Analysis ──────────────────────────

class SRNLimitationType(Enum):
    """Catalogue of reasons why the SRN cannot account for the infants' results.

    paper: "the SRN is unable to distinguish the inconsistent and consistent
    sentences, because the network … learns by altering network connection
    weights for each word independently. As a result, there is no
    generalisation to novel words." (§ conclusion, footnote 22)
    """
    NO_VARIABLE_BINDING       = auto()  # no explicit variable / placeholder slot
    WORD_INDEPENDENT_WEIGHTS  = auto()  # each word gets its own weight vector
    ZERO_TP_FOR_NOVEL_WORDS   = auto()  # test TPs are all 0 → model predicts nothing
    PHONETIC_FEATURE_LIMIT    = auto()  # phonetic-feature SRN fails exp. 2 & 3 anyway


@dataclass
class SRNFailureMode:
    """A specific experiment and the SRN limitation that rules it out.

    Footnote 22 in the paper provides the most detailed technical analysis.
    """
    experiment:    int
    limitation:    SRNLimitationType
    explanation:   str


SRN_FAILURE_MODES: list[SRNFailureMode] = [
    SRNFailureMode(
        1,
        SRNLimitationType.ZERO_TP_FOR_NOVEL_WORDS,
        "Test words never appeared in habituation; all bigram TPs are 0.0.",
    ),
    SRNFailureMode(
        2,
        SRNLimitationType.PHONETIC_FEATURE_LIMIT,
        "Feature-level SRN trained on non-varying voicing cannot use voicing "
        "to distinguish test items (footnote 22).",
    ),
    SRNFailureMode(
        3,
        SRNLimitationType.NO_VARIABLE_BINDING,
        "Both AAB and ABB contain reduplication; SRN cannot abstract the "
        "positional rule without variable binding.",
    ),
]


# ── Dual-Mechanism Hypothesis ─────────────────────────────────────────────────

class LearningMechanism(Enum):
    """The two learning tools the paper proposes infants possess.

    paper: "infants possess at least two distinct tools for learning about the
    world … one device that tracks statistical relationships such as transitional
    probabilities and another that manipulates variables, allowing children to
    learn rules." (§ conclusion)
    """
    STATISTICAL   = "statistical"    # tracks transitional probabilities (Saffran 1996)
    ALGEBRAIC     = "algebraic"      # manipulates abstract variable placeholders


@dataclass(frozen=True)
class DualMechanismAccount:
    """The paper's theoretical conclusion.

    Neither mechanism alone is sufficient for language acquisition, but
    both may be necessary prerequisites (§ conclusion final paragraph).
    """
    mechanisms:         tuple[LearningMechanism, LearningMechanism]
    sufficient_for_language: bool   # paper explicitly says False
    necessary:          bool        # paper says both are necessary prerequisites


MARCUS_1999_ACCOUNT = DualMechanismAccount(
    mechanisms=(LearningMechanism.STATISTICAL, LearningMechanism.ALGEBRAIC),
    sufficient_for_language=False,
    necessary=True,
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_aba_grammar_consistency() -> None:
    """Illustrate that AlgebraicRule(ABA) accepts "ga ti ga" and rejects "ga ti ti"."""
    rule = AlgebraicRule.from_grammar(GrammarType.ABA)

    ga = Word("ga", voiced_initial=True)
    ti = Word("ti", voiced_initial=False)

    aba_sentence = Sentence(ga, ti, ga)
    abb_sentence = Sentence(ga, ti, ti)

    assert rule.is_consistent(aba_sentence)
    assert not rule.is_consistent(abb_sentence)


def test_example_novel_word_generalisation() -> None:
    """AlgebraicRule generalises to words never seen in training (experiment 1).

    Test sentences used "wo fe wo" / "wo fe fe" — words absent from
    habituation ("ga ti ga", etc.).  The rule is purely structural.
    """
    rule = AlgebraicRule.from_grammar(GrammarType.ABA)

    wo = Word("wo", voiced_initial=True)
    fe = Word("fe", voiced_initial=False)

    novel_consistent   = Sentence(wo, fe, wo)   # "wo fe wo" — consistent with ABA
    novel_inconsistent = Sentence(wo, fe, fe)   # "wo fe fe" — inconsistent with ABA

    assert rule.is_consistent(novel_consistent)
    assert not rule.is_consistent(novel_inconsistent)


def test_example_tp_model_fails_on_novel_words() -> None:
    """Transitional probability model gives 0.0 for all novel test word pairs.

    This shows why the TP account cannot explain infants' discrimination:
    all test-word TPs w.r.t. the habituation corpus are identically zero.
    """
    ga = Word("ga", voiced_initial=True)
    ti = Word("ti", voiced_initial=False)

    model = TransitionalProbabilityModel()
    model.train([
        Sentence(ga, ti, ga),
        Sentence(ga, ti, ga),
    ])

    wo = Word("wo", voiced_initial=True)
    fe = Word("fe", voiced_initial=False)

    assert model.tp("wo", "fe") == 0.0
    assert model.tp("fe", "wo") == 0.0
    assert model.tp("fe", "fe") == 0.0

    # Consistent test: "wo fe wo"; Inconsistent: "wo fe fe" — model can't tell them apart
    consistent   = Sentence(wo, fe, wo)
    inconsistent = Sentence(wo, fe, fe)
    assert not model.can_distinguish_test(consistent, inconsistent)


def test_example_sentence_grammar_detection() -> None:
    """Sentence.grammar() correctly classifies ABA, ABB, AAB patterns."""
    ga = Word("ga", voiced_initial=True)
    ti = Word("ti", voiced_initial=False)

    assert Sentence(ga, ti, ga).grammar() == GrammarType.ABA
    assert Sentence(ga, ti, ti).grammar() == GrammarType.ABB
    assert Sentence(ga, ga, ti).grammar() == GrammarType.AAB
    assert Sentence(ga, ga, ga).grammar() is None   # no matching pattern


def test_example_experiment3_reduplication_control() -> None:
    """Both AAB and ABB contain immediate reduplication; infants still discriminate.

    Experiment 3 shows infants cannot be relying solely on detecting
    reduplication — the AAB vs ABB comparison holds reduplication constant
    and forces the infant to track *position* of the repeated element.
    """
    ga = Word("ga", voiced_initial=True)
    ti = Word("ti", voiced_initial=False)

    abb = Sentence(ga, ti, ti)   # reduplication at positions 2–3
    aab = Sentence(ga, ga, ti)   # reduplication at positions 1–2

    assert abb.has_immediate_reduplication()
    assert aab.has_immediate_reduplication()

    # Both have reduplication — discrimination requires tracking *which* slot
    # is repeated, i.e. variable binding, not just reduplication detection.
    rule_abb = AlgebraicRule.from_grammar(GrammarType.ABB)
    rule_aab = AlgebraicRule.from_grammar(GrammarType.AAB)

    assert rule_abb.is_consistent(abb)
    assert not rule_abb.is_consistent(aab)
    assert rule_aab.is_consistent(aab)
    assert not rule_aab.is_consistent(abb)


def test_example_phonetic_control_criterion() -> None:
    """Experiment 2: test features (voicing) must not vary in habituation items."""
    hab_features  = PhoneticFeatureSet(features=frozenset())          # all +voiced; no voicing variation
    test_features = PhoneticFeatureSet(features=frozenset({"voicing"}))  # test varies voicing

    # Habituation gives infants no information about voicing; still they discriminate.
    assert is_phonetically_controlled(hab_features, test_features)


def test_example_looking_time_preference() -> None:
    """TestTrial.preference() codes the looking-time direction reported in Table 1."""
    ga = Word("ga", voiced_initial=True)
    ti = Word("ti", voiced_initial=False)

    trial = TestTrial(
        consistent=Sentence(ga, ti, ga),
        inconsistent=Sentence(ga, ti, ti),
        looking_time_consistent_s=6.3,    # exp 1 group mean
        looking_time_inconsistent_s=9.0,  # exp 1 group mean
    )
    assert trial.preference() == LookingPreference.INCONSISTENT


def test_example_reported_results_structure() -> None:
    """REPORTED_RESULTS captures all three experiments from Table 1."""
    assert len(REPORTED_RESULTS) == 3
    for result in REPORTED_RESULTS:
        # All three experiments show significant preference for inconsistent items
        assert result.p_value <= 0.005
        assert result.mean_inconsistent_s > result.mean_consistent_s
        # In each experiment, at least 15 of 16 infants preferred the inconsistent side
        assert result.n_preferred_inconsistent >= 15


def test_example_dual_mechanism_account() -> None:
    """The dual-mechanism conclusion: statistical + algebraic, both necessary."""
    account = MARCUS_1999_ACCOUNT
    assert LearningMechanism.STATISTICAL in account.mechanisms
    assert LearningMechanism.ALGEBRAIC   in account.mechanisms
    assert not account.sufficient_for_language   # paper is explicit: both are prerequisites, not sufficient
    assert account.necessary


def test_example_looking_time_effect_size() -> None:
    """Compute Cohen's d-like effect from reported means and SEs for experiment 1.

    The paper does not report effect sizes directly; this illustrates how the
    group difference relates to the standard errors using numpy.
    """
    result = REPORTED_RESULTS[0]  # experiment 1
    # Approximate pooled SE (rough; equal-n design, n=16)
    pooled_se = float(np.sqrt(
        (result.se_consistent ** 2 + result.se_inconsistent ** 2) / 2
    ))
    difference = result.mean_inconsistent_s - result.mean_consistent_s
    # difference / pooled_se is a rough signal-to-noise ratio
    assert difference > 0
    ratio = difference / pooled_se
    assert ratio > 2.0   # very clear signal relative to measurement noise


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: familiarisation procedure timing details — footnote 9 describes booth
#   geometry, light-flash sequencing, and the 2-s look-away cutoff; these are
#   apparatus implementation details, not conceptual contributions
# uncovered: speech synthesiser output format — stimuli were Bell Labs synthesiser
#   audio; reproducing the acoustic generation pipeline adds no conceptual value
# uncovered: Hummel & Holyoak (1997) LISA model — the paper mentions tensor-product
#   networks with explicit variable binding as the right architecture; modelling
#   that architecture is a separate paper's contribution
# uncovered: statistical ANOVA computation — repeated-measures ANOVA is standard
#   methodology, not a paper contribution; formula derivation adds no insight here
# uncovered: Saffran et al. (1996) TP replication — the paper takes statistical
#   learning as established background; it is not re-derived here
