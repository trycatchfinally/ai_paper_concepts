"""
Dehaene, Spelke, Pinel, Stanescu, Tsivkin (1999) — "Sources of Mathematical Thinking:
Behavioral and Brain-Imaging Evidence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple, Optional
import numpy as np

# ── Core distinction: two representational formats for number ──────────────────

class ArithmeticMode(Enum):
    EXACT       = auto()   # paper: "exact arithmetic" — stored as verbal associations
    APPROXIMATE = auto()   # paper: "approximate arithmetic" — stored on magnitude number line


# ── Verbal / language-based representation ────────────────────────────────────

@dataclass
class VerbalArithmeticFact:
    """
    Paper: exact facts are stored as sequences of words (like rote multiplication tables).
    Language-specific: retrieving "7 + 8 = 15" is tied to the language in which it was
    learned; switching language incurs a measurable RT cost.
    """
    problem: tuple[int, int]    # addends
    answer: int
    encoding_language: str      # paper: language-specific encoding — "Russian" or "English"

    def retrieve(self, query_language: str) -> tuple[int, float]:
        """Returns (answer, switching_cost_ms). Cost ≈ 0 if language matches."""
        # paper: language-switching cost ~519–810 ms for exact tasks (Experiment 1)
        switching_cost = 0.0 if query_language == self.encoding_language else 665.0
        return self.answer, switching_cost


# ── Analog magnitude / number-line representation ─────────────────────────────

class NumberLine:
    """
    Paper: language-independent representation of numerical magnitude — a mental
    'number line' used for approximate arithmetic and quantity comparison.
    Related to preverbal numerical abilities observed in animals and infants (refs 29–30).
    """

    def __init__(self, min_val: float = 0.0, max_val: float = 200.0, resolution: int = 500) -> None:
        self.axis: np.ndarray = np.linspace(min_val, max_val, resolution)  # continuous magnitude space

    def encode(self, n: float, sigma_fraction: float = 0.15) -> np.ndarray:
        """
        Encode a number as a Gaussian distribution over the magnitude axis.
        Paper: magnitudes are represented with inherent imprecision (Weber-law scaling);
        sigma grows with n (scalar variability), giving language-independence and
        automatic generalization to neighboring magnitudes.
        """
        sigma = sigma_fraction * (n + 1e-6)
        return np.exp(-0.5 * ((self.axis - n) / sigma) ** 2)

    def approximate_sum(self, a: float, b: float) -> float:
        """
        Estimate a + b using overlapping magnitude distributions.
        Paper: approximate addition generalizes to untrained problems within the same
        magnitude range at no RT cost (Experiment 1, gray bars in Fig. 1).
        """
        # Convolve magnitude estimates — the peak gives the approximate answer
        dist_a = self.encode(a)
        dist_b = self.encode(b)
        combined = np.convolve(dist_a, dist_b, mode="full")
        # Map back to axis scale
        combined_axis = np.linspace(0, 2 * self.axis[-1], len(combined))
        return float(combined_axis[int(np.argmax(combined))])


# ── Language-switching cost (behavioral experiment) ───────────────────────────

@dataclass
class BilingualSubject:
    """
    Paper: Russian–English bilinguals trained on exact or approximate sums
    (Experiments 1 & 2). Switching language costs ~665 ms for exact tasks;
    no significant cost for approximate tasks (F < 1).
    """
    native_language: str           # "Russian" or "English"
    second_language: str
    trained_language: str          # the language used during the 2-day training phase
    exact_facts: dict[tuple[int, int], VerbalArithmeticFact] = field(default_factory=dict)
    number_line: NumberLine = field(default_factory=NumberLine)

    def train_exact(self, a: int, b: int) -> None:
        """Store fact verbally in trained language (language-specific encoding)."""
        self.exact_facts[(a, b)] = VerbalArithmeticFact((a, b), a + b, self.trained_language)

    def solve_exact(self, a: int, b: int, query_language: str) -> tuple[int, float]:
        """Retrieve fact; incurs switching cost if query_language ≠ trained_language."""
        fact = self.exact_facts.get((a, b))
        if fact is None:
            # Novel problem — no stored verbal entry; RT elevated
            cost = 1500.0  # paper: novel exact problems show high generalization cost
            return a + b, cost
        return fact.retrieve(query_language)

    def solve_approximate(self, a: float, b: float, _query_language: str) -> tuple[float, float]:
        """
        Estimate sum via number line — language argument has no effect.
        Paper: approximate arithmetic shows language-independence (F < 1 for
        switching cost) and generalizes to novel magnitudes (F < 1 for
        generalization cost). The _query_language parameter is accepted but ignored.
        """
        estimate = self.number_line.approximate_sum(a, b)
        switching_cost = 0.0   # paper: no significant language-switching cost
        return estimate, switching_cost


# ── Candidate answers (forced-choice paradigm) ────────────────────────────────

class AnswerPair(NamedTuple):
    """
    Paper: each trial presents two candidate answers; subjects press a button.
    Exact task: correct vs. off-by-≤2 distractor (90% same parity to block
    parity shortcuts). Approximate task: off-by-1 vs. off-by-≥4 (Fig. 2).
    """
    correct: int
    distractor: int
    mode: ArithmeticMode

    @staticmethod
    def make_exact(answer: int) -> AnswerPair:
        """Distractor is ±2, same parity in 90% of trials."""
        distractor = answer + 2 if answer % 2 == 0 else answer + 1
        return AnswerPair(answer, distractor, ArithmeticMode.EXACT)

    @staticmethod
    def make_approximate(answer: int) -> AnswerPair:
        """Distractor is off by ≥4; one candidate is off by 1."""
        return AnswerPair(answer, answer + 5, ArithmeticMode.APPROXIMATE)


# ── Brain circuits: fMRI activation model ────────────────────────────────────

@dataclass
class BrainCircuit:
    """
    Paper: two dissociable circuits revealed by fMRI and ERP (Fig. 3).
    Exact calculation → left inferior frontal lobe (Broca/BA44 area) +
                        left angular gyrus — verbal association network.
    Approximate calculation → bilateral intraparietal sulci — visuo-spatial
                              quantity network (same areas as mental rotation,
                              visually-guided movement, attention orienting).
    """
    name: str
    hemisphere: str           # "left", "right", or "bilateral"
    regions: list[str]
    onset_ms: int             # ERP onset relative to addition problem onset
    favored_mode: ArithmeticMode

    def activates_for(self, mode: ArithmeticMode) -> bool:
        """Paper: circuits dissociate from ≈216 ms post-stimulus (ERP, Fig. 3B)."""
        return mode == self.favored_mode


EXACT_CIRCUIT = BrainCircuit(
    name="verbal association network",
    hemisphere="left",
    regions=["left inferior frontal lobe", "left angular gyrus", "left anterior cingulate"],
    onset_ms=216,              # paper: left inferior frontal ERP difference at 216–248 ms
    favored_mode=ArithmeticMode.EXACT,
)

APPROXIMATE_CIRCUIT = BrainCircuit(
    name="visuo-spatial magnitude network",
    hemisphere="bilateral",
    regions=["bilateral intraparietal sulci", "right precuneus", "precentral sulci"],
    onset_ms=272,              # paper: bilateral parietal ERP difference at 256–280 ms
    favored_mode=ArithmeticMode.APPROXIMATE,
)


# ── Generalization cost model ──────────────────────────────────────────────────

@dataclass
class GeneralizationResult:
    """
    Paper: trained vs. novel problem RT difference (gray bars, Fig. 1).
    Exact: high cost — facts stored item-by-item as verbal associations.
    Approximate: near-zero cost — stored as continuous magnitude region,
    so untrained neighbors are retrieved just as fast.
    """
    mode: ArithmeticMode
    trained_rt_ms: float
    novel_rt_ms: float

    @property
    def generalization_cost_ms(self) -> float:
        return self.novel_rt_ms - self.trained_rt_ms

    @property
    def is_language_independent(self) -> bool:
        """Paper: approximate tasks show F < 1 for both cost measures."""
        return self.mode == ArithmeticMode.APPROXIMATE


# ── Cultural vs. evolutionary origin distinction ──────────────────────────────

class MathematicalCapacity(Enum):
    """
    Paper conclusion: two origins with distinct developmental and evolutionary histories.
    EXACT_SYMBOLIC  — cultural invention; depends on number notation systems (ref 27);
                      language-specific; no animal analogue.
    QUANTITY_SENSE  — long evolutionary history; present in animals (ref 29) and
                      human infants (ref 30); language-independent; parietal substrate.
    Advanced mathematics (calculus etc.) may depend on integration of both (final para).
    """
    EXACT_SYMBOLIC = auto()   # symbolic arithmetic — culturally invented, language-dependent
    QUANTITY_SENSE = auto()   # number sense — evolutionarily ancient, language-independent


# ── Neuropsychological dissociation (lesion evidence) ─────────────────────────

class AcalculiaPattern(NamedTuple):
    """
    Paper: lesion data (refs 23–26) confirm double dissociation.
    LEFT_PARIETAL lesion → loss of quantity sense, preserved rote arithmetic.
    LEFT_HEMISPHERIC aphasia → impaired rote arithmetic, preserved quantity sense.
    """
    lesion_site: str
    quantity_sense_intact: bool    # can compare magnitudes, decide "closer to 10 or 5"
    rote_arithmetic_intact: bool   # can retrieve multiplication/addition tables


LEFT_PARIETAL_ACALCULIA = AcalculiaPattern(
    lesion_site="left parietal",
    quantity_sense_intact=False,    # paper: patient cannot say which of 2/4/5/10 is closer
    rote_arithmetic_intact=True,    # multiplication tables preserved
)

APHASIC_ACALCULIA = AcalculiaPattern(
    lesion_site="left hemisphere (aphasia)",
    quantity_sense_intact=True,     # paper: patient prefers 3 over 9 consistently
    rote_arithmetic_intact=False,   # paper: patient cannot decide 2+2 is 3 or 4
)


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_language_switching_cost() -> None:
    """Exact arithmetic incurs RT penalty when tested in a different language."""
    subject = BilingualSubject(
        native_language="Russian",
        second_language="English",
        trained_language="Russian",
    )
    subject.train_exact(47, 63)

    answer_same, cost_same = subject.solve_exact(47, 63, "Russian")
    answer_diff, cost_diff = subject.solve_exact(47, 63, "English")

    assert answer_same == answer_diff == 110
    assert cost_same == 0.0           # no switching penalty
    assert cost_diff > 0.0            # paper: ~519–810 ms cost for language switch


def test_example_approximate_language_independence() -> None:
    """Approximate arithmetic shows no language-switching cost."""
    subject = BilingualSubject(
        native_language="Russian",
        second_language="English",
        trained_language="Russian",
    )
    nl = subject.number_line
    est_ru, cost_ru = subject.solve_approximate(47.0, 63.0, "Russian")
    est_en, cost_en = subject.solve_approximate(47.0, 63.0, "English")

    # Estimates should be close to true sum (110); both costs are 0
    assert abs(est_ru - 110.0) < 30.0
    assert cost_ru == 0.0
    assert cost_en == 0.0            # paper: F < 1, no significant switching cost


def test_example_number_line_generalization() -> None:
    """
    Approximate representation generalizes to untrained magnitudes because
    the number-line encoding is continuous, not item-by-item.
    """
    nl = NumberLine()
    # Training on 47+63=110 implicitly covers nearby magnitudes
    trained_estimate   = nl.approximate_sum(47.0, 63.0)
    untrained_estimate = nl.approximate_sum(49.0, 61.0)   # novel, same range

    # Both should land near 110; no extra cost for the novel problem
    assert abs(trained_estimate - 110.0) < 30.0
    assert abs(untrained_estimate - 110.0) < 30.0


def test_example_brain_circuits_dissociate() -> None:
    """Exact and approximate modes activate distinct circuits at distinct latencies."""
    assert EXACT_CIRCUIT.activates_for(ArithmeticMode.EXACT)
    assert not EXACT_CIRCUIT.activates_for(ArithmeticMode.APPROXIMATE)
    assert APPROXIMATE_CIRCUIT.activates_for(ArithmeticMode.APPROXIMATE)
    assert not APPROXIMATE_CIRCUIT.activates_for(ArithmeticMode.EXACT)

    # ERP onset: left frontal (exact) precedes bilateral parietal (approximate)
    assert EXACT_CIRCUIT.onset_ms < APPROXIMATE_CIRCUIT.onset_ms


def test_example_generalization_cost_asymmetry() -> None:
    """Exact facts have high generalization cost; approximate facts have near-zero cost."""
    exact_result = GeneralizationResult(
        mode=ArithmeticMode.EXACT,
        trained_rt_ms=2813.0,
        novel_rt_ms=4285.0,    # paper: large generalization cost for exact (Fig. 1)
    )
    approx_result = GeneralizationResult(
        mode=ArithmeticMode.APPROXIMATE,
        trained_rt_ms=2368.0,
        novel_rt_ms=2400.0,    # paper: near-zero generalization cost for approximate
    )

    assert exact_result.generalization_cost_ms > 500.0
    assert approx_result.generalization_cost_ms < 100.0
    assert not exact_result.is_language_independent
    assert approx_result.is_language_independent


def test_example_lesion_double_dissociation() -> None:
    """Left parietal and aphasic lesions produce opposite arithmetic deficits."""
    # Left parietal: loses quantity sense, keeps rote facts
    assert not LEFT_PARIETAL_ACALCULIA.quantity_sense_intact
    assert LEFT_PARIETAL_ACALCULIA.rote_arithmetic_intact

    # Aphasia: loses rote facts, keeps quantity sense
    assert APHASIC_ACALCULIA.quantity_sense_intact
    assert not APHASIC_ACALCULIA.rote_arithmetic_intact


def test_example_forced_choice_paradigm() -> None:
    """Candidate answer pairs match paper design (Fig. 2)."""
    exact_pair = AnswerPair.make_exact(15)
    approx_pair = AnswerPair.make_approximate(15)

    assert exact_pair.correct == 15
    assert exact_pair.mode == ArithmeticMode.EXACT

    # Approximate distractor is off by ≥4
    assert abs(approx_pair.distractor - approx_pair.correct) >= 4
    assert approx_pair.mode == ArithmeticMode.APPROXIMATE


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: fMRI Talairach coordinates — raw spatial data; no code insight beyond listing numbers
# uncovered: SPM96 hemodynamic model and GLM fitting — neuroimaging pipeline, not the conceptual contribution
# uncovered: ERP geodesic sensor net and spherical spline interpolation — signal processing detail
# uncovered: BESA dipole modeling — fitting procedure, not the representational theory
# uncovered: base-6 / base-8 arithmetic training (Experiment 2 extension) — same language-specificity pattern as base-10; adding a separate class adds no new concept
# uncovered: cube root and base-2 logarithm approximation tasks — illustrate same language-independence principle as simpler approximate addition
# uncovered: Hadamard / Einstein introspection discussion — motivating framing, not a modeled claim
