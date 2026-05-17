"""
Hendrycks et al. (2021) — "Measuring Mathematical Problem Solving With the MATH Dataset"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# ── Problem taxonomy ──────────────────────────────────────────────────────────

class Subject(Enum):
    PREALGEBRA           = "Prealgebra"           # §3.1; generally easiest
    ALGEBRA              = "Algebra"
    NUMBER_THEORY        = "Number Theory"
    COUNTING_PROBABILITY = "Counting and Probability"
    GEOMETRY             = "Geometry"             # §3.1; includes Asymptote figures
    INTERMEDIATE_ALGEBRA = "Intermediate Algebra"
    PRECALCULUS          = "Precalculus"          # generally hardest

class DifficultyLevel(Enum):
    LEVEL_1 = 1   # AMC 8 opening problems; ~15% accuracy for GPT-2 1.5B (§4.2)
    LEVEL_2 = 2
    LEVEL_3 = 3
    LEVEL_4 = 4
    LEVEL_5 = 5   # AIME problems; ~4% accuracy for GPT-2 1.5B (§4.2)

@dataclass
class MathProblem:
    """One entry in the MATH dataset. Paper §3.1."""
    subject:    Subject         # one of seven competition math subjects
    difficulty: DifficultyLevel # 1–5 following AoPS convention
    problem:    str             # LaTeX + natural language; may embed Asymptote code
    solution:   str             # full step-by-step derivation in LaTeX (§3.1)
    answer:     str             # boxed final answer, e.g. r"\boxed{7}" (§3.1)

# ── Answer normalization rules (§3.1) ─────────────────────────────────────────
# The paper enforces these invariants so exact-match scoring is unambiguous.

@dataclass
class NormalizationRules:
    """Canonicalization applied before exact-match comparison."""
    probabilities_as_simplified_fractions: bool = True
    matrix_fractions_use_slash: bool            = True   # x/y inside matrices
    other_fractions_use_frac: bool              = True   # \frac{x}{y} elsewhere
    coefficients_no_times_symbol: bool          = True   # "5x" not "5*x"
    multi_variable_alphabetical_order: bool     = True
    polynomials_decreasing_degree: bool         = True
    equivalent_fraction_encodings_accepted: bool = True  # \frac vs \dfrac vs x/y
    equivalent_paren_encodings_accepted: bool    = True  # \left( vs (
    units_optional: bool                         = True
    ignore_spaces: bool                          = True
    zero_point_five_equals_half: bool            = True   # 0.5 == 1/2
    factored_polynomial_order_free: bool         = True   # 4(x+1)(x-1)==4(x-1)(x+1)

def extract_boxed_answer(model_output: str) -> Optional[str]:
    r"""
    Parse the answer from a model generation.  Paper §3.1:
    'the final answers in MATH are wrapped and delimited with the \boxed{} command.'
    Returns None if no \boxed{} is found.
    """
    # stub — real implementation walks balanced braces
    ...

def answers_equivalent(predicted: str, ground_truth: str,
                        rules: NormalizationRules) -> bool:
    """Exact-match after normalization. Paper §3.1."""
    # stub — applies rules above then compares strings
    raise NotImplementedError

# ── Dataset split ─────────────────────────────────────────────────────────────

@dataclass
class MathDataset:
    """
    The MATH benchmark. Paper §3.1:
    '12,500 problems (7,500 training and 5,000 test).'
    Source: AMC 10, AMC 12, AIME, and other US competition exams from AoPS.
    """
    train: list[MathProblem] = field(default_factory=list)  # 7,500 problems
    test:  list[MathProblem] = field(default_factory=list)  # 5,000 problems

    def accuracy_by_subject(self, predictions: dict[int, str]) -> dict[Subject, float]:
        """Compute per-subject exact-match accuracy. Paper Table 1."""
        raise NotImplementedError

    def accuracy_by_difficulty(self, predictions: dict[int, str]) -> dict[DifficultyLevel, float]:
        """Compute per-level accuracy. Paper Appendix §A.4."""
        raise NotImplementedError

# ── Asymptote figure encoding ─────────────────────────────────────────────────

@dataclass
class AsymptoteGeometryProblem(MathProblem):
    """
    A MATH problem whose figure is encoded in Asymptote vector-graphics language.
    Paper §3.1: 'mathematical figures are encoded in the Asymptote language rather
    than as raster images.  This enables pure language models to process figures.'
    The asymptote_code is embedded inline in the problem LaTeX string.
    """
    asymptote_code: str = ""   # e.g. "size(40); draw(shift(1.38,0)*...)"

# ── AMPS pretraining corpus ───────────────────────────────────────────────────

class AMPSSource(Enum):
    KHAN_ACADEMY = "Khan Academy"   # 693 exercise types, >100k problems
    MATHEMATICA  = "Mathematica"    # 100 hand-designed modules, ~5M problems

@dataclass
class AMPSExample:
    """
    One entry in the Auxiliary Mathematics Problems and Solutions (AMPS) corpus.
    Paper §3.2.  Total corpus: 23 GB (>16 GB used to train BERT).
    Khan Academy: exercises from basic addition to Stokes' theorem, MIT license.
    Mathematica: ~50k problems per script across 100 modules (algebra, calculus,
    statistics, geometry, linear algebra, number theory — Table 1 in paper).
    37 of the 100 Mathematica modules include full step-by-step solutions.
    """
    source:          AMPSSource
    problem:         str           # LaTeX
    answer:          str           # LaTeX
    step_by_step:    Optional[str] = None   # present for Khan + 37 Mathematica modules

@dataclass
class AMPSCorpus:
    """Paper §3.2: 'over 100,000 Khan Academy problems ... ~5 million Mathematica problems'."""
    khan_examples:        list[AMPSExample] = field(default_factory=list)
    mathematica_examples: list[AMPSExample] = field(default_factory=list)

    # Upsampling applied during pretraining (§4.1):
    khan_upsample_factor:        int = 5    # paper: 'upsample Khan Academy by 5'
    mathematica_downsample_factor: int = 2  # paper: 'downsample Mathematica by 2'

    @property
    def total_size_gb(self) -> float:
        return 23.0   # §3.2

# ── Training regimes ──────────────────────────────────────────────────────────

class FineTuningTarget(Enum):
    """What the model is trained to predict in the fine-tuning phase. Paper §4.1."""
    FINAL_ANSWER      = "Final Answer"   # prompt: "<P> Final Answer:"
    FULL_SOLUTION     = "Full Solution"  # prompt: "<P> Full Solution:"

@dataclass
class TrainingConfig:
    """Hyperparameters used for AMPS pretraining + MATH fine-tuning. Paper §4.1."""
    pretrain_epochs:  int   = 1          # one epoch over AMPS
    optimizer:        str   = "AdamW"    # Loshchilov & Hutter (2019)
    batch_size:       int   = 128
    weight_decay:     float = 0.05
    objective:        str   = "autoregressive LM"  # standard causal LM loss
    finetuning_mix:   str   = "50% final-answer + 50% full-solution sequences"
    gpus:             int   = 8          # A100s; <1 day per model (§4.1)

@dataclass
class InferenceConfig:
    """Decoding settings at evaluation time. Paper §4.1."""
    beam_size_answer_only:   int = 20   # when generating final answer only
    beam_size_with_solution: int = 10   # when generating step-by-step solution
    default_prompt:          str = "<P> Final Answer:"  # direct answer mode

# ── Scaling analysis ──────────────────────────────────────────────────────────

@dataclass
class ScalingObservation:
    """
    Key empirical finding on model-size vs. accuracy. Paper §4.2:
    'assuming a log-linear scaling trend, models would need around 10^35 parameters
    to achieve 40% accuracy on MATH, which is impractical.'
    """
    model_params_billions: float
    amps_pretrained:       bool
    few_shot:              bool
    math_accuracy_pct:    float   # overall average across seven subjects

# Representative data points from Table 1:
SCALING_DATA: list[ScalingObservation] = [
    ScalingObservation(0.1,   True,  False, 5.4),
    ScalingObservation(0.3,   True,  False, 6.2),
    ScalingObservation(0.7,   True,  False, 6.4),
    ScalingObservation(1.5,   True,  False, 6.9),
    ScalingObservation(13.0,  False, False, 5.2),   # GPT-3 Curie, fine-tuned, no AMPS
    ScalingObservation(13.0,  False, True,  5.6),   # GPT-3 Curie, few-shot
    ScalingObservation(175.0, False, True,  5.2),   # GPT-3 Davinci, few-shot
]

# AMPS efficiency result (§4.2):
# GPT-2 0.1B + AMPS ≈ GPT-3 13B (no AMPS), i.e. AMPS ≈ 130× parameter increase

# ── Step-by-step solution experiments ─────────────────────────────────────────

@dataclass
class ScratchSpaceResult:
    """
    Comparing test-time chain-of-thought generation against direct answer output.
    Paper §4.3: generating a full solution *before* the answer *decreased* accuracy
    from 6.9% to 5.3% for GPT-2 1.5B (snowballing errors in intermediate steps).
    """
    model:             str
    answer_only_acc:   float   # prompting with "Final Answer:"
    scratchpad_acc:    float   # prompting with "Full Solution:" then extracting box
    training_solution_benefit_pct: float  # relative gain from training WITH solutions

# From paper (§4.3):
SCRATCHPAD_RESULT = ScratchSpaceResult(
    model="GPT-2 1.5B",
    answer_only_acc=6.9,
    scratchpad_acc=5.3,    # worse: model confuses itself by its own generations
    training_solution_benefit_pct=10.0,  # training ON solutions: +10% relative
)

@dataclass
class PartialHintResult:
    """
    Providing a fraction of the ground-truth solution as a hint at inference time.
    Paper §4.3 / Figure 3: even with 99% of the solution given, accuracy ~40%.
    """
    model:          str
    hint_fraction:  float   # 0.0 = no hint; 0.99 = solution minus final answer
    accuracy_pct:  float

HINT_RESULTS: list[PartialHintResult] = [
    PartialHintResult("GPT-2 0.7B", 0.00, 6.4),   # baseline
    PartialHintResult("GPT-2 0.7B", 0.99, 40.0),  # 99% of solution provided
]

# ── Error detection / calibration ─────────────────────────────────────────────

@dataclass
class CalibrationResult:
    """
    Paper §4.2: model confidence vs. correctness analysis.
    Confidence = average per-token generation probability of the answer tokens.
    AUROC 68.8% indicates poor separation between correct and incorrect answers
    (100% = perfect, 50% = chance).
    """
    model:         str
    auroc_pct:    float   # §4.2: Area Under ROC for correct-vs-incorrect detection
    overconfident: bool   # paper: 'confidences that are often around 100%'

CALIBRATION = CalibrationResult(
    model="GPT-2 1.5B",
    auroc_pct=68.8,
    overconfident=True,
)

# ── Human baseline ────────────────────────────────────────────────────────────

@dataclass
class HumanBaseline:
    """
    Paper §3.1: 20-problem sample, 1 hour, no calculator, all university CS students.
    """
    description:  str
    accuracy_pct: float

HUMAN_BASELINES: list[HumanBaseline] = [
    HumanBaseline("CS PhD student (does not like math)",             40.0),
    HumanBaseline("CS student (ambivalent toward math)",             65.0),
    HumanBaseline("CS student (likes math)",                         70.0),   # 14/20
    HumanBaseline("CS student (likes math, second participant)",     75.0),   # 15/20
    HumanBaseline("AMC 10 perfect score, USAMO attendee",            90.0),   # 18/20
    HumanBaseline("Three-time IMO gold medalist (arithmetic errors)", 90.0),  # 18/20
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_dataset_split() -> None:
    # Verify MATH split sizes match the paper (§3.1)
    ds = MathDataset(
        train=[MathProblem(Subject.ALGEBRA, DifficultyLevel.LEVEL_2,
                           "Solve $x^2=4$.", "...", r"\boxed{2}")
               for _ in range(7500)],
        test=[MathProblem(Subject.ALGEBRA, DifficultyLevel.LEVEL_2,
                          "Solve $x^2=9$.", "...", r"\boxed{3}")
              for _ in range(5000)],
    )
    assert len(ds.train) == 7500
    assert len(ds.test)  == 5000

def test_example_normalization_rules() -> None:
    # Fraction equivalence: \frac{1}{2} == 1/2 == 0.5 (§3.1)
    rules = NormalizationRules()
    assert rules.zero_point_five_equals_half is True
    assert rules.equivalent_fraction_encodings_accepted is True

def test_example_amps_upsampling() -> None:
    # Training data is not drawn uniformly — Khan is upsampled 5×,
    # Mathematica downsampled 2× to balance dataset sizes (§4.1)
    corpus = AMPSCorpus()
    assert corpus.khan_upsample_factor        == 5
    assert corpus.mathematica_downsample_factor == 2

def test_example_scratchpad_hurts() -> None:
    # Generating intermediate steps at test time *decreases* accuracy (§4.3)
    r = SCRATCHPAD_RESULT
    assert r.scratchpad_acc < r.answer_only_acc

def test_example_amps_efficiency() -> None:
    # AMPS pretraining on a 0.1B model matches a 13B model without it (§4.2)
    small = next(o for o in SCALING_DATA if o.model_params_billions == 0.1  and o.amps_pretrained)
    large = next(o for o in SCALING_DATA if o.model_params_billions == 13.0 and not o.amps_pretrained and not o.few_shot)
    # Both ~5.4% vs 5.2%
    assert abs(small.math_accuracy_pct - large.math_accuracy_pct) < 1.0

def test_example_scaling_insufficient() -> None:
    # Across the full GPT-2 range, accuracy goes from 5.4% to 6.9% — very slow (§4.2)
    gpt2_results = [o for o in SCALING_DATA if o.amps_pretrained and not o.few_shot]
    min_acc = min(o.math_accuracy_pct for o in gpt2_results)
    max_acc = max(o.math_accuracy_pct for o in gpt2_results)
    relative_gain = (max_acc - min_acc) / min_acc
    # 15× more parameters → only ~28% relative improvement
    assert relative_gain < 0.35

def test_example_asymptote_problem() -> None:
    # Geometry problem encoded with Asymptote so a text model can read the figure
    prob = AsymptoteGeometryProblem(
        subject=Subject.GEOMETRY,
        difficulty=DifficultyLevel.LEVEL_3,
        problem=r"[asy] size(40); draw(circle((0,0),1)); [/asy] Find the area.",
        solution=r"The area of a unit circle is $\pi r^2 = \pi$.",
        answer=r"\boxed{\pi}",
        asymptote_code="size(40); draw(circle((0,0),1));",
    )
    assert prob.subject == Subject.GEOMETRY
    assert "asy" in prob.problem

def test_example_hint_experiment() -> None:
    # Even 99% of the ground-truth solution as a hint yields only ~40% accuracy (§4.3)
    no_hint = next(r for r in HINT_RESULTS if r.hint_fraction == 0.00)
    full_hint = next(r for r in HINT_RESULTS if r.hint_fraction == 0.99)
    assert full_hint.accuracy_pct > no_hint.accuracy_pct
    assert full_hint.accuracy_pct < 50.0   # still well below IMO-medalist performance

def test_example_calibration_poor() -> None:
    # Model is overconfident and cannot reliably detect its own errors (§4.2)
    assert CALIBRATION.overconfident is True
    assert CALIBRATION.auroc_pct < 80.0   # well below a useful detector

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: BART architecture results (Appendix §A.5) — BART-Large 0.4B gets 4.9%,
#            slightly below GPT-2 0.1B; not architecturally distinct enough to model separately
# uncovered: C-Test / LogiQA appendix experiments — tangential intelligence-test comparisons,
#            not central to the MATH contribution
# uncovered: Mathematica script code for generating problems — domain-specific CAS scripting
#            that adds no Python modeling value beyond AMPSExample dataclass
# uncovered: full Khan Academy module list (693 modules in Appendix) — enumeration, not an idea
# uncovered: scaling extrapolation to 10^35 parameters — a back-of-envelope log-linear projection,
#            no algorithmic content; the dataclass captures the quantitative result
# uncovered: legal compliance / license analysis (Appendix §A.6) — not a technical contribution
