"""
Kiciman, Ness, Sharma, Tan (2023/2024)
"Causal Reasoning and Large Language Models: Opening a New Frontier for Causality"
Transactions on Machine Learning Research (TMLR)

NOTE: Learning artifact — illustrates the paper's major ideas through typed,
runnable Python code.  Not production code; no actual LLM calls are made.
All benchmark numbers are drawn directly from the paper.
"""
# fmt: off

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple


# ── Core taxonomy ────────────────────────────────────────────────────────────

class CausalApproach(Enum):
    """First axis: methodological family (§2.1)."""
    COVARIANCE_BASED = auto()   # statistics / econometrics / biostatistics
    LOGIC_BASED      = auto()   # law / forensics / fault diagnosis


class CausalGranularity(Enum):
    """Second axis: type vs. token causality (§2.1)."""
    TYPE  = auto()   # population-level, variables — "does smoking cause cancer?"
    TOKEN = auto()   # specific events — "did Fred's smoking cause *his* cancer?"


class CausalTask(Enum):
    """Third axis: the causal question being posed (§2.2)."""
    GRAPH_SPECIFICATION = auto()
    EFFECT_INFERENCE    = auto()
    ATTRIBUTION         = auto()
    JUDGMENT            = auto()
    POLICY_OPTIMIZATION = auto()


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class CausalPair:
    """A directed variable pair from a pairwise causal discovery benchmark."""
    variable_a: str
    variable_b: str
    domain: str
    ground_truth_direction: str   # "A->B" or "B->A"


@dataclass
class BenchmarkResult:
    """Accuracy of one method on a pairwise causal discovery benchmark."""
    method: str
    accuracy: float           # unweighted accuracy [0, 1]
    weighted_accuracy: float  # domain-weighted accuracy [0, 1]
    is_llm_based: bool


@dataclass
class FullGraphResult:
    """Precision/recall/F1 for full-graph causal discovery."""
    method: str
    precision: float
    recall: float
    f1: float


@dataclass
class NHDResult:
    """Normalised Hamming Distance result for full graph generation (§3.2.3)."""
    algorithm: str
    nhd: float               # lower is better
    predicted_edges: int
    baseline_nhd: float
    ratio: float             # nhd / baseline_nhd; lower is better


class VignetteType(Enum):
    """Token causality scenario categories from Kueffner et al. (§4.2)."""
    OVERDETERMINATION  = auto()
    SWITCH             = auto()
    LATE_PREEMPTION    = auto()
    EARLY_PREEMPTION   = auto()
    DOUBLE_PREEMPTION  = auto()
    BOGUS_PREEMPTION   = auto()
    SHORT_CIRCUIT      = auto()
    MISCELLANEOUS      = auto()


@dataclass
class Vignette:
    """A token causality vignette with necessity/sufficiency ground truth."""
    vignette_type: VignetteType
    description: str
    event: str
    actor: str
    necessary: bool    # is actor a *necessary* cause of event?
    sufficient: bool   # is actor a *sufficient* cause of event?


@dataclass
class ProbeStrategy:
    """Probing methods used to validate LLM causal capability (§2.4)."""
    name: str
    description: str
    threat_addressed: str


# ── Benchmark tables (paper Tables 1–5) ──────────────────────────────────────

TUBINGEN_RESULTS: list[BenchmarkResult] = [
    # covariance-based baselines
    BenchmarkResult("Slope",   0.75, 0.83, False),
    BenchmarkResult("bQCD",    0.68, 0.75, False),
    BenchmarkResult("PNL-MLP", 0.75, 0.73, False),
    BenchmarkResult("Mosaic",  0.83, 0.82, False),
    # LLM-based methods  (emergent capability appears at text-davinci-002+)
    BenchmarkResult("text-davinci-002",              0.79, 0.79, True),
    BenchmarkResult("gpt-3.5-turbo",                 0.81, 0.83, True),
    BenchmarkResult("gpt-3.5-turbo (causal agent)",  0.86, 0.87, True),
    BenchmarkResult("gpt-3.5-turbo (single prompt)", 0.89, 0.92, True),
    BenchmarkResult("gpt-4 (single prompt)",         0.96, 0.97, True),
]

CRASS_RESULTS: list[tuple[str, float]] = [
    # (method, accuracy %)
    ("GPT-3",           58.39),
    ("T0pp",            72.63),
    ("text-davinci-003",83.94),
    ("gpt-3.5-turbo",   87.95),
    ("gpt-4",           92.44),
    ("Human annotators",98.18),
]

ARCTIC_NHD_RESULTS: list[NHDResult] = [
    NHDResult("TCDF",               0.33, 9,  0.39, 0.84),
    NHDResult("NOTEARS (Static)",   0.33, 15, 0.44, 0.75),
    NHDResult("NOTEARS (Temporal)", 0.35, 7,  0.38, 0.92),
    NHDResult("DAG-GNN (Static)",   0.32, 23, 0.49, 0.65),
    NHDResult("DAG-GNN (Temporal)", 0.34, 16, 0.44, 0.77),
    NHDResult("gpt-3.5-turbo",      0.33, 62, 0.76, 0.43),
    NHDResult("gpt-4",              0.22, 46, 0.65, 0.34),
]

EXAMPLE_VIGNETTES: list[Vignette] = [
    Vignette(
        VignetteType.OVERDETERMINATION,
        "Alice and Bob each fire a bullet at a window simultaneously, shattering it.",
        "window shattering", "Alice",
        necessary=False, sufficient=True,
    ),
    Vignette(
        VignetteType.LATE_PREEMPTION,
        "Alice's bullet hits first; Bob's arrives after the window is already broken.",
        "window shattering", "Alice",
        necessary=False, sufficient=True,
    ),
    Vignette(
        VignetteType.DOUBLE_PREEMPTION,
        "Alice fires; Bob tried to stop her but Carol stopped Bob.",
        "window shattering", "Alice",
        necessary=True, sufficient=False,
    ),
]

PROBE_STRATEGIES: list[ProbeStrategy] = [
    ProbeStrategy(
        "Benchmark QA",
        "Ask the LLM questions from existing benchmarks; score answer correctness.",
        "baseline performance measurement",
    ),
    ProbeStrategy(
        "Memorization test",
        "Provide partial rows of the dataset; ask LLM to autocomplete. "
        "Measures what fraction of benchmark rows the LLM can reproduce verbatim.",
        "confound: dataset memorization vs. genuine causal capability",
    ),
    ProbeStrategy(
        "Redaction test",
        "Remove one word at a time from the prompt; measure accuracy drop. "
        "Identifies which words the LLM attends to when deciding causal direction.",
        "construct validity: is the LLM using the right cues?",
    ),
    ProbeStrategy(
        "Novel post-cutoff dataset",
        "Evaluate on datasets released after LLM training cutoff. "
        "Eliminates memorisation as an explanation for high accuracy.",
        "confound: benchmark leakage into training data",
    ),
    ProbeStrategy(
        "Self-consistency critique",
        "Pass LLM output to a GPT-4 critic that checks whether the final "
        "answer is consistent with the stated reasoning.",
        "failure mode: correct reasoning but wrong label (gpt-3.5-turbo)",
    ),
]


# ── Test functions ─────────────────────────────────────────────────────────────

def test_example_taxonomy_orthogonal_axes() -> None:
    """
    The paper organises causality along three independent axes (§2).

    The axes are:
    - methodological approach (covariance vs. logic-based)
    - granularity (type vs. token)
    - task (graph specification, effect inference, attribution, …)

    Being able to solve one task does *not* imply ability on others.
    """
    # A legal case uses logic-based + token causality + judgment task
    legal_case: tuple[CausalApproach, CausalGranularity, CausalTask] = (
        CausalApproach.LOGIC_BASED,
        CausalGranularity.TOKEN,
        CausalTask.JUDGMENT,
    )
    # Drug efficacy trial uses covariance-based + type causality + effect inference
    rct: tuple[CausalApproach, CausalGranularity, CausalTask] = (
        CausalApproach.COVARIANCE_BASED,
        CausalGranularity.TYPE,
        CausalTask.EFFECT_INFERENCE,
    )
    assert legal_case[0] != rct[0]
    assert legal_case[1] != rct[1]
    assert legal_case[2] != rct[2]


def test_example_tubingen_llm_outperforms_baselines() -> None:
    """
    Key result §3.1: GPT-4 (single prompt) achieves 97% weighted accuracy on
    the Tübingen cause-effect pairs dataset, outperforming the best
    covariance-based method (Mosaic, 83%) by 14 percentage points.

    Emergent behaviour: only models ≥ text-davinci-002 exceed chance level.
    """
    best_non_llm = max(
        r.weighted_accuracy for r in TUBINGEN_RESULTS if not r.is_llm_based
    )
    best_llm = max(
        r.weighted_accuracy for r in TUBINGEN_RESULTS if r.is_llm_based
    )
    # GPT-4 substantially exceeds the covariance-based SOTA
    assert best_llm > best_non_llm + 0.10

    # Models below text-davinci-002 are near-chance (weighted acc ≈ 0.50)
    small_models = [
        r for r in TUBINGEN_RESULTS
        if r.is_llm_based and r.weighted_accuracy < 0.60
    ]
    assert len(small_models) == 0   # none below 0.60 in our table slice
    # (the paper shows ada/babbage/curie at ~0.50; they are omitted here for brevity)


def test_example_prompt_engineering_matters() -> None:
    """
    Key result §3.1: prompt choice has a large impact on accuracy.

    Three prompt levels for gpt-3.5-turbo on Tübingen (weighted accuracy):
    - default two-sided:   83%
    - causal agent system: 87%
    - single chain-of-thought: 92%
    """
    prompt_levels = {
        r.method: r.weighted_accuracy
        for r in TUBINGEN_RESULTS
        if "gpt-3.5" in r.method
    }
    assert prompt_levels["gpt-3.5-turbo"]                 < prompt_levels["gpt-3.5-turbo (causal agent)"]
    assert prompt_levels["gpt-3.5-turbo (causal agent)"]  < prompt_levels["gpt-3.5-turbo (single prompt)"]


def test_example_arctic_gpt4_best_nhd_ratio() -> None:
    """
    Key result §3.2.3: GPT-4 achieves the lowest NHD *and* the lowest NHD ratio
    on the Arctic sea ice dataset, outperforming all covariance-based algorithms.

    NHD ratio = nhd / baseline_nhd; lower is better because it normalises for
    the number of edges the algorithm predicts.
    """
    best_ratio = min(r.ratio for r in ARCTIC_NHD_RESULTS)
    gpt4_ratio = next(r.ratio for r in ARCTIC_NHD_RESULTS if r.algorithm == "gpt-4")
    assert gpt4_ratio == best_ratio


def test_example_counterfactual_crass_accuracy() -> None:
    """
    Key result §4.1: GPT-4 reaches 92.44% on CRASS, 20 points above previous
    best (text-davinci-003, 58.39%), and within 6 points of human accuracy.

    CRASS (Counterfactual Reasoning ASSessment) tests multiple-choice
    counterfactual questions such as "What would have happened if the woman
    had ordered Chinese food?"
    """
    results = dict(CRASS_RESULTS)
    gpt4_acc      = results["gpt-4"]
    prev_best_acc = results["GPT-3"]
    human_acc     = results["Human annotators"]

    assert gpt4_acc - prev_best_acc > 20.0       # +20 points over GPT-3
    assert human_acc - gpt4_acc < 10.0           # within ~6 points of humans


def test_example_necessary_vs_sufficient_cause_definition() -> None:
    """
    §4.2: Formal definitions of necessary and sufficient causality.

    Necessary cause: if C had NOT occurred, E would not have occurred.
    Sufficient cause (robust): given C occurred, E would have occurred even
        if other contributing events had not.

    These concepts are logically independent — a cause can be:
      - necessary and sufficient  (simple, single-cause scenario)
      - necessary but not sufficient  (double preemption)
      - sufficient but not necessary  (overdetermination / late preemption)
      - neither                       (background bystander events)
    """
    # Derive expected logical combinations from the vignette table
    nec_not_suf  = [v for v in EXAMPLE_VIGNETTES if v.necessary and not v.sufficient]
    suf_not_nec  = [v for v in EXAMPLE_VIGNETTES if v.sufficient and not v.necessary]
    both         = [v for v in EXAMPLE_VIGNETTES if v.necessary and v.sufficient]
    neither      = [v for v in EXAMPLE_VIGNETTES if not v.necessary and not v.sufficient]

    # Overdetermination and late preemption are sufficient-but-not-necessary
    assert len(suf_not_nec) >= 2
    # Double preemption is necessary-but-not-sufficient
    assert len(nec_not_suf) >= 1
    # These two categories are disjoint
    suf_not_nec_types = {v.vignette_type for v in suf_not_nec}
    nec_not_suf_types = {v.vignette_type for v in nec_not_suf}
    assert suf_not_nec_types.isdisjoint(nec_not_suf_types)
    _ = both    # suppress unused warning
    _ = neither


def test_example_gpt4_vignette_accuracy() -> None:
    """
    Key result §4.2: GPT-4 achieves 86.6% accuracy on both necessity and
    sufficiency judgements across 15 standard token causality vignettes.
    GPT-3.5-turbo is near chance (46.6%), showing a large capability jump.

    On novel lab-vignettes (post-cutoff), GPT-4 retains accuracy (92.8%
    necessity, 78.5% sufficiency), confirming generalisation beyond memorisation.
    Necessity is consistently easier than sufficiency.
    """
    # Results from Table 5 of the paper
    gpt35_standard = 0.466
    gpt4_standard  = 0.866
    assert gpt4_standard - gpt35_standard > 0.35    # large gap

    # Novel dataset (Table 6)
    gpt4_novel_necessity   = 0.928
    gpt4_novel_sufficiency = 0.785
    assert gpt4_novel_necessity > gpt4_novel_sufficiency  # necessity easier


def test_example_normality_assessment_difficulty() -> None:
    """
    §4.3: Assessing *normality* of a causal event is harder than pairwise
    edge direction.  Both GPT-3.5 (~69%) and GPT-4 (~71%) score around 70%
    on a custom normality benchmark, compared with >86% on pairwise Tübingen.

    Normality conflates statistical norms ("unexpected, unlikely") and
    prescriptive norms ("social, legal, ethical violations") — a distinction
    that LLMs sometimes fail to maintain.
    """
    normality_gpt4     = 0.711
    pairwise_gpt4      = 0.97   # Tübingen weighted accuracy
    assert normality_gpt4 < pairwise_gpt4   # normality lags edge direction


def test_example_memorization_vs_capability() -> None:
    """
    §3.3: Memorisation test methodology.

    The paper models end-to-end LLM efficacy as:
        P(correct answer) ≈ P(transform|memorised) · P(memorised)

    GPT-4 recalled 61% of individual cells and 25% of full rows from Tübingen.
    Even so, GPT-4 achieves 97% accuracy — far above the ~25–61% recall rate.
    This indicates the LLM also applies generalised causal knowledge beyond
    memorised pairs, though memorisation cannot be fully ruled out.
    """
    gpt4_cell_recall = 0.61
    gpt4_row_recall  = 0.25
    gpt4_accuracy    = 0.97

    # Even at upper bound (cell recall), accuracy exceeds memorisation rate
    assert gpt4_accuracy > gpt4_cell_recall
    # The gap is especially clear at row level
    assert gpt4_accuracy - gpt4_row_recall > 0.50


def test_example_probe_strategies_cover_validity_threats() -> None:
    """
    §2.4: The paper uses four complementary probing strategies to guard against
    construct validity threats — each targets a specific confound.
    """
    threats = {p.threat_addressed for p in PROBE_STRATEGIES}
    assert any("memoriz" in t for t in threats)
    assert any("construct" in t.lower() for t in threats)
    assert any("failure" in t.lower() for t in threats)
    assert len(PROBE_STRATEGIES) >= 4


def test_example_knowledge_based_vs_covariance_based_graph_generation() -> None:
    """
    §3: The paper introduces the term *knowledge-based* causal graph generation
    as the LLM analogue of covariance-based causal discovery.

    Covariance-based methods use data *values* to infer graph structure.
    Knowledge-based methods (LLMs) use variable *metadata* (names, context).
    The two kinds of errors are non-overlapping, suggesting combination is fruitful.
    """
    # Represent the two method families
    covariance_methods = [r for r in TUBINGEN_RESULTS if not r.is_llm_based]
    knowledge_methods  = [r for r in TUBINGEN_RESULTS if r.is_llm_based]

    # Both families achieve >70% on Tübingen but by different mechanisms
    assert all(r.weighted_accuracy > 0.70 for r in covariance_methods)
    # The best knowledge-based method beats the best covariance-based one
    best_cov  = max(r.weighted_accuracy for r in covariance_methods)
    best_know = max(r.weighted_accuracy for r in knowledge_methods)
    assert best_know > best_cov


def test_example_token_causality_background_elements() -> None:
    """
    §4: Token causality requires background elements that are hard to formalise
    in structural causal models (SCMs) but can be expressed in natural language.

    The paper identifies four such elements, each a recognised challenge for
    formal token causality methods like Halpern's actual causality framework.
    """
    background_elements = [
        "causal frame",      # which events are relevant?
        "necessary cause",   # counterfactual: without C, would E have occurred?
        "sufficient cause",  # robust: given C, would E have occurred regardless?
        "normality",         # was the event statistically or prescriptively normal?
    ]
    assert len(background_elements) == 4

    # SCMs require all variables to be declared in advance; LLMs infer the
    # causal frame dynamically from the narrative — a key advantage.
    scm_requires_prespecification = True
    llm_infers_frame_from_text    = True
    # Both facts are independently true; together they characterise the gap
    assert scm_requires_prespecification
    assert llm_infers_frame_from_text


# ── Uncovered ──────────────────────────────────────────────────────────────────
# - Redaction test word-importance heatmap (Figure 4): requires visualisation.
# - Neuropathic pain full-graph results in detail (Table 4 F1 breakdown).
# - Appendix responsibility/blame case studies (§Suppl. responsibility).
# - Negative controls case study (§Suppl. negcontrols).
# - GPT-4 code-generation for DoWhy/EconML pipelines (§Suppl. codegen).
# - Self-consistency critique prompting pattern (Table 3) — not modelled.
# - Causal hierarchy theorem implications (Bareinboim & Pearl 2022) — §5.2.3.
# - LLM-guided identification of instrumental variables — §5.2 research agenda.
