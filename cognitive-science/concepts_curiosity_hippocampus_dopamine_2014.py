"""
Gruber, Gelman & Ranganath (2014) — "States of Curiosity Modulate
Hippocampus-Dependent Learning via the Dopaminergic Circuit"
Neuron, Vol. 84, Issue 2, pp. 486–496.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

import numpy as np

# ── Stimulus and rating types ──────────────────────────────────────────────────

class CuriosityBand(Enum):
    HIGH = "high"   # curiosity rating 4–6 on 6-point scale (§ Experimental Procedures)
    LOW  = "low"    # curiosity rating 1–3

@dataclass
class TriviaQuestion:
    question_id: int
    text:        str
    answer:      str
    curiosity:   int              # 1–6; participant's pre-scan rating
    confidence:  int              # 1–6; participant's confidence they already know the answer
                                  # questions where participants were uncertain were used (§ Methods)

    def band(self) -> CuriosityBand:
        return CuriosityBand.HIGH if self.curiosity >= 4 else CuriosityBand.LOW

# ── Four-stage experimental paradigm ──────────────────────────────────────────

class TrialPhase(Enum):
    QUESTION    = "question"      # trivia question shown; curiosity state established
    ANTICIPATION = "anticipation" # 14-second window; face judgement task; incidental encoding
    ANSWER      = "answer"        # trivia answer presented; target encoding
    CATCH       = "catch"         # ~10% of trials; letter string instead of answer (attention check)

@dataclass
class ScanTrial:
    question:        TriviaQuestion
    face_stimulus:   int                   # face ID shown during anticipation window
    phase_sequence:  list[TrialPhase]      # ordered phases executed in scanner
    catch_trial:     bool = False          # letter string replaces answer (§ Experimental Procedures)

# Study phase: 112 trials (56 high-curiosity, 56 low-curiosity)
# Each trial: QUESTION → ANTICIPATION (14 s) → ANSWER (or CATCH)

# ── Memory outcome variables ───────────────────────────────────────────────────

class MemoryOutcome(Enum):
    REMEMBERED  = "remembered"
    FORGOTTEN   = "forgotten"

@dataclass
class TargetMemory:
    """Recall of trivia *answer* (target material) — tested ~20 min and 1 day post-scan."""
    question_id:   int
    band:          CuriosityBand
    immediate:     MemoryOutcome
    one_day_delay: MemoryOutcome

@dataclass
class IncidentalMemory:
    """Recognition of *face* shown during the anticipation window — surprise test."""
    face_id:       int
    band:          CuriosityBand          # curiosity state *at encoding*, not about the face
    pr_score:      float                  # Pr = hit rate − false alarm rate (signal-detection)
    confident_hit: bool                   # high-confidence recognition (for 1-day analysis)

# ── Behavioral results ─────────────────────────────────────────────────────────

class BehavioralResult(NamedTuple):
    high_curiosity_pct: float   # percent correct / Pr score in high-curiosity condition
    low_curiosity_pct:  float   # percent correct / Pr score in low-curiosity condition
    t_stat:             float
    p_value:            float

# Immediate recall of trivia answers (Figure 2A)
TRIVIA_RECALL_IMMEDIATE = BehavioralResult(
    high_curiosity_pct = 70.6,
    low_curiosity_pct  = 54.1,
    t_stat             = 5.64,
    p_value            = 0.001,   # p < 0.001
)

# One-day-delay recall of trivia answers (Figure 2B)
TRIVIA_RECALL_ONE_DAY = BehavioralResult(
    high_curiosity_pct = 45.9,
    low_curiosity_pct  = 28.1,
    t_stat             = 11.11,
    p_value            = 0.001,   # p < 0.001
)

# Immediate face recognition (Pr; Figure 3A)
FACE_RECOGNITION_IMMEDIATE = BehavioralResult(
    high_curiosity_pct = 42.4,   # Pr score
    low_curiosity_pct  = 38.2,
    t_stat             = 1.97,
    p_value            = 0.032,
)

# One-day face recognition (confident hits only; Figure 3B)
FACE_RECOGNITION_ONE_DAY = BehavioralResult(
    high_curiosity_pct = 35.2,
    low_curiosity_pct  = 31.2,
    t_stat             = 2.44,
    p_value            = 0.011,
)

# ── Brain regions of interest (ROIs) ──────────────────────────────────────────

class BrainROI(Enum):
    SN_VTA          = "SN_VTA"           # substantia nigra / ventral tegmental area; dopamine source
    NUCLEUS_ACCUMBENS = "nucleus_accumbens"  # ventral striatum; salience + goal-relevance integration
    HIPPOCAMPUS     = "hippocampus"      # episodic memory formation; head + body regions emphasized

# The three ROIs form the paper's proposed "learning loop":
#   SN/VTA (dopamine) → nucleus accumbens (salience gating) → hippocampus (LTP/memory)

@dataclass
class ROIActivation:
    roi:       BrainROI
    hemisphere: str               # "left" | "right" | "bilateral"
    t_stat:    float
    p_value:   float
    condition: str                # description of the contrast or parametric modulation

# ── Parametric modulation of curiosity state (Figure 4) ───────────────────────

# Activity that tracks curiosity *rating* linearly during the question phase
# (i.e., the QUESTION phase, before the answer appears — anticipatory state)
CURIOSITY_PARAMETRIC_MODULATION: list[ROIActivation] = [
    ROIActivation(BrainROI.NUCLEUS_ACCUMBENS, "left",  t_stat=3.16, p_value=0.003, condition="parametric curiosity during question"),
    ROIActivation(BrainROI.NUCLEUS_ACCUMBENS, "right", t_stat=2.60, p_value=0.009, condition="parametric curiosity during question"),
    ROIActivation(BrainROI.SN_VTA,            "left",  t_stat=2.23, p_value=0.020, condition="parametric curiosity during question"),
    # Key null: no significant modulation during the *answer* phase — state-dependent, not RPE
    # RPE = reward prediction error; see contrast with Kang et al. 2009 (§ Discussion)
]

# ── Anticipatory activity predicting subsequent memory ─────────────────────────

class MemoryPredictorType(Enum):
    CURIOSITY_DEPENDENT   = "curiosity_dependent"   # only predicts memory in HIGH band
    CURIOSITY_INDEPENDENT = "curiosity_independent" # predicts memory regardless of band

@dataclass
class AnticipatoryCuriosityMemoryInteraction:
    """
    2x2 repeated-measures ANOVA: curiosity (high/low) × memory (remembered/forgotten)
    Interaction term = anticipatory activity predicts memory, but *only* in one curiosity band.
    Paper: Figure 4C–D
    """
    roi:            BrainROI
    hemisphere:     str
    f_stat:         float
    p_value:        float
    predictor_type: MemoryPredictorType

ANTICIPATORY_MEMORY_INTERACTIONS: list[AnticipatoryCuriosityMemoryInteraction] = [
    # Nucleus accumbens: curiosity-dependent memory prediction
    AnticipatoryCuriosityMemoryInteraction(BrainROI.NUCLEUS_ACCUMBENS, "left",  6.75, 0.019, MemoryPredictorType.CURIOSITY_DEPENDENT),
    AnticipatoryCuriosityMemoryInteraction(BrainROI.NUCLEUS_ACCUMBENS, "right", 8.56, 0.009, MemoryPredictorType.CURIOSITY_DEPENDENT),
    # SN/VTA: curiosity-independent — fires for memory regardless of curiosity band
    AnticipatoryCuriosityMemoryInteraction(BrainROI.SN_VTA, "left",  7.17, 0.016, MemoryPredictorType.CURIOSITY_INDEPENDENT),
    AnticipatoryCuriosityMemoryInteraction(BrainROI.SN_VTA, "right", 6.46, 0.021, MemoryPredictorType.CURIOSITY_INDEPENDENT),
    # Right hippocampus: curiosity-dependent (mirrors nucleus accumbens)
    AnticipatoryCuriosityMemoryInteraction(BrainROI.HIPPOCAMPUS, "right", float("nan"), float("nan"), MemoryPredictorType.CURIOSITY_DEPENDENT),
]

# ── Individual-difference correlations (incidental face memory) ────────────────

@dataclass
class IndividualDifferenceCorrelation:
    """
    Across participants: does higher curiosity-driven face memory benefit correlate
    with higher ROI activity during high-curiosity anticipation?  (§ Results, Figure 3C–D)
    """
    roi:            BrainROI
    hemisphere:     str
    pearson_r:      float
    p_value:        float
    variance_explained: float   # r^2

FACE_MEMORY_BENEFIT_CORRELATIONS: list[IndividualDifferenceCorrelation] = [
    IndividualDifferenceCorrelation(BrainROI.SN_VTA, "left",  pearson_r=0.618, p_value=0.002, variance_explained=0.618**2),
    IndividualDifferenceCorrelation(BrainROI.SN_VTA, "right", pearson_r=0.537, p_value=0.009, variance_explained=0.537**2),
    IndividualDifferenceCorrelation(BrainROI.HIPPOCAMPUS, "right", pearson_r=0.493, p_value=0.016, variance_explained=0.493**2),
]
# Over 50% of behavioral variance explained by SN/VTA activity alone (§ Results)

# ── Functional connectivity: SN/VTA ↔ Hippocampus ─────────────────────────────

@dataclass
class PsychophysiologicalInteraction:
    """
    PPI analysis: does connectivity between seed and target ROI increase during
    successful incidental encoding in the high-curiosity condition?
    Paper uses seed = SN/VTA; target = hippocampus.  (§ Results, Figure 3E–F)
    """
    seed:        BrainROI
    target:      BrainROI
    hemisphere:  str
    spearman_r:  float
    p_value:     float
    significant: bool

SNVTA_HIPPOCAMPUS_CONNECTIVITY = PsychophysiologicalInteraction(
    seed        = BrainROI.SN_VTA,
    target      = BrainROI.HIPPOCAMPUS,
    hemisphere  = "left",
    spearman_r  = 0.477,
    p_value     = 0.020,
    significant = True,   # Pearson r=0.432 missed Bonferroni threshold; Spearman survived
)
# No significant connectivity in low-curiosity or right-hemisphere pairs

# ── Synaptic tagging / late-LTP theoretical mechanism ─────────────────────────

class LTPPhase(Enum):
    EARLY = "E-LTP"   # protein-synthesis-independent; ~minutes
    LATE  = "L-LTP"   # protein-synthesis-dependent; hours; the phase curiosity is claimed to gate

@dataclass
class SynapticTaggingHypothesis:
    """
    Mechanism proposed in §Discussion to explain incidental memory benefit.

    Synaptic tagging (Frey & Morris 1997): a "tagged" synapse (from a weak learning
    event) can be rescued by dopamine-driven protein synthesis that would otherwise not
    persist. Curiosity-driven anticipatory dopamine acts as the rescue signal.
    """
    trigger:            str   # what sets the synaptic tag
    rescue_signal:      str   # what enables L-LTP at the tagged synapse
    receptor:           str   # D1 receptors; D1 blockade inhibits hippocampal plasticity
    ltp_phase:          LTPPhase
    retention_window:   str   # timescale consistent with L-LTP consolidation

SYNAPTIC_TAGGING = SynapticTaggingHypothesis(
    trigger          = "weak encoding of incidental face during anticipation window",
    rescue_signal    = "anticipatory dopamine release from SN/VTA during high-curiosity state",
    receptor         = "D1 dopamine receptor on hippocampal neurons",
    ltp_phase        = LTPPhase.LATE,
    retention_window = "53 minutes to 24 hours",  # aligns with L-LTP timescale (§ Discussion)
)

# ── Curiosity state as a memory modulator: summary model ──────────────────────

@dataclass
class CuriosityMemoryModel:
    """
    Schematic of the full causal chain implied by the paper.
    Not a quantitative model — a structured description of the proposed pathway.
    """
    stage: int
    description: str

CAUSAL_CHAIN: list[CuriosityMemoryModel] = [
    CuriosityMemoryModel(1, "Information gap detected → curiosity state activated (Loewenstein 1994 framework)"),
    CuriosityMemoryModel(2, "Curiosity drives anticipatory SN/VTA + nucleus accumbens activity"),
    CuriosityMemoryModel(3, "Dopamine released into hippocampus; D1 receptors activated"),
    CuriosityMemoryModel(4, "Hippocampal plasticity enhanced; synaptic tags set for concurrent encoding"),
    CuriosityMemoryModel(5, "Target (trivia answer) encoded more strongly → better recall"),
    CuriosityMemoryModel(6, "Incidental material (face) encoded via tagged synapses → better recognition"),
    CuriosityMemoryModel(7, "L-LTP consolidation over 24h preserves both target and incidental gains"),
]

# ── fMRI acquisition parameters ───────────────────────────────────────────────

@dataclass
class FMRIAcquisition:
    scanner:        str
    field_strength: str
    tr_seconds:     float    # repetition time
    te_ms:          float    # echo time
    num_slices:     int
    voxel_mm:       float    # isotropic
    volumes_per_run: int
    num_runs:       int

FMRI_PARAMS = FMRIAcquisition(
    scanner         = "Siemens Skyra",
    field_strength  = "3T",
    tr_seconds      = 1.22,   # multiband EPI; fast TR for subcortical timing
    te_ms           = 24.0,
    num_slices      = 38,
    voxel_mm        = 3.0,
    volumes_per_run = 441,
    num_runs        = 4,
)

# Preprocessing: SPM8, DARTEL normalization, 6mm Gaussian smoothing,
# ART repair for motion spike detection

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_curiosity_band_sorting() -> None:
    # illustrates how 375 trivia questions were binned into 56 high + 56 low-curiosity trials
    questions = [
        TriviaQuestion(i, f"q{i}", f"a{i}", curiosity=c, confidence=3)
        for i, c in enumerate([1, 2, 3, 4, 5, 6, 4, 2, 5, 1])
    ]
    high = [q for q in questions if q.band() == CuriosityBand.HIGH]
    low  = [q for q in questions if q.band() == CuriosityBand.LOW]
    assert all(q.curiosity >= 4 for q in high)
    assert all(q.curiosity <= 3 for q in low)

def test_example_behavioral_curiosity_memory_advantage() -> None:
    # illustrates the core behavioral result: high curiosity → better recall
    advantage_immediate = (
        TRIVIA_RECALL_IMMEDIATE.high_curiosity_pct
        - TRIVIA_RECALL_IMMEDIATE.low_curiosity_pct
    )
    advantage_one_day = (
        TRIVIA_RECALL_ONE_DAY.high_curiosity_pct
        - TRIVIA_RECALL_ONE_DAY.low_curiosity_pct
    )
    assert advantage_immediate > 0, "high curiosity should improve immediate recall"
    assert advantage_one_day > 0,   "advantage should persist to 24-hour delay"

def test_example_incidental_face_memory() -> None:
    # illustrates the key surprise finding: curiosity state improves memory for
    # *unrelated* faces seen during the anticipation window
    pr_advantage = (
        FACE_RECOGNITION_IMMEDIATE.high_curiosity_pct
        - FACE_RECOGNITION_IMMEDIATE.low_curiosity_pct
    )
    assert pr_advantage > 0, "curiosity state should boost incidental face recognition"
    # effect is subtle (~4 Pr points) but replicates at one-day delay

def test_example_individual_differences_sn_vta() -> None:
    # illustrates that variability in incidental memory benefit across participants
    # tracks SN/VTA activity (r ≈ 0.6, explaining >36% of variance)
    correlations = [c for c in FACE_MEMORY_BENEFIT_CORRELATIONS if c.roi == BrainROI.SN_VTA]
    for corr in correlations:
        assert corr.pearson_r > 0.5,           "SN/VTA should show strong positive correlation"
        assert corr.variance_explained > 0.25, "should explain substantial behavioral variance"

def test_example_anticipatory_vs_reward_prediction_error() -> None:
    # illustrates the state-dependent (anticipatory) vs. phasic RPE distinction:
    # nucleus accumbens activates during the QUESTION phase, not during ANSWER delivery
    # this differentiates the paper's account from Kang et al. 2009 (reward prediction error)
    for act in CURIOSITY_PARAMETRIC_MODULATION:
        assert act.condition.startswith("parametric curiosity during question"), (
            "curiosity-linked activation should be during question phase, not answer"
        )

def test_example_synaptic_tagging_mechanism() -> None:
    # illustrates the theoretical bridge: L-LTP timescale matches the retention windows tested
    assert SYNAPTIC_TAGGING.ltp_phase == LTPPhase.LATE
    assert "24 hours" in SYNAPTIC_TAGGING.retention_window or "53 minutes" in SYNAPTIC_TAGGING.retention_window

def test_example_causal_chain_ordering() -> None:
    # illustrates that the proposed mechanism is sequential: curiosity state → dopamine → LTP → memory
    stages = [step.stage for step in CAUSAL_CHAIN]
    assert stages == sorted(stages), "causal chain should be ordered"
    assert len(CAUSAL_CHAIN) >= 5, "chain should cover all major steps"

def test_example_variance_explained() -> None:
    # illustrates numpy computation of variance explained from Pearson r values
    r_values = np.array([c.pearson_r for c in FACE_MEMORY_BENEFIT_CORRELATIONS])
    r_squared = r_values ** 2
    # left SN/VTA explains ~38% of variance in face memory benefit
    assert float(r_squared[0]) > 0.35

def test_example_ppi_connectivity() -> None:
    # illustrates the functional connectivity result: SN/VTA → hippocampus coupling
    # predicts individual differences in incidental encoding
    conn = SNVTA_HIPPOCAMPUS_CONNECTIVITY
    assert conn.seed   == BrainROI.SN_VTA
    assert conn.target == BrainROI.HIPPOCAMPUS
    assert conn.significant is True
    assert conn.spearman_r > 0.4

def test_example_fmri_fast_tr_rationale() -> None:
    # illustrates why TR=1.22s was chosen: subcortical SN/VTA is small and needs
    # high temporal resolution; standard ~2s TRs can blur BOLD signal in midbrain
    assert FMRI_PARAMS.tr_seconds < 1.5, "fast TR required for subcortical coverage"
    assert FMRI_PARAMS.num_slices == 38

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: whole-brain activation maps — clusters in bilateral striatum, left IFG, left superior gyrus
#            not modeled; full cluster-corrected maps require NIfTI data
# uncovered: catch-trial BOLD modeling — nuisance regressor in GLM; not the contribution
# uncovered: DARTEL normalization algorithm — preprocessing detail; SPM8 internals
# uncovered: Loewenstein (1994) information-gap theory of curiosity — theoretical predecessor;
#            code adds no insight over the reference citation
# uncovered: extrinsic vs. intrinsic motivation interaction — noted as future direction in Discussion;
#            no data reported in this paper
# uncovered: age-related dopamine decline implications — Discussion speculation; no data
