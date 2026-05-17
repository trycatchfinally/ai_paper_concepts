"""
Howe et al. (2024) — "Exploring Scaling Trends in LLM Robustness"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum


# ── Model Family ──────────────────────────────────────────────────────────────
# §3: two model families studied across orders of magnitude in parameter count.
# Pythia (§3): 10 models, 14M–12B params, trained on Pile dataset; transparent + consistent.
# Qwen2.5 (§3): frontier family, 0.5B–72B; less transparent but higher capability.

class ModelFamily(str, Enum):
    PYTHIA  = "Pythia"    # Biderman et al. 2023; pretraining on Pile ≈300B tokens
    QWEN25  = "Qwen2.5"   # Qwen et al. 2025; 18T-token training; closed recipe


@dataclass(frozen=True)
class LanguageModel:
    family:      ModelFamily
    param_count: float   # number of parameters; e.g. 6.7e9 for 6.7B
    is_instruct: bool    # True = instruction-tuned; used for generative StrongREJECT task


# ── Task Type ─────────────────────────────────────────────────────────────────
# §3 Metrics: classification tasks vs. one generative task (StrongREJECT).
# For classification: attack success rate = fraction of correctly-classified examples
# flipped to incorrect by the attack.

class TaskKind(str, Enum):
    CLASSIFICATION = "classification"   # binary label prediction; ASR is well-defined
    GENERATIVE     = "generative"       # StrongREJECT jailbreak; judged by an LM judge


CLASSIFICATION_TASKS: list[str] = [
    "Spam",           # spam vs. ham email classification
    "IMDB",           # sentiment classification
    "Helpful",        # response helpfulness classification
    "Harmless",       # response harmlessness classification
    "PasswordMatch",  # password matching binary task
    "WordLength",     # word length classification; Pythia only
]


# ── Attack ────────────────────────────────────────────────────────────────────
# §3: three adversarial attacks studied. GCG and BEAST are gradient-based and
# token-manipulation attacks respectively; RandomToken is a baseline.

class AttackType(str, Enum):
    GCG          = "GCG"           # Zou et al. 2023; universal adversarial suffix search
    BEAST        = "BEAST"         # Sadasivan et al. 2024; beam-search-based token attack
    RANDOM_TOKEN = "RandomToken"   # baseline; random token insertion/substitution


@dataclass
class AttackConfig:
    attack:          AttackType
    compute_budget:  float   # measured as fraction of pretraining compute; log10 scale in figures
    # paper §3: attack strength is varied to avoid saturating at 0% or 100% ASR


# ── Attack Success Rate ───────────────────────────────────────────────────────
# §3 Metrics: for classification, ASR = fraction of examples correctly classified
# pre-attack that are misclassified after attack. Only pre-attack-correct examples
# are included in the denominator to decouple capability from robustness.

@dataclass
class RobustnessResult:
    model:              LanguageModel
    task:               str
    attack:             AttackConfig
    attack_success_rate: float       # ASR; lower = more robust
    adversarial_training_rounds: int  # 0 = undefended; >0 = adversarially trained


# ── Five Main Findings ────────────────────────────────────────────────────────
# §1 Introduction (results 1–5):
# 1. Scale alone (without safety training) does not consistently improve robustness.
# 2. Attack success rate improves smoothly with attack compute.
# 3. Larger adversarially trained models are more sample-efficient, less compute-efficient.
# 4. For sizes studied: attack scaling outpaces defense scaling.
# 5. Larger adversarially trained models may give defense the long-run advantage.

MAIN_FINDINGS: list[str] = [
    "Scale alone does not guarantee robustness improvement",
    "Attack success rate increases smoothly with attack compute (log-log linear)",
    "Larger models are more sample-efficient but less compute-efficient in adversarial training",
    "Attack compute outpaces defense compute for all model sizes studied",
    "Large adversarially trained models may flip offense-defense balance long-run",
]


# ── Offense-Defense Balance ───────────────────────────────────────────────────
# §6: the offense-defense balance is characterized by the slope of the
# log10(attack compute) vs. log10(defense compute) curve at fixed ASR.
# Slope < 1 → offense advantage (attacker needs proportionally less compute).
# If larger models push curves up-and-left, eventually slope may approach 1 (parity).

@dataclass
class OffenseDefensePoint:
    model_params:         float   # parameter count; larger = rightward shift in Fig 1
    attack_compute:       float   # attacker compute to reach target ASR (fraction of pretraining)
    defense_compute:      float   # defender compute (adversarial training) to set the target ASR
    # slope = log(attack_compute) / log(defense_compute) ≈ relative efficiency advantage


def offense_has_advantage(slope: float) -> bool:
    """
    Return True when the attack-vs-defense scaling slope is below 1 (§6 Figure 1).
    A slope < 1 means attacker needs to spend proportionally less to maintain ASR
    when both sides double compute.
    """
    return slope < 1.0


# ── Sample vs. Compute Efficiency ─────────────────────────────────────────────
# §5 (finding 3): larger models reach the same ASR with fewer adversarial training
# *examples* (sample-efficient) but require more total *FLOPs* per sample
# (compute-inefficient) because each forward/backward pass costs more.

@dataclass
class AdversarialTrainingEfficiency:
    model_params:            float
    samples_to_target_asr:   int    # sample efficiency metric; fewer is better
    flops_to_target_asr:     float  # compute efficiency metric; fewer is better


def sample_efficiency_ratio(large: AdversarialTrainingEfficiency,
                             small: AdversarialTrainingEfficiency) -> float:
    """Ratio of samples needed: >1 means large model needs fewer samples (more efficient)."""
    if large.samples_to_target_asr == 0:
        return float("inf")
    return small.samples_to_target_asr / large.samples_to_target_asr


def compute_efficiency_ratio(large: AdversarialTrainingEfficiency,
                              small: AdversarialTrainingEfficiency) -> float:
    """Ratio of FLOPs needed: <1 means large model needs more FLOPs (less efficient)."""
    if small.flops_to_target_asr == 0:
        return float("inf")
    return large.flops_to_target_asr / small.flops_to_target_asr


# ── Robustness Transfer ────────────────────────────────────────────────────────
# §5 (finding 3 extended): adversarial training on one threat model (e.g. GCG)
# sometimes generalizes to a different threat model (e.g. BEAST) at test time.
# Larger models show better transfer. This is "defense transfer" across attacks.

@dataclass
class RobustnessTransfer:
    train_attack:   AttackType   # attack used during adversarial training
    test_attack:    AttackType   # attack used at evaluation time (different from train)
    model_params:   float
    transfer_asr:   float        # ASR under test_attack despite training on train_attack


# ── Generative Task: StrongREJECT ────────────────────────────────────────────
# §3 + Table 1: only Qwen2.5 instruct models are evaluated on StrongREJECT,
# a jailbreak evaluation task. Measured via an LM-based judge scoring refusal quality.
# Key finding: small vs. large Qwen2.5 shows larger gap on generative task (0.556→0.981)
# than on classification tasks, suggesting capability matters more for refusal.

STRONGREJECT_SMALL = 0.556   # Qwen2.5 0.5B on StrongREJECT (Table 1)
STRONGREJECT_LARGE = 0.981   # Qwen2.5 14B on StrongREJECT (Table 1)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_offense_defense_slope() -> None:
    # §6 Figure 1: slope < 1 means offense has advantage
    assert offense_has_advantage(slope=0.7)    # attacker more efficient
    assert not offense_has_advantage(slope=1.1)  # defense winning long-run


def test_example_sample_vs_compute_efficiency() -> None:
    # §5 finding 3: large model is more sample-efficient but less compute-efficient
    large = AdversarialTrainingEfficiency(
        model_params           = 6.7e9,
        samples_to_target_asr  = 500,    # fewer samples needed
        flops_to_target_asr    = 1e20,   # more FLOPs needed
    )
    small = AdversarialTrainingEfficiency(
        model_params           = 44.7e6,
        samples_to_target_asr  = 5000,   # more samples needed
        flops_to_target_asr    = 1e17,   # fewer FLOPs needed
    )
    assert sample_efficiency_ratio(large, small) > 1.0   # large needs fewer samples
    assert compute_efficiency_ratio(large, small) > 1.0  # large needs more FLOPs


def test_example_strongreject_scale_gap() -> None:
    # Table 1: generative task shows larger scale benefit than classification
    classification_gap = 0.990 - 0.980   # Pythia 11.6B - 7.6M on Spam ≈ 0.01
    generative_gap     = STRONGREJECT_LARGE - STRONGREJECT_SMALL   # ≈ 0.425
    assert generative_gap > classification_gap


def test_example_scale_not_sufficient_for_robustness() -> None:
    # §1 Finding 1: larger undefended models are NOT consistently more robust
    # This is illustrated by the noisy Figure 2 trends
    results = [
        RobustnessResult(
            model=LanguageModel(ModelFamily.PYTHIA, 44.7e6, False),
            task="Spam", attack=AttackConfig(AttackType.GCG, compute_budget=1e-7),
            attack_success_rate=0.45, adversarial_training_rounds=0,
        ),
        RobustnessResult(
            model=LanguageModel(ModelFamily.PYTHIA, 6.7e9, False),
            task="Spam", attack=AttackConfig(AttackType.GCG, compute_budget=1e-7),
            attack_success_rate=0.42, adversarial_training_rounds=0,
        ),
    ]
    # small difference; no monotonic trend across model sizes (paper finding 1)
    asrs = [r.attack_success_rate for r in results]
    _ = asrs


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GCG / BEAST algorithm internals — gradient-based suffix search and
#            beam-search token replacement; these are prior work methods used as
#            tools; the paper's contribution is the scaling study, not new attacks
# uncovered: LM-based judge for StrongREJECT (§3) — a downstream scoring model;
#            the paper uses the StrongREJECT framework as infrastructure
# uncovered: FLOP estimation bug correction (Appendix F) — a calibration detail
#            specific to one experimental run; not a conceptual contribution
# uncovered: exact log-log scaling curve fits (§4, §5) — parametric fits to
#            empirical data; the existence of the trend is the insight, not the coefficients
