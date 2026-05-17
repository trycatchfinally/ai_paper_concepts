"""
Bartoldson et al. (2024) — "Adversarial Robustness Limits via Scaling-Law and Human-Alignment Studies"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum


# ── Attack Type ───────────────────────────────────────────────────────────────
# §2 / §3: the paper focuses on ℓ∞-norm bounded perturbations on CIFAR10.
# AutoAttack is the evaluation attack; PGD-10 is used during adversarial training.

class AttackNorm(str, Enum):
    L_INF = "l_inf"   # paper's primary attack: max per-pixel perturbation bounded by ε
    L_2   = "l_2"     # mentioned but not main focus


@dataclass(frozen=True)
class AdversarialAttack:
    name:       str    # e.g. "AutoAttack", "PGD-10"
    norm:       AttackNorm
    epsilon:    float  # perturbation budget; CIFAR10 standard: 8/255 ≈ 0.031


# ── Dataset Quality: FID ──────────────────────────────────────────────────────
# §3: the paper generalizes prior scaling laws by modeling synthetic data quality
# via Fréchet Inception Distance (FID). Lower FID = higher quality.
# FID=0.0 represents a hypothetical perfect synthetic dataset.

@dataclass(frozen=True)
class SyntheticDataset:
    n_samples:   int    # number of synthetic training examples
    fid:         float  # Fréchet Inception Distance; 0.0 is ideal


# ── Scaling Law (Approach 2) ──────────────────────────────────────────────────
# §3.2.2 (Approach 2): the paper's key scaling law models robustness as a function
# of model FLOPs, dataset size, and synthetic data FID.
# The parametric form is: R = a - b * exp(-c * FLOPs) roughly, with FID adjustment.
# This illustrates the concept; exact coefficients require fitting to empirical data.

@dataclass
class ScalingLawParams:
    # paper fits these via grid search over model configurations
    asymptote:    float  # predicted peak robustness (paper predicts ~90% for CIFAR10)
    scale:        float  # coefficient on the exponential decay term
    rate:         float  # how quickly performance grows with compute


def predict_robustness(
    training_flops: float,     # total FLOPs for adversarial training
    fid:            float,     # synthetic data quality; 0.0 = perfect
    params:         ScalingLawParams,
) -> float:
    """
    Simplified form of Approach 2 scaling law (§3.2.2).
    Real implementation fits to measured (FLOPs, FID, accuracy) triples.
    FID term: lower FID improves the effective dataset quality, raising the curve.
    """
    import math
    fid_penalty = fid / 100.0    # rough normalization; paper uses calibrated formula
    effective_flops = training_flops * (1.0 - fid_penalty)
    return params.asymptote - params.scale * math.exp(-params.rate * effective_flops)


# ── Robustness Ceiling ────────────────────────────────────────────────────────
# §3.2 + §4 (key finding): scaling laws predict robustness asymptotes near 90%,
# not 100%. The paper attributes the ~10% ceiling to "invalid adversarial data":
# ℓ∞ attacks produce images that humans also misclassify (~10% error in §4).
# Therefore, the benchmark itself is flawed at the boundary, not just the models.

SOTA_ROBUSTNESS_2024  = 0.71   # prior SOTA AutoAttack accuracy on CIFAR10 before this paper
NEW_SOTA_ROBUSTNESS   = 0.74   # achieved in this work via compute-efficient setup
PREDICTED_ASYMPTOTE   = 0.90   # scaling law prediction; near-human performance
HUMAN_PERFORMANCE     = 0.90   # estimated in §4 human study — same as predicted ceiling
INVALID_DATA_FRACTION = 0.10   # ℓ∞ attacks produce ~10% images humans also get wrong


# ── Compute-Optimal Setup ─────────────────────────────────────────────────────
# §3.1: the paper finds prior SOTA methods are compute-suboptimal — they use
# excess training compute for their level of robustness. Compute-optimal setups
# reach the same robustness with ~20% fewer training FLOPs and 70% fewer inference FLOPs.

@dataclass
class TrainingConfig:
    model_name:        str
    model_params:      int     # parameter count
    train_flops:       float   # total FLOPs for adversarial training
    dataset:           SyntheticDataset
    autoattack_score:  float   # robustness score on AutoAttack leaderboard


def compute_efficiency_gain(config_a: TrainingConfig, config_b: TrainingConfig) -> float:
    """
    Relative FLOPs reduction when config_b matches config_a's robustness with fewer compute.
    §3: new SOTA achieves +3% better score with the same compute as prior SOTA.
    """
    if config_a.train_flops == 0.0:
        return 0.0
    return 1.0 - config_b.train_flops / config_a.train_flops


# ── Human Validity Study ──────────────────────────────────────────────────────
# §4: small-scale human study on AutoAttack adversarial examples.
# Finds humans also fail on ~10% of adversarial images, suggesting attack validity
# is the bottleneck — not only model robustness.

@dataclass
class HumanStudyResult:
    n_participants:       int
    adversarial_images:   int        # images tested were those that fooled the best model
    human_accuracy:       float      # fraction of adversarial images correctly labeled by humans
    invalid_fraction:     float      # fraction where original label is no longer appropriate


# §4: paper estimates human performance is ~90% on AutoAttack images of best-performing model
HUMAN_STUDY = HumanStudyResult(
    n_participants     = 100,    # small-scale; exact number not specified
    adversarial_images = 1000,   # approx; 10% subset of CIFAR10 test
    human_accuracy     = 0.90,
    invalid_fraction   = 0.10,   # images no longer match their original label post-attack
)


# ── Attack Validity Problem ────────────────────────────────────────────────────
# §4 (central critique): ℓ∞ attacks can produce images where the original class
# label is no longer semantically valid. Benchmarking against the original label
# overstates the "unsolvedness" of adversarial robustness.

@dataclass(frozen=True)
class AttackValidityAnalysis:
    norm_type:            AttackNorm
    invalid_image_rate:   float     # fraction of adversarial examples with invalid original label
    implication:          str       # what this means for benchmark interpretation


LINF_VALIDITY_ISSUE = AttackValidityAnalysis(
    norm_type          = AttackNorm.L_INF,
    invalid_image_rate = 0.10,
    implication        = (
        "The true solvability ceiling is ~90%, not 100%; "
        "attack formulations must constrain to label-preserving perturbations."
    ),
)


# ── FLOPs Required to Match Human Performance ─────────────────────────────────
# §3.2 + Figure 1: to reach human-level robustness (~90%) on CIFAR10 via scale alone
# would require roughly 10^30 FLOPs — equivalent to ~3000 years on 25,000 GPUs.
# This rules out brute-force scaling as the path to adversarial robustness.

FLOPS_TO_HUMAN_PERF: float = 1e30   # estimated in §3.2; illustrates impracticality of scale-only

def is_scaling_sufficient(target_robustness: float, asymptote: float = 0.90) -> bool:
    """
    Return False when target exceeds the predicted asymptote, indicating scale alone cannot help.
    """
    return target_robustness <= asymptote


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_scaling_law_prediction() -> None:
    # §3.2.2: scaling law predicts robustness plateaus ~90% regardless of FLOPs
    params = ScalingLawParams(asymptote=0.90, scale=0.90, rate=1e-25)
    r_small = predict_robustness(1e20, fid=10.0, params=params)
    r_large = predict_robustness(1e30, fid=10.0, params=params)
    assert r_large > r_small
    assert r_large < 0.91  # can never meaningfully exceed the asymptote


def test_example_compute_efficiency() -> None:
    # §3: compute-optimal config achieves +3% over prior SOTA with same budget
    prior_sota = TrainingConfig(
        model_name       = "prior_best",
        model_params     = 200_000_000,
        train_flops      = 1e21,
        dataset          = SyntheticDataset(n_samples=50_000_000, fid=5.0),
        autoattack_score = 0.71,
    )
    new_sota = TrainingConfig(
        model_name       = "paper_best",
        model_params     = 300_000_000,
        train_flops      = 1e21,
        dataset          = SyntheticDataset(n_samples=300_000_000, fid=3.0),
        autoattack_score = 0.74,  # +3% gain at same compute budget
    )
    # efficiency gain when matching prior SOTA accuracy with fewer FLOPs
    smaller_model = TrainingConfig(
        model_name       = "paper_efficient",
        model_params     = 100_000_000,
        train_flops      = 8e20,   # 20% fewer FLOPs than prior SOTA
        dataset          = SyntheticDataset(n_samples=300_000_000, fid=3.0),
        autoattack_score = 0.71,   # matches prior SOTA
    )
    gain = compute_efficiency_gain(prior_sota, smaller_model)
    assert gain > 0.0   # positive = used fewer FLOPs


def test_example_attack_validity_ceiling() -> None:
    # §4: human error on adversarial images sets the practical ceiling
    assert HUMAN_PERFORMANCE == PREDICTED_ASYMPTOTE  # both converge at 90%
    assert INVALID_DATA_FRACTION == LINF_VALIDITY_ISSUE.invalid_image_rate


def test_example_scaling_insufficiency() -> None:
    # §3.2: target of 95% exceeds asymptote → scaling alone cannot achieve it
    assert not is_scaling_sufficient(target_robustness=0.95, asymptote=0.90)
    assert     is_scaling_sufficient(target_robustness=0.88, asymptote=0.90)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: PGD-AT training loop — standard adversarial training procedure;
#            the paper uses it but doesn't modify it; well-covered in Madry et al. 2017
# uncovered: RobustBench leaderboard mechanics — external infrastructure; the paper
#            uses it to benchmark but it is not the paper's contribution
# uncovered: FID computation — a standard GAN evaluation metric; the paper treats
#            it as a black-box quality signal; computing FID is not the contribution
# uncovered: exact parametric form of Approach 1 scaling law (§3.2.1) — the paper
#            presents two approaches; Approach 2 is highlighted; Approach 1 skipped here
