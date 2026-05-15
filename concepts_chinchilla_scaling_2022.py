"""
Hoffmann et al. (2022) — "Training Compute-Optimal Large Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple


# ── Core compute-optimal scaling law ──────────────────────────────────────────

class ScalingLaw(NamedTuple):
    """
    The Chinchilla scaling law (§4, Table 3).
    Key finding: for a fixed compute budget C (in FLOPs), model size N and
    number of training tokens D should be scaled equally:
        N_opt ∝ C^0.5  and  D_opt ∝ C^0.5
    This overturned the prior Kaplan et al. (2020) recommendation which held
    training tokens constant and scaled only N.
    """
    exponent_n: float = 0.5   # paper: model size exponent (≈ 0.5)
    exponent_d: float = 0.5   # paper: token count exponent (≈ 0.5)
    # Chinchilla coefficient for N_opt: N_opt ≈ a * C^0.5
    coeff_n:    float = 0.1   # approximate; exact value varies by estimation method
    # Chinchilla coefficient for D_opt: D_opt ≈ b * C^0.5
    coeff_d:    float = 10.0  # approximate; 20 tokens/parameter as rule of thumb


def compute_optimal_allocation(
    compute_budget_flops: float,
    law: ScalingLaw = ScalingLaw(),
) -> tuple[float, float]:
    """
    Given a FLOP budget, return (N_opt, D_opt): the compute-optimal parameter
    count and token count.  Paper §4, main result.
    Rule of thumb: for every doubling of model size, double the training tokens.
    """
    n_opt = law.coeff_n * (compute_budget_flops ** law.exponent_n)
    d_opt = law.coeff_d * (compute_budget_flops ** law.exponent_d)
    return n_opt, d_opt


# ── Training run representation ───────────────────────────────────────────────

@dataclass
class TrainingRun:
    """
    One data point in the 400+ model sweep used to fit the scaling law. §3.
    Paper trained models from 70M to 16B parameters on 5–500B tokens.
    """
    model_name:       str
    param_count:      float   # in billions (N in paper notation)
    token_count:      float   # in billions (D in paper notation)
    final_loss:       float   # cross-entropy loss on evaluation set

    @property
    def flop_estimate(self) -> float:
        """
        Approximate compute: C ≈ 6 * N * D  (FLOPs).
        Factor-of-6 rule: 2 forward + 4 backward per parameter per token.
        """
        return 6.0 * (self.param_count * 1e9) * (self.token_count * 1e9)


# ── Three estimation methods for the scaling law ──────────────────────────────

class EstimationMethod:
    """
    Paper §3 uses three independent methods to derive N_opt, D_opt curves.
    All three converge on the equal-scaling conclusion.
    """

    @staticmethod
    def approach_1_fixed_flops(
        runs: list[TrainingRun],
        target_flops: float,
    ) -> tuple[float, float]:
        """
        Method 1: group runs by compute budget; find loss-minimizing (N, D) per bucket.
        Fit a power law through the optima.  §3.1.
        """
        # stub: fit IsoFLOP curves, return (N_opt, D_opt) at target_flops
        ...
        return 0.0, 0.0

    @staticmethod
    def approach_2_parametric_loss(
        runs: list[TrainingRun],
    ) -> tuple[float, float, float, float]:
        """
        Method 2: fit a parametric loss model L(N, D) = E + A/N^alpha + B/D^beta
        via L-BFGS, then minimize over the compute-budget constraint. §3.2.
        Returns (A, B, alpha, beta).
        """
        # stub: nonlinear least-squares fit; returns fitted coefficients
        ...
        return 0.0, 0.0, 0.0, 0.0

    @staticmethod
    def approach_3_isoflop_curves(
        runs: list[TrainingRun],
        flop_buckets: list[float],
    ) -> list[tuple[float, float]]:
        """
        Method 3: for each FLOP bucket, fit a parabola around the minimum loss
        to find the optimal (N, D) pair.  §3.3.
        Returns list of (N_opt, D_opt) for each bucket.
        """
        # stub: quadratic fit per bucket; enumerate optima
        ...
        return []


# ── The Chinchilla model itself ───────────────────────────────────────────────

@dataclass
class ChinchillaModel:
    """
    The compute-optimal model trained to validate the scaling law. §4.
    Trained with same compute as Gopher (280B) but 4× more tokens.
    Uniformly outperforms Gopher, GPT-3 (175B), and Megatron-Turing NLG (530B).
    """
    param_count_b:    float = 70.0    # 70B parameters (N)
    token_count_b:    float = 1_400.0 # 1.4T tokens (D); ~20 tokens per parameter
    training_flops:   float = field(default_factory=lambda: 6 * 70e9 * 1.4e12)
    # paper: same compute budget as Gopher (6 * 280e9 * 300e9 ≈ same order)
    mmlu_accuracy:    float = 0.675   # §4: 67.5% on MMLU, >7% improvement over Gopher


# ── Prior vs Chinchilla recommendations ───────────────────────────────────────

@dataclass
class ScalingRecommendation:
    """
    Comparison table for Kaplan et al. 2020 vs Chinchilla recommendations. §2.
    Kaplan: scale N faster than D (keep D roughly constant).
    Chinchilla: scale N and D equally.
    """
    source:          str
    n_exponent:      float   # how fast to grow N with compute
    d_exponent:      float   # how fast to grow D with compute


KAPLAN_LAW    = ScalingRecommendation("Kaplan et al. 2020", n_exponent=0.73, d_exponent=0.27)
CHINCHILLA_LAW = ScalingRecommendation("Hoffmann et al. 2022", n_exponent=0.5, d_exponent=0.5)


# ── Undertraining diagnosis ────────────────────────────────────────────────────

@dataclass
class UndertrainingDiagnosis:
    """
    Paper abstract: "current large language models are significantly undertrained."
    Models like GPT-3 and Gopher were trained with far fewer tokens than optimal
    for their size, following the Kaplan scaling recipe.
    """
    model_name:           str
    actual_tokens_b:      float   # tokens actually used
    optimal_tokens_b:     float   # D_opt for this model's compute budget

    @property
    def undertraining_ratio(self) -> float:
        """How many times more data should have been used."""
        return self.optimal_tokens_b / self.actual_tokens_b


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_compute_optimal_allocation() -> None:
    # illustrates the equal-scaling law: doubling compute → sqrt(2) more params and tokens
    c1 = 1e21
    c2 = 2 * c1
    n1, d1 = compute_optimal_allocation(c1)
    n2, d2 = compute_optimal_allocation(c2)
    ratio_n = n2 / n1
    ratio_d = d2 / d1
    assert abs(ratio_n - math.sqrt(2)) < 0.01
    assert abs(ratio_d - math.sqrt(2)) < 0.01


def test_example_flop_estimate() -> None:
    # illustrates the 6ND FLOP formula; Gopher ~= 6 * 280B * 300B tokens
    gopher = TrainingRun("Gopher", param_count=280.0, token_count=300.0, final_loss=2.1)
    flops = gopher.flop_estimate
    assert flops > 0


def test_example_undertraining() -> None:
    # GPT-3 was trained on ~300B tokens but Chinchilla law says it needed ~3T for 175B params
    gpt3 = UndertrainingDiagnosis("GPT-3", actual_tokens_b=300.0, optimal_tokens_b=3_000.0)
    assert gpt3.undertraining_ratio == 10.0


def test_example_chinchilla_vs_gopher() -> None:
    # Chinchilla: 70B params, 1.4T tokens; Gopher: 280B params, 300B tokens
    # same compute budget → Chinchilla wins on downstream tasks
    gopher_n, gopher_d = 280.0, 300.0
    chinchilla_n, chinchilla_d = 70.0, 1_400.0
    # tokens-per-parameter ratio
    assert chinchilla_d / chinchilla_n > gopher_d / gopher_n


def test_example_scaling_recommendations() -> None:
    # Chinchilla: equal exponents; Kaplan: N scales faster
    assert CHINCHILLA_LAW.n_exponent == CHINCHILLA_LAW.d_exponent
    assert KAPLAN_LAW.n_exponent > KAPLAN_LAW.d_exponent


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: L-BFGS fitting procedure for parametric loss model — numerical optimization detail
# uncovered: downstream benchmark tables (MMLU, BIG-bench, etc.) — empirical results, not structural
# uncovered: tokenizer and data pipeline for MassiveText — infrastructure, not the scaling contribution
# uncovered: carbon cost / compute efficiency analysis — mentioned but not a core conceptual contribution
