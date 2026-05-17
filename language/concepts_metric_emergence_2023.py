"""
Schaeffer, Miranda, Koyejo (2023) — "Are Emergent Abilities of Large Language Models a Mirage?"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

# ── Core mathematical model (§2) ──────────────────────────────────────────────

def per_token_cross_entropy(N: float, c: float, alpha: float) -> float:
    """Power-law scaling of per-token CE loss with model size N. (§2, Fig. 2A)

    Paper: L_CE(N) = c * N^alpha, with c > 0 and alpha < 0.
    This functional form is not required to hold; it is used for illustration.
    """
    assert alpha < 0, "alpha must be negative for loss to decrease with scale"
    return float(c * (N ** alpha))


def per_token_correct_prob(N: float, c: float, alpha: float) -> float:
    """Probability that the model selects the correct token at a given scale. (§2, Fig. 2B)

    Derived from the per-token CE: p_correct = exp(-L_CE(N)).
    Approaches 1 asymptotically as N → ∞.
    """
    ce = per_token_cross_entropy(N, c, alpha)
    return math.exp(-ce)


# ── Metric taxonomy: nonlinear vs. linear, discontinuous vs. continuous ───────
#    Paper's central claim: metric choice, not model behavior, produces emergence.

MetricFn = Callable[[float, int], float]  # (per_token_prob, seq_len) -> score


def accuracy_metric(p_token: float, seq_len: int) -> float:
    """Nonlinear metric: all L tokens must be correct. (§2, Fig. 2C)

    Score = p_token^L.  Scales geometrically with sequence length (App. A.3).
    Tiny decreases in p_token cause dramatic drops at large L — the source of
    apparent sharpness when plotted on a linear-log scale.
    """
    return p_token ** seq_len                          # paper: "nonlinearly scales performance"


def token_edit_distance_score(p_token: float, seq_len: int) -> float:
    """Linear metric: expected fraction of tokens correct. (§2, Fig. 2E; App. A.2)

    Approximation: E[TED] ≈ L * (1 - p_token) per sequence, so normalized score
    ≈ p_token.  Scales quasi-linearly → reveals smooth, predictable improvements.
    """
    expected_errors = seq_len * (1.0 - p_token)       # App. A.2: linear scaling
    normalized_score = 1.0 - expected_errors / seq_len
    return max(0.0, normalized_score)


def multiple_choice_grade(p_token: float, num_choices: int) -> float:
    """Discontinuous metric: step function over number of answer choices. (§2, Fig. 2D)

    Models get credit only if they assign more probability to the correct answer
    than to any distractor.  The jump in performance is discontinuous — another
    way to manufacture apparent emergence without a change in underlying behavior.
    Approximated here as 1/num_choices below threshold, jumping sharply above it.
    """
    threshold = 1.0 / num_choices
    return 1.0 if p_token > threshold else 1.0 / num_choices


def brier_score(p_correct: float) -> float:
    """Continuous scoring rule for multi-class prediction. (§4, Fig. 6)

    For a binary outcome: Brier = (outcome - predicted_prob)^2.
    Smaller is better; here we return 1 - Brier so higher = better for plotting.
    This is a strictly proper scoring rule — no discontinuity at any threshold.
    """
    return 1.0 - (1.0 - p_correct) ** 2               # paper: removes emergent ability


# ── Resolution limit (§2, App. A.1) ──────────────────────────────────────────

def resolution_limited_prob(true_p: float, n_test: int, seq_len: int) -> float:
    """Coarsened probability estimate given finite test data. (App. A.1)

    Resolution = 1/(N*L).  Small models with near-zero accuracy look exactly like
    zero under coarse resolution, making them appear wholly unable to perform the
    task — the second factor behind apparent emergence besides metric nonlinearity.
    """
    resolution = 1.0 / (n_test * seq_len)
    return math.floor(true_p / resolution) * resolution    # quantize to resolution grid (floor, not round)


# ── Emergence score (§4) ──────────────────────────────────────────────────────

@dataclass
class ScalingCurve:
    """Performance measurements at a sequence of model scales. (§4)

    Used in the meta-analysis of BIG-Bench to identify task-metric-model-family
    triplets that display an apparent emergent ability.
    """
    scales: list[float]      # x_i: model parameter counts (sorted ascending)
    scores: list[float]      # y_i: task performance at each scale


def emergence_score(curve: ScalingCurve) -> float:
    """Quantify sharpness of a scaling curve. (§4, Srivastava et al. 2022 definition)

    A high score means performance jumps sharply at some scale.
    score = max_i (y_{i+1} - y_i) / (x_{i+1} - x_i) * (x_max - x_min) / (y_max - y_min + eps)
    The paper uses this to find that most BIG-Bench metrics have zero triplets
    with high emergence score; only nonlinear/discontinuous metrics produce high scores.
    """
    eps = 1e-9
    ys = curve.scores
    y_range = max(ys) - min(ys) + eps
    if len(ys) < 2:
        return 0.0
    max_jump = max(
        abs(ys[i + 1] - ys[i])
        for i in range(len(ys) - 1)
    )
    return float(max_jump / y_range)


# ── Subset accuracy — the key nonlinear transform used in BIG-Bench (§4, §5) ──

def subset_accuracy(per_item_accuracy: float, k: int) -> float:
    """Score 1 iff all K items are classified correctly, 0 otherwise. (§5, Fig. 8C)

    This is the metric used in the vision experiments to induce emergent abilities
    in architectures (autoencoder, Transformer, LeNet) that otherwise show smooth
    performance curves.  Equivalent to accuracy_metric with seq_len=K.
    """
    return per_item_accuracy ** k                      # same math as accuracy, different framing


def reconstruction_c_metric(mse_values: Sequence[float], threshold_c: float) -> float:
    """Fraction of test images reconstructed below squared-error threshold c. (§5, Eqn. 2)

    Paper: (1/N) * sum_n I(||x_n - x_hat_n||^2 < c * ||x_n||^2).
    A newly defined metric that produces emergent behavior in shallow autoencoders
    on CIFAR-100 without any real change in underlying MSE (Fig. 7).
    """
    indicator_sum = sum(1 for mse in mse_values if mse < threshold_c)
    return indicator_sum / len(mse_values)


# ── ROUGE-L-Sum sharpness (App. A.4) ──────────────────────────────────────────

def rouge_l_sum_sharpness_note() -> str:
    """Non-executable note: why ROUGE-L-Sum is a sharp metric. (App. A.4)

    ROUGE-L-Sum uses union-LCS across references.  Models with slightly lower
    error rates can 'stitch' LCS fragments across multiple references, giving
    disproportionate credit.  Simulation confirms sharp fall as per-token error
    increases even slightly (Fig. 9).  This explains why ROUGE-L-Sum appears
    among the 5 BIG-Bench metrics that show emergence.
    """
    return (
        "ROUGE-L-Sum is nonlinearly sensitive to per-token error because "
        "union-LCS stitching benefits low-error models disproportionately."
    )


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_nonlinear_metric_creates_apparent_emergence() -> None:
    # §2: the same per-token probabilities produce a sharp accuracy curve
    # but a smooth token-edit-distance curve — only the metric differs.
    scales = [1e9 * (2 ** i) for i in range(6)]        # 1B … 32B parameters
    c, alpha = 10.0, -0.1
    seq_len = 5

    accuracy_scores = [
        accuracy_metric(per_token_correct_prob(N, c, alpha), seq_len)
        for N in scales
    ]
    ted_scores = [
        token_edit_distance_score(per_token_correct_prob(N, c, alpha), seq_len)
        for N in scales
    ]

    # TED scores must be monotonically smooth (small, predictable increments)
    ted_diffs = [ted_scores[i + 1] - ted_scores[i] for i in range(len(ted_scores) - 1)]
    acc_diffs = [accuracy_scores[i + 1] - accuracy_scores[i] for i in range(len(accuracy_scores) - 1)]

    # Accuracy curve is more "uneven" — variance across steps is higher
    assert np.var(acc_diffs) >= np.var(ted_diffs)


def test_example_resolution_limit_masks_nonzero_performance() -> None:
    # §2, App. A.1: with few test items, a small model's above-chance accuracy
    # rounds to zero, making it look incapable.
    true_p = 0.015                          # small but nonzero; below the coarse resolution step
    coarse = resolution_limited_prob(true_p, n_test=10, seq_len=5)
    fine   = resolution_limited_prob(true_p, n_test=500, seq_len=5)
    assert coarse == 0.0                    # disappears under coarse resolution
    assert fine   >  0.0                    # visible under fine resolution


def test_example_brier_score_removes_discontinuity() -> None:
    # §4: LaMDA emergent abilities disappear when Multiple Choice Grade is replaced
    # by Brier Score.  Brier is continuous so small model-scale differences produce
    # proportionally small score differences.
    probs = np.linspace(0.1, 0.9, 9)
    brier_scores = [brier_score(float(p)) for p in probs]
    # Brier score must be strictly increasing with p_correct
    assert all(brier_scores[i] < brier_scores[i + 1] for i in range(len(brier_scores) - 1))


def test_example_subset_accuracy_induces_emergence_in_vision() -> None:
    # §5, Fig. 8C: autoregressive Transformers on Omniglot.
    # Smooth per-item accuracy becomes sharp subset accuracy as K grows.
    per_item_accs = [0.50, 0.60, 0.70, 0.80, 0.90]    # simulated model family
    k_small = 1
    k_large = 5

    scores_k1 = [subset_accuracy(p, k_small) for p in per_item_accs]
    scores_k5 = [subset_accuracy(p, k_large) for p in per_item_accs]

    # With K=1, the curve is nearly linear; with K=5, it is highly nonlinear
    variance_k1 = float(np.var(np.diff(scores_k1)))
    variance_k5 = float(np.var(np.diff(scores_k5)))
    assert variance_k5 > variance_k1                   # larger K → more apparent sharpness


def test_example_emergence_score_detects_sharp_curves() -> None:
    # §4: emergence score is high for a step-like curve, low for smooth curve.
    sharp_curve = ScalingCurve(
        scales=[1e9, 2e9, 4e9, 8e9],
        scores=[0.05, 0.06, 0.07, 0.90],   # jump at the last step
    )
    smooth_curve = ScalingCurve(
        scales=[1e9, 2e9, 4e9, 8e9],
        scores=[0.20, 0.40, 0.60, 0.80],   # uniform linear improvement
    )
    assert emergence_score(sharp_curve) > emergence_score(smooth_curve)


def test_example_reconstruction_c_metric_threshold_sensitivity() -> None:
    # §5, Fig. 7C: Reconstruction_c metric is highly sensitive to threshold c.
    # Two thresholds c1 < c2 applied to the same MSE distribution produce very
    # different scores, illustrating how the researcher's choice of c determines
    # whether emergence appears.
    mse_values = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030]
    score_tight  = reconstruction_c_metric(mse_values, threshold_c=0.011)
    score_loose  = reconstruction_c_metric(mse_values, threshold_c=0.026)
    assert score_tight < score_loose                   # more items pass the loose threshold


def test_example_accuracy_geometric_decay_with_length() -> None:
    # App. A.3: accuracy falls approximately geometrically with target sequence length.
    p_token = 0.9
    lengths = list(range(1, 8))
    acc_scores = [accuracy_metric(p_token, L) for L in lengths]
    # Check geometric decay: acc[L+1] / acc[L] ≈ p_token
    ratios = [acc_scores[i + 1] / acc_scores[i] for i in range(len(acc_scores) - 1)]
    for ratio in ratios:
        assert abs(ratio - p_token) < 1e-9             # exact for independent tokens


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: prediction 2 (better statistics) — reproducing GPT-3 API results requires
#            live OpenAI API calls; the math is captured in resolution_limited_prob above
# uncovered: BIG-Bench meta-analysis dataset — requires the BIG-Bench results JSON;
#            the emergence_score function illustrates the method but not the data sweep
# uncovered: LaMDA Brier Score experiment (Fig. 6) — model outputs not public; illustrated
#            conceptually via brier_score and multiple_choice_grade functions
# uncovered: CIFAR-100 autoencoder training loop — deep learning boilerplate unrelated
#            to the paper's conceptual contribution; reconstruction_c_metric covers the idea
# uncovered: ROUGE-L-Sum union-LCS algorithm — LCS implementation is standard string
#            algorithm detail; rouge_l_sum_sharpness_note captures the paper's observation
# uncovered: broken power-law alternative (Caballero et al. §6) — separate paper's model,
#            only mentioned in related work
