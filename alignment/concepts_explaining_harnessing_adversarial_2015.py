"""
Goodfellow, Shlens & Szegedy (2015) — "Explaining and Harnessing Adversarial Examples"
ICLR 2015. Google Inc., Mountain View, CA.

NOTE: Learning artifact. Illustrates the paper's core contributions through typed,
annotated Python. Not a production implementation. Run with pytest or directly.

Key contributions:
1. Linear hypothesis — adversarial examples arise from linearity in high-dim spaces,
   not from nonlinearity or overfitting.
2. Fast Gradient Sign Method (FGSM) — a cheap, closed-form adversarial attack:
   x_adv = x + eps * sign(grad_x J(theta, x, y))
3. Adversarial training as regularization — mixing clean and FGSM examples during
   training reduces test error beyond dropout alone.
4. Cross-model transferability explained — models trained on the same task learn
   similar linear structure, so adversarial directions transfer.
5. RBF networks as a contrast — locally confident, globally uncertain; naturally
   resistant to adversarial examples but poor at generalization.
"""
# fmt: off
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, NamedTuple, Sequence


# ── Core data structures ──────────────────────────────────────────────────────

@dataclass
class LinearClassifier:
    """Minimal linear model: f(x) = w^T x + b."""
    weights: list[float]  # shape (n_features,)
    bias: float = 0.0

    @property
    def n_features(self) -> int:
        return len(self.weights)

    def activate(self, x: list[float]) -> float:
        return sum(wi * xi for wi, xi in zip(self.weights, x)) + self.bias


@dataclass
class FGSMAttack:
    """Fast Gradient Sign Method attack parameters."""
    epsilon: float          # max-norm budget for the perturbation
    grad: list[float]       # gradient of loss w.r.t. input, shape (n,)

    def perturbation(self) -> list[float]:
        """eta = eps * sign(grad_x J)"""
        return [self.epsilon * _sign(g) for g in self.grad]

    def perturb(self, x: list[float]) -> list[float]:
        eta = self.perturbation()
        return [xi + ei for xi, ei in zip(x, eta)]


class TransferResult(NamedTuple):
    """Transferability experiment: how often does model_b agree with model_a's error?"""
    model_a_label: str
    model_b_label: str
    agreement_rate: float   # fraction of model_a errors reproduced by model_b


@dataclass
class AdversarialTrainingConfig:
    """Configuration for mixed adversarial + clean training (Section 5 of paper)."""
    alpha: float = 0.5      # weight on clean loss; (1-alpha) on adversarial loss
    epsilon: float = 0.25   # FGSM budget used during training


@dataclass
class ExperimentResult:
    """Holds accuracy numbers from the paper's MNIST experiments."""
    model_name: str
    clean_error_rate: float          # error on clean test examples
    adversarial_error_rate: float    # error on FGSM adversarial examples
    avg_confidence_on_errors: float  # model confidence when wrong (adversarial)
    notes: list[str] = field(default_factory=list)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sign(x: float) -> float:
    if x > 0:
        return 1.0
    if x < 0:
        return -1.0
    return 0.0


def _dot(a: list[float], b: list[float]) -> float:
    return sum(ai * bi for ai, bi in zip(a, b))


def _linf_norm(v: list[float]) -> float:
    return max(abs(x) for x in v)


def _l1_norm(v: list[float]) -> float:
    return sum(abs(x) for x in v)


# ── 1. Linear hypothesis: activation shift grows with dimensionality ──────────

def activation_shift(
    weights: list[float],
    epsilon: float,
) -> float:
    """
    Theorem (Section 3): for a linear model w^T x, perturbing x by
    eta = eps * sign(w) maximises the activation increase subject to ||eta||_inf <= eps.
    The resulting shift is eps * ||w||_1, which grows linearly with dimension n.

    Key insight: even though each individual perturbation is bounded by eps,
    the cumulative effect across n dimensions is eps * sum(|w_i|).
    """
    return epsilon * _l1_norm(weights)


def test_example_linear_hypothesis_scales_with_dimension() -> None:
    """
    Demonstrates that a classifier's vulnerability scales linearly with dimension.
    A perturbation of per-feature magnitude eps causes an activation change of
    eps * n * avg_weight_magnitude — growing with n even as eps stays fixed.
    """
    epsilon = 1.0 / 255  # one 8-bit step: imperceptible

    # Small dimensional problem
    weights_low_dim = [0.1] * 10
    shift_low = activation_shift(weights_low_dim, epsilon)

    # High dimensional problem (same per-feature magnitude)
    weights_high_dim = [0.1] * 1000
    shift_high = activation_shift(weights_high_dim, epsilon)

    assert shift_high >= 100 * shift_low, (
        "Activation shift must grow ~linearly with dimensionality"
    )

    # Sanity check: the perturbation norm stays bounded
    eta_low  = [epsilon * _sign(w) for w in weights_low_dim]
    eta_high = [epsilon * _sign(w) for w in weights_high_dim]
    assert _linf_norm(eta_low)  <= epsilon + 1e-9
    assert _linf_norm(eta_high) <= epsilon + 1e-9


def test_example_fgsm_is_optimal_perturbation_for_linear_model() -> None:
    """
    For a linear model f(x) = w^T x, FGSM with eta = eps * sign(w) is the
    exact maximiser of w^T eta subject to ||eta||_inf <= eps.
    No other direction can cause a larger activation increase.
    """
    import random
    random.seed(42)
    n = 50
    weights = [random.gauss(0, 1) for _ in range(n)]
    epsilon = 0.25

    # FGSM perturbation
    eta_fgsm = [epsilon * _sign(w) for w in weights]
    shift_fgsm = _dot(weights, eta_fgsm)

    # Compare with a random perturbation of the same max-norm
    eta_random = [epsilon * _sign(random.gauss(0, 1)) for _ in range(n)]
    shift_random = _dot(weights, eta_random)

    assert shift_fgsm >= shift_random, (
        "FGSM must be at least as effective as a random same-norm perturbation"
    )
    assert math.isclose(shift_fgsm, epsilon * _l1_norm(weights), rel_tol=1e-9)


# ── 2. FGSM attack construction ───────────────────────────────────────────────

def fgsm_perturb(
    x: list[float],
    loss_gradient: list[float],
    epsilon: float,
) -> list[float]:
    """
    x_adv = x + eps * sign(grad_x J(theta, x, y))

    In practice, loss_gradient is computed via backpropagation once.
    Cost: O(n) after gradient is available — much cheaper than L-BFGS.
    """
    attack = FGSMAttack(epsilon=epsilon, grad=loss_gradient)
    return attack.perturb(x)


def test_example_fgsm_perturbation_respects_linf_budget() -> None:
    """
    The FGSM perturbation satisfies ||eta||_inf <= eps by construction,
    since each component is exactly +eps or -eps (or 0 for zero gradient).
    """
    epsilon = 0.25
    # Simulate gradient of loss w.r.t. a flat 28x28 MNIST image
    import random
    random.seed(0)
    grad = [random.gauss(0, 1) for _ in range(784)]
    x    = [random.random() for _ in range(784)]

    x_adv = fgsm_perturb(x, grad, epsilon)
    eta   = [xa - xi for xa, xi in zip(x_adv, x)]

    assert _linf_norm(eta) <= epsilon + 1e-9
    # Each component of eta is exactly ±epsilon (or 0 if gradient is 0)
    for e, g in zip(eta, grad):
        if g != 0.0:
            assert math.isclose(abs(e), epsilon, rel_tol=1e-9)


# ── 3. Adversarial training objective ─────────────────────────────────────────

def adversarial_objective(
    clean_loss: float,
    adversarial_loss: float,
    alpha: float = 0.5,
) -> float:
    """
    J_tilde = alpha * J(theta, x, y) + (1-alpha) * J(theta, x + eps*sign(grad), y)

    alpha=0.5 used in the paper (not tuned; initial guess worked well enough).
    The supply of adversarial examples is refreshed each step, so the model
    trains against its current vulnerability rather than a fixed attack corpus.
    """
    return alpha * clean_loss + (1.0 - alpha) * adversarial_loss


def test_example_adversarial_objective_interpolates_losses() -> None:
    """
    The adversarial objective is a convex combination of clean and adversarial loss.
    At alpha=1.0 it reduces to standard training; at alpha=0.0 to pure adversarial training.
    """
    cfg = AdversarialTrainingConfig(alpha=0.5, epsilon=0.25)
    clean_loss = 0.4
    adv_loss   = 1.2

    obj = adversarial_objective(clean_loss, adv_loss, alpha=cfg.alpha)
    assert math.isclose(obj, 0.5 * clean_loss + 0.5 * adv_loss, rel_tol=1e-9)

    # Degenerate case: clean only
    assert math.isclose(adversarial_objective(0.4, 1.2, alpha=1.0), 0.4)
    # Degenerate case: adversarial only
    assert math.isclose(adversarial_objective(0.4, 1.2, alpha=0.0), 1.2)


# ── 4. Cross-model transferability of adversarial examples ────────────────────

def transferability_hypothesis(
    model_a_weights: list[float],
    model_b_weights: list[float],
    epsilon: float,
) -> dict[str, float]:
    """
    The paper explains cross-model transfer via a shared linear structure:
    different models trained on the same task learn similar weight directions,
    so the FGSM direction computed for model A also increases model B's loss.

    This function measures the alignment between the two models' FGSM directions.
    Perfect alignment (cosine=1) means 100% transfer; zero means no transfer.
    """
    sign_a = [_sign(w) for w in model_a_weights]
    sign_b = [_sign(w) for w in model_b_weights]

    dot_ab   = _dot(sign_a, sign_b)
    norm_a   = math.sqrt(_dot(sign_a, sign_a))
    norm_b   = math.sqrt(_dot(sign_b, sign_b))
    cosine   = dot_ab / (norm_a * norm_b + 1e-12)

    # Fraction of features where both models assign the same sign
    agreement = sum(1 for sa, sb in zip(sign_a, sign_b) if sa == sb) / len(sign_a)

    return {"cosine_alignment": cosine, "feature_agreement": agreement}


def test_example_transfer_high_for_similar_models() -> None:
    """
    Two models trained on the same linear task recover similar weights,
    so adversarial examples transfer with high cosine alignment.
    """
    import random
    random.seed(7)

    # Ground-truth weight direction (unknown to the models, but both approximate it)
    true_direction = [random.gauss(0, 1) for _ in range(100)]

    # Model A approximates true direction with small noise
    weights_a = [w + random.gauss(0, 0.05) for w in true_direction]
    # Model B also approximates true direction with independent small noise
    weights_b = [w + random.gauss(0, 0.05) for w in true_direction]

    # Unrelated model: random weights
    weights_rand = [random.gauss(0, 1) for _ in range(100)]

    result_similar = transferability_hypothesis(weights_a, weights_b, epsilon=0.25)
    result_diff    = transferability_hypothesis(weights_a, weights_rand, epsilon=0.25)

    assert result_similar["cosine_alignment"] > result_diff["cosine_alignment"], (
        "Similar models should have higher FGSM direction alignment than unrelated models"
    )
    assert result_similar["feature_agreement"] > 0.8, (
        "Models trained on the same task should agree on >80% of sign directions"
    )


# ── 5. RBF networks: locally confident, globally uncertain ────────────────────

def rbf_response(x: list[float], mu: list[float], beta: float) -> float:
    """
    p(y=1 | x) = exp(-beta * ||x - mu||^2)

    RBF units are only confident near their centre mu.
    Far from mu, the response decays to 0 — no overconfident wrong prediction.
    This makes RBF networks naturally resistant to adversarial examples
    (error rate high but *confidence* stays low when fooled).
    """
    sq_dist = sum((xi - mi) ** 2 for xi, mi in zip(x, mu))
    return math.exp(-beta * sq_dist)


def test_example_rbf_confidence_decays_away_from_centre() -> None:
    """
    An RBF unit is highly confident near mu but uncertain far from it,
    which is the source of its adversarial robustness.
    A linear unit, by contrast, responds with equal (or growing) confidence
    in all directions — including adversarial ones.
    """
    n   = 10
    mu  = [0.0] * n
    beta = 1.0

    # Point very close to mu
    near = [0.01] * n
    # Point far from mu (simulates an adversarial or rubbish input)
    far  = [3.0] * n

    conf_near = rbf_response(near, mu, beta)
    conf_far  = rbf_response(far,  mu, beta)

    assert conf_near > 0.9,   "RBF should be confident near its centre"
    assert conf_far  < 0.01,  "RBF should be uncertain far from its centre"
    assert conf_near > conf_far


# ── 6. Adversarial training vs. L1 weight decay ───────────────────────────────

def l1_regularized_logistic_loss_approx(
    activation: float,
    l1_penalty: float,
    epsilon: float,
) -> float:
    """
    Adversarial training for logistic regression minimises:
        E[ zeta(y * (eps * ||w||_1 - w^T x - b)) ]

    This resembles L1 regularisation but with a key difference:
    the L1 penalty is *subtracted from the model activation* rather than
    added to the cost.  When predictions are confident, zeta saturates and the
    adversarial penalty effectively disappears — the model is not penalised for
    being confident.  L1 weight decay never deactivates, making it more
    conservative (pessimistic) than adversarial training.
    """
    # zeta(z) = log(1 + exp(z)) — softplus
    adv_activation = epsilon * l1_penalty - activation
    return math.log(1.0 + math.exp(adv_activation))


def test_example_adversarial_training_vs_l1_weight_decay() -> None:
    """
    At high confidence (large activation), adversarial training incurs near-zero
    additional penalty because zeta saturates, while L1 weight decay keeps
    penalising.  This is the "more pessimistic" characterisation from Section 4.
    """
    # Simulated: ||w||_1 = 5, eps = 0.25, so adversarial contribution = 1.25
    l1_norm_w = 5.0
    epsilon   = 0.25

    # Low-confidence regime: activation ~ 0
    loss_low_conf  = l1_regularized_logistic_loss_approx(0.0,  l1_norm_w, epsilon)
    # High-confidence regime: activation >> adversarial correction
    loss_high_conf = l1_regularized_logistic_loss_approx(10.0, l1_norm_w, epsilon)

    assert loss_high_conf < loss_low_conf, (
        "At high confidence the adversarial penalty should saturate and decrease"
    )
    # Contrast: L1 weight decay is proportional to ||w||_1 regardless of confidence
    l1_cost_always = epsilon * l1_norm_w
    assert l1_cost_always > loss_high_conf, (
        "L1 weight decay does not deactivate at high confidence; adversarial training does"
    )


# ── 7. Paper result summary ───────────────────────────────────────────────────

PAPER_RESULTS: list[ExperimentResult] = [
    ExperimentResult(
        model_name="Softmax regression (MNIST)",
        clean_error_rate=0.016,
        adversarial_error_rate=0.999,
        avg_confidence_on_errors=0.793,
        notes=["eps=0.25", "FGSM attack"],
    ),
    ExperimentResult(
        model_name="Maxout network (MNIST, naive)",
        clean_error_rate=0.0094,
        adversarial_error_rate=0.894,
        avg_confidence_on_errors=0.976,
        notes=["eps=0.25", "FGSM attack"],
    ),
    ExperimentResult(
        model_name="Maxout network (MNIST, adversarially trained)",
        clean_error_rate=0.0084,
        adversarial_error_rate=0.179,
        avg_confidence_on_errors=0.814,
        notes=["eps=0.25", "FGSM adversarial training", "also +dropout"],
    ),
    ExperimentResult(
        model_name="Maxout network (MNIST, large + adv. training, best of 5)",
        clean_error_rate=0.0077,
        adversarial_error_rate=None,   # type: ignore[arg-type]  # not reported separately
        avg_confidence_on_errors=0.814,
        notes=["1600 units/layer", "early stopping on adversarial validation error"],
    ),
    ExperimentResult(
        model_name="RBF network (MNIST)",
        clean_error_rate=None,         # type: ignore[arg-type]  # not reported
        adversarial_error_rate=0.554,
        avg_confidence_on_errors=0.012,
        notes=["eps=0.25", "high error but low confidence — naturally robust"],
    ),
    ExperimentResult(
        model_name="MP-DBM generative model (MNIST)",
        clean_error_rate=0.0088,
        adversarial_error_rate=0.975,
        avg_confidence_on_errors=None,  # type: ignore[arg-type]
        notes=["eps=0.25", "generative training does NOT confer robustness"],
    ),
]


def test_example_adversarial_training_improves_robustness() -> None:
    """
    Adversarial training cuts MNIST adversarial error from 89.4% to 17.9%,
    while also slightly improving clean accuracy (0.94% -> 0.84%).
    """
    naive   = next(r for r in PAPER_RESULTS if "naive" in r.model_name)
    trained = next(r for r in PAPER_RESULTS if "adversarially trained" in r.model_name)

    assert trained.adversarial_error_rate < naive.adversarial_error_rate, (
        "Adversarial training must reduce adversarial error rate"
    )
    assert trained.clean_error_rate < naive.clean_error_rate, (
        "Adversarial training also slightly improves clean accuracy in this experiment"
    )


def test_example_generative_training_does_not_confer_robustness() -> None:
    """
    The MP-DBM (a generative model) achieves 97.5% adversarial error —
    comparable to shallow linear models.  Being generative is not sufficient
    to resist adversarial perturbations.
    """
    dbm = next(r for r in PAPER_RESULTS if "DBM" in r.model_name)
    assert dbm.adversarial_error_rate > 0.90, (
        "Generative model (MP-DBM) must be highly vulnerable to FGSM"
    )


# ── Uncovered ──────────────────────────────────────────────────────────────────
# - Actual neural network forward/backward pass — stdlib only; no autograd.
# - GoogLeNet ImageNet panda→gibbon demo (requires model weights & images).
# - Rubbish class fooling image generation (Appendix) — gradient ascent on noise.
# - Ensemble adversarial robustness experiments (91.1% error on ensemble of 12).
# - Convolutional maxout results on CIFAR-10 (eps=0.1, 87.15% error).
# - Hidden-layer perturbation experiments and rotational perturbations.
# - Deep RBF networks and quadratic unit exploration (inconclusive in paper).
# - L-BFGS adversarial example generation from Szegedy et al. (2014) — baseline.
# - Early stopping on adversarial validation set (training procedure detail).
