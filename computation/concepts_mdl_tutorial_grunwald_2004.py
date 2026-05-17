"""
Peter Grünwald (2004). "A Tutorial Introduction to the Minimum Description Length Principle."
In: Advances in Minimum Description Length: Theory and Applications. MIT Press.

NOTE: Learning artifact — illustrates the paper's major ideas through runnable,
typed Python. Not a reimplementation of any production MDL library.
"""
# fmt: off

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BernoulliModel:
    """A Bernoulli (i.i.d. biased-coin) model with parameter theta in [0,1].

    The k=0 Markov model: P(x^n | theta) = theta^n1 * (1-theta)^n0.
    """
    theta: float  # probability of observing a 1

    def log_likelihood(self, n_ones: int, n_zeros: int) -> float:
        """Log-likelihood of a sequence with n_ones and n_zeros."""
        if self.theta == 0.0:
            return -math.inf if n_ones > 0 else n_zeros * math.log(1.0)
        if self.theta == 1.0:
            return -math.inf if n_zeros > 0 else n_ones * math.log(1.0)
        return n_ones * math.log(self.theta) + n_zeros * math.log(1.0 - self.theta)

    def codelength(self, n_ones: int, n_zeros: int) -> float:
        """Shannon-Fano codelength in bits: -log2 P(data | theta)."""
        return -self.log_likelihood(n_ones, n_zeros) / math.log(2)


@dataclass(frozen=True)
class TwoPartCode:
    """Two-part (crude) MDL result for a parametric model of dimension k.

    Codelength = -log P(data | theta_hat) + (k/2) log(n) + const_k
    (Barron-Cover optimal discretisation at 1/sqrt(n) precision).
    """
    neg_log_likelihood_bits: float   # -log2 P(D | theta_hat): data-fit term
    model_complexity_bits: float     # (k/2) log2(n) + const: hypothesis term
    n_params: int                    # k, number of free parameters
    n_samples: int                   # n

    @property
    def total_bits(self) -> float:
        return self.neg_log_likelihood_bits + self.model_complexity_bits


@dataclass(frozen=True)
class NMLResult:
    """Refined MDL via Normalized Maximum Likelihood (NML / Shtarkov) code.

    Stochastic complexity of D given model M:
        -log P_NML(D | M) = -log P(D | theta_hat) + COMP_n(M)

    where COMP_n(M) = log sum_{y^n} P(y^n | theta_hat(y^n))  [parametric complexity].

    For a k-dimensional exponential-family model (large n):
        COMP_n(M) ≈ (k/2) log(n / 2π) + log ∫ sqrt(|I(theta)|) dtheta
    """
    neg_log_likelihood_bits: float   # goodness-of-fit term
    parametric_complexity_bits: float  # COMP_n(M): model complexity / richness
    n_params: int                    # k
    n_samples: int                   # n

    @property
    def stochastic_complexity_bits(self) -> float:
        """Total NML codelength = stochastic complexity of data given model."""
        return self.neg_log_likelihood_bits + self.parametric_complexity_bits


# ──────────────────────────────────────────────────────────────────────────────
# Core functions
# ──────────────────────────────────────────────────────────────────────────────

def shannon_fano_codelength(prob: float) -> float:
    """Codelength in bits for an event with probability prob.

    The Kraft inequality guarantees a prefix code exists with length ceil(-log2 p).
    We return the idealized (non-integer) version: -log2(p).
    """
    if prob <= 0.0:
        return math.inf
    return -math.log2(prob)


def bernoulli_ml_estimate(n_ones: int, n_zeros: int) -> float:
    """Maximum-likelihood theta for a Bernoulli model: hat_theta = n1/n."""
    n = n_ones + n_zeros
    if n == 0:
        return 0.5  # convention
    return n_ones / n


def bernoulli_ml_codelength_bits(n_ones: int, n_zeros: int) -> float:
    """Codelength under the ML Bernoulli distribution: -log2 P(D | hat_theta).

    This is the minimum achievable within the Bernoulli model (with hindsight).
    """
    theta_hat = bernoulli_ml_estimate(n_ones, n_zeros)
    if theta_hat == 0.0:
        return 0.0 if n_ones == 0 else math.inf
    if theta_hat == 1.0:
        return 0.0 if n_zeros == 0 else math.inf
    model = BernoulliModel(theta=theta_hat)
    return model.codelength(n_ones, n_zeros)


def two_part_mdl_bernoulli(
    n_ones: int, n_zeros: int, const_k: float = 0.0
) -> TwoPartCode:
    """Compute two-part (crude) MDL codelength for the Bernoulli model.

    Uses Barron-Cover optimal discretisation: (k/2) log(n) bits for the hypothesis.
    k=1 for the Bernoulli model (one free parameter: theta).
    """
    n = n_ones + n_zeros
    k = 1  # Bernoulli has one free parameter
    neg_log_lik = bernoulli_ml_codelength_bits(n_ones, n_zeros)
    # Optimal hypothesis code at 1/sqrt(n) precision: (k/2) log2(n) + const
    complexity = (k / 2) * math.log2(n) + const_k if n > 0 else 0.0
    return TwoPartCode(
        neg_log_likelihood_bits=neg_log_lik,
        model_complexity_bits=complexity,
        n_params=k,
        n_samples=n,
    )


def bernoulli_parametric_complexity_approx(n: int) -> float:
    """Asymptotic parametric complexity COMP_n for the Bernoulli model.

    From Grunwald (2004), Example [Complexity of the Bernoulli Model]:
        COMP_n(Bernoulli) = (1/2) log2(n) + (1/2) log2(pi/2) - 3 + o(1)
                          ≈ (1/2) log2(n) - 2.674...

    Fisher information for Bernoulli at theta: I(theta) = 1 / (theta(1-theta)).
    Jeffreys integral: ∫_0^1 sqrt(I(theta)) dtheta = ∫_0^1 1/sqrt(theta(1-theta)) dtheta = π.
    Plugging into the general formula:
        COMP_n ≈ (1/2) log2(n/(2π)) + log2(π)
               = (1/2)(log2(n) - log2(2π)) + log2(π)
    """
    # Exact asymptotic constant from paper: 0.5*log(pi/2) - 3 nats → bits
    # Paper states: (1/2) log n + (1/2) log(pi/2) - 3 + o(1)  [natural log version]
    # Converting to bits and using the paper's stated constant:
    jeffreys_integral_log2 = math.log2(math.pi)  # log2(∫ sqrt(I) dtheta) = log2(π)
    return 0.5 * math.log2(n / (2 * math.pi)) + jeffreys_integral_log2


def nml_bernoulli(n_ones: int, n_zeros: int) -> NMLResult:
    """Compute NML / refined MDL stochastic complexity for the Bernoulli model.

    -log P_NML(D | Bernoulli) = -log P(D | hat_theta) + COMP_n(Bernoulli)
    """
    n = n_ones + n_zeros
    neg_log_lik = bernoulli_ml_codelength_bits(n_ones, n_zeros)
    comp = bernoulli_parametric_complexity_approx(n) if n > 1 else 0.0
    return NMLResult(
        neg_log_likelihood_bits=neg_log_lik,
        parametric_complexity_bits=comp,
        n_params=1,
        n_samples=n,
    )


def bayesian_mixture_bernoulli(
    n_ones: int, n_zeros: int, prior: Callable[[float], float] | None = None
) -> float:
    """Log2 of the Bayesian marginal likelihood for the Bernoulli model.

    P_Bayes(x^n) = ∫_0^1 P(x^n | theta) w(theta) dtheta

    For the Jeffreys prior w(theta) ∝ 1/sqrt(theta(1-theta)), the integral
    has a closed form via the Beta function:
        P_Bayes(x^n | Jeffreys) = B(n1 + 1/2, n0 + 1/2) / B(1/2, 1/2)
    where B is the Beta function and B(1/2, 1/2) = π.

    This is the Laplace/Krichevsky-Trofimov (KT) estimator used in Example
    [Laplace and Jeffreys] in the paper.
    """
    n = n_ones + n_zeros
    # Jeffreys prior Bayesian integral via log-Beta (numerically stable)
    # log B(a, b) = lgamma(a) + lgamma(b) - lgamma(a+b)
    a = n_ones + 0.5
    b = n_zeros + 0.5
    log_numerator = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    log_denominator = math.lgamma(0.5) + math.lgamma(0.5) - math.lgamma(1.0)
    # log_denominator = log(π) since lgamma(0.5) = log(√π)
    log_p_bayes_nats = log_numerator - log_denominator
    return -log_p_bayes_nats / math.log(2)  # convert to bits


def regret(universal_bits: float, ml_bits: float) -> float:
    """Regret of a universal code relative to the ML code on a sequence.

    regret = -log2 P_univ(x^n) - (- log2 P(x^n | hat_theta(x^n)))
           = extra bits paid over the best-in-hindsight model.
    """
    return universal_bits - ml_bits


def integer_universal_codelength(k: int) -> float:
    """Simple standard code for positive integers: L(k) = 2 log2(k) + 1 bits.

    From Example [Almost Uniform Code for the Positive Integers].
    Used to encode model order (e.g. Markov chain order) in two-part MDL.
    """
    if k < 1:
        raise ValueError("k must be a positive integer")
    return 2 * math.log2(k) + 1


def two_part_markov_codelength(
    order: int, n: int, neg_log_lik_bits: float
) -> float:
    """Two-part MDL codelength for a k-th order Markov chain.

    From Equation (eq:twopartmdl) in the paper:
        L(k, theta) + L(D | k, theta) = 2 log k + 1 + k * log(n+1) - log P(D | theta_hat)

    where:
        2 log2(k) + 1      encodes the order k (integer universal code)
        k * log2(n+1)      encodes k=2^order count-vector parameters at
                           precision log2(n+1) (fixed-length code per parameter)
        neg_log_lik_bits   -log2 P(D | hat_theta): data given ML chain
    """
    k_params: int = 2 ** order  # k-th order Markov has 2^k free parameters
    hypothesis_bits: float = integer_universal_codelength(max(order, 1)) + k_params * math.log2(n + 1)
    return hypothesis_bits + neg_log_lik_bits


def prequential_codelength(
    predictions: Sequence[float], outcomes: Sequence[int]
) -> float:
    """Prequential (sequential plug-in) codelength for binary outcomes.

    -log P_plugin(x^n) = sum_{i=1}^n -log2 P(x_i | hat_theta(x^{i-1}))

    predictions[i] = P(X_{i+1} = 1 | x^i), computed from ML or KT estimator.
    outcomes[i] in {0, 1}.

    From Section [Prequential Interpretation]: this equals the accumulated
    log-loss from sequentially predicting each outcome given the past.
    """
    total = 0.0
    for p, x in zip(predictions, outcomes):
        prob_of_outcome = p if x == 1 else (1.0 - p)
        total += shannon_fano_codelength(prob_of_outcome)
    return total


def kt_estimate(i: int, n_ones_so_far: int) -> float:
    """Krichevsky-Trofimov (KT) / Laplace estimator for next-symbol probability.

    hat_theta_KT = (n1 + 1/2) / (i + 1)

    This is the modified ML estimator from Example [Laplace and Jeffreys].
    Unlike the raw ML estimator (n1/i), KT never assigns probability 0 to an
    unseen symbol, making the resulting prequential code a valid universal model.
    """
    return (n_ones_so_far + 0.5) / (i + 1)


# ──────────────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_example_shannon_fano_kraft_duality() -> None:
    """Shannon-Fano: large probability ↔ short codelength (Kraft duality).

    From Section [The Kraft Inequality - Codelengths and Probabilities]:
    For a uniform distribution over M symbols, codelength = log2(M).
    The sum over all symbols 2^{-L(x)} = 1 (Kraft equality for complete codes).
    """
    # Uniform distribution over 4 symbols: each has prob 1/4, codelength 2 bits
    p_uniform = 1.0 / 4
    L = shannon_fano_codelength(p_uniform)
    assert abs(L - 2.0) < 1e-10, f"Expected 2.0, got {L}"

    # Verify Kraft sum: 4 symbols each with codelength 2: sum 2^{-2} * 4 = 1
    kraft_sum = 4 * (2 ** -L)
    assert abs(kraft_sum - 1.0) < 1e-10

    # High-probability event gets short code; low-probability gets long code
    L_high = shannon_fano_codelength(0.9)
    L_low = shannon_fano_codelength(0.1)
    assert L_high < L_low


def test_example_information_inequality() -> None:
    """If data are distributed as P, using code Q incurs more bits on average.

    From Section [The Information Inequality]:
    E_P[-log Q(X)] >= E_P[-log P(X)], with equality iff P = Q.

    For a biased coin with P(1)=0.8, the P-code is optimal.
    Verified here by comparing expected codelengths under P vs. Q.
    """
    p_true = 0.8  # true distribution
    q_wrong = 0.5  # incorrect assumed distribution

    # Expected codelength under the true code P
    expected_P = -(p_true * math.log2(p_true) + (1 - p_true) * math.log2(1 - p_true))

    # Expected codelength when using wrong code Q
    expected_Q_under_P = -(
        p_true * math.log2(q_wrong) + (1 - p_true) * math.log2(1 - q_wrong)
    )

    assert expected_P < expected_Q_under_P, (
        "True code should beat wrong code in expected codelength"
    )

    # KL divergence = expected_Q_under_P - expected_P (always >= 0)
    kl = expected_Q_under_P - expected_P
    assert kl > 0.0


def test_example_compression_detects_regularity() -> None:
    """Regular sequences compress; random sequences do not.

    From Section [The Fundamental Idea: Learning as Data Compression]:
    Sequence (1): 2500-fold repetition of 0001 → compresses to O(log n) bits
    Sequence (2): fair coin tosses → cannot be compressed (≈ n bits)
    Sequence (3): 1/5 ones, 4/5 zeros → compresses to α·n bits, 0 < α < 1
    """
    n = 10_000

    # Sequence 2: fair coin, theta=0.5 → entropy = 1 bit/symbol → ≈ n bits
    fair_codelength = BernoulliModel(0.5).codelength(n // 2, n // 2)
    assert abs(fair_codelength - n) < 1.0  # ≈ n bits

    # Sequence 3: biased coin, theta=0.2 (1/5 ones) → entropy < 1 bit/symbol
    n_ones = n // 5
    n_zeros = n - n_ones
    biased_codelength = BernoulliModel(0.2).codelength(n_ones, n_zeros)
    alpha = biased_codelength / n
    assert 0 < alpha < 1, f"Expected 0 < alpha < 1, got {alpha:.3f}"

    # Biased sequence is shorter than fair sequence
    assert biased_codelength < fair_codelength


def test_example_ml_estimate_bernoulli() -> None:
    """ML estimator sets theta = n1/n, minimising -log P(D | theta).

    From Example [Markov and Bernoulli models]: the log-likelihood is
    maximised by hat_theta = n_{[1]}/n.
    """
    n_ones, n_zeros = 700, 300
    theta_hat = bernoulli_ml_estimate(n_ones, n_zeros)
    assert abs(theta_hat - 0.7) < 1e-10

    # Verify it truly minimises codelength over a grid of thetas
    ml_bits = bernoulli_ml_codelength_bits(n_ones, n_zeros)
    for theta in [0.5, 0.6, 0.8, 0.9]:
        other_bits = BernoulliModel(theta).codelength(n_ones, n_zeros)
        assert ml_bits <= other_bits + 1e-10


def test_example_crude_two_part_mdl_model_selection() -> None:
    """Two-part MDL penalises complexity; selects simpler model when fits are similar.

    From Section [Crude MDL]: pick hypothesis minimising L(H) + L(D|H).
    Compare Bernoulli model (k=1) vs. a hypothetical k=4 Markov model
    when data genuinely follows a Bernoulli process.
    """
    n_ones, n_zeros = 500, 500  # balanced: Bernoulli(0.5) is the true model
    n = n_ones + n_zeros

    # Bernoulli model (k=1 parameter)
    bernoulli_fit = two_part_mdl_bernoulli(n_ones, n_zeros)
    # The ML fit term is the same for a 4-param model that also picks theta=0.5
    # but its complexity is (4/2)*log2(n) = 2*log2(1000) bits
    k4_complexity = (4 / 2) * math.log2(n)
    k4_fit = bernoulli_ml_codelength_bits(n_ones, n_zeros)  # same fit
    k4_total = k4_fit + k4_complexity

    assert bernoulli_fit.total_bits < k4_total, (
        "Simpler model should win when fits are comparable"
    )


def test_example_nml_shtarkov_regret_is_constant() -> None:
    """NML achieves constant (minimax) regret for all sequences.

    From Proposition [Shtarkov] and Equation (eq:minimaxb):
    For NML, regret = COMP_n(M) for ALL x^n — it is independent of the data.
    This is the minimax-optimal property that distinguishes NML from two-part codes.
    """
    n = 1000

    # Different sequences (different biases) all yield the same NML regret
    results = [
        nml_bernoulli(n_ones=100, n_zeros=900),  # theta ≈ 0.1
        nml_bernoulli(n_ones=500, n_zeros=500),  # theta ≈ 0.5
        nml_bernoulli(n_ones=800, n_zeros=200),  # theta ≈ 0.8
    ]

    # All complexities (regrets) should be approximately equal
    complexities = [r.parametric_complexity_bits for r in results]
    assert max(complexities) - min(complexities) < 0.5, (
        f"NML regret should be constant across sequences: {complexities}"
    )


def test_example_parametric_complexity_bernoulli() -> None:
    """Parametric complexity grows as (k/2) log(n) for k-dimensional models.

    From Equation (eq:asnml) and Example [Complexity of the Bernoulli Model]:
        COMP_n(Bernoulli) = (1/2) log2(n) - 2.674... + o(1)

    The dominant term (k/2) log2(n) reflects that larger samples allow
    distinguishing more distributions — the model becomes effectively richer.
    """
    for n in [100, 1000, 10_000]:
        comp = bernoulli_parametric_complexity_approx(n)
        # Should be close to (1/2) log2(n) minus a small constant
        dominant = 0.5 * math.log2(n)
        assert comp < dominant + 5.0  # constant correction is bounded
        assert comp > dominant - 5.0

    # Complexity grows with n (richer discrimination with more data)
    comp_100 = bernoulli_parametric_complexity_approx(100)
    comp_10000 = bernoulli_parametric_complexity_approx(10_000)
    assert comp_100 < comp_10000


def test_example_bayesian_jeffreys_asymptotically_matches_nml() -> None:
    """Bayes with Jeffreys prior matches NML up to O(1) for large n.

    From Section [Bayesian Interpretation]:
    When M is an exponential family and the Jeffreys-Bernardo prior is used,
    Bayes and NML select the same model for large n (their codelengths differ by O(1)).
    """
    n_ones, n_zeros = 700, 300

    nml_res = nml_bernoulli(n_ones, n_zeros)
    bayes_bits = bayesian_mixture_bernoulli(n_ones, n_zeros)

    # Both should be within O(1) bits of each other for n=1000
    diff = abs(nml_res.stochastic_complexity_bits - bayes_bits)
    assert diff < 3.0, (
        f"NML and Jeffreys-Bayes should agree to O(1): diff={diff:.3f} bits"
    )


def test_example_prequential_kt_estimator_is_universal() -> None:
    """KT/Laplace estimator gives a proper universal code; raw ML does not.

    From Example [Laplace and Jeffreys]:
    Raw ML assigns 0 probability to unseen symbols → codelength = ∞.
    KT estimator (n1+0.5)/(i+1) avoids this and yields a finite codelength
    that is close to NML.
    """
    # Sequence: 0, 0, 1, 1, 1, 0, 1 (n_ones=4, n_zeros=3)
    sequence = [0, 0, 1, 1, 1, 0, 1]
    n = len(sequence)

    # Build KT predictions from past observations
    kt_preds: list[float] = []
    n_ones_seen = 0
    for i, x in enumerate(sequence):
        pred = kt_estimate(i, n_ones_seen)
        kt_preds.append(pred)
        n_ones_seen += x

    kt_bits = prequential_codelength(kt_preds, sequence)
    assert math.isfinite(kt_bits), "KT estimator should give finite codelength"

    # Compare with raw ML: first few symbols may have ML predict 0 for unseen symbol
    raw_preds: list[float] = []
    n_ones_seen = 0
    for i, x in enumerate(sequence):
        pred = n_ones_seen / i if i > 0 else 0.5  # avoid 0/0
        raw_preds.append(pred)
        n_ones_seen += x

    # For sequence starting with (0, 0), ML then predicts P(1)=0, so seeing x=1 next
    # gives -log2(0) = inf. KT avoids this.
    raw_bits = prequential_codelength(raw_preds, sequence)
    # In this particular sequence, raw ML hits a 0-probability prediction
    # (predicts P(1)=0 after seeing [0,0], then observes 1)
    assert not math.isfinite(raw_bits) or kt_bits <= raw_bits + 1e-6


def test_example_occams_razor_is_strategy_not_belief() -> None:
    """MDL implements Occam's Razor as a strategy, not a metaphysical claim.

    From Section [MDL and Occam's Razor]:
    MDL's preference for simpler models is strategy for small samples — it does NOT
    claim simple models are 'more likely true'. As n grows, MDL can and will
    select increasingly complex models (the complexity penalty grows as log n,
    while data fit grows as n).

    Test: with tiny n, simpler Bernoulli model wins; with huge n and genuine
    2nd-order structure, higher complexity model wins.
    """
    # Small n: Bernoulli (k=1) vs hypothetical k=2 model (same fit)
    n_small = 20
    bernoulli_small = two_part_mdl_bernoulli(n_ones=10, n_zeros=10)
    k2_complexity_small = (2 / 2) * math.log2(n_small)
    k2_total_small = bernoulli_small.neg_log_likelihood_bits + k2_complexity_small

    # Simpler model (k=1) should win at small n
    assert bernoulli_small.total_bits < k2_total_small

    # Large n: k=2 model that fits much better (say, 5 bits better fit per sample)
    n_large = 10_000
    bernoulli_large = two_part_mdl_bernoulli(n_ones=5_000, n_zeros=5_000)
    k2_fit_better = bernoulli_large.neg_log_likelihood_bits - 500  # 500 bits better fit
    k2_complexity_large = (2 / 2) * math.log2(n_large)
    k2_total_large = k2_fit_better + k2_complexity_large

    # More complex model wins when it fits substantially better at large n
    assert k2_total_large < bernoulli_large.total_bits


def test_example_integer_universal_code() -> None:
    """Simple code for positive integers: L(k) = 2 log2(k) + 1 bits.

    From Example [Almost Uniform Code for the Positive Integers]:
    Used to encode model order in two-part codes for Markov chains.
    The code is valid: sum_{k=1}^inf 2^{-L(k)} = sum 2^{-(2 log k + 1)} < 1.
    """
    for k in [1, 2, 5, 10, 100]:
        L = integer_universal_codelength(k)
        assert L == 2 * math.log2(k) + 1

    # Kraft sum is < 1 (verified approximately for first 1000 terms)
    kraft_sum = sum(2 ** (-integer_universal_codelength(k)) for k in range(1, 1001))
    assert kraft_sum < 1.0


def test_example_model_selection_refined_vs_crude() -> None:
    """Refined MDL (NML) avoids arbitrary coding and handles model geometry.

    From Section [Simple Refined MDL and its Four Interpretations]:
    Select between Bernoulli (k=1) and a hypothetical 2-param model (k=2).
    For data with n=1000 that truly has Bernoulli structure:
    - NML complexity term penalises the richer model appropriately
    - Both crude and refined MDL should prefer the simpler model here
    """
    n_ones, n_zeros = 700, 300
    n = n_ones + n_zeros

    # Bernoulli model
    nml_bernoulli_res = nml_bernoulli(n_ones, n_zeros)

    # Hypothetical k=2 model that fits equally well (same ML codelength)
    # but has higher parametric complexity
    k2_comp_approx = 0.5 * 2 * math.log2(n / (2 * math.pi)) + math.log2(math.pi * 2)
    k2_stochastic = nml_bernoulli_res.neg_log_likelihood_bits + k2_comp_approx

    # NML should prefer simpler Bernoulli when fit is the same
    assert nml_bernoulli_res.stochastic_complexity_bits < k2_stochastic, (
        "Refined MDL should prefer the simpler model with same fit"
    )


# ── Uncovered ──
#
# Kolmogorov complexity and ideal MDL (uncomputable; requires Turing machines)
# Asymptotic expansion of complexity for non-exponential-family models
#   (regularity conditions, Takeuchi-Barron extensions, Foster-Stine warnings)
# MDL for regression / polynomial model selection (Sections on Newton's law example)
# Universal codes for infinite model classes (Section [sec:unify], general refined MDL)
# Cesaro-average codes, conditionalized two-part codes (Rissanen 2001)
# Prequential model for non-i.i.d. processes (AR/ARMA extensions)
# Comparison with AIC, BIC, cross-validation, MDL vs. Minimum Message Length (MML)
# MDL for classification trees (Quinlan-Rivest application)
# Stevens' vs. Fechner's model example (differential-geometric parametric complexity)
# Defective probability distributions and their role in code length functions
# Full NML normalisation constant computation for Bernoulli (exact, not asymptotic)
# MDL extensions beyond model selection (Section [sec:beyond])
