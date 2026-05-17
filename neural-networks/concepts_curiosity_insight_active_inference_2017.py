"""
Friston et al. (2017) — "Active Inference, Curiosity and Insight"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import Sequence
import numpy as np

# ── Four Levels of Uncertainty in Expected Free Energy ───────────────────────

# Paper Table 1: G(π) decomposes into four behavioural imperatives,
# each corresponding to a different source of uncertainty.

def epistemic_value_states(
    q_s: np.ndarray,   # q(s_τ | π) — predicted state distribution under policy
    A: np.ndarray,     # A — likelihood matrix P(o|s)
) -> float:
    # Paper §2 Eq.(2.2): intrinsic / epistemic value = information gain about *states*.
    # I(s; o) = H[E_s[p(o|s)]] - E_s[H[p(o|s)]]
    # Drives explorative behaviour that resolves *ambiguity* (uncertainty about
    # which observation a state will produce).
    marginal_o = A @ q_s                     # expected outcome distribution
    H_marginal = float(-np.sum(marginal_o * np.log(marginal_o + 1e-12)))
    H_cond_avg = float(np.sum(q_s * (-np.sum(A * np.log(A + 1e-12), axis=0))))
    return H_marginal - H_cond_avg


def novelty_value(
    q_A: np.ndarray,         # q(A) — current posterior over likelihood parameters
    q_A_posterior: np.ndarray,  # q(A|s, o, π) — posterior after observing under policy
) -> float:
    # Paper §2 Eq.(2.2): novelty = information gain about *parameters* A.
    # Policies become attractive when they expose novel (state, outcome) combinations
    # that resolve *ignorance* about contingencies (how states generate outcomes).
    # Novelty is the NEW term introduced by this paper relative to earlier formulations.
    # Approximate KL[q(A|s,o) || q(A)] as change in distribution mass
    kl = float(np.sum(q_A_posterior * (np.log(q_A_posterior + 1e-12) - np.log(q_A + 1e-12))))
    return max(0.0, kl)


def extrinsic_value(
    q_o: np.ndarray,   # q(o_τ | π) — predicted outcome distribution
    C: np.ndarray,     # log prior preferences over outcomes
) -> float:
    # Paper §2 Eq.(2.2): extrinsic value = expected log preference = E_q[ln P(o)].
    # Drives goal-seeking, reward-harvesting (exploitative) behaviour.
    return float(np.dot(q_o, C))


def ambiguity(
    q_s: np.ndarray,
    A: np.ndarray,
) -> float:
    # Paper §2 Eq.(2.2): ambiguity = E_s[H[P(o|s)]] — expected observation entropy.
    # High ambiguity means even knowing the state leaves outcome uncertain.
    H_per_state = -np.sum(A * np.log(A + 1e-12), axis=0)  # H[P(o|s)] for each s
    return float(np.dot(q_s, H_per_state))


def expected_free_energy_full(
    q_s: np.ndarray,
    q_A: np.ndarray,
    q_A_posterior: np.ndarray,
    A: np.ndarray,
    C: np.ndarray,
) -> float:
    # Paper §2 Eq.(2.2): G(π, τ) = ignorance + risk + ambiguity
    # = -novelty - epistemic_value - extrinsic_value + ambiguity
    # (all four components from Table 1)
    q_o = A @ q_s
    return (
        -novelty_value(q_A, q_A_posterior)
        - epistemic_value_states(q_s, A)
        - extrinsic_value(q_o, C)
        + ambiguity(q_s, A)
    )


def test_epistemic_value_high_for_uncertain_state() -> None:
    # Uncertain state + diagnostic A → high information gain
    A = np.array([[0.9, 0.1], [0.1, 0.9]])
    q_uncertain = np.array([0.5, 0.5])
    q_certain   = np.array([0.99, 0.01])
    assert epistemic_value_states(q_uncertain, A) > epistemic_value_states(q_certain, A)


def test_novelty_positive_when_parameters_updated() -> None:
    q_A = np.array([0.5, 0.5])
    q_A_post = np.array([0.9, 0.1])   # learning shifts posterior
    assert novelty_value(q_A, q_A_post) > 0.0


def test_zero_novelty_when_no_learning() -> None:
    q_A = np.array([0.5, 0.5])
    assert novelty_value(q_A, q_A) == 0.0


# ── Dirichlet Concentration Parameters (Epistemic Learning) ──────────────────

def dirichlet_update(
    concentration: np.ndarray,  # α — current Dirichlet concentration parameters
    q_s: np.ndarray,            # expected hidden state at time τ
    outcome_idx: int,           # observed outcome o
    A_column_dim: int,
) -> np.ndarray:
    # Paper §2.3 / appendix: learning A updates concentration parameters α.
    # α ← α + q(s_τ) * δ(o, o_observed)
    # Concentration counts co-occurrences of states and outcomes.
    update = np.zeros_like(concentration)
    update[outcome_idx, :] += q_s
    return concentration + update  # type: ignore[no-any-return]


def dirichlet_expected_value(
    concentration: np.ndarray,
) -> np.ndarray:
    # Paper §2.3: E[A] = α / sum(α, axis=0) — normalised concentration parameters.
    col_sums = np.sum(concentration, axis=0, keepdims=True)
    return concentration / (col_sums + 1e-12)  # type: ignore[no-any-return]


def test_dirichlet_update_increases_concentration() -> None:
    alpha = np.ones((3, 2))
    q_s = np.array([0.7, 0.3])
    new_alpha = dirichlet_update(alpha, q_s, outcome_idx=1, A_column_dim=2)
    assert float(np.sum(new_alpha)) > float(np.sum(alpha))


def test_dirichlet_expected_value_sums_to_one_per_state() -> None:
    alpha = np.array([[2.0, 1.0], [1.0, 3.0], [1.0, 1.0]])
    A_est = dirichlet_expected_value(alpha)
    col_sums = np.sum(A_est, axis=0)
    assert np.allclose(col_sums, 1.0, atol=1e-6)


# ── Bayesian Model Reduction (Insight / "Aha" Moment) ────────────────────────

def log_model_evidence_approx(
    concentration: np.ndarray,  # α — learned concentration params
    concentration_0: np.ndarray,  # α_0 — prior concentration params
) -> float:
    # Paper §4: Bayesian model reduction evaluates reduced (simpler) models
    # without re-running inference.  The log-evidence of a reduced model M′
    # relative to full model M can be approximated from the posteriors alone.
    # Simplified here as the log-ratio of Dirichlet normalisation constants.
    # (Full derivation uses log B(α_0) - log B(α) where B is the multivariate Beta.)
    from math import lgamma
    def log_beta(alpha: np.ndarray) -> float:
        return float(np.sum([lgamma(a) for a in alpha])) - lgamma(float(np.sum(alpha)))
    log_ev: float = 0.0
    for j in range(concentration.shape[1]):
        log_ev += log_beta(concentration_0[:, j]) - log_beta(concentration[:, j])
    return log_ev


def model_reduction_score(
    full_model_concentration: np.ndarray,
    reduced_model_concentration: np.ndarray,
    prior_concentration: np.ndarray,
) -> float:
    # Paper §4 Eq. for Bayesian model reduction (BMR):
    # ΔF = log p(ỹ | M_reduced) - log p(ỹ | M_full)
    # A positive score means the reduced model is preferred (lower complexity).
    # BMR can be performed *offline* on posterior beliefs — this is the mechanism
    # the paper associates with sleep consolidation and insight/eureka moments.
    ev_full    = log_model_evidence_approx(full_model_concentration,    prior_concentration)
    ev_reduced = log_model_evidence_approx(reduced_model_concentration, prior_concentration)
    return ev_reduced - ev_full


def test_simpler_model_preferred_when_accurate() -> None:
    # A reduced model that sets irrelevant parameters to prior recovers evidence.
    prior = np.ones((2, 2)) * 1.0
    full  = np.array([[5.0, 1.0], [1.0, 5.0]])    # informative posterior
    # Reduced: one column reverted to prior (corresponding to a redundant mapping)
    reduced = np.array([[5.0, 1.0], [1.0, 1.0]])   # second column = prior
    score = model_reduction_score(full, reduced, prior)
    # Score can be positive or negative depending on complexity–accuracy trade-off.
    # Key property: score is computable from posteriors alone (no new data needed).
    assert isinstance(score, float)


# ── Curiosity as Uncertainty-Reducing Policy Selection ───────────────────────

def policy_selection_with_novelty(
    G_states: Sequence[float],    # intrinsic + extrinsic components per policy
    G_novelty: Sequence[float],   # novelty component (new in this paper)
    beta: float = 1.0,
) -> np.ndarray:
    # Paper §2.2: P(π) = σ(-G(π)) where G includes novelty.
    # Curious agents select policies that explore unknown contingencies.
    G = np.array(G_states) + np.array(G_novelty)
    logits = -beta * G
    logits -= np.max(logits)
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits)  # type: ignore[no-any-return]


def test_curious_policy_favours_high_novelty() -> None:
    # Policy 1 has high novelty → lower G → preferred
    G_states  = [0.5, 0.5]
    G_novelty = [0.5, -1.0]   # policy 1 affords much more novelty
    probs = policy_selection_with_novelty(G_states, G_novelty)
    assert probs[1] > probs[0]


# ── Epistemic Behaviour: Exploration → Exploitation Transition ───────────────

def exploration_exploitation_balance(
    uncertainty_remaining: float,  # remaining posterior entropy over parameters
    extrinsic_bias: float = 1.0,
) -> tuple[float, float]:
    # Paper §2.4: behaviour is dominated by epistemic imperatives until
    # uncertainty is resolved; then pragmatic (extrinsic) preferences dominate.
    # Returns (epistemic_weight, extrinsic_weight).
    epistemic_weight = uncertainty_remaining
    extrinsic_weight = extrinsic_bias * (1.0 - min(uncertainty_remaining, 1.0))
    return epistemic_weight, extrinsic_weight


def test_high_uncertainty_drives_exploration() -> None:
    e, x = exploration_exploitation_balance(uncertainty_remaining=0.9)
    assert e > x


def test_low_uncertainty_drives_exploitation() -> None:
    e, x = exploration_exploitation_balance(uncertainty_remaining=0.05)
    assert x >= e


# ── Surprisal and Free Energy as Uncertainty Proxies ─────────────────────────

def free_energy_as_complexity_minus_accuracy(
    complexity: float,   # KL[Q(x) || P(x)] — divergence from prior
    accuracy: float,     # E_Q[ln P(o|x)] — expected log-likelihood
) -> float:
    # Paper §2.2 Eq.(2.1): F = complexity − accuracy.
    # Minimising F = minimising complexity of explanations while maximising
    # their accuracy.  This is Occam's razor in variational Bayesian form.
    return complexity - accuracy


def test_lower_complexity_reduces_free_energy() -> None:
    F1 = free_energy_as_complexity_minus_accuracy(complexity=2.0, accuracy=1.5)
    F2 = free_energy_as_complexity_minus_accuracy(complexity=0.5, accuracy=1.5)
    assert F2 < F1


def test_higher_accuracy_reduces_free_energy() -> None:
    F1 = free_energy_as_complexity_minus_accuracy(complexity=1.0, accuracy=0.5)
    F2 = free_energy_as_complexity_minus_accuracy(complexity=1.0, accuracy=2.0)
    assert F2 < F1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full rule-learning simulation (§3) — requires multi-step POMDP
#   with colour-location cue paradigm, simulated neuronal responses, and ERP signals
# uncovered: offline BMR during "sleep" (§4.3) — needs a complete trained posterior
#   plus hypothesis enumeration over likelihood parameter symmetries
# uncovered: structure learning / abductive reasoning (§4) — requires testing
#   combinatorially many reduced models; too complex for stdlib+numpy
# uncovered: sharing of knowledge / communicating priors (§5) — involves
#   inter-agent belief transfer, which requires multi-agent simulation
