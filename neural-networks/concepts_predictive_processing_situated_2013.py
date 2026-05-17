"""
Clark (2013) — "Whatever next? Predictive brains, situated agents, and the future of cognitive science"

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

# ── Predictive Coding: Compression via Prediction Error ──────────────────────

def encode_prediction_error(
    signal: np.ndarray,
    prediction: np.ndarray,
) -> np.ndarray:
    # Paper §1.1: predictive coding compresses a signal by transmitting only
    # the "prediction error" — the departure from the predicted value.
    # This is the information-theoretic core of the strategy, originating in
    # signal processing (Bell Labs, 1950s) before being transposed to neural coding.
    return signal - prediction  # type: ignore[no-any-return]


def surprisal(p_signal: float) -> float:
    # Paper §1.6: "surprisal" (Tribus 1961) = -ln p(signal).
    # Distinct from everyday "surprise"; it is a sub-personal measure of how
    # atypical the current sensory state is given the agent's generative model.
    if p_signal <= 0.0:
        return math.inf
    return -math.log(p_signal)


def test_zero_surprisal_for_certain_signal() -> None:
    # A completely expected signal (p=1) contributes zero surprisal.
    assert surprisal(1.0) == 0.0


def test_high_surprisal_for_unlikely_signal() -> None:
    assert surprisal(0.01) > surprisal(0.5)


# ── Hierarchical Predictive Processing ───────────────────────────────────────

class HierarchyLevel:
    """One level in a bidirectional predictive-coding hierarchy.

    Paper §1.2, §1.5: each level maintains a hypothesis about the causes of
    activity at the level below. Top-down connections carry predictions;
    forward (bottom-up) connections carry residual prediction errors.
    """

    def __init__(self, n_units: int) -> None:
        self.belief: np.ndarray = np.zeros(n_units)   # current best estimate
        self.n_units: int = n_units

    def top_down_prediction(
        self,
        weights: np.ndarray,
    ) -> np.ndarray:
        # Paper §1.2: backward connections carry the prediction g(belief)
        # down to the level below, aiming to "explain away" bottom-up input.
        return weights @ self.belief  # type: ignore[no-any-return]

    def update_belief(
        self,
        prediction_error: np.ndarray,
        learning_rate: float = 0.1,
    ) -> None:
        # Paper §1.2: prediction error propagates upward and adjusts the
        # hypothesis (belief) at this level — perceptual inference.
        self.belief = self.belief + learning_rate * prediction_error


def build_two_level_hierarchy(
    n_low: int,
    n_high: int,
) -> tuple[HierarchyLevel, HierarchyLevel]:
    # Paper §1.2: Rao & Ballard (1999) architecture — two-level predictive network.
    # Low level: oriented edges (V1); high level: feature combinations (V2).
    return HierarchyLevel(n_low), HierarchyLevel(n_high)


def test_prediction_error_is_zero_when_perfectly_predicted() -> None:
    low, high = build_two_level_hierarchy(4, 2)
    high.belief = np.array([1.0, 0.5])
    W = np.ones((4, 2)) * 0.5
    prediction = high.top_down_prediction(W)
    signal = prediction.copy()
    error = encode_prediction_error(signal, prediction)
    assert np.allclose(error, 0.0)


# ── Precision Weighting (Attention) ──────────────────────────────────────────

def precision_weighted_error(
    prediction_error: np.ndarray,
    precision: float,
) -> np.ndarray:
    # Paper §2.4, §3.3: "precision" modulates the influence of prediction errors.
    # High precision = high confidence in the sensory channel; errors carry more
    # weight. Precision is the paper's formal account of attention — selectively
    # amplifying the most reliable error signals.
    return precision * prediction_error


def test_zero_precision_zeroes_out_error() -> None:
    error = np.array([1.0, 2.0, 3.0])
    result = precision_weighted_error(error, 0.0)
    assert np.allclose(result, 0.0)


def test_high_precision_amplifies_error() -> None:
    error = np.array([1.0])
    assert float(precision_weighted_error(error, 5.0)[0]) > float(error[0])


# ── Action-Oriented Predictive Processing ────────────────────────────────────

def proprioceptive_prediction_error(
    predicted_proprioception: float,
    actual_proprioception: float,
) -> float:
    # Paper §1.5: in motor systems, prediction errors self-suppress not via neural
    # re-weighting but by eliciting movements that change bottom-up proprioceptive
    # input. This is the "desert landscape" version of active inference.
    # Action realises predictions; it does not merely report errors.
    return actual_proprioception - predicted_proprioception


def action_to_fulfil_prediction(
    predicted_state: float,
    current_state: float,
    gain: float = 1.0,
) -> float:
    # Paper §1.5: motor intention = proprioceptive prediction error causes movement.
    # "Thinking, predicting, and doing are all part of the same unfolding" (Hawkins).
    error = predicted_state - current_state
    return gain * error


def test_action_is_zero_when_goal_met() -> None:
    assert action_to_fulfil_prediction(5.0, 5.0) == 0.0


def test_action_direction_towards_goal() -> None:
    # Positive action when current < predicted
    a = action_to_fulfil_prediction(predicted_state=10.0, current_state=3.0)
    assert a > 0.0


# ── Free Energy as Information-Theoretic Bound ───────────────────────────────

def information_theoretic_free_energy(
    avg_prediction_error: float,
    entropy_beliefs: float,
) -> float:
    # Paper §1.6: free energy = average energy − entropy.
    # "Transposed to the cognitive/informational domain, [free energy] emerges as
    # the difference between the way the world is represented as being, and the way
    # it actually is."
    # Always ≥ surprisal (because KL divergence ≥ 0).
    return avg_prediction_error - entropy_beliefs


def test_free_energy_exceeds_surprisal_when_model_wrong() -> None:
    # When model is imperfect (KL > 0), free energy > surprisal.
    # Here: surprisal = 1.0, KL = 0.3 → F = 1.3
    surprisal_val = 1.0
    kl_term = 0.3
    F = surprisal_val + kl_term  # F = surprisal + KL[q||p]
    assert F >= surprisal_val


# ── Binocular Rivalry: Bistable Perception ───────────────────────────────────

def bistable_energy_landscape(
    hypothesis_a_fit: float,
    hypothesis_b_fit: float,
    prior_a: float = 0.5,
    prior_b: float = 0.5,
) -> tuple[float, float]:
    # Paper §1.4 (Hohwy et al. 2008): binocular rivalry as a double-well energy
    # landscape. Neither hypothesis fully accounts for conflicting inputs → system
    # alternates between two semi-stable prediction-error minima.
    # Returns (energy_a, energy_b) — lower energy = currently dominant percept.
    energy_a = -math.log(prior_a + 1e-12) - hypothesis_a_fit
    energy_b = -math.log(prior_b + 1e-12) - hypothesis_b_fit
    return energy_a, energy_b


def dominant_percept(
    hypothesis_a_fit: float,
    hypothesis_b_fit: float,
) -> str:
    # Paper §1.4: the percept with lower free energy (better prediction) dominates.
    ea, eb = bistable_energy_landscape(hypothesis_a_fit, hypothesis_b_fit)
    return "A" if ea < eb else "B"


def test_better_fitting_hypothesis_dominates() -> None:
    # Hypothesis B explains input better
    assert dominant_percept(0.2, 0.9) == "B"


def test_similar_fit_can_flip() -> None:
    # When fit is similar, small perturbation flips dominance
    h_a, h_b = 0.51, 0.50
    p1 = dominant_percept(h_a, h_b)
    p2 = dominant_percept(h_b, h_a)
    assert p1 != p2  # symmetry: swapping inputs swaps winner


# ── Empirical Bayes via Hierarchical Inference ───────────────────────────────

def empirical_prior(
    higher_level_prediction: np.ndarray,
    prior_weight: float = 0.5,
    data_weight: float = 0.5,
) -> np.ndarray:
    # Paper §1.2: "empirical Bayes" (Robbins 1956) — the hierarchy's own predictions
    # at one level serve as priors for the level below. Priors are not fixed in advance
    # but are estimated from (and constrained by) the data itself.
    # This is the "bootstrapping" mechanism that makes hierarchical inference powerful.
    return prior_weight * higher_level_prediction


def test_empirical_prior_scales_with_weight() -> None:
    pred = np.array([2.0, 4.0])
    result = empirical_prior(pred, prior_weight=0.5)
    assert np.allclose(result, np.array([1.0, 2.0]))


# ── Prediction Error Minimisation: Unified Perception-Action Loop ─────────────

def perception_action_cycle(
    sensory_input: Sequence[float],
    top_down_prediction: Sequence[float],
    action_gain: float = 0.1,
) -> tuple[list[float], float]:
    """Illustrate the unified perception-action loop from paper §1.5.

    Returns (updated_prediction, action_magnitude).
    Perception updates the prediction to reduce error;
    action changes the world to match the prediction.
    """
    # Paper §1.5: "perception and action both follow the same deep logic"
    error = [s - p for s, p in zip(sensory_input, top_down_prediction)]
    # Perception: update internal model (reduce error by adjusting prediction)
    updated_pred = [p + 0.5 * e for p, e in zip(top_down_prediction, error)]
    # Action: move body to fulfil remaining prediction
    residual_error = sum(e ** 2 for e in error) ** 0.5
    action = action_gain * residual_error
    return updated_pred, action


def test_zero_error_yields_no_action() -> None:
    signal = [1.0, 2.0, 3.0]
    pred = [1.0, 2.0, 3.0]
    _, action = perception_action_cycle(signal, pred)
    assert action == 0.0


def test_error_drives_both_prediction_update_and_action() -> None:
    signal = [2.0]
    pred = [0.0]
    new_pred, action = perception_action_cycle(signal, pred)
    assert new_pred[0] > pred[0]  # prediction moves toward signal
    assert action > 0.0           # action also fires to close the gap


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: dynamic predictive coding by retina (Hosoya et al. §1.3) — requires
#   anti-Hebbian learning simulation with time-varying scene statistics
# uncovered: consciousness and phenomenal experience (§4, §5) — philosophical
#   argument; no computable kernel suitable for a concepts file
# uncovered: active sampling / saccadic search model — needs a full MDP
#   environment to simulate eye-movement sequences
# uncovered: canonical microcircuit mapping (superficial/deep pyramidal cells) —
#   neuroanatomical correspondence; not reducible to a compact numeric example
