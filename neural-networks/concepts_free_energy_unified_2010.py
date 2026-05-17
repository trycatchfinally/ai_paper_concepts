"""
Friston (2010) — "The free-energy principle: a unified brain theory?"
Nature Reviews Neuroscience, doi:10.1038/nrn2787

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numpy.typing import NDArray

# ── Core information-theoretic quantities ─────────────────────────────────────

def surprisal(p: float) -> float:
    """Negative log-probability of an outcome (Box 1, glossary).

    Paper calls this 'surprise' or 'self information'. A fish out of water
    has high surprisal — both colloquially and mathematically.
    """
    assert 0.0 < p <= 1.0, "probability must be in (0, 1]"
    return -math.log(p)                        # paper: -ln p(s̃ | m)


def entropy(probs: NDArray[np.float64]) -> float:
    """Average surprisal over a distribution (glossary).

    Biological agents must keep this low — their phenotype defines a small
    set of admissible sensory states. Low entropy ⟺ predictable organism.
    """
    probs = probs[probs > 0]                   # avoid log(0)
    return float(-np.sum(probs * np.log(probs)))


def kl_divergence(q: NDArray[np.float64], p: NDArray[np.float64]) -> float:
    """Kullback-Leibler divergence D_KL(q ‖ p) (glossary).

    Non-negative; zero iff q == p. Used throughout: free energy = surprise +
    D_KL(recognition ‖ posterior). Because D_KL ≥ 0, free energy upper-bounds
    surprise (Box 1, 'optimizing the sufficient statistics').
    """
    mask = (q > 0) & (p > 0)
    return float(np.sum(q[mask] * (np.log(q[mask]) - np.log(p[mask]))))


# ── Recognition density and generative model ──────────────────────────────────

@dataclass
class GenerativeModel:
    """Joint density p(s̃, ϑ | m) over sensory data and their causes (Box 1).

    The agent *is* its generative model: what the model can represent defines
    the agent's phenotype and determines what counts as surprising for it.

    Attributes:
        log_likelihood:  ln p(s̃ | ϑ) — maps causes to expected sensations
        log_prior:       ln p(ϑ)      — prior beliefs over causes
    """
    log_likelihood: Callable[[NDArray[np.float64], NDArray[np.float64]], float]
    log_prior:      Callable[[NDArray[np.float64]], float]

    def log_joint(
        self,
        sensory: NDArray[np.float64],
        causes:  NDArray[np.float64],
    ) -> float:
        """ln p(s̃, ϑ) = ln p(s̃ | ϑ) + ln p(ϑ)."""
        return self.log_likelihood(sensory, causes) + self.log_prior(causes)


@dataclass
class RecognitionDensity:
    """Approximate posterior q(ϑ | μ) encoded by internal brain states μ (Box 1).

    Paper calls the sufficient statistics 'internal states' (μ). Under the
    Laplace assumption the density is Gaussian, so μ = (mean, log_precision).
    This is the simplest case — the paper notes it leads directly to predictive
    coding.
    """
    mean:          NDArray[np.float64]   # paper: μ  (conditional expectation)
    log_precision: NDArray[np.float64]   # paper: ln Π  (inverse variance)

    @property
    def precision(self) -> NDArray[np.float64]:
        return np.exp(self.log_precision)  # paper: Π = γ (precision parameter)

    @property
    def variance(self) -> NDArray[np.float64]:
        return 1.0 / self.precision        # Laplace assumption §'Bayesian brain'


# ── Free energy: three equivalent formulations ────────────────────────────────

class FreeEnergy:
    """Variational free energy F(s̃, μ) — an upper bound on surprisal (Box 1).

    The paper gives three mathematically equivalent formulations that each
    illuminate a different aspect of what minimization achieves.
    """

    @staticmethod
    def energy_minus_entropy(
        log_joint: float,
        recognition_entropy: float,
    ) -> float:
        """Formulation 1: F = ⟨-ln p(s̃, ϑ)⟩_q - H[q]  (Box 1, first form).

        Connects information-theoretic free energy to statistical thermodynamics.
        The agent needs both a generative model (for energy) and a recognition
        density (for entropy) to evaluate this.
        """
        energy = -log_joint                    # paper: energy = -ln p(s̃, ϑ | m)
        return energy - recognition_entropy    # F = energy - entropy(q)

    @staticmethod
    def surprise_plus_divergence(
        surprisal_val: float,
        kl_div:        float,
    ) -> float:
        """Formulation 2: F = -ln p(s̃ | m) + D_KL(q ‖ p_posterior)  (Box 1).

        Because D_KL ≥ 0, this shows F ≥ surprise. Minimizing F over internal
        states μ drives q toward the true posterior — Bayes-optimal inference.
        """
        return surprisal_val + kl_div          # F ≥ surprise, with equality when q = p(ϑ|s̃)

    @staticmethod
    def complexity_minus_accuracy(
        kl_prior:       float,
        expected_log_likelihood: float,
    ) -> float:
        """Formulation 3: F = complexity - accuracy  (Box 1, §'Bayesian brain').

        complexity = D_KL(q ‖ prior) — Bayesian surprise; how much beliefs
                     changed from prior to posterior.
        accuracy   = ⟨ln p(s̃ | ϑ)⟩_q — expected log-likelihood under q.

        Action can only affect accuracy (sensory data), not complexity.
        This is why action minimizes prediction error: it maximizes accuracy.
        """
        complexity = kl_prior                  # paper: Bayesian surprise (§'efficient coding')
        accuracy   = expected_log_likelihood   # paper: accuracy term
        return complexity - accuracy           # F = complexity - accuracy


# ── Hierarchical generative model ─────────────────────────────────────────────

@dataclass
class HierarchyLevel:
    """One level i of the hierarchical generative model (Box 2).

    Causal states v(t)^(i) link adjacent levels; hidden states x(t)^(i) carry
    dynamics over time. The equations of motion are:

        ẋ^(i) = f^(i)(x^(i), v^(i); θ^(i)) + w^(i)
        v^(i-1) = g^(i)(x^(i), v^(i); θ^(i)) + z^(i)

    Random fluctuations w (state noise) and z (observation noise) are Gaussian
    with precision Π^(i)(γ).
    """
    level:     int
    hidden_f:  Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]  # f^(i): motion function
    output_g:  Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]  # g^(i): output function
    precision: NDArray[np.float64]   # Π^(i) — modulates error signal weight


@dataclass
class HierarchicalBrain:
    """Cortical hierarchy of levels implementing the generative model (Box 2).

    Forward (bottom-up) connections carry precision-weighted prediction errors ξ.
    Backward (top-down) connections carry predictions from state units.
    """
    levels: list[HierarchyLevel] = field(default_factory=list)

    def prediction_error(
        self,
        level_idx:    int,
        observed:     NDArray[np.float64],
        predicted:    NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Precision-weighted prediction error ξ^(i) = Π^(i) · ε^(i)  (Box 2).

        ε^(i) = observed - predicted  (plain residual)
        ξ^(i) = Π^(i) · ε^(i)        (precision-weighted; this is what propagates upward)

        High-precision errors exert greater influence on higher-level state units.
        This is the currency of bottom-up message passing.
        """
        lv  = self.levels[level_idx]
        eps = observed - predicted             # paper: ε (prediction error)
        return lv.precision * eps             # paper: ξ = Π ε


# ── Predictive coding message passing ─────────────────────────────────────────

@dataclass
class PredictiveCodingState:
    """Snapshot of one gradient-descent step in predictive coding (Box 2, §'Bayesian brain').

    Two neuronal populations exchange messages per level:
      - state units  encode conditional expectations μ
      - error units  encode precision-weighted prediction error ξ

    State units are updated (recognition dynamics) by error from same level
    and level below. Error units are updated by predictions from same level
    and level above.
    """
    mu:  NDArray[np.float64]   # state unit activity  — conditional expectation
    xi:  NDArray[np.float64]   # error unit activity  — precision-weighted prediction error

    def recognition_update(
        self,
        error_below:      NDArray[np.float64],
        error_same_level: NDArray[np.float64],
        learning_rate:    float = 0.1,
    ) -> NDArray[np.float64]:
        """Gradient descent on F with respect to μ (Box 2, recognition dynamics).

        μ̇ = -∂F/∂μ ≈ ξ_below - ξ_same

        State units integrate bottom-up error from level below and lateral error
        at same level, then refine top-down predictions to 'explain away' errors.
        """
        dmu = error_below - error_same_level   # paper: dμ/dt ∝ ξ^(i-1) - ξ^(i)
        return self.mu + learning_rate * dmu


def explain_away(
    top_down_prediction: NDArray[np.float64],
    bottom_up_error:     NDArray[np.float64],
) -> NDArray[np.float64]:
    """Net input to an error unit after top-down suppression (§'Bayesian brain').

    Excitatory bottom-up input (+ξ_below) is countered by inhibitory top-down
    prediction. When predictions match inputs, net drive is zero — silence.
    Repetition suppression and mismatch negativity follow from this directly.
    """
    return bottom_up_error - top_down_prediction  # net = excitation - inhibition


# ── Active inference ───────────────────────────────────────────────────────────

@dataclass
class ActiveInferenceAgent:
    """Agent that minimizes F by both updating beliefs and acting (Box 1, §'active inference').

    Perception: change recognition density q to minimize D_KL(q ‖ p_posterior).
    Action:     change sensory data s̃ to increase accuracy — sample expected inputs.

    The two routes to lower F are mathematically symmetric but mechanistically
    distinct: perception changes μ; action changes s̃ via motor output a(t).
    """
    recognition: RecognitionDensity
    action:       NDArray[np.float64]   # paper: a(t) — motor signal

    def perceptual_update(
        self,
        prediction_error: NDArray[np.float64],
        learning_rate:    float = 0.1,
    ) -> RecognitionDensity:
        """Update internal states μ to reduce F (perception path, Box 1).

        Recognition dynamics: μ̇ = -∂F/∂μ  (gradient descent on free energy).
        Under Laplace assumption this reduces to chasing precision-weighted errors.
        """
        new_mean = self.recognition.mean + learning_rate * prediction_error
        return RecognitionDensity(
            mean          = new_mean,
            log_precision = self.recognition.log_precision,
        )

    def active_inference_update(
        self,
        proprioceptive_error: NDArray[np.float64],
        learning_rate:        float = 0.1,
    ) -> NDArray[np.float64]:
        """Update action a to reduce proprioceptive prediction error (§'optimal control').

        ȧ = -∂F/∂a  — action changes sensory input to match predictions.
        Motor commands are reframed as predictions: the motor cortex sends
        a prediction that proprioceptors will report a certain state, and
        spinal reflex arcs resolve the error by moving the limb.
        """
        return self.action - learning_rate * proprioceptive_error


# ── Precision, attention, and synaptic gain ────────────────────────────────────

@dataclass
class PrecisionControl:
    """Precision Π encodes reliability of prediction errors (§'biased competition').

    Optimizing expected precision γ is equivalent to controlling the synaptic
    gain of error units. High precision → error unit has large influence on
    state units above.

    Candidate neural implementations:
      - classical neuromodulators (dopamine, acetylcholine) — slow gain control
      - fast gamma synchrony — increases effective postsynaptic gain rapidly
    """
    base_precision:         float   # prior precision (inverse variance of noise)
    attentional_modulation: float   # paper: μ_γ — expected precision; the 'gain knob'

    @property
    def effective_gain(self) -> float:
        """Synaptic gain of error units after attentional modulation (§'biased competition').

        Biased competition: attended stimuli get higher precision → their errors
        dominate the state-unit update; unattended stimuli are suppressed.
        """
        return self.base_precision * self.attentional_modulation


# ── Hebbian plasticity as free-energy minimization over parameters ─────────────

def hebbian_weight_update(
    presynaptic:  NDArray[np.float64],   # paper: prediction (top-down drive)
    postsynaptic: NDArray[np.float64],   # paper: prediction error (error unit)
    current_weight: NDArray[np.float64],
    learning_rate:  float = 0.01,
) -> NDArray[np.float64]:
    """Gradient descent on F w.r.t. synaptic parameters θ yields Hebbian rule (Box 2, §'cell assembly').

    ΔW ∝ postsynaptic · presynaptic

    When pre (predictions) and post (errors) are correlated, connection strengthens,
    so predictions can suppress errors more efficiently. This is a delta rule
    resting on Hebbian mechanisms — cell assemblies encode causal regularities.
    """
    delta_w = learning_rate * np.outer(postsynaptic, presynaptic)
    return current_weight + delta_w    # paper: Δθ ∝ -∂F/∂θ = ξ · μ^T


# ── Value, surprise, and neural Darwinism ─────────────────────────────────────

def value_from_surprisal(log_prob_state: float) -> float:
    """Value is inversely proportional to surprise (§'neural Darwinism').

    V(s) ∝ -surprise(s) = ln p(s)

    Valuable states are precisely those the agent *expects* to be in.
    Natural selection optimizes the prior (generative model) so expected states
    are also reproductively fit states — innate priors are genetically heritable.
    """
    return log_prob_state             # V ∝ ln p(s), so high probability ↔ high value


def adaptive_fitness(state_surprisals: NDArray[np.float64]) -> float:
    """Free fitness = negative entropy = negative average surprise (§'neural Darwinism').

    An agent that spends time only in a small set of states has low entropy
    and high 'free fitness'. Minimizing free energy (and entropy) IS maximizing
    adaptive fitness — the two optimization problems are the same problem.
    """
    return -float(np.mean(state_surprisals))   # paper: free fitness = -H[p(s)]


# ── Optimal control: value as negative free energy ────────────────────────────

@dataclass
class PolicyPrior:
    """Prior expectations about motion through state space (§'optimal control').

    Rather than solving the Bellman equation, the free-energy formulation
    encodes goals as *prior expectations* that certain attractors will be visited.
    Action then minimizes prediction error w.r.t. these priors — motor control
    falls out of the same gradient descent used for perception.

    The mountain-car example (Fig 3) uses a prior that induces positive
    divergence (negative friction) in non-target states, forcing exploration
    until the target attractor is reached.
    """
    target_state:   NDArray[np.float64]   # paper: prior attractor (innate value state)
    exploration_gain: float               # paper: negative friction / dissipation prior

    def cost(self, current_state: NDArray[np.float64]) -> float:
        """Instantaneous cost = rate of change of value = -(dV/dt) (Suppl. S4).

        When the agent is near the target attractor, cost ≈ 0 (exploitation).
        Far from target, cost is high and exploration (instability) is preferred.
        """
        dist = float(np.linalg.norm(current_state - self.target_state))
        return dist * self.exploration_gain    # paper: c(x) = negative friction at non-target


# ── Infomax as special case of free energy ────────────────────────────────────

def mutual_information_bound(
    accuracy:    float,
    complexity:  float,
) -> float:
    """Mutual information I(s̃; ϑ) is maximized when F = complexity - accuracy is minimized (§'efficient coding').

    Infomax (Barlow 1961, Linsker 1990) says maximize I(input; representation).
    Free-energy principle says minimize F = complexity - accuracy.
    These are equivalent when uncertainty is ignored (Laplace + no action, Suppl. S3).

    Efficiency (low complexity) ensures no excess model parameters — sparse coding
    and synaptic pruning both follow as consequences.
    """
    return accuracy - complexity   # I(s̃; ϑ) ≈ accuracy - complexity = -F


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_surprisal_and_entropy() -> None:
    # illustrates that low-entropy distributions have low average surprisal,
    # matching the paper's claim that phenotypes must keep sensory entropy low
    certain = np.array([0.99, 0.01])
    uncertain = np.array([0.5, 0.5])
    assert entropy(certain) < entropy(uncertain)
    assert surprisal(0.01) > surprisal(0.99)


def test_example_free_energy_upper_bounds_surprise() -> None:
    # illustrates formulation 2: F = surprise + D_KL ≥ surprise
    # because D_KL is always non-negative (Box 1)
    q    = np.array([0.6, 0.4])
    post = np.array([0.7, 0.3])
    kl   = kl_divergence(q, post)
    true_surprisal = 1.2   # arbitrary stand-in for -ln p(s̃ | m)
    free_energy = FreeEnergy.surprise_plus_divergence(true_surprisal, kl)
    assert free_energy >= true_surprisal


def test_example_kl_zero_when_equal() -> None:
    # D_KL(p ‖ p) = 0 — free energy equals surprise when q is the true posterior
    p = np.array([0.3, 0.5, 0.2])
    assert abs(kl_divergence(p, p)) < 1e-9


def test_example_complexity_minus_accuracy() -> None:
    # illustrates formulation 3: action can only change accuracy (sensory data)
    # whereas internal state updates change complexity; both reduce F (Box 1)
    prior       = np.array([0.5, 0.5])
    recognition = np.array([0.8, 0.2])
    complexity  = kl_divergence(recognition, prior)   # Bayesian surprise
    accuracy    = 0.9                                  # stand-in for ⟨ln p(s̃|ϑ)⟩_q
    fe          = FreeEnergy.complexity_minus_accuracy(complexity, accuracy)
    assert isinstance(fe, float)


def test_example_prediction_error_propagation() -> None:
    # illustrates hierarchical message passing: precision-weighted errors flow upward
    level = HierarchyLevel(
        level     = 1,
        hidden_f  = lambda x, v: x,
        output_g  = lambda x, v: v,
        precision = np.array([2.0, 2.0]),
    )
    brain = HierarchicalBrain(levels=[level])
    observed  = np.array([1.0, 0.5])
    predicted = np.array([0.8, 0.6])
    xi = brain.prediction_error(0, observed, predicted)
    # precision-weighted error should differ from plain residual
    plain_error = observed - predicted
    assert not np.allclose(xi, plain_error)
    assert np.allclose(xi, level.precision * plain_error)


def test_example_explain_away() -> None:
    # illustrates how top-down predictions cancel bottom-up error;
    # when prediction = input, error unit is silent (repetition suppression)
    prediction = np.array([1.0, 0.5])
    error      = np.array([1.0, 0.5])   # perfect prediction
    net        = explain_away(prediction, error)
    assert np.allclose(net, np.zeros(2))   # silence when prediction matches


def test_example_active_inference_motor() -> None:
    # illustrates that motor control is just another gradient descent on F:
    # the agent moves the arm to eliminate proprioceptive prediction error
    rec    = RecognitionDensity(
        mean          = np.array([0.0]),
        log_precision = np.array([0.0]),
    )
    agent  = ActiveInferenceAgent(recognition=rec, action=np.array([0.0]))
    prop_error = np.array([0.3])   # limb not yet at predicted position
    new_action = agent.active_inference_update(prop_error)
    # action moves in direction that would reduce proprioceptive error
    assert new_action[0] < agent.action[0]


def test_example_hebbian_plasticity_encodes_regularities() -> None:
    # illustrates that gradient descent on F w.r.t. θ yields Hebbian rule:
    # weights grow when pre (predictions) and post (errors) co-activate
    W    = np.zeros((2, 2))
    pre  = np.array([1.0, 0.0])   # active prediction
    post = np.array([0.5, 0.0])   # corresponding error
    W2   = hebbian_weight_update(pre, post, W, learning_rate=1.0)
    assert W2[0, 0] > 0.0         # synapse strengthened
    assert W2[1, 1] == 0.0        # inactive synapse unchanged


def test_example_value_equals_negative_surprise() -> None:
    # illustrates V ∝ ln p(s) — valuable states are expected states;
    # natural selection optimizes priors so expected ≡ fit
    high_prob_state = math.log(0.9)   # ln p for an unsurprising state
    low_prob_state  = math.log(0.01)  # ln p for a surprising state
    assert value_from_surprisal(high_prob_state) > value_from_surprisal(low_prob_state)


def test_example_infomax_as_free_energy() -> None:
    # illustrates §'efficient coding': infomax is free-energy minimization
    # with uncertainty ignored; maximizing mutual information ≡ minimizing F
    accuracy   = 0.85
    complexity = 0.10
    mi_bound   = mutual_information_bound(accuracy, complexity)
    fe         = FreeEnergy.complexity_minus_accuracy(complexity, accuracy)
    assert abs(mi_bound + fe) < 1e-9   # MI = -F exactly in this formulation


def test_example_precision_modulates_attentional_gain() -> None:
    # illustrates that precision optimization = attentional gain control;
    # high attentional modulation amplifies error unit influence (§'biased competition')
    attended   = PrecisionControl(base_precision=1.0, attentional_modulation=3.0)
    unattended = PrecisionControl(base_precision=1.0, attentional_modulation=0.5)
    assert attended.effective_gain > unattended.effective_gain


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: Lorenz-attractor birdsong simulation (Fig 1) — runnable simulation requires
#            a full ODE integrator and synthetic syrinx; the concept (perceptual categorization
#            by converging on a fixed point in cause-space) is captured by the recognition
#            update equations already illustrated
# uncovered: mountain-car trajectory rollout (Fig 3) — requires a full ODE simulation loop
#            with the squashing nonlinearity on action; the policy prior concept is captured
#            by PolicyPrior.cost and the exploration-exploitation framing
# uncovered: variational Bayes / Laplace approximation derivations — mathematical proofs
#            that code doesn't add insight beyond the Gaussian sufficient-statistics encoding
#            already shown in RecognitionDensity
# uncovered: Supplementary information S1–S5 — formal derivations linking free energy to
#            fluctuation theorem, infomax, Bellman equation, and itinerant dynamics; all are
#            mathematical arguments where code would not illuminate the paper's contribution
# uncovered: dopamine as surprise vs. reward-prediction-error (§'Conclusions') — an open
#            empirical question; no code model is warranted
# uncovered: particle filtering / probabilistic population codes (§'Bayesian brain') —
#            mentioned as alternative recognition density schemes; not the paper's own contribution
