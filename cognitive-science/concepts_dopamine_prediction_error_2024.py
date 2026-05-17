"""
Gershman et al. (2024) — "Explaining dopamine through prediction errors and beyond"
Nature Neuroscience. https://doi.org/10.1038/s41593-024-01705-4

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import numpy.typing as npt

# ── Box 1: Temporal Difference Learning and the RPE hypothesis ────────────────

# V(s): discounted expected future reward from state s under policy π
# paper: "value" (Box 1, eq. 1); γ is the discount factor
def value_function_bellman(
    reward: float,
    next_value: float,
    gamma: float = 0.95,
) -> float:
    """Bellman equation: V(s) = E[r_t + γ·V(s_{t+1})]  (Box 1, eq. 2)."""
    return reward + gamma * next_value


def temporal_difference_error(
    reward: float,
    current_value: float,
    next_value: float,
    gamma: float = 0.95,
) -> float:
    """δ_t = r_t + γ·V̂_{t+1} − V̂_t  (Box 1, eq. 3).

    The core RPE hypothesis: phasic dopamine neuron firing reports δ_t.
    Positive δ → reward better than expected; negative δ → worse than expected.
    """
    return reward + gamma * next_value - current_value


@dataclass
class LinearValueApproximator:
    """V̂_t = w · f(s_t)  (Box 1, eq. 5).

    paper: linear function approximation; w are modifiable weights,
    f(s) are 'feature functions' over states.
    """
    weights: npt.NDArray[np.float64]

    def predict(self, features: npt.NDArray[np.float64]) -> float:
        """V̂(s) = w^T · f(s)."""
        return float(np.dot(self.weights, features))

    def update(
        self,
        features: npt.NDArray[np.float64],
        td_error: float,
        alpha: float = 0.1,
    ) -> None:
        """w ← w + α · δ · f(s_t)  (Box 1, eq. 4).

        Gradient of linear V̂ w.r.t. w is just the feature vector f(s_t).
        """
        self.weights += alpha * td_error * features


# ── Dopamine ramps: value decay model (§ "Why does dopamine ramp up?") ───────

def rpe_as_value_derivative(
    v_next: float,
    v_current: float,
) -> float:
    """δ_t ≈ V̂_{t+1} − V̂_t when γ ≈ 1 and no reward mid-trajectory.

    Key insight: RPE ramps when the value function approximation is convex
    (slope increasing with proximity to reward).  §"Why does dopamine ramp up?"
    """
    return v_next - v_current


@dataclass
class UncertaintyKernel:
    """p(t | τ): posterior over objective time given noisy internal timekeeping τ.

    paper: 'uncertainty kernel' — the distribution of actual times likely given
    the animal's time estimate.  §"Why does dopamine ramp up?", eq. after ref. 89.

    With noisy timekeeping, the smoothed value estimate V̂_τ = ∫ V̂_t · p(t|τ) dt
    overestimates true value V̂_t when V̂ is convex (Jensen's inequality).
    """
    std: float = 1.0  # width of temporal uncertainty; grows with elapsed time

    def smooth_value(
        self,
        value_fn: Callable[[float], float],
        tau: float,
        n_samples: int = 200,
    ) -> float:
        """V̂_τ = E_{p(t|τ)}[V̂_t]; Gaussian uncertainty kernel."""
        rng = np.random.default_rng(0)
        times = rng.normal(tau, self.std, n_samples)
        return float(np.mean([value_fn(t) for t in times]))


def value_decay_rpe(
    td_error: float,
    value_current: float,
    sensory_informativeness: float,
    lambda_decay: float = 0.1,
) -> float:
    """Modified TD error with value-decay correction  (ref. 22, Mikhael et al. 2022).

    δ_corrected = δ_t − λ · I(sensory) · V̂_t

    paper: "decay value estimates in proportion to the informativeness of sensory
    feedback" to correct Jensen's-inequality bias.  Produces asymptotically nonzero,
    ramping RPEs in spatial navigation but zero ramps in Pavlovian tasks (no
    sensory feedback → I = 0 → no decay term).
    """
    return td_error - lambda_decay * sensory_informativeness * value_current


# ── Box 2: Successor Representation (SR) ─────────────────────────────────────

# M(s, s') = E[Σ_{k=0}^∞ γ^k · I(s_{t+k} = s') | s_t = s]
# paper: 'predictive map'; discounted expected state occupancy  (Box 2)

@dataclass
class SuccessorRepresentation:
    """M ∈ R^{n_states × n_states}: discounted future state visitation.

    Value decomposes as V(s) = M(s, :) · R  (Box 2, eq. 1).
    Separates structure of the environment (M) from reward function (R),
    allowing fast value recomputation when rewards change but transitions don't.
    """
    n_states: int
    gamma: float = 0.95
    alpha: float = 0.1
    # M[s, s'] estimates discounted expected visits to s' from s
    M: npt.NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        self.M = np.eye(self.n_states, dtype=np.float64)  # initialise to identity

    def value(self, reward_fn: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """V = M · R  (Box 2, eq. 1)."""
        return self.M @ reward_fn

    def td_update(self, state: int, next_state: int) -> None:
        """M(s, :) ← M(s, :) + α · [I(s') + γ·M(s', :) − M(s, :)]  (Box 2, eq. 4).

        paper: 'vector-valued prediction error'; one component per possible state.
        This is the generalized prediction error (GPE) that dopamine is hypothesized
        to encode when representing sensory feature predictions (Box 2, eq. 5).
        """
        indicator = np.zeros(self.n_states)
        indicator[next_state] = 1.0
        gpe = indicator + self.gamma * self.M[next_state] - self.M[state]
        self.M[state] += self.alpha * gpe

    def generalized_prediction_error(
        self,
        state: int,
        next_state: int,
    ) -> npt.NDArray[np.float64]:
        """δ_t^{SR} = I(s') + γ·M(s', :) − M(s, :)  (Box 2, eq. 5).

        paper: vector rather than scalar error; "opens the door to partially
        explaining the diverse tuning profiles of dopamine neurons" (§sensory features).
        """
        indicator = np.zeros(self.n_states)
        indicator[next_state] = 1.0
        return indicator + self.gamma * self.M[next_state] - self.M[state]  # type: ignore[no-any-return]


# ── Generalized Value Function and dopamine heterogeneity (Fig. 4) ────────────

@dataclass
class GeneralizedValueFunction:
    """V^π(s; g) = E[Σ γ^k · g_{t+k} | s_t = s, π]  (Fig. 4 caption).

    paper: 'generalized value function'; g_t is the 'cumulant' — any quantity of
    interest (reward magnitude, sensory identity, motor feature, threat signal).
    Different dopamine neuron populations (or distributed population codes) report
    generalized prediction errors for different cumulants.
    """
    cumulant_name: str   # e.g. "reward_magnitude", "flavor_identity", "threat"
    weights: npt.NDArray[np.float64]

    def predict(self, features: npt.NDArray[np.float64]) -> float:
        return float(np.dot(self.weights, features))

    def gpe(
        self,
        cumulant: float,
        features_now: npt.NDArray[np.float64],
        features_next: npt.NDArray[np.float64],
        gamma: float = 0.95,
    ) -> float:
        """Generalized prediction error for this cumulant channel."""
        return cumulant + gamma * self.predict(features_next) - self.predict(features_now)


# ── Box 4: Phasic/Tonic duality via Average-Reward RL ────────────────────────

@dataclass
class AverageRewardTDAgent:
    """Dual-channel model linking phasic RPE to tonic average-reward estimate (Box 4).

    paper: differential value Ṽ(s) = V(s) − ρ̄ (where ρ̄ is asymptotic avg reward).
    Phasic dopamine → δ_t (RPE referenced to average reward).
    Tonic dopamine  → ρ̂_t (time-integral / accumulator of phasic signals).

    Ref: Wan et al. (2021); Box 4.
    """
    avg_reward: float = 0.0    # ρ̂_t: tonic dopamine proxy
    eta: float = 0.2           # step-size for average-reward update
    alpha: float = 0.1         # learning rate for differential value
    n_features: int = 4
    weights: npt.NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        self.weights = np.zeros(self.n_features)

    def average_reward_rpe(
        self,
        reward: float,
        features_now: npt.NDArray[np.float64],
        features_next: npt.NDArray[np.float64],
    ) -> float:
        """δ_t = r_t − ρ̂_t + Ṽ_{t+1} − Ṽ_t  (Box 4, eq. 3).

        No discount (γ = 1) in average-reward formulation;
        ρ̂_t replaces the discounting role.
        """
        v_now  = float(np.dot(self.weights, features_now))
        v_next = float(np.dot(self.weights, features_next))
        return reward - self.avg_reward + v_next - v_now

    def update(
        self,
        reward: float,
        features_now: npt.NDArray[np.float64],
        features_next: npt.NDArray[np.float64],
    ) -> float:
        """Update both channels with the same δ_t (Box 4).

        Tonic accumulates: ρ̂_{t+1} = ρ̂_t + η · δ_t
        Value weights:     w ← w + α · δ_t · f(s_t)
        Returns δ_t so caller can inspect the phasic signal.
        """
        delta = self.average_reward_rpe(reward, features_now, features_next)
        self.avg_reward += self.eta * delta          # tonic update
        self.weights    += self.alpha * delta * features_now  # phasic update
        return delta


# ── Action prediction error (§ motor features; ref. 72) ──────────────────────

def action_prediction_error(
    action_taken: int,
    action_probs: Sequence[float],
) -> float:
    """'Action surprise': deviation of sampled action from highest-probability action.

    paper: APE = −log P(action_taken | policy); signal is nonspecific
    (any low-probability action evokes it) and is value-free.
    Explains why motor dopamine signals don't distinguish movement types (§motor).
    Decreases with practice as actions become more reliable (less surprising).
    Ref 72: action prediction errors in dopamine projections to tail of striatum.
    """
    p = action_probs[action_taken]
    return -math.log(max(p, 1e-9))


# ── Novelty bonus and exploration (§ sensory features; ref. 35) ───────────────

def novelty_bonus_rpe(
    base_rpe: float,
    is_novel: bool,
    bonus_magnitude: float = 0.5,
) -> float:
    """RPE + exploration bonus for novel stimuli (Kakade & Dayan 2002, ref. 35).

    paper: "novelty responses might reflect an exploration bonus added to the RPE,
    possibly due to the optimistic initialization of value estimates."
    Threat contexts may use a novelty *penalty* instead (posterior striatum, ref. 36-37).
    """
    bonus = bonus_magnitude if is_novel else 0.0
    return base_rpe + bonus


# ── Perceived saliency hypothesis (§ Beyond RPEs; refs. 91-92) ───────────────

def perceived_saliency(
    stimulus_intensity: float,   # physical property; higher = more salient
    attentional_value: float,    # cognitive; higher when stimulus is novel
) -> float:
    """Perceived saliency = stimulus_saliency × attentional_value  (ref. 91).

    paper: alternative to RPE; predicts dopamine increases for *both* appetitive
    and aversive stimuli, and for omission of expected aversive stimuli
    (absence of predicted stimulus is perceived as novel → high attentional value).
    Cannot be explained by unsigned RPE (because receipt > omission if magnitudes matched).
    """
    return stimulus_intensity * attentional_value


# ── Projection-specific / labeled-line functional diversity (Box 3) ──────────

@dataclass
class DopamineProjection:
    """Model of a single anatomically distinct dopamine projection (Box 3).

    paper: functional diversity arises from both (a) signal content and
    (b) downstream receptor type (D1R vs D2R).
    Examples: VTA-lateral-shell ≈ classic RPE; VTA-medial-shell ≈ motivational state;
    posterior striatum ≈ threat prediction error (ref. 37).
    """
    name: str                    # e.g. "VTA→ventral_striatum_lateral"
    cumulant: str                # what this projection encodes
    d1r_targets: bool = True     # D1R: Go / direct pathway (promotes action)
    d2r_targets: bool = False    # D2R: NoGo / indirect pathway (inhibits action)

    def downstream_effect(self, dopamine_signal: float) -> str:
        """Qualitative effect on downstream circuit (Box 3, §action selection)."""
        if dopamine_signal > 0:
            return "Go (D1R activation promotes action)" if self.d1r_targets else "inhibited"
        else:
            return "NoGo (D2R-mediated suppression)" if self.d2r_targets else "no effect"


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_td_learning_basic() -> None:
    # illustrates Box 1: TD update reduces prediction error across trials
    approx = LinearValueApproximator(weights=np.zeros(3))
    features = np.array([1.0, 0.5, 0.2])
    for _ in range(50):
        delta = temporal_difference_error(
            reward=1.0,
            current_value=approx.predict(features),
            next_value=0.0,  # terminal state
        )
        approx.update(features, delta)
    # after learning, V̂ should be near 1.0
    assert approx.predict(features) > 0.8


def test_example_rpe_ramp_convex_value() -> None:
    # illustrates §ramp: RPE ramps when value function is convex
    # simulate 10 steps approaching reward; value is quadratic (convex)
    n_steps = 10
    values = [(t / n_steps) ** 2 for t in range(n_steps + 1)]  # convex
    rpes = [
        rpe_as_value_derivative(values[t + 1], values[t])
        for t in range(n_steps)
    ]
    # each RPE should be larger than the previous (ramping)
    assert all(rpes[i] <= rpes[i + 1] for i in range(len(rpes) - 1))


def test_example_value_decay_zero_in_pavlovian() -> None:
    # illustrates §ramp value-decay model: no ramp when sensory_informativeness = 0
    td_err = 0.5
    rpe = value_decay_rpe(td_err, value_current=1.0, sensory_informativeness=0.0)
    assert rpe == td_err  # Pavlovian: no decay correction


def test_example_sr_vector_gpe() -> None:
    # illustrates Box 2: SR TD update produces vector-valued prediction error
    sr = SuccessorRepresentation(n_states=4)
    gpe = sr.generalized_prediction_error(state=0, next_state=1)
    assert gpe.shape == (4,)
    assert gpe[1] == 1.0 + sr.gamma * sr.M[1, 1] - sr.M[0, 1]


def test_example_sr_value_decomposition() -> None:
    # illustrates Box 2: V = M · R; reward change is fast after SR is learned
    sr = SuccessorRepresentation(n_states=3, gamma=0.9)
    # learn M by simulating a chain 0→1→2→0...
    trajectory = [0, 1, 2, 0, 1, 2, 0]
    for t in range(len(trajectory) - 1):
        sr.td_update(trajectory[t], trajectory[t + 1])
    rewards = np.array([0.0, 0.0, 1.0])
    values = sr.value(rewards)
    assert values[2] > values[0]   # state 2 (gives reward) has highest value


def test_example_generalized_value_function() -> None:
    # illustrates Fig. 4: different cumulants → different GPE channels
    n_features = 4
    flavor_gvf  = GeneralizedValueFunction("flavor_identity",  np.zeros(n_features))
    threat_gvf  = GeneralizedValueFunction("threat_prediction", np.zeros(n_features))
    f_now  = np.array([1.0, 0.0, 0.5, 0.2])
    f_next = np.array([0.8, 0.1, 0.4, 0.3])
    # different cumulant values produce independently evolving GPE channels
    gpe_flavor = flavor_gvf.gpe(cumulant=0.3, features_now=f_now, features_next=f_next)
    gpe_threat = threat_gvf.gpe(cumulant=0.9, features_now=f_now, features_next=f_next)
    assert gpe_flavor != gpe_threat


def test_example_phasic_tonic_dual_channel() -> None:
    # illustrates Box 4: same δ_t updates both phasic weights and tonic avg reward
    agent = AverageRewardTDAgent(n_features=3)
    f_now  = np.array([1.0, 0.0, 0.0])
    f_next = np.array([0.0, 1.0, 0.0])
    for _ in range(100):
        agent.update(reward=1.0, features_now=f_now, features_next=f_next)
    # tonic channel should converge toward actual reward rate
    assert abs(agent.avg_reward - 1.0) < 0.5


def test_example_action_prediction_error() -> None:
    # illustrates §motor: action surprise is high for low-probability actions
    probs_practiced = [0.95, 0.03, 0.02]   # well-learned policy
    probs_novel     = [0.34, 0.33, 0.33]   # uncertain policy
    # taking the rare action (index 1) from a practiced policy = high surprise
    ape_practiced = action_prediction_error(1, probs_practiced)
    ape_novel     = action_prediction_error(1, probs_novel)
    assert ape_practiced > ape_novel


def test_example_novelty_bonus() -> None:
    # illustrates §sensory: novelty adds an exploration bonus to RPE
    base = 0.0
    novel_rpe    = novelty_bonus_rpe(base, is_novel=True)
    familiar_rpe = novelty_bonus_rpe(base, is_novel=False)
    assert novel_rpe > familiar_rpe


def test_example_perceived_saliency_aversive() -> None:
    # illustrates §beyond RPEs: aversive stimuli can drive high saliency
    # even when reward value is negative — due to high attentional value
    aversive_saliency = perceived_saliency(stimulus_intensity=0.8, attentional_value=1.5)
    neutral_saliency  = perceived_saliency(stimulus_intensity=0.2, attentional_value=0.1)
    assert aversive_saliency > neutral_saliency


def test_example_labeled_line_projection() -> None:
    # illustrates Box 3: D1R vs D2R projection determines sign of behavioral effect
    vta_lateral = DopamineProjection(
        name="VTA→ventral_striatum_lateral",
        cumulant="reward_RPE",
        d1r_targets=True,
        d2r_targets=False,
    )
    pos_effect = vta_lateral.downstream_effect(dopamine_signal=1.0)
    assert "Go" in pos_effect


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: Bellman equation for differential (average-reward) value — math is in Box 4
#            but implementing convergence proofs (Wan et al. 2021) adds no code insight
# uncovered: opponent actor learning (OpAL) model (ref. 86) — would require separate
#            direct/indirect pathway weight vectors; skipped as tangential to main thesis
# uncovered: MoSeq behavioral syllable extraction (ref. 100) — deep learning pipeline,
#            not a concept the paper introduces; cited as enabling technology only
# uncovered: PKA/D1R/D2R biochemical signaling cascades (§new methods, ref. 98-99) —
#            sub-cellular dynamics; code adds little beyond a state-machine sketch
# uncovered: causal inference / retrospective inference hypothesis (ref. 95) — model
#            is described qualitatively; no equations given in paper for formalization
# uncovered: adaptive learning rate model (ref. 97, Coddington et al. 2023) —
#            distinguishes preparatory vs reactive behavior; own paper is the right place
# uncovered: distributional RL / opponent striatal circuit (ref. 107-108, Dabney et al.) —
#            cited but not developed in this paper
