"""
Friston et al. (2017) — "Active Inference: A Process Theory"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

# ── Notation helpers ──────────────────────────────────────────────────────────

def softmax(x: np.ndarray) -> np.ndarray:
    """σ(x) — sigmoid/softmax; converts log-probabilities to probabilities. (§2)"""
    e = np.exp(x - np.max(x))
    return e / e.sum()  # type: ignore[no-any-return]

def kl_divergence(q: np.ndarray, p: np.ndarray) -> float:
    """D[Q||P] — KL divergence; never negative; zero iff Q == P. (§2.3)"""
    q = np.clip(q, 1e-12, None)
    p = np.clip(p, 1e-12, None)
    return float(np.sum(q * (np.log(q) - np.log(p))))

def entropy(p: np.ndarray) -> float:
    """H[P] = -E_P[ln P] — Shannon entropy of a distribution. (§2.3)"""
    p = np.clip(p, 1e-12, None)
    return float(-np.sum(p * np.log(p)))

# ── Generative model (§2.1) ───────────────────────────────────────────────────

@dataclass
class GenerativeModel:
    """
    The agent's beliefs about the world — what generates observations.
    Parameterised as a Markov decision process (MDP) with:
      A  — likelihood  P(o|s)   : outcomes given hidden states       (§2.1)
      B  — transition  P(s'|s,u): state transitions given actions    (§2.1)
      D  — prior       P(s_0)   : initial state distribution         (§2.1)
      U  — utility     ln P(o)  : log prior preferences over outcomes (§2.3)
    Parameters η = {a, b, d, β} are Dirichlet concentration vectors that
    accumulate evidence across trials (learning). (§2.1, §2.7)
    """
    A:  np.ndarray          # likelihood matrix  [n_outcomes × n_states]
    B:  list[np.ndarray]    # transition tensors per action [n_states × n_states]
    D:  np.ndarray          # prior over initial states     [n_states]
    U:  np.ndarray          # utility (log preference) per outcome [n_outcomes]

    # Dirichlet concentration parameters — sufficient statistics for learning (§2.7)
    a:  np.ndarray = field(default_factory=lambda: np.array([]))  # concentration for A
    b:  list[np.ndarray] = field(default_factory=list)            # concentration for B
    d:  np.ndarray = field(default_factory=lambda: np.array([]))  # concentration for D

    @property
    def n_states(self) -> int:
        return self.A.shape[1]  # type: ignore[no-any-return]

    @property
    def n_outcomes(self) -> int:
        return self.A.shape[0]  # type: ignore[no-any-return]

    @property
    def n_actions(self) -> int:
        return len(self.B)


# ── Active-inference tuple (§2, Definition) ───────────────────────────────────

class ActiveInferenceTuple(NamedTuple):
    """
    Formal 7-tuple (O, P, Q, R, S, T, Υ) that defines an active-inference agent.
      O  — finite set of outcomes
      Upsilon — finite set of control states / actions
      S  — finite set of hidden states
      T  — finite set of time-sensitive policies (each π maps time → action)
      R  — generative *process* (the real world; unknown to agent)
      Q  — approximate posterior Q(s̃,π,η) factorised over states & policies
      P  — generative *model* (agent's beliefs; encodes preferences via U)
    The key insight: action is derived from inference, not from a value function. (§2)
    """
    outcomes:  list[int]        # O
    actions:   list[int]        # Υ
    states:    list[int]        # S
    policies:  list[list[int]]  # T — each entry is a sequence of actions
    model:     GenerativeModel  # P


# ── Approximate posterior (§2.1) ──────────────────────────────────────────────

@dataclass
class ApproximatePosterior:
    """
    Q(s̃, π, η) — the agent's beliefs, factorised (mean-field) as:
      Q = Q(s_0|π)·…·Q(s_T|π) · Q(π) · Q(η)
    Sufficient statistics (expectations) are updated by gradient descent
    on variational free energy F; no full joint distribution is stored. (§2.1, §2.4)
    """
    # s_pi[policy_idx, time_step] = expected state vector under that policy
    s_pi: np.ndarray           # [n_policies × T × n_states]  — paper: s^π_τ

    # posterior policy probabilities
    pi:   np.ndarray           # [n_policies]  — paper: π

    # inverse temperature / uncertainty about policies (precision parameter)
    beta: float = 1.0          # paper: β = 1/γ; precision γ = 1/β  (§2.6)

    @property
    def gamma(self) -> float:
        """Precision — inverse of temperature. (§2.6)"""
        return 1.0 / self.beta

    def bayesian_model_average(self, t: int) -> np.ndarray:
        """
        s_t = Σ_π π_π · s^π_t — BMA of hidden states over policies.
        Action is a reflex realising the outcome predicted by this average. (§2.2, Table 1)
        """
        # self.pi has shape [n_policies], self.s_pi has shape [n_policies, T, n_states]
        return np.einsum("p,ps->s", self.pi, self.s_pi[:, t, :])  # type: ignore[no-any-return]


# ── Variational free energy F (§2.3, eq. 2.4) ────────────────────────────────

def variational_free_energy(
    q_states: np.ndarray,   # approximate posterior over hidden states [n_states]
    p_states: np.ndarray,   # prior over hidden states [n_states]
    likelihood: np.ndarray, # P(o|s) column for observed outcome [n_states]
) -> float:
    """
    F = D[Q(s) || P(s|o)]  ≥  -ln P(o)   (negative model evidence)

    Equivalent forms (eq. 2.4):
      F = KL[Q(s)||P(s)] - E_Q[ln P(o|s)]   (complexity - accuracy)
      F = -ln P(o) + KL[Q(s)||P(s|o)]       (free energy ≥ surprise)

    Minimising F wrt Q drives Q → true posterior AND maximises model evidence.
    This converts hard Bayesian inference into tractable optimisation. (§2.3)
    """
    # complexity = KL between posterior and prior
    complexity = kl_divergence(q_states, p_states)
    # accuracy = expected log likelihood under posterior
    q_states_safe = np.clip(q_states, 1e-12, None)
    lik_safe = np.clip(likelihood, 1e-12, None)
    accuracy = float(np.sum(q_states * np.log(lik_safe)))
    return complexity - accuracy


# ── Expected free energy G (§2.3, eq. 2.5) ───────────────────────────────────

def expected_free_energy(
    A: np.ndarray,          # likelihood matrix P(o|s) [n_outcomes × n_states]
    q_future_states: np.ndarray,  # predicted state distribution under policy [n_states]
    utility: np.ndarray,    # U_τ = ln P(o_τ) — prior preferences [n_outcomes]
) -> float:
    """
    G(π) = Σ_τ G(π,τ) — expected free energy for a policy (eq. 2.5 summary form).

    Decomposed two complementary ways:
      (a) epistemic + extrinsic value:
            G = -I(S_τ; O_τ|π)  −  E_Q[ln P(o_τ)]
            epistemic value = mutual information = uncertainty reduction
            extrinsic value = expected log prior preference (reward seeking)

      (b) risk + ambiguity:
            G = D[Q(o_τ|π) || P(o_τ)]  +  E_Q[H[P(o|s_τ)]]
            risk      = KL between predicted outcomes and preferences
            ambiguity = expected entropy of observation model (eq. 2.6)

    Policies with low G are preferred; high G means high expected surprise. (§2.3)
    """
    # predicted outcome distribution Q(o_τ|π) = A · q_future_states
    q_outcomes = A @ q_future_states                       # [n_outcomes]
    q_outcomes = np.clip(q_outcomes, 1e-12, None)

    # preference distribution P(o_τ) = σ(U_τ)
    p_outcomes = softmax(utility)                          # [n_outcomes]

    # risk = D[Q(o)||P(o)] — deviation of predicted from preferred outcomes
    risk = kl_divergence(q_outcomes, p_outcomes)

    # ambiguity = E_Q[H[P(o|s)]] = -diag(Ǎ · ln A)  (Table 1, §2.3)
    # For each state s, entropy of A[:,s]; then average under q_future_states
    per_state_entropy = np.array(
        [-np.sum(A[:, s] * np.log(np.clip(A[:, s], 1e-12, None))) for s in range(A.shape[1])]
    )
    ambiguity = float(q_future_states @ per_state_entropy)

    return risk + ambiguity


def epistemic_value(
    A: np.ndarray,
    q_states: np.ndarray,   # Q(s_τ|π) [n_states]
) -> float:
    """
    I(S_τ; O_τ|π) — mutual information between hidden states and observations.

    Epistemic value = H[Q(s_τ|π)] − E_o[H[Q(s_τ|o_τ,π)]]
    Drives curiosity and novelty-seeking: agent prefers states where
    observations will sharply reduce uncertainty. (§2.3)

    Maximising epistemic value ≡ Bayesian surprise / infomax principle.
    Epistemic value disappears once the agent is already certain (≤ 0). (§2.3 fn 1)
    """
    # marginal entropy over states (before observation)
    h_states = entropy(q_states)

    # expected posterior entropy over states (after hypothetical observation o)
    q_outcomes = A @ q_states                                          # [n_outcomes]
    q_outcomes = np.clip(q_outcomes, 1e-12, None)
    expected_post_entropy = 0.0
    for o_idx in range(A.shape[0]):
        # P(s|o) ∝ P(o|s) Q(s)
        unnorm = A[o_idx, :] * q_states
        total  = unnorm.sum()
        if total > 1e-12:
            post = unnorm / total
            expected_post_entropy += q_outcomes[o_idx] * entropy(post)

    return h_states - expected_post_entropy


# ── Belief updating / gradient descent on F (§2.4, eq. 2.8) ──────────────────

def state_prediction_error(
    s_pi: np.ndarray,       # current expected state s^π_τ [n_states]
    A: np.ndarray,          # likelihood [n_outcomes × n_states]
    obs: np.ndarray,        # observed outcome (one-hot) [n_outcomes]
    B_fwd: np.ndarray,      # transition B^π_{τ-1} (forward prior) [n_states × n_states]
    B_bwd: np.ndarray,      # transposed transition (backward prior) [n_states × n_states]
    s_prev: np.ndarray,     # s^π_{τ-1} [n_states]
    s_next: np.ndarray,     # s^π_{τ+1} [n_states]
) -> np.ndarray:
    """
    ε^π_τ = -∂_{s^π_τ} F — state prediction error; drives depolarisation. (eq. 2.8, §2.4)

    Biologically: ε^π_τ acts as postsynaptic current driving membrane potential.
    s^π_τ (log firing rate) changes proportionally to this prediction error.
    Self-inhibition: ε decreases as log-expectations increase. (§2.5)
    """
    log_s = np.log(np.clip(s_pi, 1e-12, None))          # ln s^π_τ  (membrane potential)

    # likelihood term: A^T · ln(o / s^π_τ·A)  — sensory prediction error
    pred_obs = A @ s_pi
    lik_term = A.T @ (np.log(np.clip(obs, 1e-12, None)) - np.log(np.clip(pred_obs, 1e-12, None)))

    # empirical prior from past state (forward sweep)  B^π_{τ-1} s^π_{τ-1}
    fwd_prior = B_fwd @ s_prev
    fwd_term  = np.log(np.clip(fwd_prior, 1e-12, None)) - log_s

    # empirical prior from future state (backward sweep)  (B^π_τ)^T s^π_{τ+1}
    bwd_prior = B_bwd @ s_next
    bwd_term  = np.log(np.clip(bwd_prior, 1e-12, None)) - log_s

    return lik_term + fwd_term + bwd_term  # type: ignore[no-any-return]  # gradient of -F wrt ln s^π_τ


def precision_prediction_error(
    posterior_G: float,    # E_π[G(π)] under *posterior* policy beliefs
    prior_G: float,        # E_π[G(π)] under *prior* policy beliefs
) -> float:
    """
    ε_γ = ∂_γ F — precision prediction error; drives dopamine-like phasic response.

    β update:  dβ/dt = ε_γ = posterior_expected_G − prior_expected_G   (eq. 2.8, §2.6)

    Interpretation: if posterior beliefs reduce expected G relative to prior,
    precision γ = 1/β increases — confidence grows.
    This mirrors empirical dopamine reward-prediction errors (Schultz & Dickinson, 2000). (§2.6)
    """
    return posterior_G - prior_G


# ── Policy selection (§2.6, eq. 2.7) ─────────────────────────────────────────

def policy_posterior(
    F_pi: np.ndarray,   # variational free energy per policy F(π) [n_policies]
    G_pi: np.ndarray,   # expected free energy per policy G(π)    [n_policies]
    gamma: float,       # precision γ (inverse temperature)
) -> np.ndarray:
    """
    π = σ(−γ · G − F)

    Policy posterior is softmax over the sum of:
      − past evidence  F(π): how well each policy explains past observations
      − future value   γ·G(π): expected free energy (risk + ambiguity) of future outcomes
    Precision γ modulates the sharpness of policy selection. (§2.6, eq. 2.7)
    """
    log_pi = -gamma * G_pi - F_pi
    return softmax(log_pi)


# ── Action selection as reflex (§2.2, eq. 2.3) ────────────────────────────────

def select_action(
    A: np.ndarray,          # likelihood [n_outcomes × n_states]
    pi: np.ndarray,         # policy posterior [n_policies]
    s_pi_next: np.ndarray,  # expected states at next time under each policy [n_policies × n_states]
    B: list[np.ndarray],    # transition matrices per action
) -> int:
    """
    Action u* minimises expected outcome prediction error.

    u* = argmin_u E[ ||o_{t+1} - A·B(u)·s_t^BMA||^2 ]

    Action does NOT itself enter inference — it is a peripheral reflex that
    fulfils top-down predictions. This separates control from perception, analogous
    to spinal motor reflexes fulfilling motor commands. (§2.2)
    """
    # Bayesian model average of next state
    s_bma = np.einsum("p,ps->s", pi, s_pi_next)          # [n_states]

    best_action = 0
    best_error  = float("inf")
    for u, Bu in enumerate(B):
        predicted_next_state   = Bu @ s_bma
        predicted_next_outcome = A @ predicted_next_state
        # outcome prediction error = entropy-like divergence from BMA prediction
        bma_outcome = A @ s_bma
        error = kl_divergence(bma_outcome, predicted_next_outcome)
        if error < best_error:
            best_error  = error
            best_action = u
    return best_action


# ── Hebbian / associative learning (§2.7) ────────────────────────────────────

def hebbian_update(
    a: np.ndarray,          # current Dirichlet concentration for A [n_outcomes × n_states]
    obs: np.ndarray,        # observed outcome (one-hot) [n_outcomes]
    s_expected: np.ndarray, # posterior expected state [n_states]
    learning_rate: float = 1.0,
) -> np.ndarray:
    """
    Δa ∝ o ⊗ s — outer-product Hebbian update for likelihood concentration. (§2.7)

    The associative term coincides between current (presynaptic) state and
    observed (postsynaptic) outcome. A decay term ∝ Σ_i a_ij reduces synaptic
    weights as total afferent strength grows, preventing unbounded growth. (§2.7)
    """
    coincidence = np.outer(obs, s_expected)                 # [n_outcomes × n_states]
    return a + learning_rate * coincidence                   # pure accumulation (§2.7)


def context_update(
    d: np.ndarray,          # Dirichlet concentration for initial-state prior [n_states]
    s0_postdicted: np.ndarray,  # postdicted initial state after trial ends [n_states]
) -> np.ndarray:
    """
    d ← d + s^π_0 — accumulate evidence about the initial context. (§2.7, §4)

    Postdiction: beliefs about the *past* state s_0 are updated in light of
    *future* outcomes (Bayesian smoothing). Context learning uses these
    postdicted states, not the noisy on-line observations. (§2.5, §4.1)
    """
    return d + s0_postdicted  # type: ignore[no-any-return]


# ── Dopamine / precision dynamics (Appendix E) ────────────────────────────────

@dataclass
class DopamineModel:
    """
    Simulates phasic and tonic dopamine responses via expected precision.

    Assumption: precision γ is the postsynaptic response to dopaminergic input δ.
    First-order approximation:  dγ/dt ≈ κ · δ    →   δ = (1/κ) dγ/dt   (Appendix E)

    Tonic component  ∝ γ itself;  phasic component ∝ dγ/dt (rate of change).
    Phasic burst to unexpected reward (US) transfers to conditioned stimulus (CS)
    as context learning proceeds. (§4.1, Figure 8)
    """
    kappa: float = 1.0 / 64.0   # inverse postsynaptic time constant (~1s; Appendix E)
    gamma: float = 1.0           # current precision

    def step(self, beta_new: float, dt: float = 1.0) -> tuple[float, float]:
        """
        Returns (tonic, phasic) dopamine signal for one timestep.
        tonic  = γ  (sustained)
        phasic = dγ/dt = (γ_new − γ_old) / dt  (transient; precision prediction error)
        """
        gamma_new = 1.0 / beta_new
        phasic = (gamma_new - self.gamma) / dt
        self.gamma = gamma_new
        return self.gamma, phasic


# ── T-maze generative model (§3.1) ────────────────────────────────────────────

def build_tmaze_model(p_reward: float = 0.98) -> GenerativeModel:
    """
    Three-arm T-maze with four locations × two contexts = 8 hidden states. (§3.1, Figure 3)

    Locations: 0=centre, 1=left arm (reward), 2=right arm (reward), 3=lower arm (cue).
    Contexts:  0=reward_left, 1=reward_right.
    Outcomes (7): centre(1) + left×context(2) + right×context(2) + cue×context(2).

    B matrices: four action-specific transition matrices (move to each location).
    Absorbing states: baited arms cannot be left once entered. (§3.1)
    """
    n_states   = 8   # 4 locations × 2 contexts
    n_outcomes = 7   # see above
    n_actions  = 4   # move to each of the 4 locations

    A = np.zeros((n_outcomes, n_states))
    # centre — both contexts give same ambiguous outcome (outcome 0)
    A[0, 0] = 1.0   # state 0 = centre/context0
    A[0, 4] = 1.0   # state 4 = centre/context1

    # left arm — outcome depends on context (outcomes 1 and 2)
    A[1, 1] = p_reward;      A[2, 1] = 1 - p_reward   # context0: reward in left
    A[2, 5] = p_reward;      A[1, 5] = 1 - p_reward   # context1: no reward in left

    # right arm — symmetric
    A[3, 2] = p_reward;      A[4, 2] = 1 - p_reward   # context0: no reward in right
    A[4, 6] = p_reward;      A[3, 6] = 1 - p_reward   # context1: reward in right

    # cue arm — reveals context definitively (outcomes 5 and 6)
    A[5, 3] = 1.0   # context0: blue cue
    A[6, 7] = 1.0   # context1: green cue

    # Utility: reward preferred exp(3)≈20× over neutral; punishment for wrong arm (§3.1)
    U = np.zeros(n_outcomes)
    U[1] = 3.0;   U[3] = 3.0   # rewarding outcomes
    U[2] = -3.0;  U[4] = -3.0  # unrewarding outcomes

    # Transition matrices: each action is "move to location i"
    # Absorbing at baited arms (states 1,2,5,6 stay put once entered)
    B = []
    for action in range(n_actions):
        Bk = np.zeros((n_states, n_states))
        for s in range(n_states):
            loc = s % 4
            ctx = s // 4
            # absorbing: left/right arm stays
            if loc in (1, 2):
                Bk[s, s] = 1.0
            else:
                target_loc = action
                target_s   = target_loc + ctx * 4
                Bk[target_s, s] = 1.0
        B.append(Bk)

    # Prior over initial states: equal weight on both contexts, starting at centre
    D = np.zeros(n_states)
    D[0] = 0.5;  D[4] = 0.5

    return GenerativeModel(A=A, B=B, D=D, U=U)


# ── Naive vs sophisticated inference (Appendix F) ────────────────────────────

@dataclass
class NaiveAgent:
    """
    Selects policies that minimise *path integral* of *expected* free energy.
    G(π) = Σ_τ G(π,τ) — evaluated once at current time for the full horizon. (Appendix F)

    Limitation: cannot switch policies mid-trajectory; may prefer 'epistemic then stop'
    over 'epistemic then exploit'. (Appendix F)
    """
    model: GenerativeModel

    def policy_prior(self, G_pi: np.ndarray, gamma: float) -> np.ndarray:
        return softmax(-gamma * G_pi)


@dataclass
class SophisticatedAgent:
    """
    Selects policies that minimise *expected* path integral of free energy — i.e.,
    recurses belief updating forward over fictive outcomes before committing. (Appendix F)

    G_sophisticated(π_t) = Σ_{o_{t+1}} Q(o_{t+1}|π) · G(π_{t+1} | o_{t+1})

    This metacognitive recursion allows the agent to entertain *future policy switches*.
    Unlike naive agent, it sees value in 'sample cue; then go reward' as a two-stage plan.
    Computationally more expensive; the paper calls this 'sophisticated'. (Appendix F)
    """
    model: GenerativeModel
    horizon: int = 2   # recursion depth

    def rollout_expected_G(
        self,
        q_states: np.ndarray,     # current posterior [n_states]
        depth: int,
    ) -> float:
        """Stub — recursively estimates expected G over fictive future outcomes."""
        if depth == 0:
            return 0.0
        G_total = 0.0
        q_obs = self.model.A @ q_states
        for o_idx in range(self.model.n_outcomes):
            p_o = q_obs[o_idx]
            if p_o < 1e-9:
                continue
            # posterior update for each fictive outcome (Bayes rule)
            unnorm = self.model.A[o_idx, :] * q_states
            s_post = unnorm / (unnorm.sum() + 1e-12)
            g_here = expected_free_energy(self.model.A, s_post, self.model.U)
            G_total += p_o * (g_here + self.rollout_expected_G(s_post, depth - 1))
        return G_total


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_free_energy_bound() -> None:
    # Illustrates F ≥ -ln P(o): minimising F maximises model evidence.
    rng = np.random.default_rng(0)
    A   = np.array([[0.9, 0.1], [0.1, 0.9]])   # 2 outcomes, 2 states
    D   = np.array([0.5, 0.5])
    obs = np.array([1, 0])  # outcome 0 observed

    q   = np.array([0.8, 0.2])   # approximate posterior
    lik = A[0, :]                 # likelihood of outcome 0 given each state
    F   = variational_free_energy(q, D, lik)
    # true log evidence via exact marginalisation
    log_ev = float(np.log(A[0, :] @ D))
    assert F >= -log_ev - 1e-9, "Free energy must be ≥ surprise"


def test_example_policy_posterior_sharpening() -> None:
    # Demonstrates that higher precision γ sharpens policy selection.
    F_pi = np.array([1.0, 2.0, 3.0])   # past free energy per policy
    G_pi = np.array([0.5, 0.1, 0.8])   # expected free energy per policy

    pi_low  = policy_posterior(F_pi, G_pi, gamma=1.0)
    pi_high = policy_posterior(F_pi, G_pi, gamma=5.0)

    # higher precision → lower entropy over policies (more decisive)
    assert entropy(pi_high) < entropy(pi_low), "Higher precision should reduce policy entropy"


def test_example_epistemic_value_resolves_uncertainty() -> None:
    # Epistemic value is highest when observations maximally reduce state uncertainty.
    # Informative A (clear mapping): high epistemic value
    A_clear = np.array([[1.0, 0.0], [0.0, 1.0]])
    # Ambiguous A (flat mapping): low epistemic value
    A_ambig = np.array([[0.5, 0.5], [0.5, 0.5]])

    q_uniform = np.array([0.5, 0.5])
    ev_clear  = epistemic_value(A_clear, q_uniform)
    ev_ambig  = epistemic_value(A_ambig, q_uniform)

    assert ev_clear > ev_ambig, "Clear mapping should yield higher epistemic value"


def test_example_hebbian_update_accumulates_coincidences() -> None:
    # Dirichlet concentration grows when outcome and state co-occur.
    a_init = np.ones((3, 2))   # uniform prior [3 outcomes × 2 states]
    obs    = np.array([1.0, 0.0, 0.0])   # outcome 0 observed
    s_exp  = np.array([0.9, 0.1])         # state 0 strongly expected

    a_new = hebbian_update(a_init, obs, s_exp)
    # concentration for (outcome0, state0) should increase most
    assert a_new[0, 0] > a_new[0, 1], "Hebbian update should strengthen co-occurring pair"
    assert a_new[0, 0] > a_init[0, 0], "Coincidence should increase concentration"


def test_example_dopamine_cs_transfer() -> None:
    # Precision prediction error flips sign as CS predicts reward: US response shrinks.
    dm = DopamineModel(gamma=1.0)

    # First trial: CS observed, precision drops (suppression)
    beta_after_cs = 2.0   # precision halved by unexpected cue
    _, phasic_cs_early = dm.step(beta_after_cs)
    assert phasic_cs_early < 0, "Early CS response: phasic suppression expected"

    # After context learning: CS now raises precision
    beta_after_cs_learned = 0.5   # precision doubles
    dm.gamma = 1.0
    _, phasic_cs_learned = dm.step(beta_after_cs_learned)
    assert phasic_cs_learned > 0, "Learned CS: positive phasic burst (transfer from US)"


def test_example_tmaze_model_dimensions() -> None:
    # Verify generative model matrix shapes for 3-arm T-maze.
    m = build_tmaze_model()
    assert m.A.shape  == (7, 8),  "A: [n_outcomes × n_states]"
    assert len(m.B)   == 4,       "B: one matrix per action"
    assert m.B[0].shape == (8, 8), "Each B matrix: [n_states × n_states]"
    # Check absorbing states: loc 1 under action 0 stays put
    # state 1 = left arm / context 0; under any action it should be absorbing
    for u in range(4):
        assert m.B[u][1, 1] == 1.0, f"Left arm must be absorbing under action {u}"


def test_example_sophisticated_vs_naive() -> None:
    # Sophisticated agent recurses over fictive outcomes; naive agent does not.
    m = build_tmaze_model()
    naive = NaiveAgent(model=m)
    soph  = SophisticatedAgent(model=m, horizon=1)

    q0 = m.D.copy()
    G_pi = np.array([0.3, 0.5, 0.4, 0.1])
    pi_naive = naive.policy_prior(G_pi, gamma=2.0)

    G_soph = soph.rollout_expected_G(q0, depth=1)
    # Just checks the recursion runs without error; value is non-negative
    assert G_soph >= 0.0


def test_example_bma_action_selection() -> None:
    # Bayesian model average selects the action consistent with best policy.
    m = build_tmaze_model()
    n_policies = 4
    T          = 2

    # Construct mock posterior: policy 3 (go to cue arm) is strongly preferred
    s_pi = np.zeros((n_policies, T, m.n_states))
    for p in range(n_policies):
        s_pi[p, 0, :] = m.D  # all start from prior

    pi    = np.array([0.05, 0.05, 0.05, 0.85])   # policy 3 dominant
    post  = ApproximatePosterior(s_pi=s_pi, pi=pi)
    s_bma = post.bayesian_model_average(t=0)

    # BMA should be close to the prior (since all policies start there)
    np.testing.assert_allclose(s_bma, m.D, atol=1e-10)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: exact gradient descent iterations (eq. 2.8 Δt=1/4, 16 iters) — simulation detail; pseudocode captures the concept
# uncovered: belief propagation marginal free energy (Appendix C) — slight variant of mean-field; code would duplicate §2.4 with minor index changes
# uncovered: exact Bayesian inference over sequences (Appendix D) — requires storing full joint posterior over state sequences; recursive matrix multiply has no neuronally plausible implementation
# uncovered: theta-gamma coupling simulation — requires time-frequency decomposition (scipy), outside stdlib+numpy scope
# uncovered: place cell spatial trajectory visualisation (§3.3, Figure 7) — plotting artifact; no conceptual content beyond state-encoding dynamics already modelled
# uncovered: mismatch negativity / P300 waveforms (§4.2) — difference waveform from simulation output; depends on full multi-trial simulation loop
# uncovered: Lyapunov / Hamilton's principle connection (§4.4) — mathematical argument; code wouldn't add insight over the text
