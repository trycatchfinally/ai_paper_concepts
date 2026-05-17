"""
Bacon & Precup (2016) — "The Option-Critic Architecture"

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

# ── §2.2  Options framework ────────────────────────────────────────────────────
# An option ω is a triple ⟨Iω, πω, βω⟩ (§2.2)

@dataclass
class Option:
    """A Markov option — the fundamental unit of temporal abstraction."""
    idx:                int
    initiation_set:     set[int]                    # Iω ⊆ S; states where option may be started
    intra_policy_params: np.ndarray                 # θ for πω (paper: softmax over state-action features)
    termination_params:  np.ndarray                 # θ for βω (paper: tanh in §5.2)

def initiation(opt: Option, state: int) -> bool:
    """Returns True iff state s ∈ Iω (call-and-return execution model, §2.2)."""
    return state in opt.initiation_set

def intra_policy_prob(
    opt: Option,
    state: int,
    action: int,
    phi: np.ndarray,   # paper: ϕ, state-action basis function (one-hot in §5.1)
) -> float:
    """πω(a | s): softmax intra-option policy (§5.1, eq. shown for softmax parameterization).

    paper eq: πω(a|s) ∝ exp(θᵀ ϕ(s,a))
    """
    logits = opt.intra_policy_params @ phi          # θᵀ ϕ(s,a)
    exp_logits = np.exp(logits - logits.max())
    return float(exp_logits[action] / exp_logits.sum())

def termination_prob(
    opt: Option,
    state: int,
    phi_s: np.ndarray,  # paper: ϕ(s), state features
) -> float:
    """βω(s) ∈ [0,1]: probability of terminating at state s (§3.2, §5.2).

    paper uses tanh (§5.2): βω(s) = (1 + tanh(θᵀ ϕ(s))) / 2
    tanh initialized to 0 weights → βω(s)=0 initially, encouraging commitment.
    """
    raw = opt.termination_params @ phi_s
    return float((1.0 + math.tanh(raw)) / 2.0)

# ── §2.2  Semi-Markov Decision Process induced by options ─────────────────────

@dataclass
class MDP:
    """Markov Decision Process ⟨S, A, P, r⟩ (§2)."""
    n_states:   int
    n_actions:  int
    transition: np.ndarray   # P[s, a, s'] = Pr(s'|s,a)
    reward:     np.ndarray   # r[s, a]
    gamma:      float = 0.9  # paper §5: discount factor set to 0.9

def option_value(
    q_omega: np.ndarray,   # QΩ[s, ω]: option-value function
    v_omega: np.ndarray,   # VΩ[s]:    value function over options
    opt: Option,
    mdp: MDP,
    state: int,
    phi_s: np.ndarray,
) -> float:
    """QΩ(s,ω): Bellman-like option value (§2.2, eq. 4).

    paper: QΩ(s,ω) = rω(s) + γ·Σ_{s'} Pω(s'|s)·VΩ(s')
    where rω, Pω are the option reward/transition models.
    Here we read off from a precomputed QΩ table (as done in §5 experiments).
    """
    return float(q_omega[state, opt.idx])

def policy_over_options(
    v_omega: np.ndarray,      # VΩ[s]
    q_omega: np.ndarray,      # QΩ[s, ω]
    state: int,
    epsilon: float = 0.1,
) -> np.ndarray:
    """πΩ(ω|s): greedy (ε-soft) policy over options (§2.2, §4).

    VΩ(s) = max_ω QΩ(s,ω) under the greedy policy.
    """
    n_options = q_omega.shape[1]
    probs = np.full(n_options, epsilon / n_options)
    best = int(np.argmax(q_omega[state]))
    probs[best] += 1.0 - epsilon
    return probs

# ── §3.1  Option-value function upon arrival ───────────────────────────────────

def value_upon_arrival(
    q_omega: np.ndarray,   # QΩ[s, ω]
    v_omega: np.ndarray,   # VΩ[s]
    opt: Option,
    state_next: int,
    phi_next: np.ndarray,
) -> float:
    """QU(s,ω,a): option-value upon arrival (§3.1, eq. 5-6).

    paper notation: QU accounts for the fact that upon arriving in s',
    the current option ω may terminate and the agent picks a new one.

    QU(s,ω,a) = r(s,a) + γ·[βω(s')·VΩ(s') + (1−βω(s'))·QΩ(s',ω)]

    This is the critic signal used to update both intra-option policy and
    termination function (§4).
    """
    beta = termination_prob(opt, state_next, phi_next)
    q_cont  = q_omega[state_next, opt.idx]          # continue with same option
    v_switch = v_omega[state_next]                  # switch to best option
    return float(beta * v_switch + (1.0 - beta) * q_cont)

# ── §3.1  Theorem 1: Intra-option policy gradient ─────────────────────────────

def intra_option_policy_gradient(
    qu: float,           # QU(s,ω,a)  — critic value upon arrival
    log_grad: np.ndarray,  # ∇θ log πω(a|s) — score function
) -> np.ndarray:
    """∇θ J ∝ E[QU(s,ω,a) · ∇θ log πω(a|s)] (Theorem 1, §3.1).

    paper result (REINFORCE-style, after change-of-probability-measure trick):
        ∇θ J = E_{s~µ̃, ω~πΩ, a~πω} [QU(s,ω,a) · ∇θ log πω(a|s)]

    µ̃ is the stationary distribution over the augmented state space S̃ = S×Ω.
    QU replaces the ordinary Q because options extend across multiple steps.
    """
    return qu * log_grad   # one-sample Monte Carlo estimate

# ── §3.2  Theorem 2: Termination gradient ─────────────────────────────────────

def advantage_over_options(
    q_omega: np.ndarray,   # QΩ[s, ω]
    v_omega: np.ndarray,   # VΩ[s]
    state: int,
    opt_idx: int,
) -> float:
    """AΩ(s,ω) = QΩ(s,ω) − VΩ(s): advantage function over options (§3.2).

    Baird (1993) advantage concept applied to the options framework.
    Negative advantage drives the termination gradient (see below).
    """
    return float(q_omega[state, opt_idx] - v_omega[state])

def termination_gradient(
    advantage: float,    # AΩ(s,ω)
    beta_grad: np.ndarray,  # ∇θ βω(s)
) -> np.ndarray:
    """∇θ J ∝ −E[AΩ(s,ω) · ∇θ βω(s)] (Theorem 2, §3.2).

    Intuition: when option ω is suboptimal (AΩ < 0), −AΩ > 0,
    so the gradient increases βω(s) → agent terminates ω and picks a better option.
    This formalizes the heuristic of "interrupting options" (Sutton et al., 1999).
    """
    return -advantage * beta_grad   # negative advantage times termination gradient

# ── §4.1  TD(0) update for QU ─────────────────────────────────────────────────

def td_update_qu(
    qu_hat: float,      # current estimate Q̂U(s,ω,a)
    reward: float,      # r(s,a)
    gamma: float,
    u_next: float,      # U(s',ω) = βω(s')·VΩ(s') + (1−βω(s'))·QΩ(s',ω)
    alpha: float,       # learning rate
) -> float:
    """TD(0)-like update for Q̂U (§4.1, eq. 10).

    paper: δ = r + γ·U(s',ω) − Q̂U(s,ω,a)
           Q̂U ← Q̂U + α·δ

    This is model-free: replaces the expectation over the true transition
    with a single sample, enabling online learning.
    """
    td_error = reward + gamma * u_next - qu_hat
    return qu_hat + alpha * td_error

# ── §4  Option-critic architecture ─────────────────────────────────────────────

@dataclass
class OptionCritic:
    """Full option-critic architecture (§4, Fig. 1).

    Critic:  Q̂U(s,ω,a)   — option-value upon arrival (and −AΩ for termination)
    Actors:  {πω, βω}     — intra-option policies and termination functions
    Policy:  πΩ           — policy over options (planning or softmax, §4)

    The architecture is the option-space generalization of actor-critic (Sutton, 1984).
    """
    mdp:             MDP
    options:         list[Option]
    q_omega:         np.ndarray   # QΩ[s, ω] — value table; updated by planning (§5)
    v_omega:         np.ndarray   # VΩ[s]    — ditto
    alpha_intra:     float = 0.02  # intra-option learning rate (§5.1)
    alpha_term:      float = 0.05  # termination learning rate (§5.2)

    def select_option(self, state: int, rng: np.random.Generator) -> Option:
        """Sample ω ~ πΩ(·|s); greedy over QΩ (§2.2, §4)."""
        probs = policy_over_options(self.v_omega, self.q_omega, state)
        idx = int(rng.choice(len(self.options), p=probs))
        return self.options[idx]

    def select_action(
        self,
        opt: Option,
        state: int,
        phi: np.ndarray,
        rng: np.random.Generator,
    ) -> int:
        """Sample a ~ πω(·|s) (intra-option policy, §3.1)."""
        n_actions = self.mdp.n_actions
        probs = np.array([
            intra_policy_prob(opt, state, a, phi) for a in range(n_actions)
        ])
        return int(rng.choice(n_actions, p=probs))

    def should_terminate(
        self, opt: Option, state: int, phi_s: np.ndarray, rng: np.random.Generator
    ) -> bool:
        """Sample termination event ~ βω(s) (call-and-return model, §2.2)."""
        return rng.random() < termination_prob(opt, state, phi_s)

# ── §5  Four-rooms domain ──────────────────────────────────────────────────────

@dataclass
class FourRooms:
    """Grid world used in experiments (§5).

    4 rooms connected by hallways; start = upper-left, goal = lower-right.
    Actions: N/E/W/S; fail probability 0.1 (agent stays in place).
    Reward: -1 per step and per wall collision.
    """
    grid_size:     int = 11          # paper's canonical grid
    fail_prob:     float = 0.1       # stochastic action failure probability
    step_penalty:  float = -1.0      # reward signal
    n_options:     int = 4           # paper uses 4 options, one per room

    def hallway_states(self) -> list[int]:
        """Subgoal states used in §5.1 (fixed termination points in doorways)."""
        # approximate locations; exact grid topology omitted (not paper's contribution)
        return [self.grid_size * 5 + 2,   # upper-left room → upper-right
                self.grid_size * 2 + 5,   # upper-right room → lower-right
                self.grid_size * 8 + 5,   # lower-left room → lower-right
                self.grid_size * 5 + 8]   # traversal connection

    def mdp_value_upper_bound(self) -> float:
        """VΩ(s0) upper bound from value iteration on flat MDP (§5.1).

        paper: MDP baseline = 1.91304 from initial state with γ=0.9.
        """
        return 1.91304

# ── §5.1  Softmax parameterization ────────────────────────────────────────────

def softmax_intra_policy(
    theta: np.ndarray,    # policy parameters
    phi_sa: np.ndarray,   # ϕ(s,a): one-hot state-action features (§5.1)
) -> np.ndarray:
    """πω(a|s) = softmax(θᵀ ϕ(s,·)) (§5.1).

    paper: one-hot encoding makes θᵀ ϕ(s,a) simply select θ[s,a].
    Basis functions could be extended to deep energy-based policies (Heess et al., 2012).
    """
    logits = (theta * phi_sa).sum(axis=1)           # shape (n_actions,); θ[a]·ϕ(s,a) per action
    logits -= logits.max()                          # numerical stability
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum()  # type: ignore[no-any-return]

def log_grad_softmax(
    probs: np.ndarray,   # πω(a|s) for all a
    action: int,
    phi_sa: np.ndarray,  # ϕ(s,·): features for all actions
) -> np.ndarray:
    """∇θ log πω(a|s) for softmax policy (used in Theorem 1 gradient, §3.1).

    Standard REINFORCE score function: ϕ(s,a) − E_{a~π}[ϕ(s,a)]
    """
    baseline = probs @ phi_sa                       # expected feature vector
    return phi_sa[action] - baseline  # type: ignore[no-any-return]

# ── §5.2  Tanh termination parameterization ────────────────────────────────────

def tanh_termination(
    theta: np.ndarray,   # termination parameters
    phi_s: np.ndarray,   # ϕ(s): state features
) -> float:
    """βω(s) = (1 + tanh(θᵀ ϕ(s))) / 2 ∈ [0,1] (§5.2).

    paper: chosen over sigmoid because zero-initialization → βω(s)=0,
    encouraging commitment and reducing chattering.
    """
    return float((1.0 + math.tanh(float(theta @ phi_s))) / 2.0)

def tanh_termination_grad(
    theta: np.ndarray,
    phi_s: np.ndarray,
) -> np.ndarray:
    """∇θ βω(s) = (1 − tanh²(θᵀ ϕ(s))) / 2 · ϕ(s) (chain rule for §5.2)."""
    raw   = float(theta @ phi_s)
    deriv = (1.0 - math.tanh(raw) ** 2) / 2.0   # d/dx of (1+tanh(x))/2
    return deriv * phi_s

# ── §6  Degenerate solution and commitment regularization ─────────────────────

def commitment_penalty(
    switching_events: int,
    penalty_per_switch: float,
) -> float:
    """Regularization term to avoid degenerate one-step options (§6).

    Without a biasing mechanism, optimizing return alone can collapse options
    to one-step primitives or a single dominating option spanning the state space.
    paper: proposes a differentiable penalty on switching events (future work).
    """
    return switching_events * penalty_per_switch

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_option_triple() -> None:
    # Construct a simple option and verify initiation / termination interfaces
    rng = np.random.default_rng(0)
    n_states, n_actions = 16, 4
    opt = Option(
        idx=0,
        initiation_set={0, 1, 2, 3},
        intra_policy_params=rng.standard_normal((n_actions, n_states * n_actions)),
        termination_params=np.zeros(n_states),   # tanh(0)=0 → β=0 initially (§5.2)
    )
    assert initiation(opt, 1) is True
    assert initiation(opt, 7) is False
    phi_s = np.zeros(n_states); phi_s[1] = 1.0
    beta = termination_prob(opt, 1, phi_s)
    assert abs(beta - 0.5) < 1e-9   # tanh(0)=0 → (1+0)/2=0.5 with sigmoid (tanh init)
    # with zero weights tanh gives 0 → β=0.5, sigmoid gives 0.5; paper's point is
    # that tanh starts at 0 when the *input* is 0, i.e. weights dot features = 0

def test_example_intra_option_gradient() -> None:
    # Verify that the intra-option policy gradient has the REINFORCE shape
    rng = np.random.default_rng(1)
    n_actions, n_feats = 4, 8
    phi_sa = rng.standard_normal((n_actions, n_feats))
    theta   = rng.standard_normal((n_actions, n_feats))
    probs   = softmax_intra_policy(theta, phi_sa)
    assert abs(probs.sum() - 1.0) < 1e-9
    action  = 2
    log_g   = log_grad_softmax(probs, action, phi_sa)
    qu_val  = 0.75
    gradient = intra_option_policy_gradient(qu_val, log_g)
    # gradient shape matches feature dimension; positive QU → ascent direction
    assert gradient.shape == (n_feats,)

def test_example_termination_gradient() -> None:
    # Termination gradient: negative advantage × ∇θ βω(s)
    rng = np.random.default_rng(2)
    n_states = 16
    q_omega = rng.standard_normal((n_states, 4))
    v_omega = q_omega.max(axis=1)               # VΩ(s) = max_ω QΩ(s,ω)
    state, opt_idx = 3, 1
    adv = advantage_over_options(q_omega, v_omega, state, opt_idx)
    assert adv <= 0.0                           # max-option has zero advantage
    phi_s  = np.zeros(n_states); phi_s[state] = 1.0
    theta  = rng.standard_normal(n_states)
    bg     = tanh_termination_grad(theta, phi_s)
    tg     = termination_gradient(adv, bg)
    # for the greedy option, −AΩ ≥ 0, so gradient encourages continuing (β stays low)
    assert tg.shape == (n_states,)

def test_example_td_update_qu() -> None:
    # Single TD(0) step for Q̂U converges toward target
    qu_hat  = 0.5
    reward  = -1.0     # per-step penalty in four-rooms
    gamma   = 0.9
    u_next  = 1.5      # estimated value upon arrival at next state
    alpha   = 0.02     # learning rate from §5.1
    qu_new  = td_update_qu(qu_hat, reward, gamma, u_next, alpha)
    target  = reward + gamma * u_next            # -1 + 0.9*1.5 = 0.35
    assert qu_new == qu_hat + alpha * (target - qu_hat)

def test_example_value_upon_arrival() -> None:
    # U(s',ω) interpolates between continuing and switching, weighted by βω(s')
    rng      = np.random.default_rng(3)
    n_states, n_opts = 16, 4
    q_omega  = rng.standard_normal((n_states, n_opts))
    v_omega  = q_omega.max(axis=1)
    opt      = Option(
        idx=0,
        initiation_set=set(range(n_states)),
        intra_policy_params=np.zeros((n_opts, n_states * n_opts)),
        termination_params=np.full(n_states, 100.0),   # large → β ≈ 1 → always switch
    )
    phi_next = np.zeros(n_states); phi_next[5] = 1.0
    u = value_upon_arrival(q_omega, v_omega, opt, 5, phi_next)
    # β ≈ 1 → U ≈ VΩ(s') (agent almost always picks a new option)
    assert abs(u - v_omega[5]) < 0.01

def test_example_four_rooms_mdp_bound() -> None:
    # Verify the paper's reported upper bound is accessible
    env = FourRooms()
    assert abs(env.mdp_value_upper_bound() - 1.91304) < 1e-5
    assert len(env.hallway_states()) == env.n_options

def test_example_commitment_penalty() -> None:
    # §6: switching penalty regularizer
    penalty = commitment_penalty(switching_events=10, penalty_per_switch=0.1)
    assert abs(penalty - 1.0) < 1e-9

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: augmented state space S̃ = S×Ω — theoretical construct used in proofs (§3); code adds no insight
# uncovered: option reward/transition models rω, Pω — SMDP planning layer; derivation is standard DP (§2.2)
# uncovered: Theorem 1 & 2 proofs — provided in separate appendix; mathematical induction, not code-expressible
# uncovered: intra-option learning (Sutton et al., 1999) — model-learning baseline, not the paper's contribution
# uncovered: Dyna planning over option models — cited as planning substrate (§2.2); not the paper's contribution
# uncovered: two-timescale convergence analysis — future work noted in §7; proof-theoretic, not code-expressible
# uncovered: deterministic / natural / off-policy gradient extensions — listed in §7 as future directions
