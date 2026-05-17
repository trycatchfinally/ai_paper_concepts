"""
Watkins and Dayan (1992) — "Q-learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


# ── Markov decision process ───────────────────────────────────────────────────
# §2: the agent operates in a discrete, finite, controlled Markov process.
# paper: "At step n, the agent is equipped to register the state xₙ (∈ X)
# and can choose its action aₙ (∈ A) accordingly."
# paper: Prob[yₙ = y | xₙ, aₙ] = Pₓy[aₙ]   (transition probability)
# paper: mean reward = Rₓ(a)                  (depends only on state and action)

@dataclass(frozen=True)
class FiniteMDP:
    """
    §2: a finite discrete Markov decision process.
    paper: X is the state space; A is the action space; P and R are known in theory
    but NOT known to the Q-learning agent — it learns without a model.
    """
    n_states:  int
    n_actions: int
    P:         np.ndarray   # paper: Pₓᵧ[a]; shape (n_states, n_actions, n_states)
    R:         np.ndarray   # paper: Rₓ(a); shape (n_states, n_actions)
    gamma:     float        # paper: γ — discount factor; 0 < γ < 1


# ── Optimal value and Q-value functions ──────────────────────────────────────
# §2: the paper defines two central quantities.
#
# State-value function under policy π:
#   V^π(x) = Rₓ(π(x)) + γ Σᵧ Pₓᵧ[π(x)] V^π(y)
#
# Optimal state-value:
#   V*(x) = max_a { Rₓ(a) + γ Σᵧ Pₓᵧ[a] V*(y) }
#
# Q-values (action-values):
#   Q^π(x,a) = Rₓ(a) + γ Σᵧ Pₓᵧ[a] V^π(y)
# paper: "the Q value is the expected discounted reward for executing action a at
# state x and following policy π thereafter."
#
# Key property: V*(x) = max_a Q*(x,a)
# An optimal policy: π*(x) = argmax_a Q*(x,a)

def compute_optimal_q_values(mdp: FiniteMDP, n_iter: int = 1000) -> np.ndarray:
    """
    §2: compute Q*(x,a) via exact value iteration (requires known model).
    paper: uses Bellman optimality equation — this is what Q-learning approximates.
    """
    Q = np.zeros((mdp.n_states, mdp.n_actions))
    for _ in range(n_iter):
        V = np.max(Q, axis=1)   # paper: V_{n-1}(y) = max_b Q_{n-1}(y,b)
        Q_new = mdp.R + mdp.gamma * (mdp.P * V[np.newaxis, np.newaxis, :]).sum(axis=2)
        Q = Q_new
    return Q


# ── Q-learning update rule ────────────────────────────────────────────────────
# §2 (Equation at core): the Q-learning update.
# After observing (xₙ, aₙ, yₙ, rₙ):
#
#   Qₙ(x,a) = (1 - αₙ) Qₙ₋₁(x,a) + αₙ [rₙ + γ Vₙ₋₁(yₙ)]   if x = xₙ, a = aₙ
#   Qₙ(x,a) = Qₙ₋₁(x,a)                                       otherwise
#
# where Vₙ₋₁(y) = max_b Qₙ₋₁(y,b)
#
# paper: "By trying all actions in all states repeatedly, it learns which are
# best overall, judged by long-term discounted reward."

@dataclass
class QLearningAgent:
    """
    §2: a Q-learning agent maintaining a table Qₙ(x,a).
    paper: "a simple way for agents to learn how to act optimally in
    controlled Markovian domains."
    """
    Q:          np.ndarray    # paper: Qₙ(x,a); shape (n_states, n_actions)
    alpha:      float         # paper: αₙ — learning rate (may vary with n)
    gamma:      float         # paper: γ — discount factor
    visit_count: np.ndarray = field(default_factory=lambda: np.array([]))
    # paper: nᵢ(x,a) = index of ith visit to (x,a); used for convergence conditions


def q_update(
    agent: QLearningAgent,
    x: int,    # paper: xₙ — current state
    a: int,    # paper: aₙ — chosen action
    r: float,  # paper: rₙ — immediate reward received
    y: int,    # paper: yₙ — next state reached
) -> QLearningAgent:
    """
    §2: one Q-learning update (one episode step).
    paper: Qₙ(xₙ,aₙ) = (1-αₙ)Qₙ₋₁(xₙ,aₙ) + αₙ[rₙ + γ Vₙ₋₁(yₙ)]
    """
    v_next = float(np.max(agent.Q[y]))          # paper: Vₙ₋₁(yₙ)
    target = r + agent.gamma * v_next            # paper: rₙ + γ Vₙ₋₁(yₙ)
    new_Q = agent.Q.copy()
    new_Q[x, a] = (1 - agent.alpha) * agent.Q[x, a] + agent.alpha * target
    return QLearningAgent(Q=new_Q, alpha=agent.alpha, gamma=agent.gamma,
                          visit_count=agent.visit_count)


def greedy_policy(Q: np.ndarray, state: int) -> int:
    """
    §2: the greedy policy — π*(x) = argmax_a Q(x,a).
    paper: "if an agent can learn the Q values, it can easily decide what is optimal."
    """
    return int(np.argmax(Q[state]))


# ── Convergence theorem ───────────────────────────────────────────────────────
# §2 (Theorem): the paper's central result.
# Given bounded rewards |rₙ| ≤ R, learning rates 0 < αₙ < 1, and:
#   Σᵢ αₙᵢ(x,a) = ∞     (visits each state-action pair infinitely often)
#   Σᵢ αₙᵢ(x,a)² < ∞   (learning rates not too large)
# Then Qₙ(x,a) → Q*(x,a) as n → ∞ with probability 1.
#
# paper: "The most important condition implicit in the convergence theorem is
# that the sequence of episodes must include an infinite number of episodes
# for each starting state and action."

def satisfies_convergence_conditions(
    alpha_schedule: list[float],
) -> tuple[bool, bool]:
    """
    §2 Theorem: check the two Robbins-Monro conditions on a learning rate schedule.
    Returns (sum_diverges, sum_sq_converges).
    """
    total     = sum(alpha_schedule)
    total_sq  = sum(a**2 for a in alpha_schedule)
    sum_diverges   = total > 10.0    # proxy: sum should grow without bound (harmonic sum over 100k ≈ 11.5)
    sum_sq_conv    = total_sq < 1e6  # proxy: sum of squares should be bounded
    return sum_diverges, sum_sq_conv


# ── Action-replay process (ARP) ───────────────────────────────────────────────
# §3: the convergence proof is built on a fictional construct called the ARP.
# paper: "The key to the convergence proof is an artificial controlled Markov
# process called the action-replay process ARP, constructed from the episode
# sequence and the learning rate sequence αₙ."
#
# Intuition (§3 "card game"): imagine each episode (xₜ, aₜ, yₜ, rₜ, αₜ)
# written on a card in a deck. The ARP state (x,n) replays episodes to
# construct a process whose values are exactly the Qₙ values.
#
# Two lemmas chain together:
#   Lemma A: Qₙ are the optimal values of ARP truncated to n levels.
#   Lemma B: ARP values converge to the real process values as n → ∞.
# The theorem follows: Qₙ → Q*.

@dataclass(frozen=True)
class ARPCard:
    """
    §3: one episode recorded as an "ARP card."
    paper: "(xₜ, aₜ, yₜ, rₜ, αₜ) written on a card"
    """
    state:       int     # paper: xₜ
    action:      int     # paper: aₜ
    next_state:  int     # paper: yₜ
    reward:      float   # paper: rₜ
    alpha:       float   # paper: αₜ — learning rate at this step


@dataclass
class ARPDeck:
    """
    §3: the full sequence of ARP cards (one per episode step).
    paper: "an infinite deck, with the first episode-card next-to-bottom."
    The deck encodes all the randomness of the learning process.
    """
    cards: list[ARPCard] = field(default_factory=list)

    def add(self, card: ARPCard) -> None:
        self.cards.append(card)


def simulate_arp_value(
    deck: ARPDeck,
    x: int,      # paper: starting state x in the ARP
    a: int,      # paper: action to evaluate at (x, n)
    n: int,      # paper: level n (use cards with index ≤ n)
    q_init: np.ndarray,  # paper: Q₀(x,a) on the "bottom card"
    gamma: float,
) -> float:
    """
    §3 (Lemma A sketch): compute the ARP value for state (x, n) and action a.
    Simplified: replay matching cards in order, discounting by (1-α) weighting.
    paper: "start from Q₀; replay matching episodes with biased coin flips."
    """
    truncated = deck.cards[:n]
    q_val = q_init[x, a]
    for card in reversed(truncated):
        if card.state == x and card.action == a:
            v_next = q_init[card.next_state, int(np.argmax(q_init[card.next_state]))]
            target = card.reward + gamma * v_next
            q_val = (1 - card.alpha) * q_val + card.alpha * target
    return float(q_val)


# ── ε-greedy exploration ──────────────────────────────────────────────────────
# §2 (discussion): the convergence theorem requires all (x,a) visited infinitely.
# paper: "this may be considered a strong condition on the way states and actions
# are selected." In practice, ε-greedy exploration satisfies this asymptotically.

def epsilon_greedy_action(
    Q: np.ndarray,
    state: int,
    epsilon: float,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """
    §2 (discussion): ε-greedy policy for ensuring exploration.
    With probability ε, choose a random action; otherwise exploit Q.
    """
    if rng is None:
        rng = np.random.default_rng()
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return greedy_policy(Q, state)


# ── Extension: absorbing Markov environments ──────────────────────────────────
# §4.1: the paper sketches an extension to non-discounted episodic (γ=1) MDPs
# with an absorbing terminal state. Convergence holds if the problem is still
# well-posed (all trajectories reach the terminal with probability 1).
# paper: "we can also treat the undiscounted absorbing case … Q*(x,a) represents
# the expected total reward before absorption."

@dataclass(frozen=True)
class EpisodicMDP:
    """
    §4.1: episodic MDP with a terminal (absorbing) state.
    paper: "non-discounted, absorbing, Markov environments" as an extension.
    """
    n_states:  int
    n_actions: int
    terminal:  int        # paper: absorbing state; R=0, self-loop
    P:         np.ndarray  # shape (n_states, n_actions, n_states)
    R:         np.ndarray  # shape (n_states, n_actions)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_q_update_converges() -> None:
    # §2: Q-learning on a trivial two-state, one-action MDP converges to true Q*.
    # MDP: state 0 → state 1 with r=1.0; state 1 is terminal.
    P = np.array([[[0.0, 1.0], [0.0, 1.0]],
                  [[0.0, 1.0], [0.0, 1.0]]])   # shape (2,2,2): both actions go to s1
    R = np.array([[1.0, 0.0], [0.0, 0.0]])
    mdp = FiniteMDP(n_states=2, n_actions=2, P=P, R=R, gamma=0.9)
    Q_star = compute_optimal_q_values(mdp, n_iter=1000)
    # Q*(0, a) should be approximately R(0,a) + γ * max_b Q*(1,b)
    # Q*(1, a) ≈ 0  (terminal state)
    assert Q_star[0, 0] > 0.5   # reachable state has positive value
    assert abs(Q_star[1, 0]) < 0.5   # terminal state near 0


def test_example_greedy_policy() -> None:
    # §2: greedy policy selects argmax_a Q(x,a).
    Q = np.array([[0.2, 0.8, 0.5],
                  [0.1, 0.3, 0.7]])
    assert greedy_policy(Q, 0) == 1   # max at action 1 for state 0
    assert greedy_policy(Q, 1) == 2   # max at action 2 for state 1


def test_example_convergence_conditions() -> None:
    # §2 Theorem: verify Robbins-Monro conditions on a 1/(1+i) schedule.
    schedule = [1.0 / (1 + i) for i in range(100_000)]
    sum_div, sum_sq = satisfies_convergence_conditions(schedule)
    assert sum_div     # Σ 1/(1+i) diverges (harmonic series)
    assert sum_sq      # Σ 1/(1+i)² converges


def test_example_epsilon_greedy_explores() -> None:
    # §2 discussion: ε=1.0 means pure random — all actions selected eventually.
    Q = np.zeros((1, 5))
    rng = np.random.default_rng(seed=0)
    actions = {epsilon_greedy_action(Q, 0, epsilon=1.0, rng=rng) for _ in range(200)}
    assert len(actions) == 5   # all 5 actions visited under pure random


def test_example_q_update_td_error() -> None:
    # §2: verify one Q-update moves Q(x,a) toward target.
    Q_init = np.zeros((3, 2))
    agent  = QLearningAgent(Q=Q_init, alpha=0.5, gamma=0.9,
                            visit_count=np.zeros((3, 2)))
    # transition: state 0, action 1, reward 1.0, next state 2
    agent2 = q_update(agent, x=0, a=1, r=1.0, y=2)
    # Q(0,1) should have moved from 0 toward target = 1.0 + 0.9*0 = 1.0
    assert agent2.Q[0, 1] > 0.0
    assert agent2.Q[0, 0] == 0.0   # untouched


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal ARP convergence proof (§3 / Appendix) — Lemma A and Lemma B
#            are proved by careful stochastic-approximation arguments showing
#            that ARP values are exactly Qₙ and that ARP values converge to Q*;
#            the proofs are mathematical and not illuminated by code
# uncovered: multi-Q update extension (§4.2) — the paper sketches a variant
#            where multiple Q values are updated per episode using "sub-episodes";
#            requires indexing into the episode by sub-sequence matching
# uncovered: function approximation warning (§2 footnote) — Watkins notes Q-learning
#            may not converge with general function approximators (non-lookup-table);
#            this became the core challenge addressed by DQN's target network in 2015
# uncovered: relationship to TD methods (§1) — the paper positions Q-learning as
#            model-free and off-policy in contrast to Sutton's (1988) on-policy TD;
#            a formal comparison requires implementing both and measuring convergence
