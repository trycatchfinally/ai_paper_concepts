"""
Sutton, Precup & Singh (1999) — "Between MDPs and semi-MDPs:
A framework for temporal abstraction in reinforcement learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Sequence
import numpy as np

# ── §1  MDP Framework ─────────────────────────────────────────────────────────

State  = int   # paper: s ∈ S — discrete state index
Action = int   # paper: a ∈ A — primitive action index

@dataclass
class MDP:
    """Discrete-time, finite Markov decision process.  §1"""
    n_states:  int
    n_actions: int
    # P[s, a, s'] = Pr(s_{t+1}=s' | s_t=s, a_t=a)           paper: p^a_{ss'}  (§1 eq. after Def.)
    P:         np.ndarray   # shape (n_states, n_actions, n_states)
    # R[s, a] = E[r_{t+1} | s_t=s, a_t=a]                   paper: r^a_s      (§1)
    R:         np.ndarray   # shape (n_states, n_actions)
    gamma:     float = 0.9  # paper: γ ∈ [0,1] discount rate  (§1 eq.1)

    @property
    def n_states_plus(self) -> int:
        """S+ includes the terminal state at index n_states.  §1"""
        return self.n_states + 1


# ── §1  Value Functions ────────────────────────────────────────────────────────

def bellman_value(
    mdp: MDP,
    policy: np.ndarray,       # π[s, a] = probability of choosing a in s
    V: np.ndarray,            # current estimate, shape (n_states,)
) -> np.ndarray:
    """One step of Bellman evaluation for a flat policy.
    V^π(s) = Σ_a π(s,a)[r^a_s + γ Σ_{s'} p^a_{ss'} V^π(s')]   §1 eq.(2)
    """
    new_V = np.zeros(mdp.n_states)
    for s in range(mdp.n_states):
        for a in range(mdp.n_actions):
            new_V[s] += policy[s, a] * (
                mdp.R[s, a]
                + mdp.gamma * np.dot(mdp.P[s, a], V)
            )
    return new_V


def bellman_optimality(mdp: MDP, V: np.ndarray) -> np.ndarray:
    """One step of Bellman optimality — value iteration.
    V*(s) = max_a [r^a_s + γ Σ_{s'} p^a_{ss'} V*(s')]          §1 eq.(4)
    """
    Q = mdp.R + mdp.gamma * np.einsum("san,n->sa", mdp.P, V)   # Q[s,a]
    return Q.max(axis=1)  # type: ignore[no-any-return]


# ── §2  Options ────────────────────────────────────────────────────────────────

# An option o = <I, π, β> consists of three components.         §2 Definition

Policy            = Callable[[State], np.ndarray]   # π: S → Δ(A)
TerminationCond   = Callable[[State], float]         # β: S+ → [0,1]
InitiationSet     = frozenset[State]                 # I ⊆ S

@dataclass
class Option:
    """Temporally extended action.  §2

    Markov option: π and β depend only on current state.
    Semi-Markov option: they may depend on full history since initiation.
    """
    initiation_set:      InitiationSet       # I — states from which option may be taken
    policy:              Policy              # π — selects primitive action while running
    termination_cond:    TerminationCond     # β — probability of stopping in each state
    name:                str = ""

    def is_available(self, s: State) -> bool:
        """Option o is available in s iff s ∈ I.  §2"""
        return s in self.initiation_set

    def is_primitive(self, n_actions: int) -> bool:
        """Primitive option: I = {s: a ∈ A_s}, lasts 1 step, β(s)=1 everywhere.  §2
        Every primitive action a has a corresponding single-step option.
        """
        _ = n_actions   # used conceptually, not enforced here
        return False    # stub; real check would verify β ≡ 1


def primitive_option_from_action(a: Action, mdp: MDP) -> Option:
    """Wrap a primitive action as a degenerate option.  §2
    β(s) = 1 for all s; option always terminates after exactly one step.
    """
    def _policy(s: State) -> np.ndarray:
        probs = np.zeros(mdp.n_actions)
        probs[a] = 1.0
        return probs

    def _terminate(s: State) -> float:
        return 1.0   # always terminates after one step

    return Option(
        initiation_set=frozenset(range(mdp.n_states)),
        policy=_policy,
        termination_cond=_terminate,
        name=f"primitive_{a}",
    )


# ── §2  Option-Value Function ──────────────────────────────────────────────────

@dataclass
class OptionValueTable:
    """Q^µ(s, o): value of taking option o in state s under policy µ.
    Generalises Q^π(s,a) to temporally extended options.              §2 eq.(5)
    Bellman form:  Q^µ(s,o) = r^o_s + Σ_{s'} p^o_{ss'} V^µ(s')      §3 eq.(9)
    """
    Q: np.ndarray   # shape (n_states, n_options)

    def value_of_state(self, s: State, policy_over_options: np.ndarray) -> float:
        """V^µ(s) = Σ_o µ(s,o) Q^µ(s,o).   §2 / §3 eq.(8)"""
        return float(np.dot(policy_over_options[s], self.Q[s]))


# ── §3  Multi-Time Model ───────────────────────────────────────────────────────

@dataclass
class MultiTimeModel:
    """Model of an option's consequences in the SMDP sense.  §3

    For each state s where option o may be initiated:
      r_s^o  = E[r_{t+1} + γ r_{t+2} + … + γ^{k-1} r_{t+k} | E(o,s,t)]   eq.(6)
      p_{ss'}^o = Σ_k p(s',k) γ^k                                           eq.(7)
                  (discounted probability of terminating in s')
    These are "multi-time" because they combine outcomes at many different times. §3
    """
    reward:      np.ndarray   # r^o[s],     shape (n_states,)
    transition:  np.ndarray   # p^o[s, s'], shape (n_states, n_states)


# ── §3.1  SMDP Planning — Synchronous Value Iteration ─────────────────────────

def smdp_value_iteration(
    mdp: MDP,
    options: Sequence[Option],
    models: Sequence[MultiTimeModel],
    n_iterations: int = 100,
) -> np.ndarray:
    """Synchronous value iteration (SVI) over a set of options.  §3.1 eq.(13)

    V_k(s) = max_{o ∈ O_s} [r^o_s + Σ_{s'} p^o_{ss'} V_{k-1}(s')]

    Reduces to conventional value iteration when O = A (all primitive options).
    Convergence guaranteed by standard SMDP theory: lim_{k→∞} V_k = V*_O.  §3.1
    """
    V = np.zeros(mdp.n_states)
    for _ in range(n_iterations):
        new_V = np.full(mdp.n_states, -np.inf)
        for o_idx, (opt, model) in enumerate(zip(options, models)):
            for s in range(mdp.n_states):
                if not opt.is_available(s):
                    continue
                q = model.reward[s] + np.dot(model.transition[s], V)
                if q > new_V[s]:
                    new_V[s] = q
        V = new_V
    return V


# ── §3.2  SMDP Q-Learning ─────────────────────────────────────────────────────

def smdp_q_learning_update(
    Q:       np.ndarray,   # Q[s, o_idx], current estimate of Q*_O
    s:       State,
    o_idx:   int,
    s_next:  State,
    r:       float,        # cumulative discounted reward over option duration
    k:       int,          # number of primitive steps elapsed          paper: k
    gamma:   float,
    alpha:   float,
) -> None:
    """SMDP one-step Q-learning update.  §3.2

    Q(s,o) ← Q(s,o) + α[r + γ^k max_{o'} Q(s',o') - Q(s,o)]

    Converges to Q*_O under the same conditions as conventional Q-learning.  §3.2
    Options are treated as opaque indivisible units here — unlike intra-option methods.
    """
    target = r + (gamma ** k) * Q[s_next].max()
    Q[s, o_idx] += alpha * (target - Q[s, o_idx])


# ── §4  Interruption ──────────────────────────────────────────────────────────

def should_interrupt(
    s:     State,
    o_idx: int,
    Q:     np.ndarray,   # Q^µ[s, o_idx]  or  Q*_O[s, o_idx]
) -> bool:
    """Check whether switching away from the current option improves expected return.

    Interrupt when V^µ(s) > Q^µ(s, o), i.e. when the expected value under
    the best available option exceeds the value of staying with the current one.
    §4 — modified termination condition β'(s)=1 whenever Q^µ(s,o) < V^µ(s)
    """
    v_mu_s = Q[s].max()           # V^µ(s) = max_{o'} Q^µ(s, o') under greedy µ
    return bool(float(Q[s, o_idx]) < v_mu_s)


@dataclass
class InterruptedOption:
    """Option o' derived from o by augmenting the termination condition.  §4

    β'(s) = 1  if  Q^µ(s, o) < V^µ(s)   [interrupt]
    β'(s) = β(s)   otherwise             [original termination]

    Theorem 2 (Interruption): V^{µ'} ≥ V^µ with strict improvement wherever
    there is a positive probability of an interrupted history.             §4
    """
    base_option:   Option
    Q_mu:          np.ndarray   # Q^µ[s, o_idx] — value table guiding interruption
    o_idx:         int

    def termination_prob(self, s: State) -> float:
        """Modified β' that may terminate early on each step.  §4"""
        if should_interrupt(s, self.o_idx, self.Q_mu):
            return 1.0   # interrupt — equivalent to adding interruption to β
        return self.base_option.termination_cond(s)


# ── §5  Intra-Option Model Learning ───────────────────────────────────────────

@dataclass
class IntraOptionModelEstimates:
    """Running estimates of r^o_s and p^o_{sx} for all options simultaneously.  §5

    SMDP model learning (eqs. 16–17) updates only when an option terminates.
    Intra-option model learning (eqs. 18–19) updates every step, for every
    option whose policy is consistent with the action just taken.
    """
    r_hat: np.ndarray   # r̂^o[s],      shape (n_options, n_states)
    p_hat: np.ndarray   # p̂^o[s, x],   shape (n_options, n_states, n_states_plus)


def intra_option_model_update(
    estimates: IntraOptionModelEstimates,
    o_idx:     int,
    s:         State,
    a:         Action,
    r_next:    float,
    s_next:    State,
    option:    Option,
    alpha:     float,
    gamma:     float,
) -> None:
    """One-step intra-option model update.  §5 eqs.(18)–(19)

    Applied only when action a is consistent with the Markov policy π of option o
    (i.e., π(s, ·) would have selected a).  Off-policy: updates without executing o.

    r̂^o_s ← r̂^o_s + α[r + γ(1-β(s')) r̂^o_{s'} - r̂^o_s]              eq.(18)
    p̂^o_{sx} ← p̂^o_{sx} + α[γ(1-β(s')) p̂^o_{s'x} + γβ(s')δ_{s'x} - p̂^o_{sx}]  eq.(19)
    """
    beta_next = option.termination_cond(s_next)   # β(s')
    cont      = 1.0 - beta_next                   # 1 - β(s')

    # eq.(18)
    r_target = r_next + gamma * cont * estimates.r_hat[o_idx, s_next]
    estimates.r_hat[o_idx, s] += alpha * (r_target - estimates.r_hat[o_idx, s])

    # eq.(19) — update for each possible termination state x
    for x in range(estimates.p_hat.shape[2]):
        indicator = 1.0 if s_next == x else 0.0
        p_target  = gamma * cont * estimates.p_hat[o_idx, s_next, x] + gamma * beta_next * indicator
        estimates.p_hat[o_idx, s, x] += alpha * (p_target - estimates.p_hat[o_idx, s, x])


# ── §6  Intra-Option Q-Learning ───────────────────────────────────────────────

def option_u_value(
    Q:     np.ndarray,   # Q[s, o_idx] estimates of Q*_O
    s:     State,
    o_idx: int,
    option: Option,
) -> float:
    """U*(s, o) — continuation value used in intra-option Q update.  §6

    U*_O(s, o) = (1 - β(s)) Q*_O(s, o) + β(s) max_{o'} Q*_O(s, o')

    Interpolates between continuing the current option and switching at termination.
    """
    beta  = option.termination_cond(s)
    return float((1.0 - beta) * Q[s, o_idx] + beta * Q[s].max())


def intra_option_q_update(
    Q:       np.ndarray,   # Q[s, o_idx] estimates of Q*_O
    s:       State,
    a:       Action,
    r_next:  float,
    s_next:  State,
    options: Sequence[Option],
    alpha:   float,
    gamma:   float,
) -> None:
    """One-step intra-option Q-learning.  §6 eq.(21)

    Q(s, o) ← Q(s, o) + α[r + γ U(s', o) - Q(s, o)]

    Applied to every option o whose deterministic policy π(s, ·) is consistent
    with action a.  Off-policy: option o need not be the one being executed.

    Theorem 3: Converges w.p.1 to Q*_O for all Markov options with deterministic
    policies, provided every action occurs in every state infinitely often.  §6
    """
    for o_idx, opt in enumerate(options):
        if not opt.is_available(s):
            continue
        # Check consistency: π(s, ·) must assign non-zero probability to a
        action_probs = opt.policy(s)
        if action_probs[a] <= 0.0:
            continue
        U = option_u_value(Q, s_next, o_idx, opt)
        Q[s, o_idx] += alpha * (r_next + gamma * U - Q[s, o_idx])


# ── §7  Subgoals for Learning Options ─────────────────────────────────────────

@dataclass
class Subgoal:
    """Terminal subgoal value function g : G → ℝ.  §7

    g(s) assigns a desirability score to each termination state s ∈ G.
    An option that terminates in G is rewarded/penalised according to g.
    Example: g = +1 for the target hallway, 0 for all other states.  §7
    """
    target_states: frozenset[State]   # G ⊆ S
    values: dict[State, float]        # g : G → ℝ


def subgoal_q_update(
    Qg:      np.ndarray,   # Q_g[s, a] — subgoal-specific action-value estimates
    s:       State,
    a:       Action,
    r_next:  float,
    s_next:  State,
    subgoal: Subgoal,
    alpha:   float,
    gamma:   float,
) -> None:
    """Q-learning update for learning a subgoal-achieving option policy.  §7

    If s' ∉ G:   Q_g(s,a) ← Q_g(s,a) + α[r + γ max_{a'} Q_g(s',a') - Q_g(s,a)]
    If s' ∈ G:   Q_g(s,a) ← Q_g(s,a) + α[r + γ g(s')                - Q_g(s,a)]

    Learns the policy for reaching G regardless of the global task reward.
    The same off-policy experience (e.g., random actions) trains all subgoal options
    simultaneously — a key efficiency gain.  §7
    """
    if s_next in subgoal.target_states:
        target = r_next + gamma * subgoal.values[s_next]
    else:
        target = r_next + gamma * Qg[s_next].max()
    Qg[s, a] += alpha * (target - Qg[s, a])


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_primitive_option_as_special_case() -> None:
    """Primitive actions are degenerate options with β≡1; uniform treatment. §2"""
    mdp = MDP(
        n_states=4, n_actions=2,
        P=np.ones((4, 2, 4)) / 4,
        R=np.zeros((4, 2)),
    )
    opt = primitive_option_from_action(0, mdp)
    assert opt.is_available(0)
    assert opt.is_available(3)
    assert opt.termination_cond(0) == 1.0   # always terminates after one step
    probs = opt.policy(2)
    assert probs[0] == 1.0 and probs[1] == 0.0


def test_example_option_value_function() -> None:
    """Q^µ(s,o) reduces to Q^π(s,a) for primitive options. §2"""
    n_s, n_o = 4, 2
    Q = np.array([[0.5, 0.8], [0.3, 0.6], [0.9, 0.2], [0.1, 0.4]])
    table = OptionValueTable(Q=Q)
    # Uniform policy over options
    mu = np.ones((n_s, n_o)) / n_o
    v = table.value_of_state(0, mu)
    assert abs(v - 0.65) < 1e-9   # (0.5 + 0.8) / 2


def test_example_smdp_q_learning_update() -> None:
    """SMDP Q-learning jumps from option initiation to termination. §3.2"""
    n_s, n_o = 5, 3
    Q = np.zeros((n_s, n_o))
    # Option runs for k=3 steps, accumulates discounted reward r=0.9
    smdp_q_learning_update(Q, s=0, o_idx=1, s_next=3, r=0.9, k=3,
                           gamma=0.9, alpha=0.5)
    # Target = 0.9 + 0.9^3 * max(Q[3]) = 0.9 + 0  (Q still zeros)
    assert abs(Q[0, 1] - 0.5 * 0.9) < 1e-9


def test_example_interruption_check() -> None:
    """Option should be interrupted when switching yields higher expected return. §4"""
    # Q[s, o_idx] — two options in state s=0
    Q = np.array([[0.3, 0.9]])   # option 0 has value 0.3, option 1 has value 0.9
    # Following option 0: Q[0,0]=0.3 < max=0.9 → interrupt
    assert should_interrupt(s=0, o_idx=0, Q=Q)
    # Following option 1: Q[0,1]=0.9 == max=0.9 → do not interrupt
    assert not should_interrupt(s=0, o_idx=1, Q=Q)


def test_example_option_u_value() -> None:
    """U*(s,o) interpolates between continuing and switching at β. §6"""
    Q = np.array([[0.4, 0.8, 0.6]])   # 3 options in state 0

    # Build a stub option with β(0)=0.0 (never terminates in state 0)
    never_terminate = Option(
        initiation_set=frozenset([0]),
        policy=lambda s: np.array([1.0]),
        termination_cond=lambda s: 0.0,
    )
    u = option_u_value(Q, s=0, o_idx=0, option=never_terminate)
    assert abs(u - 0.4) < 1e-9   # β=0 → pure continuation value

    # Always-terminate option (β=1) → value equals best available option
    always_terminate = Option(
        initiation_set=frozenset([0]),
        policy=lambda s: np.array([1.0]),
        termination_cond=lambda s: 1.0,
    )
    u2 = option_u_value(Q, s=0, o_idx=0, option=always_terminate)
    assert abs(u2 - 0.8) < 1e-9   # β=1 → max over options


def test_example_intra_option_q_consistency_filter() -> None:
    """Only options consistent with the taken action receive an update. §6"""
    n_s, n_a, n_o = 4, 2, 2
    Q = np.zeros((n_s, n_o))

    # Option 0 policy always picks action 0; option 1 always picks action 1
    def make_policy(fixed_action: int) -> Policy:
        def _policy(s: State) -> np.ndarray:
            return np.eye(n_a)[fixed_action]  # type: ignore[no-any-return]
        return _policy

    options: list[Option] = [
        Option(
            initiation_set=frozenset(range(n_s)),
            policy=make_policy(a),
            termination_cond=lambda s: 0.5,
        )
        for a in range(n_o)
    ]

    # Action 0 is taken → only option 0 should be updated
    intra_option_q_update(Q, s=0, a=0, r_next=1.0, s_next=1,
                          options=options, alpha=0.5, gamma=0.9)
    assert Q[0, 0] != 0.0   # option 0 updated
    assert Q[0, 1] == 0.0   # option 1 not consistent — not updated


def test_example_subgoal_q_update_at_terminal_state() -> None:
    """Reaching G substitutes subgoal value g(s') for bootstrap. §7"""
    n_s, n_a = 4, 2
    Qg = np.zeros((n_s, n_a))
    goal = Subgoal(target_states=frozenset([3]), values={3: 1.0})

    # Transition into goal state s'=3
    subgoal_q_update(Qg, s=0, a=1, r_next=0.0, s_next=3,
                     subgoal=goal, alpha=0.5, gamma=0.9)
    expected = 0.5 * (0.0 + 0.9 * 1.0)   # α * (r + γ g(s'))
    assert abs(Qg[0, 1] - expected) < 1e-9


def test_example_subgoal_q_update_non_terminal() -> None:
    """Away from G, standard Q-learning bootstrap applies. §7"""
    n_s, n_a = 4, 2
    Qg = np.zeros((n_s, n_a))
    Qg[2, 0] = 0.5   # pre-seed some value at s'=2
    goal = Subgoal(target_states=frozenset([3]), values={3: 1.0})

    subgoal_q_update(Qg, s=0, a=0, r_next=0.0, s_next=2,
                     subgoal=goal, alpha=0.5, gamma=0.9)
    expected = 0.5 * (0.0 + 0.9 * 0.5)   # α * (r + γ max Qg[s'])
    assert abs(Qg[0, 0] - expected) < 1e-9


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: semi-Markov options with history-dependent policies — history (Ω) representation adds no code insight beyond Markov case
# uncovered: option composition (ab operator) — sequential composition is definitional; no algorithmic content to model
# uncovered: flat(µ) construction — converting a policy-over-options to a flat primitive policy; purely notational
# uncovered: convergence proof of intra-option Q-learning (Theorem 3) — contraction argument; better read as math
# uncovered: interruption theorem proof (Theorem 2) — repeated telescoping argument over trajectories; better read as math
# uncovered: rooms gridworld simulation — domain-specific grid mechanics; the key ideas (SVI, SMDP Q-learning) are captured above
# uncovered: landmark navigation continuous example (§4 Fig.7) — 2-D controller geometry; not essential to understand options framework
# uncovered: dynamical system (mass-position) interruption example (§4 Fig.8) — continuous physics; same point as landmark example
# uncovered: eligibility-trace extensions to intra-option methods — mentioned as future work in §6; not developed in paper
# uncovered: restricted-option optimal value function V*_O (eq.10–12) — straightforward generalisation of V*; covered by smdp_value_iteration structure
