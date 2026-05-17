"""
Lewandowski et al. (2025) — "The World Is Bigger! A Computationally-Embedded
Perspective on the Big World Hypothesis"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np

# ── §2 Algorithmic Complexity ──────────────────────────────────────────────────

# Paper: "the algorithmic complexity of a string … is the length of the shortest
# program that computes it and halts" (Kolmogorov 1965, Definition 1).
# K(x | y) is the conditional Kolmogorov complexity; K(x) := K(x | ε).
# Uncomputable in general — all uses below are approximations or stubs.

def algorithmic_complexity(x: str, y: str = "") -> int:
    """Stub for K(x | y): length of shortest program outputting x given y.

    §2 Def 1 — uncomputable in general; approximated via prediction error
    in §5 (agent-relative complexity, Definition 8).
    """
    raise NotImplementedError("K is uncomputable; use agent_relative_complexity")


# ── §3.1 Algorithmic Markov Process ───────────────────────────────────────────

# Paper: "an algorithmic Markov process … is a discrete process defined on a
# countable state-space Ω := {ω : Ξ → Σ : |ω| < ∞}" (§3.1 Definition 2).
# A state ω maps indices ξ ∈ Ξ to symbols in Σ; only finitely many are non-blank.
# The transition function T : Ω → Ω must be computable in poly(|ω|) time.
# Key insight: any Turing machine can be represented as such a process
# (§3.1 Proposition 1), so universal computation lives inside the formalism.

Sigma = str                            # paper: finite symbol-set Σ with blank □
Xi    = int                            # paper: index-set Ξ (countably infinite)
State = dict[Xi, Sigma]                # paper: ω : Ξ → Σ (finite support)
TransitionFn = Callable[[State], State]# paper: T : Ω → Ω


def state_size(omega: State, blank: Sigma = "□") -> int:
    """Count non-blank symbols |ω|. Paper §3.1: size determines complexity class."""
    return sum(1 for v in omega.values() if v != blank)


@dataclass
class AlgorithmicMarkovProcess:
    """§3.1 Definition 2 — the base class for universal-local environments."""
    index_set:   list[Xi]              # paper: Ξ
    symbol_set:  list[Sigma]           # paper: Σ
    blank:       Sigma                 # paper: □ ∈ Σ
    transition:  TransitionFn          # paper: T (poly-time computable)

    def step(self, omega: State) -> State:
        return self.transition(omega)


# ── §3.2 Uniform Locality and Boundaried Markov Processes ────────────────────

# Paper: "uniform locality means that the transition function can be decomposed
# into identical local transition functions" (§3.2).
# Each cell ξ has a boundary b({ξ}) ⊂ Ξ (finite neighbour set).
# The substate at ξ updates based only on ξ and its boundary — locality.
# Conway's Game of Life is the canonical example (§3.3): Ξ = Z², each cell
# updates from its 8 neighbours (Moore neighbourhood = boundary-space).

BoundaryFn = Callable[[Xi], list[Xi]]  # paper: b : Ξ → F(Ξ), finite subsets


@dataclass
class BoundariedMarkovProcess:
    """§3.2 Definition 4 — local dynamics for a finite substate-space F.

    The k-horizon boundary bk(F) = set of all indices that influence F
    within k transition steps (boundary grows with horizon k).
    """
    substate_indices: list[Xi]         # paper: F — the finite region of interest
    boundary_fn:      BoundaryFn       # paper: b : {ξ} → b({ξ}) per cell
    local_transition: TransitionFn     # paper: T|F — restricted transition

    def boundary_space(self, k: int = 1) -> list[Xi]:
        """Collect the k-horizon boundary (§3.2 Definition 4).

        Returns the cells first reachable at exactly k hops from substate_indices —
        the outermost shell of the k-step expansion, not the cumulative set.
        k=1: immediate neighbours; k>1: iteratively expand the frontier.
        """
        seen: set[Xi] = set(self.substate_indices)
        frontier: list[Xi] = list(self.substate_indices)
        for _ in range(k):
            next_frontier: list[Xi] = []
            for xi in frontier:
                for nb in self.boundary_fn(xi):
                    if nb not in seen:
                        seen.add(nb)
                        next_frontier.append(nb)
            frontier = next_frontier
        return frontier


@dataclass
class UniversalLocalEnvironment:
    """§3 — an algorithmic Markov process that is both (i) computationally universal
    and (ii) uniformly local (§3.2 Definition 5).

    Universality: can simulate any Turing machine (Church-Turing thesis).
    Uniform locality: every index ξ admits a boundaried Markov process
    isomorphic to a single reference boundaried process at ξ★.

    Conway's Game of Life satisfies both properties (§3.3):
      - Universal because it can simulate a universal Turing machine.
      - Local because each cell's next state depends only on its 8 neighbours.
    """
    base_process:     AlgorithmicMarkovProcess
    boundary_fn:      BoundaryFn       # paper: b — same structure at every ξ
    reference_index:  Xi               # paper: ξ★ — the canonical reference cell


# ── §4.1 Embedded Automaton ───────────────────────────────────────────────────

# Paper: "an embedded automaton is defined by A := (Ω|X, Ω|Y, Ω|Θ, u, π)"
# (§4.1 Definition 6).
# Ω|X: input space (observations from environment)
# Ω|Y: output space (actions sent to environment)
# Ω|Θ: internal state (parameters / memory of the agent)
# π : Ω|X × Ω|Θ → Ω|Y  — output function (paper: policy)
# u : Ω|X × Ω|Θ → Ω|Θ  — state update function (paper: learning rule)
#
# Proposition 2: if b^k(Θ) = X (boundary of internal state equals input space),
# then the automaton is a k-horizon boundaried Markov process and its environment
# is a POMDP (partially observable Markov decision process).
# Proposition 3: capacity is upper bounded by |Θ| (finite) — implicit constraint.

InternalState = np.ndarray    # paper: θ ∈ Ω|Θ — finite, bounded
Observation   = np.ndarray    # paper: x ∈ Ω|X
Action        = np.ndarray    # paper: y ∈ Ω|Y

OutputFn      = Callable[[Observation, InternalState], Action]
UpdateFn      = Callable[[Observation, InternalState], InternalState]


@dataclass
class EmbeddedAutomaton:
    """§4.1 Definition 6 — an agent simulated inside a universal-local environment.

    The automaton is implicitly constrained (Proposition 3): |Θ| is finite,
    so there exist input-output sequences it cannot realize.
    """
    internal_state:  InternalState     # paper: θ ∈ Ω|Θ
    output_fn:       OutputFn          # paper: π (x; θ)  — policy
    update_fn:       UpdateFn          # paper: u (x; θ)  — learning rule / update

    def step(self, x: Observation) -> tuple[Action, EmbeddedAutomaton]:
        """One agent-environment interaction step (§4.1).

        Returns (action y, updated automaton with new internal state θ').
        """
        y:        Action        = self.output_fn(x, self.internal_state)
        theta_p:  InternalState = self.update_fn(x, self.internal_state)
        return y, EmbeddedAutomaton(theta_p, self.output_fn, self.update_fn)

    @property
    def capacity(self) -> int:
        """§4.1 Proposition 3 — capacity ≤ |Θ| = number of state elements."""
        return int(self.internal_state.size)


# Behaviour tuple b_t = (x_t, y_t) concatenated as a single vector (§4.2).
BehaviourTuple = np.ndarray   # paper: b_t = (x_t, y_t)


def behaviour_sequence(
    automaton: EmbeddedAutomaton,
    observations: list[Observation],
) -> list[BehaviourTuple]:
    """Collect the behaviour sequence b_{0:T-1} = (b_0, b_1, …, b_{T-1}).

    §4.2: past b_{0:t-1} and T-horizon future b_{t:t+T-1} are the two halves
    used to define interactivity.
    """
    agent   = automaton
    history: list[BehaviourTuple] = []
    for x in observations:
        y, agent = agent.step(x)
        bt: BehaviourTuple = np.concatenate([x, y])
        history.append(bt)
    return history


# ── §4.2 Interactivity ────────────────────────────────────────────────────────

# Paper Definition 7 (Interactivity):
#   I_T(A | x_t, b_{0:t-1}) = K(b_{t:t+T-1} | ε)  — K(b_{t:t+T-1} | b_{0:t-1})
#
# High interactivity requires BOTH:
#   (i)  high unconditional complexity K(future | ε)  — future is hard to compress
#   (ii) low conditional complexity K(future | past)  — past predicts the future
#
# Theorem 1: max interactivity is asymptotically bounded above AND below by a
# function of the automaton's capacity |Θ|.  Seeking more interactivity always
# benefits from more capacity.
#
# This is the Interactivity Thesis (§4.3):
#   "Interactivity measures a capability for continually adaptive behaviour."

def interactivity(
    future_complexity_unconditional: int,  # paper: K(b_{t:t+T-1} | ε)
    future_complexity_conditional:   int,  # paper: K(b_{t:t+T-1} | b_{0:t-1})
) -> int:
    """§4.2 Definition 7 — true interactivity (uncomputable; stub).

    Approximated in §5 via temporal-difference prediction errors.
    """
    return future_complexity_unconditional - future_complexity_conditional


# ── §5 Agent-Relative Interactivity ──────────────────────────────────────────

# Because K is uncomputable, §5 approximates via distortion-rate theory:
# measure complexity by prediction error under a constrained reference machine
# (the agent itself).
#
# Definition 8: a predictor v : Ω|X∪Y × Ω|Θ → Ω|X∪Y is added to the automaton.
# Agent-relative complexity of b_{t:t+T-1} | b_{0:t-1} is the sum of future
# TD errors under dynamic parameters θ (updated by u at each step).
#
# Agent-relative interactivity:
#   Î_T = K̂_A(future | ε) − K̂_A(future | past)
#       = static TD errors − dynamic TD errors
#
# Static errors use θ_ref := θ_{t-1} (frozen); dynamic errors use live θ_t+k.

PredictorFn = Callable[[BehaviourTuple, InternalState], BehaviourTuple]


def td_error(
    predictor:      PredictorFn,
    params:         InternalState,
    current_b:      BehaviourTuple,
    next_b:         BehaviourTuple,
    gamma:          float = 0.99,
) -> float:
    """One-step temporal difference error δ_t under params θ.

    §5 Definition 8: v(b_t; θ) ≈ Σ_k γ^k b_{t+k+1}
    δ_t(θ) = b_{t+1} + γ v(b_{t+1}; θ) − v(b_t; θ)
    """
    v_current: BehaviourTuple = predictor(current_b, params)
    v_next:    BehaviourTuple = predictor(next_b,    params)
    target:    BehaviourTuple = next_b + gamma * v_next
    delta:     float          = float(np.linalg.norm(target - v_current))
    return delta


def agent_relative_complexity_conditional(
    predictor:    PredictorFn,
    update_fn:    UpdateFn,
    params_init:  InternalState,
    future_seq:   list[BehaviourTuple],
    eta:          float = 0.01,
    gamma:        float = 0.99,
) -> float:
    """K̂_A(future | past): cumulative TD errors with dynamic (learning) params.

    §5 — dynamic parameters θ_{t+k} are updated at each step via semi-gradient
    TD(0), so prediction improves over the sequence.  Lower = more predictable.
    """
    theta = params_init
    total_error: float = 0.0
    for i in range(len(future_seq) - 1):
        b_t    = future_seq[i]
        b_next = future_seq[i + 1]
        delta  = td_error(predictor, theta, b_t, b_next, gamma)
        total_error += delta
        # semi-gradient TD(0) update (simplified; paper uses full gradient)
        # θ ← θ + η δ ∇_θ v(b_t; θ)
        dummy_gradient: InternalState = np.zeros_like(theta)   # stub
        theta = theta + eta * delta * dummy_gradient
    return total_error


def agent_relative_complexity_unconditional(
    predictor:   PredictorFn,
    params_ref:  InternalState,             # paper: θ_ref := θ_{t-1} (static/frozen)
    future_seq:  list[BehaviourTuple],
    gamma:       float = 0.99,
) -> float:
    """K̂_A(future | ε): cumulative TD errors with static (frozen) reference params.

    §5 — uses θ_ref = θ_{t-1} throughout, yielding errors as if the agent
    never learned during the rollout.  Higher = more complex future.
    """
    total_error: float = 0.0
    for i in range(len(future_seq) - 1):
        delta = td_error(predictor, params_ref, future_seq[i], future_seq[i + 1], gamma)
        total_error += delta
    return total_error


def agent_relative_interactivity(
    static_complexity:  float,   # paper: K̂_A(future | ε)    — static TD errors
    dynamic_complexity: float,   # paper: K̂_A(future | past) — dynamic TD errors
) -> float:
    """§5 — Î_T = static errors − dynamic errors.

    High when future is hard to predict without learning (static errors high)
    but easy to predict with learning (dynamic errors low).
    Agents that stop learning: dynamic errors → static errors → Î_T → 0.
    """
    return static_complexity - dynamic_complexity


# ── §5.1 RL Algorithm for Interactivity-Seeking ──────────────────────────────

# Three steps (§5.1):
# 1. Learn value function v(b_t; θ) via TD(0) to predict discounted future behaviour.
#    This generalises the successor representation (Dayan 1993) and successor
#    features (Barreto et al. 2017) — v predicts BOTH future observations AND actions.
# 2. Compute Î_T as static_errors − dynamic_errors over a model rollout.
# 3. Meta-learn the policy π to maximise Î_T.
#    Meta-gradients arise because dynamic errors depend on the value function's
#    own parameter update (similar to cross-prop / MAML §5.1 footnote 1).
#
# Theorem 2 (Big World): an interactivity-seeking agent is
#   (i)  capacity-limited (cannot exceed interactivity bounded by |Θ|), AND
#   (ii) suboptimal if it stops learning (interactivity collapses to zero).

@dataclass
class InteractivitySeekingAgent:
    """§5.1 — RL agent that maximises agent-relative interactivity.

    Value function: linear v(b_t; W_t) = W_t b_t  (§6 instantiation).
    Policy: deep network (linear or ReLU) π(b_t; θ_t), normalised by RMSNorm.
    Optimiser: RMSProp found best stability vs Adam or vanilla SGD (§6).
    """
    value_params:  np.ndarray          # paper: W_t (linear value function weights)
    policy_params: list[np.ndarray]    # paper: θ_t (deep network layers)
    gamma:         float = 0.99
    eta_value:     float = 0.01        # paper: η for TD(0) value update
    eta_policy:    float = 0.001       # paper: meta-gradient policy step

    def value(self, b: BehaviourTuple) -> BehaviourTuple:
        """v(b; W) = W b  — linear successor-feature-style prediction (§6)."""
        return self.value_params @ b  # type: ignore[no-any-return]

    def policy(self, b: BehaviourTuple) -> Action:
        """π(b; θ) — deep linear or ReLU network followed by RMSNorm (§6).

        RMSNorm(x) = x / rms(x) ensures bounded output range.
        """
        h: np.ndarray = b
        for W in self.policy_params:
            h = W @ h
            # linear variant: no activation; ReLU variant: np.maximum(0, h)
        rms = float(np.sqrt(np.mean(h ** 2)) + 1e-8)
        return h / rms   # paper: b_{t+1} := RMSNorm(π(b_t; θ_t))

    def td_update(self, b_t: BehaviourTuple, b_next: BehaviourTuple) -> float:
        """Semi-gradient TD(0) update for linear value function (§5.1).

        W_t+1 = W_t + η δ_t ∇_W v(b_t; W_t)  where ∇_W v = b_t^T.
        """
        v_t:    BehaviourTuple = self.value(b_t)
        v_next: BehaviourTuple = self.value(b_next)
        delta_vec              = b_next + self.gamma * v_next - v_t
        delta_norm:    float   = float(np.linalg.norm(delta_vec))
        # outer product gradient for linear predictor
        self.value_params = self.value_params + self.eta_value * np.outer(delta_vec, b_t)
        return delta_norm


# ── §6 Self-Predicting Agent (Environment-Free Evaluation) ───────────────────

# §6: to evaluate continual learning capability without an external environment,
# the agent observes only its own previous action (self-predicting agent).
# Even with full control over its experience stream, interactivity is still
# implicitly constrained by |Θ|.
#
# Key findings (§6):
# • Deep ReLU networks fail to sustain interactivity — produce unpredictable actions.
# • Deep linear networks sustain interactivity — learn a non-stationary wave of
#   actions that are locally predictable by a static linear function but require
#   a dynamic linear function for global prediction.
# • Wider/deeper linear networks scale interactivity (Figure 5).
# This suggests loss of plasticity (Dohare et al. 2024) is the failure mode
# for ReLU networks in interactivity-seeking.

@dataclass
class SelfPredictingAgent:
    """§6 — agent whose only observation is its own previous action.

    Ω|X = Ω|b(Θ): the boundary-space equals the input space, which here
    is the agent's own output from the previous step.
    """
    automaton: EmbeddedAutomaton
    action_dim: int                    # dimensionality of y_t

    def run(self, steps: int) -> list[BehaviourTuple]:
        """Generate a behaviour sequence from a random initial action."""
        x: Observation = np.random.randn(self.action_dim)
        agent          = self.automaton
        seq: list[BehaviourTuple] = []
        for _ in range(steps):
            y, agent = agent.step(x)
            seq.append(np.concatenate([x, y]))
            x = y          # next observation is this step's action
        return seq


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_state_size() -> None:
    """Illustrates finite support of an algorithmic Markov state (§3.1 Def 2)."""
    omega: State = {0: "1", 1: "□", 2: "0", 3: "□", 4: "1"}
    assert state_size(omega) == 3     # only non-blank cells count toward |ω|


def test_example_boundary_expansion() -> None:
    """Shows that k-horizon boundaries grow with horizon (§3.2 Def 4).

    In 1D (like a Turing machine tape), each step expands by one cell on each side.
    """
    # 1D tape: index ξ has boundary {ξ-1, ξ+1}
    tape_boundary: BoundaryFn = lambda xi: [xi - 1, xi + 1]
    bmp = BoundariedMarkovProcess(
        substate_indices=[5],
        boundary_fn=tape_boundary,
        local_transition=lambda s: s,  # identity; structure is the point
    )
    b1 = set(bmp.boundary_space(k=1))
    b2 = set(bmp.boundary_space(k=2))
    assert b1 == {4, 6}
    assert b2 == {3, 7}                # k=2 expands one cell further each side


def test_example_embedded_automaton_step() -> None:
    """Single step of an embedded automaton (§4.1 Definition 6).

    π outputs the mean of observation; u accumulates a running sum.
    """
    dim = 4
    theta_init: InternalState = np.zeros(dim)

    def pi(x: Observation, theta: InternalState) -> Action:
        return np.array([float(np.mean(x))])  # scalar action

    def u(x: Observation, theta: InternalState) -> InternalState:
        return theta + x  # type: ignore[no-any-return]   # accumulate observation into state

    agent = EmbeddedAutomaton(theta_init, pi, u)
    x     = np.ones(dim)
    y, agent2 = agent.step(x)
    assert y.shape == (1,)
    assert float(y[0]) == 1.0
    assert np.allclose(agent2.internal_state, x)  # state updated to x
    assert agent2.capacity == dim


def test_example_interactivity_sign() -> None:
    """Interactivity is non-negative when past reduces future complexity (§4.2 Def 7).

    If conditioning on past cuts complexity in half, interactivity is positive.
    """
    # unconditional complexity: 100 bits; conditional: 40 bits
    result = interactivity(100, 40)
    assert result == 60

    # agent that stopped learning: both complexities equal → interactivity = 0
    assert interactivity(80, 80) == 0


def test_example_agent_relative_interactivity_sign() -> None:
    """Static errors > dynamic errors → positive interactivity (§5).

    A learning agent reduces its prediction error; a stopped agent does not.
    """
    # Scenario: static (frozen) predictor incurs 50 total error;
    #           dynamic (learning) predictor incurs 15 after adapting.
    static_err  = 50.0
    dynamic_err = 15.0
    irt = agent_relative_interactivity(static_err, dynamic_err)
    assert irt > 0.0

    # If the agent stops learning, dynamic errors equal static errors.
    assert agent_relative_interactivity(50.0, 50.0) == 0.0


def test_example_self_predicting_sequence_length() -> None:
    """Self-predicting agent generates a sequence with correct shape (§6)."""
    dim         = 3
    theta_init  = np.zeros(dim)
    W_in        = np.eye(dim)           # identity output function: y = θ (stub)

    def pi(x: Observation, theta: InternalState) -> Action:
        # simplest possible policy: return normalised input
        nrm = float(np.linalg.norm(x)) + 1e-8
        return x / nrm

    def u(x: Observation, theta: InternalState) -> InternalState:
        return theta * 0.9 + x * 0.1   # exponential moving average

    automaton = EmbeddedAutomaton(theta_init, pi, u)
    spa = SelfPredictingAgent(automaton, action_dim=dim)
    seq = spa.run(steps=10)
    assert len(seq) == 10
    for bt in seq:
        assert bt.shape == (2 * dim,)   # concatenation of x and y


def test_example_capacity_constraint() -> None:
    """Proposition 3: capacity is bounded by the size of the internal state space."""
    small_agent = EmbeddedAutomaton(
        internal_state=np.zeros(16),
        output_fn=lambda x, t: x[:1],
        update_fn=lambda x, t: t,
    )
    large_agent = EmbeddedAutomaton(
        internal_state=np.zeros(1024),
        output_fn=lambda x, t: x[:1],
        update_fn=lambda x, t: t,
    )
    assert small_agent.capacity == 16
    assert large_agent.capacity == 1024
    # Theorem 1 implication: large_agent can sustain strictly higher interactivity.
    assert large_agent.capacity > small_agent.capacity


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Definition 5 uniform locality isomorphism — the bijections αξ, βξ
#   making each boundaried process isomorphic to the reference ξ★ are a structural
#   bookkeeping result; modelling them adds no insight beyond Definition 4 above.
# uncovered: Proposition 1 proof (Turing machine → algorithmic Markov process) —
#   this is a representation argument; code would just re-state a Turing machine
#   simulator, which is covered in other concepts files.
# uncovered: Proposition 2 proof (automaton ↔ POMDP equivalence) —
#   a mathematical equivalence proof; code cannot add insight.
# uncovered: Theorem 1 capacity bounds proof — existence argument using counting;
#   non-trivial to express in code without reproducing the full complexity theory.
# uncovered: Theorem 2 (Big World) proof — follows from Theorem 1 + interactivity
#   definition; the intuition is captured in test_example_interactivity_sign.
# uncovered: meta-gradient policy optimisation (§5.1 footnote 1) — requires
#   differentiable rollout model and cross-prop / MAML machinery; not the paper's
#   main conceptual contribution.
# uncovered: RMSProp vs Adam comparison (§6) — empirical hyperparameter selection;
#   no structural insight to model.
# uncovered: deep linear vs ReLU experimental results (§6 Figure 4/5) — empirical
#   findings; the structural distinction is captured in InteractivitySeekingAgent.policy.
