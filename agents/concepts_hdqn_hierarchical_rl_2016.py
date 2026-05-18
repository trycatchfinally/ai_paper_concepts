"""
Kulkarni et al. (2016) — "Hierarchical Deep Reinforcement Learning: Integrating
Temporal Abstraction and Intrinsic Motivation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import random
from dataclasses import dataclass, field
from typing import Callable, Sequence
import numpy as np


# ---------------------------------------------------------------------------
# Core MDP types
# ---------------------------------------------------------------------------

State  = np.ndarray   # raw sensory observation s ∈ S
Action = int          # primitive action a ∈ A
Goal   = int          # intrinsic goal g ∈ G (index into goal set)


# ---------------------------------------------------------------------------
# Section 3: h-DQN two-level hierarchy
# ---------------------------------------------------------------------------

@dataclass
class IntrinsicCritic:
    """Binary internal critic: reward = 1 iff goal reached, else 0 (Sec. 3).

    Paper uses a minimal binary assumption; the critic computes whether
    the agent entity has 'reached' the goal entity.
    """
    goal_positions: dict[Goal, tuple[int, int]]   # goal → (row, col) in image space

    def reward(self, state: State, goal: Goal) -> float:
        """r(s, g) ∈ {0, 1}."""
        # Stub: in real implementation, check pixel-level entity position.
        # Returns 1.0 when the agent overlaps the goal entity's bounding box.
        _ = state, goal
        return 0.0                                # placeholder


class QFunction:
    """Tabular Q-function stub.  In the paper, replaced by a DQN (Fig. 4).

    Q1(s, a; θ1, g) — controller: maximizes intrinsic reward.
    Q2(s, g; θ2)    — meta-controller: maximizes extrinsic reward.
    """
    def __init__(self, n_states: int, n_choices: int) -> None:
        # Q-table; n_choices is |A| for controller or |G| for meta-controller
        self.table = np.zeros((n_states, n_choices))

    def value(self, state_idx: int, choice: int) -> float:
        return float(self.table[state_idx, choice])

    def update(
        self,
        state_idx: int,
        choice: int,
        target: float,
        lr: float,
    ) -> None:
        self.table[state_idx, choice] += lr * (target - self.table[state_idx, choice])

    def greedy(self, state_idx: int) -> int:
        return int(np.argmax(self.table[state_idx]))


def eps_greedy(state_idx: int, choices: Sequence[int], eps: float, q: QFunction) -> int:
    """Algorithm 2: ε-greedy selection over actions or goals."""
    if random.random() < eps:
        return random.choice(list(choices))       # explore
    return q.greedy(state_idx)                    # exploit


# ---------------------------------------------------------------------------
# Separate experience replay memories D1 and D2 (Sec. 3)
# ---------------------------------------------------------------------------

@dataclass
class Transition:
    """Low-level controller transition: (s, a, g, r, s')."""
    state:      int
    action:     Action
    goal:       Goal
    reward:     float
    next_state: int


@dataclass
class MetaTransition:
    """High-level meta-controller transition: (s0, g, F, s_N).

    F = accumulated extrinsic reward over the goal episode; collected at
    slower time-scale than Transition (Sec. 3, Fig. 1).
    """
    state:          int
    goal:           Goal
    total_extrinsic: float   # F = Σ f_t over the controller episode
    next_state:     int


@dataclass
class ReplayMemory:
    """Fixed-capacity replay buffer (independent for D1 and D2)."""
    capacity: int
    _buf: list[Transition | MetaTransition] = field(default_factory=list)

    def push(self, t: Transition | MetaTransition) -> None:
        if len(self._buf) >= self.capacity:
            self._buf.pop(0)
        self._buf.append(t)

    def sample(self, n: int) -> list[Transition | MetaTransition]:
        return random.sample(self._buf, min(n, len(self._buf)))


# ---------------------------------------------------------------------------
# TD targets for Q1 and Q2 (Sec. 3, Eq. 1-3)
# ---------------------------------------------------------------------------

def controller_target(
    r: float,
    next_state: int,
    goal: Goal,
    q1: QFunction,
    n_actions: int,
    gamma: float,
) -> float:
    """y1 = r + γ * max_{a'} Q1(s', a'; θ1, g)  (Eq. after Eq. 3 in paper)."""
    best_next = max(q1.value(next_state, a) for a in range(n_actions))
    return r + gamma * best_next


def meta_controller_target(
    F: float,
    next_state: int,
    q2: QFunction,
    n_goals: int,
    gamma: float,
) -> float:
    """y2 = F + γ * max_{g'} Q2(s_N, g'; θ2)  (Sec. 3)."""
    best_next = max(q2.value(next_state, g) for g in range(n_goals))
    return F + gamma * best_next


# ---------------------------------------------------------------------------
# Exploration schedule (Sec. 3: Algorithm 1, step 24)
# ---------------------------------------------------------------------------

@dataclass
class EpsSchedule:
    """Annealing ε schedule; separate per goal for the controller (Sec. 3).

    If success_rate > 0.9, ε1_g is set to 0.1 (near-greedy); else 1.0 (pure explore).
    """
    eps_start: float = 1.0
    eps_end:   float = 0.1
    _step:     int   = 0

    def anneal(self, total_steps: int) -> None:
        self._step += 1

    def current(self, total_steps: int) -> float:
        frac = min(1.0, self._step / max(total_steps, 1))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    @staticmethod
    def controller_eps(success_rate: float) -> float:
        """Goal-conditioned ε1_g: 0.1 if >90 % success, else 1.0."""
        return 0.1 if success_rate > 0.9 else 1.0


# ---------------------------------------------------------------------------
# Stochastic decision process from Experiment 1 (Sec. 4, Fig. 2)
# ---------------------------------------------------------------------------

@dataclass
class StochasticChainMDP:
    """6-state chain: s2=start, s1=terminal.

    Right action succeeds 50 % of the time (stochastic); left is deterministic.
    Reward = 1 if s6 was visited before reaching s1, else 0.01 (Sec. 4).
    """
    n_states:        int = 6           # states indexed 1-6
    start_state:     int = 2
    terminal_state:  int = 1
    goal_state:      int = 6           # key waypoint for high reward

    def step(self, state: int, action: int) -> tuple[int, float]:
        """action=0: left (deterministic); action=1: right (50% stochastic)."""
        if action == 0:                            # left always succeeds
            next_s = max(1, state - 1)
        else:                                      # right succeeds 50 %
            next_s = (state + 1) if random.random() < 0.5 else (state - 1)
            next_s = max(1, min(self.n_states, next_s))
        reward = 0.0
        return next_s, reward


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_eps_greedy_explore() -> None:
    q = QFunction(n_states=6, n_choices=6)
    # With eps=1.0 all actions are random; distribution covers choices
    counts = [0] * 6
    for _ in range(600):
        a = eps_greedy(state_idx=0, choices=list(range(6)), eps=1.0, q=q)
        counts[a] += 1
    assert all(c > 0 for c in counts), "pure exploration should visit all choices"


def test_example_controller_target() -> None:
    q1 = QFunction(n_states=10, n_choices=4)
    q1.table[5, 2] = 0.9                           # best action at next state
    target = controller_target(
        r=1.0, next_state=5, goal=0, q1=q1, n_actions=4, gamma=0.99
    )
    assert target > 1.0, "bootstrapped target should exceed immediate reward"


def test_example_replay_push_and_sample() -> None:
    mem = ReplayMemory(capacity=5)
    for i in range(8):
        mem.push(Transition(state=i, action=0, goal=0, reward=0.0, next_state=i + 1))
    assert len(mem._buf) == 5              # oldest entries displaced
    batch = mem.sample(3)
    assert len(batch) == 3


def test_example_controller_eps_schedule() -> None:
    eps = EpsSchedule.controller_eps(success_rate=0.95)
    assert eps == 0.1
    eps_explore = EpsSchedule.controller_eps(success_rate=0.5)
    assert eps_explore == 1.0


def test_example_chain_mdp_left_deterministic() -> None:
    mdp = StochasticChainMDP()
    next_s, _ = mdp.step(state=4, action=0)   # left
    assert next_s == 3


# uncovered: DQN convolutional architecture (Fig. 4) — requires neural network library
# uncovered: two-phase training procedure (pre-train controller, then joint) — training loop detail
# uncovered: object detection pipeline for Montezuma goals — computer vision, out of scope
# uncovered: SMDP / options framework (Sutton 1999) — cited foundation; not novel here
# uncovered: successor representation subgoal discovery — referenced as related work only
