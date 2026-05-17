"""
Dayan & Hinton (1993) — "Feudal Reinforcement Learning"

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

# ── Core vocabulary ────────────────────────────────────────────────────────────

# The paper models a strict control hierarchy inspired by a feudal fiefdom (§2).
# "Strict" means each manager controls exactly the sub-managers one level below,
# and only the lowest level managers act in the world.
#
# Each manager lives at a level in the hierarchy.  Level 0 is the top (one agent
# covering the whole state space); the highest level index is the lowest
# (finest-grain) manager that moves in the world.

Level = int          # 0 = top manager, L-1 = leaf/actuator manager
Action = int         # action index: NSEW = 0..3, SEARCH (*) = 4 (§3)
Task   = int         # a sub-goal index set by the manager above (§2)
State  = tuple[int, int]   # coarse (managerial) position at a given level


# ── Two key principles (§2) ────────────────────────────────────────────────────

@dataclass
class RewardHiding:
    """Reward Hiding principle (§2).

    A sub-manager is rewarded *solely* based on whether it satisfied its
    manager's sub-task — regardless of whether that sub-task helped the
    overall goal.

    This lets low-level managers become competent at sub-goals even when
    the high-level manager is still making mistakes.
    """
    sub_task_achieved: bool   # did the sub-manager reach the commanded sub-goal?
    global_goal_achieved: bool  # did the top-level goal fire?

    def sub_manager_reward(self) -> float:
        # paper: "if a sub-manager achieves the sub-goal it is given it is
        # rewarded, even if this does not lead to satisfaction of the manager's
        # own goal" (§2)
        return 1.0 if self.sub_task_achieved else 0.0


@dataclass
class InformationHiding:
    """Information Hiding principle (§2).

    Information is hidden *downward* (sub-managers don't see the super-task)
    and *upward* (super-managers don't see the sub-manager's internal choices).

    Each manager only perceives the world at the granularity of its own level.
    """
    level: Level
    coarse_state: State          # what this manager observes
    received_task: Task          # the sub-goal set by the manager above
    # sub_manager_choices hidden from super-manager; super_task hidden from here


# ── Q-learning at each managerial level (§2, §3) ──────────────────────────────

@dataclass
class ManagerQTable:
    """Per-manager Q-table.

    Each manager maintains Q-values over (coarse_state, received_task, action).
    'action' here is the sub-task it sets for its own sub-manager (§2, §3).

    At all levels except the lowest, actions are sub-tasks (NSEW + SEARCH*).
    At the lowest level, actions are primitive moves (NSEW only).
    """
    level: Level
    n_states: int          # number of distinct coarse states at this level
    n_tasks: int           # number of tasks this manager can receive from above
    n_actions: int         # number of actions / sub-tasks available
    alpha: float = 0.1     # learning rate
    gamma: float = 0.9     # discount factor

    # Q[s, task, a] — paper uses Q-learning (Watkins 1989), referenced §2 §3
    Q: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.Q = np.zeros((self.n_states, self.n_tasks, self.n_actions))

    def best_action(self, state_idx: int, task: Task) -> Action:
        """Greedy action selection (used after learning)."""
        return int(np.argmax(self.Q[state_idx, task]))

    def softmax_action(self, state_idx: int, task: Task, temp: float = 1.0) -> Action:
        """Softmax / Boltzmann exploration (§3: 'standard Q-learning softmax method')."""
        logits = self.Q[state_idx, task] / max(temp, 1e-8)
        probs  = np.exp(logits - logits.max())
        probs /= probs.sum()
        return int(np.random.choice(len(probs), p=probs))

    def update(
        self,
        state_idx: int,
        task: Task,
        action: Action,
        reward: float,
        next_state_idx: int,
        next_task: Task,
        done: bool,
    ) -> None:
        """Standard Q-update (Watkins 1989), conditioned on received task."""
        target = reward if done else reward + self.gamma * self.Q[next_state_idx, next_task].max()
        self.Q[state_idx, task, action] += self.alpha * (target - self.Q[state_idx, task, action])


# ── Managerial hierarchy (§2, §3) ─────────────────────────────────────────────

# Action codes for the maze task (§3)
NORTH  = 0
SOUTH  = 1
EAST   = 2
WEST   = 3
SEARCH = 4   # paper's '*' — search within current coarse region rather than moving

@dataclass
class FeudalHierarchy:
    """A strict feudal hierarchy of Q-learning managers (§2).

    levels[0] = top manager (coarsest view)
    levels[-1] = leaf manager (finest grain, actually moves in the world)

    Only the leaf-level manager executes primitive NSEW moves.
    All other managers execute sub-tasks drawn from {NSEW, SEARCH}.
    """
    levels: list[ManagerQTable]

    @property
    def depth(self) -> int:
        return len(self.levels)

    def act(
        self,
        coarse_states: list[int],  # one per level
        received_tasks: list[Task], # one per level (top level's 'task' is always SEARCH)
        temp: float = 1.0,
    ) -> list[Action]:
        """Each manager selects an action (sub-task for level below, or move at leaf)."""
        actions: list[Action] = []
        for lvl, mgr in enumerate(self.levels):
            a = mgr.softmax_action(coarse_states[lvl], received_tasks[lvl], temp)
            actions.append(a)
        return actions


# ── Multi-grid state coarsening for the maze task (§3) ────────────────────────

@dataclass
class MultiGridMaze:
    """Hierarchical grid decomposition used in the maze experiment (§3).

    A fine-grain N×N grid is split into successively coarser grids.
    Level 0 sees the whole space as one quadrant.
    Each level divides each cell of the level above into four sub-cells.
    The paper uses a 32×32 grid with multiple levels (Figure 1).
    """
    fine_size: int          # e.g. 32
    n_levels: int           # e.g. 4

    def coarse_size(self, level: Level) -> int:
        """Number of cells per dimension at this level (finest = fine_size, coarsest = 2)."""
        # level 0 → coarsest; level n_levels-1 → finest
        divisor = 2 ** (self.n_levels - 1 - level)
        return int(max(self.fine_size // divisor, 1))

    def coarsen(self, fine_pos: State, level: Level) -> State:
        """Map a fine-grain (row, col) to the coarse state at 'level' (§3)."""
        divisor = 2 ** (self.n_levels - 1 - level)
        return (fine_pos[0] // divisor, fine_pos[1] // divisor)

    def state_index(self, coarse_pos: State, level: Level) -> int:
        """Flatten a 2-D coarse position to a scalar Q-table index."""
        cols = self.coarse_size(level)
        return coarse_pos[0] * cols + coarse_pos[1]


# ── Conditional update rule (§3) ───────────────────────────────────────────────

def should_update_manager(
    commanded_action: Action,
    achieved_action: Action,
    level: Level,
    n_levels: int,
) -> bool:
    """A manager's Q-values are only updated when its sub-manager obeyed (§3).

    Paper: "The values at every level at which this causes a state transition
    are updated according to the length of path at that level, if the state
    transition is what was ordered at all lower levels."

    This 'honest labour' constraint prevents super-managers from learning
    from sub-manager insubordination.
    """
    return commanded_action == achieved_action


# ── Path-length reward shaping (§3) ───────────────────────────────────────────

def path_length_reward(steps_taken: int, max_steps: int) -> float:
    """Reward is proportional to how quickly the sub-task was achieved (§3).

    The paper uses path length (number of steps) as the cost signal passed
    upward from sub-managers to managers.  Shorter paths → higher reward.
    """
    return max(0.0, 1.0 - steps_taken / max_steps)


# ── Exploration advantage (§3, §4) ────────────────────────────────────────────

@dataclass
class ExplorationComparison:
    """Captures the key advantage of feudal exploration described in §3/§4.

    Standard flat Q-learning must explore each fine-grain state individually.
    The feudal system can decide at a high level that the goal is elsewhere
    and issue large-scale moves directly — bypassing fine-grain search.

    This is equivalent to Singh's (1992b) variable temporal resolution
    advantage, but achieved through hierarchical task-setting rather than
    explicit composite sub-tasks (§3).
    """
    flat_q_steps_to_advantage: int    # iterations before flat Q converges
    feudal_steps_to_advantage: int    # earlier inflection point (Figure 2)

    def feudal_eventually_dominates(self) -> bool:
        # paper: "after a while, it learns much more quickly how to navigate"
        return self.feudal_steps_to_advantage < self.flat_q_steps_to_advantage


# ── Non-Markovian risk at coarse levels (§4) ──────────────────────────────────

@dataclass
class NonMarkovianRisk:
    """Coarse-level states can be non-Markovian (§4).

    The future trajectory of the agent depends on fine-grain information not
    visible to coarse-level managers.  This can make the coarse MDP unsolvable.

    The paper cites Moore & Atkeson (1993) as a candidate fix: detect such
    cases and switch to a finer resolution adaptively.
    """
    fine_state: State        # full resolution state
    coarse_state: State      # what the high-level manager sees
    aliased_fine_states: list[State]  # other fine states that map to the same coarse state

    def is_aliased(self) -> bool:
        """True when multiple fine states share the same coarse representation."""
        return len(self.aliased_fine_states) > 1


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_reward_hiding() -> None:
    # Verify that a sub-manager is rewarded for hitting its sub-goal even when
    # the global goal was not reached (the core Reward Hiding principle, §2).
    rh_success = RewardHiding(sub_task_achieved=True,  global_goal_achieved=False)
    rh_failure = RewardHiding(sub_task_achieved=False, global_goal_achieved=True)
    assert rh_success.sub_manager_reward() == 1.0
    assert rh_failure.sub_manager_reward() == 0.0


def test_example_q_table_update() -> None:
    # Check that a single Q-update moves Q toward the target value.
    mgr = ManagerQTable(level=1, n_states=4, n_tasks=5, n_actions=5, alpha=0.5, gamma=0.9)
    before = float(mgr.Q[0, 0, NORTH])
    mgr.update(
        state_idx=0, task=0, action=NORTH, reward=1.0,
        next_state_idx=1, next_task=0, done=True,
    )
    after = float(mgr.Q[0, 0, NORTH])
    assert after > before, "Q-value should increase after positive reward"


def test_example_multi_grid_coarsening() -> None:
    # Coarsening a fine position (20, 20) in a 32×32, 4-level grid
    # should map to progressively coarser coordinates at higher levels.
    maze = MultiGridMaze(fine_size=32, n_levels=4)
    fine_pos: State = (20, 20)
    coarsest = maze.coarsen(fine_pos, level=0)
    middle   = maze.coarsen(fine_pos, level=2)
    finest   = maze.coarsen(fine_pos, level=3)
    assert finest == fine_pos, "level 3 (finest) should be the identity map"
    assert coarsest[0] <= middle[0] <= finest[0], "coarser levels have smaller indices"


def test_example_feudal_hierarchy_act() -> None:
    # Build a 3-level hierarchy and verify it returns one action per level.
    levels = [
        ManagerQTable(level=0, n_states=1,  n_tasks=1, n_actions=5),  # top
        ManagerQTable(level=1, n_states=4,  n_tasks=5, n_actions=5),  # mid
        ManagerQTable(level=2, n_states=16, n_tasks=5, n_actions=4),  # leaf (no SEARCH)
    ]
    hierarchy = FeudalHierarchy(levels=levels)
    actions = hierarchy.act(
        coarse_states=[0, 2, 10],
        received_tasks=[0, SEARCH, NORTH],
        temp=1.0,
    )
    assert len(actions) == 3
    for a in actions:
        assert isinstance(a, int)


def test_example_path_length_reward() -> None:
    # Shorter paths yield higher rewards (§3).
    r_fast = path_length_reward(steps_taken=2,  max_steps=10)
    r_slow = path_length_reward(steps_taken=9,  max_steps=10)
    r_zero = path_length_reward(steps_taken=10, max_steps=10)
    assert r_fast > r_slow
    assert r_zero == 0.0


def test_example_conditional_update() -> None:
    # A manager's Q-table should only update when the sub-manager obeyed (§3).
    assert should_update_manager(NORTH, NORTH, level=1, n_levels=4) is True
    assert should_update_manager(NORTH, SOUTH, level=1, n_levels=4) is False


def test_example_non_markovian_risk() -> None:
    # Two fine states aliased to the same coarse state → Markov property breaks.
    risk = NonMarkovianRisk(
        fine_state=(4, 4),
        coarse_state=(1, 1),
        aliased_fine_states=[(4, 4), (5, 5)],
    )
    assert risk.is_aliased()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: softmax temperature annealing schedule — paper mentions it but gives no formula; code stub suffices
# uncovered: Singh (1992a) gating / mixture-of-sub-managers comparison — adjacent work, not implemented here
# uncovered: full maze simulation with barriers and goal placement — simulation internals, not the paper's contribution
# uncovered: Figure 3 action-probability visualization — rendering artifact, not a data-structure concept
# uncovered: Moore & Atkeson adaptive resolution integration — future work cited in §4, not part of this paper
# uncovered: convergence / optimality proofs — not provided in the paper; exist for flat Q-learning but not feudal variant
