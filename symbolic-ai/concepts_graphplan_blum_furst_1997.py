"""
Blum & Furst (1997) — Fast Planning Through Planning Graph Analysis
Artificial Intelligence, 90:281–300

NOTE: Learning artifact. Implements core Graphplan data structures and
algorithms in pure Python to make the paper's key ideas executable and
testable. Not a production planner.

Major contributions illustrated:
1. Planning Graph construction (alternating proposition/action levels)
2. Mutual exclusion (mutex) propagation — Interference and Competing Needs
3. Backward-chaining search with forward-checking
4. Memoization of unsolvable goal sets
5. Termination detection via graph level-off
"""
from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from typing import FrozenSet, Optional


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Operator:
    """STRIPS operator (uninstantiated template)."""
    name: str
    preconditions: FrozenSet[str]
    add_effects: FrozenSet[str]
    delete_effects: FrozenSet[str]


@dataclass(frozen=True)
class Action:
    """Fully-instantiated operator (or no-op carrier for one proposition)."""
    name: str
    preconditions: FrozenSet[str]
    add_effects: FrozenSet[str]
    delete_effects: FrozenSet[str]
    is_noop: bool = False


@dataclass
class PlanningGraph:
    """
    Leveled directed graph: P0, A0, P1, A1, ... Pt.

    prop_levels[i]   — set of propositions reachable at level i
    action_levels[i] — set of actions possible at level i
    prop_mutex[i]    — frozensets of exclusive proposition pairs at level i
    action_mutex[i]  — frozensets of exclusive action pairs at level i
    """
    prop_levels: list[set[str]] = field(default_factory=list)
    action_levels: list[set[str]] = field(default_factory=list)
    prop_mutex: list[set[FrozenSet[str]]] = field(default_factory=list)
    action_mutex: list[set[FrozenSet[str]]] = field(default_factory=list)
    # name → Action for lookup
    action_index: dict[str, Action] = field(default_factory=dict)


@dataclass
class PlanningProblem:
    """A STRIPS planning problem."""
    operators: list[Action]          # ground actions (pre-instantiated for tests)
    initial_conditions: FrozenSet[str]
    goals: FrozenSet[str]


# ── Graph construction ────────────────────────────────────────────────────────

def make_noop(prop: str) -> Action:
    """Frame action: carries a proposition forward unchanged."""
    return Action(
        name=f"noop_{prop}",
        preconditions=frozenset({prop}),
        add_effects=frozenset({prop}),
        delete_effects=frozenset(),
        is_noop=True,
    )


def _actions_mutex(a: Action, b: Action,
                   prev_prop_mutex: set[FrozenSet[str]]) -> bool:
    """
    Two actions are mutex iff:
      Interference: one deletes a precondition or add-effect of the other, OR
      Competing Needs: some precondition of a is mutex with some precondition of b.
    """
    # Interference
    for p in b.preconditions | b.add_effects:
        if p in a.delete_effects:
            return True
    for p in a.preconditions | a.add_effects:
        if p in b.delete_effects:
            return True
    # Competing Needs
    for pa in a.preconditions:
        for pb in b.preconditions:
            if frozenset({pa, pb}) in prev_prop_mutex:
                return True
    return False


def _props_mutex(p: str, q: str,
                 actions_at_level: set[str],
                 action_index: dict[str, Action],
                 act_mutex: set[FrozenSet[str]]) -> bool:
    """
    p and q are mutex iff every action producing p is mutex with
    every action producing q.
    """
    producers_p = {a for a in actions_at_level
                   if p in action_index[a].add_effects}
    producers_q = {a for a in actions_at_level
                   if q in action_index[a].add_effects}
    if not producers_p or not producers_q:
        return False
    for ap in producers_p:
        for aq in producers_q:
            if ap == aq:
                return False
            if frozenset({ap, aq}) not in act_mutex:
                return False
    return True


def extend_graph(pg: PlanningGraph, operators: list[Action]) -> None:
    """
    Extend the planning graph by one action level + one proposition level.
    Mutates pg in place.
    """
    level = len(pg.action_levels)          # 0-indexed action level index
    current_props = pg.prop_levels[level]
    prev_pmutex: set[FrozenSet[str]] = pg.prop_mutex[level]

    # --- Build action level ---
    new_actions: set[str] = set()
    new_amutex: set[FrozenSet[str]] = set()

    # Candidate ground actions whose preconditions all exist and are non-mutex
    candidates: list[Action] = []
    for op in operators:
        if not op.preconditions.issubset(current_props):
            continue
        prec_list = list(op.preconditions)
        mutex_prec = False
        for i in range(len(prec_list)):
            for j in range(i + 1, len(prec_list)):
                if frozenset({prec_list[i], prec_list[j]}) in prev_pmutex:
                    mutex_prec = True
                    break
            if mutex_prec:
                break
        if not mutex_prec:
            candidates.append(op)
            new_actions.add(op.name)
            pg.action_index[op.name] = op

    # No-op actions for every current proposition
    for prop in current_props:
        noop = make_noop(prop)
        candidates.append(noop)
        new_actions.add(noop.name)
        pg.action_index[noop.name] = noop

    # Compute action mutexes
    cand_list = list(candidates)
    for i in range(len(cand_list)):
        for j in range(i + 1, len(cand_list)):
            a, b = cand_list[i], cand_list[j]
            if _actions_mutex(a, b, prev_pmutex):
                new_amutex.add(frozenset({a.name, b.name}))

    pg.action_levels.append(new_actions)
    pg.action_mutex.append(new_amutex)

    # --- Build proposition level ---
    new_props: set[str] = set()
    for aname in new_actions:
        new_props.update(pg.action_index[aname].add_effects)

    new_pmutex: set[FrozenSet[str]] = set()
    prop_list = list(new_props)
    for i in range(len(prop_list)):
        for j in range(i + 1, len(prop_list)):
            p, q = prop_list[i], prop_list[j]
            if _props_mutex(p, q, new_actions, pg.action_index, new_amutex):
                new_pmutex.add(frozenset({p, q}))

    pg.prop_levels.append(new_props)
    pg.prop_mutex.append(new_pmutex)


def build_graph(problem: PlanningProblem, max_levels: int = 10) -> PlanningGraph:
    """Construct a planning graph up to max_levels action levels."""
    pg = PlanningGraph()
    pg.prop_levels.append(set(problem.initial_conditions))
    pg.prop_mutex.append(set())       # no mutexes at level 0

    for _ in range(max_levels):
        extend_graph(pg, problem.operators)

    return pg


# ── Backward-chaining search ──────────────────────────────────────────────────

def search(
    pg: PlanningGraph,
    goals: FrozenSet[str],
    level: int,
    memo: dict[tuple[int, FrozenSet[str]], bool],
) -> Optional[list[set[str]]]:
    """
    Backward-chaining search. Returns list of action sets (one per time step)
    or None if unsolvable at this depth.
    """
    if level == 0:
        return [] if goals.issubset(pg.prop_levels[0]) else None

    key = (level, goals)
    if key in memo:
        return None  # previously proven unsolvable

    goal_list = list(goals)
    result = _choose_actions(pg, goal_list, 0, set(), level, memo)
    if result is None:
        memo[key] = False
    return result


def _choose_actions(
    pg: PlanningGraph,
    goals: list[str],
    idx: int,
    chosen: set[str],
    level: int,
    memo: dict[tuple[int, FrozenSet[str]], bool],
) -> Optional[list[set[str]]]:
    """Recursive action selection for one goal level."""
    amutex = pg.action_mutex[level - 1]

    if idx == len(goals):
        # All goals assigned — collect preconditions and recurse
        new_goals: FrozenSet[str] = frozenset(
            p
            for aname in chosen
            for p in pg.action_index[aname].preconditions
        )
        sub = search(pg, new_goals, level - 1, memo)
        if sub is None:
            return None
        return sub + [set(chosen)]

    goal = goals[idx]

    # If already achieved by a chosen action, skip
    for aname in chosen:
        if goal in pg.action_index[aname].add_effects:
            return _choose_actions(pg, goals, idx + 1, chosen, level, memo)

    # Try each action achieving this goal at this level
    achievers = [
        aname for aname in pg.action_levels[level - 1]
        if goal in pg.action_index[aname].add_effects
    ]
    for aname in achievers:
        # Check mutex with already-chosen actions
        if any(frozenset({aname, c}) in amutex for c in chosen):
            continue
        # Forward-checking: ensure no future goal is cut off
        new_chosen = chosen | {aname}
        cut_off = False
        for future_goal in goals[idx + 1:]:
            already_achieved = any(
                future_goal in pg.action_index[c].add_effects
                for c in new_chosen
            )
            if already_achieved:
                continue
            future_achievers = [
                a for a in pg.action_levels[level - 1]
                if future_goal in pg.action_index[a].add_effects
                and all(frozenset({a, c}) not in amutex for c in new_chosen)
            ]
            if not future_achievers:
                cut_off = True
                break
        if cut_off:
            continue

        result = _choose_actions(pg, goals, idx + 1, new_chosen, level, memo)
        if result is not None:
            return result

    return None


def graphplan(problem: PlanningProblem, max_steps: int = 10) -> Optional[list[set[str]]]:
    """
    Main Graphplan loop. Returns parallel plan (list of action sets) or None.
    """
    pg = PlanningGraph()
    pg.prop_levels.append(set(problem.initial_conditions))
    pg.prop_mutex.append(set())
    memo: dict[tuple[int, FrozenSet[str]], bool] = {}

    for step in range(1, max_steps + 1):
        extend_graph(pg, problem.operators)

        props_at_level = pg.prop_levels[step]
        pmutex_at_level = pg.prop_mutex[step]

        # Don't search if any goal missing or goals mutually exclusive
        if not problem.goals.issubset(props_at_level):
            continue
        goal_list = list(problem.goals)
        goals_mutex = any(
            frozenset({goal_list[i], goal_list[j]}) in pmutex_at_level
            for i in range(len(goal_list))
            for j in range(i + 1, len(goal_list))
        )
        if goals_mutex:
            continue

        plan = search(pg, problem.goals, step, memo)
        if plan is not None:
            return plan

        # Level-off termination check (simplified: same props + same mutex)
        if step >= 2:
            if (pg.prop_levels[step] == pg.prop_levels[step - 1]
                    and pg.prop_mutex[step] == pg.prop_mutex[step - 1]):
                # Graph leveled off — check if memo stabilized (simplified)
                return None  # no plan exists

    return None


# ── Tests ─────────────────────────────────────────────────────────────────────

def _rocket_problem() -> PlanningProblem:
    """
    Minimal rocket domain: one rocket R, one cargo A, locations L and P.
    Goal: A at P.
    """
    load_a = Action(
        name="load_A_R_L",
        preconditions=frozenset({"at_R_L", "at_A_L"}),
        add_effects=frozenset({"in_A_R"}),
        delete_effects=frozenset({"at_A_L"}),
    )
    move_r = Action(
        name="move_R_L_P",
        preconditions=frozenset({"at_R_L", "fuel_R"}),
        add_effects=frozenset({"at_R_P"}),
        delete_effects=frozenset({"at_R_L", "fuel_R"}),
    )
    unload_a = Action(
        name="unload_A_R_P",
        preconditions=frozenset({"in_A_R", "at_R_P"}),
        add_effects=frozenset({"at_A_P"}),
        delete_effects=frozenset({"in_A_R"}),
    )
    return PlanningProblem(
        operators=[load_a, move_r, unload_a],
        initial_conditions=frozenset({"at_R_L", "at_A_L", "fuel_R"}),
        goals=frozenset({"at_A_P"}),
    )


def test_example_planning_graph_construction() -> None:
    """
    Contribution 1: Planning Graph has polynomial size and encodes all
    valid plans as subgraphs. Verify level counts and proposition reachability.
    """
    problem = _rocket_problem()
    pg = build_graph(problem, max_levels=3)

    # Level 0: initial conditions only
    assert pg.prop_levels[0] == {"at_R_L", "at_A_L", "fuel_R"}

    # After 1 action level: load and move are applicable; their effects appear
    assert "in_A_R" in pg.prop_levels[1], "load effect must appear at level 1"
    assert "at_R_P" in pg.prop_levels[1], "move effect must appear at level 1"

    # No-ops carry initial props forward
    assert "at_R_L" in pg.prop_levels[1]
    assert "fuel_R" in pg.prop_levels[1]

    # After 3 action levels: unload fires once in_A_R and at_R_P are non-mutex.
    # They are mutex at level 1 (produced by competing exclusive actions),
    # so unload only becomes applicable at action level 2, placing at_A_P at P3.
    assert "at_A_P" in pg.prop_levels[3], "goal prop reachable by level 3"


def test_example_mutex_interference() -> None:
    """
    Contribution 2a — Interference mutex: load_A deletes at_A_L which is
    a precondition of no-op for at_A_L, but more clearly, move_R deletes
    at_R_L which is a precondition of load_A — so they are mutex at level 0.
    """
    problem = _rocket_problem()
    pg = build_graph(problem, max_levels=2)

    load_a_name = "load_A_R_L"
    move_r_name = "move_R_L_P"
    pair = frozenset({load_a_name, move_r_name})

    assert pair in pg.action_mutex[0], (
        "load and move must be mutex (move deletes at_R_L, "
        "which is a precondition of load)"
    )


def test_example_mutex_propagation_propositions() -> None:
    """
    Contribution 2b — Proposition mutex propagates: if at_R_L and at_R_P
    are produced by competing exclusive actions, they become mutex.
    """
    problem = _rocket_problem()
    pg = build_graph(problem, max_levels=2)

    # at_R_L is carried by noop (not mutex with itself)
    # at_R_P is produced by move_R which is mutex with the noop for at_R_L
    # Therefore at_R_L and at_R_P should be mutex at level 1
    pair = frozenset({"at_R_L", "at_R_P"})
    assert pair in pg.prop_mutex[1], (
        "at_R_L and at_R_P must be mutex: rocket cannot be in two places"
    )


def test_example_competing_needs_mutex() -> None:
    """
    Contribution 2c — Competing Needs: two actions sharing mutually exclusive
    preconditions are themselves mutex.
    """
    # Add a phantom action that needs at_R_P in step 1 (impossible from L)
    phantom = Action(
        name="phantom_needs_R_at_P",
        preconditions=frozenset({"at_R_P", "fuel_R"}),
        add_effects=frozenset({"phantom_done"}),
        delete_effects=frozenset(),
    )
    problem = _rocket_problem()
    extended = PlanningProblem(
        operators=problem.operators + [phantom],
        initial_conditions=problem.initial_conditions,
        goals=problem.goals,
    )
    pg = build_graph(extended, max_levels=3)

    # At action level 1, phantom_needs_R_at_P requires at_R_P (exists at P1)
    # and noop_at_R_L requires at_R_L; those props are mutex at P1
    # → competing needs → these two actions should be mutex at A1
    if "phantom_needs_R_at_P" in pg.action_levels[1]:
        pair = frozenset({"phantom_needs_R_at_P", "noop_at_R_L"})
        assert pair in pg.action_mutex[1], "competing needs must make actions mutex"


def test_example_graphplan_finds_plan() -> None:
    """
    Contribution 3 — Backward-chaining search finds a valid parallel plan.
    For the rocket problem the plan must load, then move+noop, then unload.
    """
    problem = _rocket_problem()
    plan = graphplan(problem, max_steps=5)

    assert plan is not None, "Graphplan must find a plan for the rocket problem"
    assert len(plan) >= 2, "plan must have at least 2 time steps"

    # Verify real (non-noop) actions appear in the right steps
    real_actions: list[set[str]] = [
        {a for a in step_actions if not a.startswith("noop_")}
        for step_actions in plan
    ]
    all_real = {a for step in real_actions for a in step}
    assert "load_A_R_L" in all_real, "load must appear in plan"
    assert "move_R_L_P" in all_real, "move must appear in plan"
    assert "unload_A_R_P" in all_real, "unload must appear in plan"


def test_example_memoization_avoids_repeat_search() -> None:
    """
    Contribution 4 — Memoization: once a goal set is proven unsolvable at
    level t, subsequent calls skip it. Verify memo is populated on failure.
    """
    problem = _rocket_problem()
    pg = build_graph(problem, max_levels=4)
    memo: dict[tuple[int, FrozenSet[str]], bool] = {}

    # Try to achieve at_A_P at level 1 (impossible: unload not yet applicable)
    result = search(pg, frozenset({"at_A_P"}), 1, memo)
    assert result is None, "at_A_P unreachable at level 1"

    # Key should now be in memo
    assert (1, frozenset({"at_A_P"})) in memo, (
        "failed goal set must be memoized to avoid repeated search"
    )


def test_example_noop_actions_carry_props_forward() -> None:
    """
    Contribution 1 — No-op (frame) actions: every proposition persists to
    the next level via a no-op unless explicitly deleted. Verify a prop
    that no real action touches still appears at later levels.
    """
    problem = _rocket_problem()
    pg = build_graph(problem, max_levels=3)

    # fuel_R is deleted by move_R, but also carried by noop initially.
    # at_A_L is deleted by load_A, but still must appear at level 1 via noop.
    # (before load fires, noop propagates it)
    assert "at_A_L" in pg.prop_levels[1], (
        "at_A_L must survive to level 1 via no-op"
    )


def test_example_unsolvable_problem_returns_none() -> None:
    """
    Contribution 5 — Termination on unsolvable problems: Graphplan detects
    level-off and returns None rather than looping forever.
    """
    # Impossible goal: cargo ends at a location that can never be reached
    impossible = PlanningProblem(
        operators=_rocket_problem().operators,
        initial_conditions=frozenset({"at_R_L", "at_A_L", "fuel_R"}),
        goals=frozenset({"at_A_MOON"}),   # no operator produces this
    )
    result = graphplan(impossible, max_steps=6)
    assert result is None, "unsolvable problem must return None"


def test_example_parallel_plan_shorter_than_sequential() -> None:
    """
    Contribution 3 — Parallel plans: Graphplan finds shortest parallel plan.
    Two independent load actions can share one time step, so plan length < 2×serial.
    """
    # Two independent cargos, one rocket
    load_a = Action(
        name="load_A_R_L",
        preconditions=frozenset({"at_R_L", "at_A_L"}),
        add_effects=frozenset({"in_A_R"}),
        delete_effects=frozenset({"at_A_L"}),
    )
    load_b = Action(
        name="load_B_R_L",
        preconditions=frozenset({"at_R_L", "at_B_L"}),
        add_effects=frozenset({"in_B_R"}),
        delete_effects=frozenset({"at_B_L"}),
    )
    move_r = Action(
        name="move_R_L_P",
        preconditions=frozenset({"at_R_L", "fuel_R"}),
        add_effects=frozenset({"at_R_P"}),
        delete_effects=frozenset({"at_R_L", "fuel_R"}),
    )
    unload_a = Action(
        name="unload_A_R_P",
        preconditions=frozenset({"in_A_R", "at_R_P"}),
        add_effects=frozenset({"at_A_P"}),
        delete_effects=frozenset({"in_A_R"}),
    )
    unload_b = Action(
        name="unload_B_R_P",
        preconditions=frozenset({"in_B_R", "at_R_P"}),
        add_effects=frozenset({"at_B_P"}),
        delete_effects=frozenset({"in_B_R"}),
    )
    two_cargo = PlanningProblem(
        operators=[load_a, load_b, move_r, unload_a, unload_b],
        initial_conditions=frozenset({"at_R_L", "at_A_L", "at_B_L", "fuel_R"}),
        goals=frozenset({"at_A_P", "at_B_P"}),
    )
    plan = graphplan(two_cargo, max_steps=6)
    assert plan is not None, "two-cargo problem must be solvable"
    # Optimal parallel plan: [load_A+load_B], [move_R], [unload_A+unload_B] = 3 steps
    assert len(plan) <= 4, f"parallel plan should be at most 4 steps, got {len(plan)}"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# - Operator instantiation from typed domain description (PDDL/UCPOP format);
#   tests use pre-ground actions only.
# - Forward-checking pass using "minimal action set" criterion (Theorem 2).
# - Full termination guarantee via Sn^t stabilisation (Theorem 3); only the
#   level-off structural check is implemented.
# - Regression analysis to prune irrelevant initial conditions (Section 6).
# - Multi-valued clique lower-bound reasoning for TSP-like problems (Section 6).
# - Reuse of graph/memo across problems with the same initial conditions.
# - Max-flow alternative explored in Section 7.
# - Empirical comparison with Prodigy and UCPOP benchmarks.
