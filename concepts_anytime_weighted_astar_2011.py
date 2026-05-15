"""
Hansen & Zhou (2007) — "Anytime Heuristic Search"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import heapq
from dataclasses import dataclass, field
from typing import Callable, Optional

# ── §2.1: A* Baseline ─────────────────────────────────────────────────────────

State = str    # abstract node label

@dataclass
class Node:
    """A search node tracked on the Open or Closed list (§2.1)."""
    state:  State
    g:      float          # paper: g(n) — cost of best path from start to n
    h:      float          # paper: h(n) — admissible heuristic estimate to goal
    parent: Optional[Node] = field(default=None, repr=False)

    @property
    def f(self) -> float:
        # paper: f(n) = g(n) + h(n) — lower bound on any solution through n (§2.1)
        return self.g + self.h

    def __lt__(self, other: Node) -> bool:
        return self.f < other.f

HeuristicFn = Callable[[State], float]    # h(node) → admissible estimate
CostFn      = Callable[[State, State], float]  # c(n, n') → edge cost

# ── §2.2: Weighted A* ─────────────────────────────────────────────────────────

@dataclass
class WeightedNode:
    """
    Node with both admissible f and weighted f' evaluation functions (§2.2).
    paper: f'(n) = g(n) + w × h(n), where w ≥ 1.0 is a user-set weight.
    """
    state:  State
    g:      float
    h:      float          # admissible heuristic (for lower bound)
    w:      float = 1.0    # paper: weight parameter w ≥ 1.0

    @property
    def f(self) -> float:
        # paper: f(n) = g(n) + h(n) — admissible lower bound (§2.3)
        return self.g + self.h

    @property
    def f_prime(self) -> float:
        # paper: f'(n) = g(n) + w × h(n) — non-admissible, used for node selection (§2.2)
        return self.g + self.w * self.h

    def __lt__(self, other: WeightedNode) -> bool:
        return self.f_prime < other.f_prime

def weighted_astar_first_solution(
    start:      State,
    goal:       State,
    successors: Callable[[State], list[State]],
    cost_fn:    CostFn,
    heuristic:  HeuristicFn,
    w:          float = 1.5,
) -> Optional[tuple[list[State], float]]:
    """
    Weighted A* (WA*) — finds a first solution with suboptimality ≤ w (§2.2).
    paper: "if h(n) is admissible, the suboptimality bound is w" (§2.2).
    paper: ε-admissible where ε = w − 1.0.
    """
    open_heap: list[WeightedNode] = []
    closed:    dict[State, float] = {}

    s = WeightedNode(state=start, g=0.0, h=heuristic(start), w=w)
    heapq.heappush(open_heap, s)

    while open_heap:
        n = heapq.heappop(open_heap)
        if n.state in closed and closed[n.state] <= n.g:
            continue
        closed[n.state] = n.g
        if n.state == goal:
            return ([], n.g)   # path extraction omitted for brevity
        for succ in successors(n.state):
            new_g = n.g + cost_fn(n.state, succ)
            if succ not in closed or closed[succ] > new_g:
                sn = WeightedNode(state=succ, g=new_g, h=heuristic(succ), w=w)
                heapq.heappush(open_heap, sn)
    return None

# ── §2.3: Anytime Weighted A* (Anytime WA*) ───────────────────────────────────

@dataclass
class AnytimeWAStarState:
    """
    Full state of the Anytime WA* algorithm (Algorithm 1, §2.3).
    paper: open list, closed list, current incumbent solution, and error bound.
    """
    open_list:   list[WeightedNode] = field(default_factory=list)   # paper: OPEN
    closed_list: dict[State, WeightedNode] = field(default_factory=dict)  # paper: CLOSED
    incumbent:   Optional[WeightedNode] = None   # best goal node found so far
    w:           float = 1.5

    @property
    def upper_bound(self) -> float:
        # paper: "upper bound = f-cost of best solution found so far" (§2.3.2)
        return self.incumbent.f if self.incumbent else float("inf")

    @property
    def lower_bound(self) -> float:
        # paper: "lower bound = least f-cost of any currently open node" (§2.3.2)
        return self.open_list[0].f if self.open_list else 0.0

    @property
    def error_bound(self) -> float:
        # paper: Algorithm 1 — error = f(incumbent) − min_{x∈OPEN} f(x) (§2.3.2)
        if self.incumbent is None:
            return float("inf")
        if not self.open_list:
            return 0.0    # open list empty → converged to optimal
        return self.upper_bound - self.lower_bound

def anytime_wa_star(
    start:       State,
    goal:        State,
    successors:  Callable[[State], list[State]],
    cost_fn:     CostFn,
    heuristic:   HeuristicFn,
    w:           float = 1.5,
    interrupted: Callable[[], bool] = lambda: False,
) -> AnytimeWAStarState:
    """
    Anytime Weighted A* — Algorithm 1 from §2.3.
    Three key changes over WA* (§2.3):
      1. Uses non-admissible f'(n) = g(n) + w×h(n) to find first solution quickly.
      2. Continues search after first solution to find improved solutions.
      3. Uses admissible f(n) = g(n) + h(n) with upper-bound pruning to detect convergence.
    paper: "creates an anytime algorithm that finds improved solutions and eventually
    converges to an optimal solution" (§2.3).
    """
    state_obj = AnytimeWAStarState(w=w)
    s = WeightedNode(state=start, g=0.0, h=heuristic(start), w=w)
    heapq.heappush(state_obj.open_list, s)

    while state_obj.open_list and not interrupted():
        n = heapq.heappop(state_obj.open_list)

        # paper: incumbent pruning — skip if f(n) ≥ upper_bound (§2.3)
        if n.f >= state_obj.upper_bound:
            continue

        if n.state in state_obj.closed_list and state_obj.closed_list[n.state].g <= n.g:
            continue
        state_obj.closed_list[n.state] = n

        for succ in successors(n.state):
            new_g   = n.g + cost_fn(n.state, succ)
            new_h   = heuristic(succ)
            new_f   = new_g + new_h

            # paper: "test whether f-cost of newly generated node < current upper bound" (§2.3)
            if new_f >= state_obj.upper_bound:
                continue

            sn = WeightedNode(state=succ, g=new_g, h=new_h, w=w)

            # paper: "test whether a node is a goal as soon as generated, not when expanded" (§2.3)
            if succ == goal:
                if state_obj.incumbent is None or new_g < state_obj.upper_bound:
                    state_obj.incumbent = sn    # improved upper bound
                continue

            if succ in state_obj.closed_list:
                if state_obj.closed_list[succ].g > new_g:
                    # paper: "reopen node when better path found" (§2.1, consistent heuristic note)
                    del state_obj.closed_list[succ]
                    heapq.heappush(state_obj.open_list, sn)
            else:
                heapq.heappush(state_obj.open_list, sn)

    return state_obj

# ── §2.3.1: Convergence Theorem ────────────────────────────────────────────────

# Theorem 1 (§2.3.1): Anytime WA* always terminates and the last solution is optimal.
# Proof sketch (encoded as comments, not code):
#   - Before optimal found: any optimal path has a node n on Open with f(n) ≤ f*.
#     → f'(n) ≤ w × f*  (bounded expansion set, guarantees termination)
#   - After optimal found: only nodes with f(n) < f* remain; finite set → terminates.

def optimal_solution_test(search_state: AnytimeWAStarState) -> bool:
    """
    paper: "convergence test — best solution is optimal iff no open node has f < f(incumbent)" (§2.3.1).
    Returns True when the incumbent is provably optimal.
    """
    if search_state.incumbent is None:
        return False
    return not any(n.f < search_state.upper_bound for n in search_state.open_list)

# ── §2.3.2: Error Bound ────────────────────────────────────────────────────────

@dataclass
class BoundedSolution:
    """
    An anytime solution together with its current suboptimality bound (§2.3.2).
    paper: the algorithm "refines both an upper and lower bound on the optimal cost" (§2.3.2).
    """
    solution_cost: float   # upper bound: cost of best solution found
    lower_bound:   float   # lower bound: min f-value in Open list

    @property
    def suboptimality_bound(self) -> float:
        # paper: error = f(incumbent) − min_{x∈OPEN} f(x) (Algorithm 1)
        return self.solution_cost - self.lower_bound

# ── §3: Anytime RBFS ──────────────────────────────────────────────────────────

@dataclass
class RBFSFrame:
    """
    Recursive Best-First Search (RBFS) stack frame (§3).
    paper: RBFS is a memory-efficient version of A* that uses O(bd) space (§3).
    paper: "Weighted RBFS transformed into Anytime RBFS by same three-step approach" (§3).
    """
    node:           State
    g:              float
    h:              float
    f_limit:        float    # paper: "f-limit — threshold controlling how deep to search" (§3)
    best_alternate: float    # paper: "f-value of the best alternative at this level" (§3)

    @property
    def f_prime(self) -> float:
        # paper: f'(n) = g(n) + w × h(n) for weighted RBFS (§3)
        return self.g + self.h   # w=1 shown here; caller applies weight

# paper §3: Anytime RBFS uses the same three changes as Anytime WA*:
#   1. Non-admissible f' for node selection
#   2. Continue after first solution found
#   3. Admissible f for convergence pruning
# Stub — full recursive implementation omitted (recursion structure, not core contribution).

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_weighted_node_evaluation() -> None:
    # illustrates §2.2: f vs f' — weighted evaluation inflates h to bias depth-first
    n = WeightedNode(state="a", g=2.0, h=3.0, w=2.0)
    assert n.f == 5.0          # admissible lower bound
    assert n.f_prime == 8.0    # non-admissible, used for ordering

def test_example_suboptimality_bound() -> None:
    # illustrates §2.2: ε-admissibility — cost ≤ w × optimal
    w = 1.5
    # if optimal is 10, first solution cost ≤ 15
    optimal = 10.0
    assert w * optimal == 15.0

def test_example_anytime_convergence() -> None:
    # illustrates §2.3.1: open list empty → error = 0 → optimal found
    s = AnytimeWAStarState()
    goal_node = WeightedNode(state="goal", g=5.0, h=0.0, w=1.5)
    s.incumbent = goal_node
    # open list is empty → error bound is 0
    assert s.error_bound == 0.0

def test_example_bounded_solution_report() -> None:
    # illustrates §2.3.2: suboptimality bound narrows as search continues
    sol = BoundedSolution(solution_cost=12.0, lower_bound=10.0)
    assert sol.suboptimality_bound == 2.0   # still 2 above lower bound

def test_example_incumbent_pruning() -> None:
    # illustrates §2.3: nodes with f ≥ upper_bound are pruned without expansion
    s = AnytimeWAStarState()
    s.incumbent = WeightedNode(state="goal", g=10.0, h=0.0)
    assert s.upper_bound == 10.0
    pruned_node = WeightedNode(state="x", g=8.0, h=3.0)   # f = 11 ≥ 10
    assert pruned_node.f >= s.upper_bound   # would be skipped

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Anytime RBFS recursive implementation (§3) — recursion bookkeeping, not core idea
# uncovered: dynamic weighting variant (Pohl 1973) — adjusts w with depth; tangential
# uncovered: Enhanced A* comparison (Ikeda & Imai 1994) — related prior work, §2.3 footnote
# uncovered: empirical domains — sliding-tile puzzles, STRIPS planning, sequence alignment (§2.4); not code-amenable
# uncovered: AND/OR graph anytime extensions — mentioned in §2.2, not elaborated
