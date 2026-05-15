"""
Kaindl & Kainz (1997) — "Bidirectional Heuristic Search Reconsidered"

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

# ── §2.1: Core A* Data Structures ─────────────────────────────────────────────

State = str   # abstract state identifier; paper works with node labels

@dataclass
class Node:
    """A search node on the Open or Closed list (§2.1)."""
    state:  State
    g:      float          # paper: g(n) — cost of best path found from start s to n
    h:      float          # paper: h(n) — heuristic estimate of cost from n to goal
    parent: Optional[Node] = field(default=None, repr=False)

    @property
    def f(self) -> float:
        # paper: f(n) = g(n) + h(n) — evaluation function used by A* (§2.1)
        return self.g + self.h

    def __lt__(self, other: Node) -> bool:
        return self.f < other.f

HeuristicFn = Callable[[State, State], float]   # h(node, goal) → estimate
CostFn      = Callable[[State, State], float]   # k1(m, n) → edge cost

# ── §2.1: A* ──────────────────────────────────────────────────────────────────

@dataclass
class AStarResult:
    """Return value of a unidirectional A* search."""
    path:        list[State]
    cost:        float
    nodes_expanded: int

def astar(
    start: State,
    goal:  State,
    successors: Callable[[State], list[State]],
    cost_fn:    CostFn,
    heuristic:  HeuristicFn,
) -> Optional[AStarResult]:
    """
    Standard A* search (Hart, Nilsson & Raphael 1968), as reviewed in §2.1.
    Open list is a min-heap ordered by f(n) = g(n) + h(n).
    Closed list tracks expanded nodes; reopening handles inconsistent heuristics.
    """
    open_heap: list[Node] = []
    open_map:  dict[State, Node] = {}
    closed:    dict[State, Node] = {}
    expanded = 0

    s_node = Node(state=start, g=0.0, h=heuristic(start, goal))
    heapq.heappush(open_heap, s_node)
    open_map[start] = s_node

    while open_heap:
        n = heapq.heappop(open_heap)
        if n.state in closed and closed[n.state].g <= n.g:
            continue
        closed[n.state] = n
        expanded += 1

        if n.state == goal:
            path: list[State] = []
            cur: Optional[Node] = n
            while cur is not None:
                path.append(cur.state)
                cur = cur.parent
            return AStarResult(path=list(reversed(path)), cost=n.g, nodes_expanded=expanded)

        for succ in successors(n.state):
            new_g = n.g + cost_fn(n.state, succ)
            if succ in closed and closed[succ].g <= new_g:
                continue
            h_val = heuristic(succ, goal)
            succ_node = Node(state=succ, g=new_g, h=h_val, parent=n)
            heapq.heappush(open_heap, succ_node)
            open_map[succ] = succ_node

    return None

# ── §2.2: BHPA — Traditional Bidirectional Heuristic Search (Pohl 1971) ───────

@dataclass
class BidirState:
    """
    State for bidirectional search: two A*-style frontiers running simultaneously.
    paper: "BHPA can be viewed as two A*-type searches in opposite directions" (§2.2.1).
    """
    open_fwd:    list[Node] = field(default_factory=list)    # paper: Open1 — forward frontier
    open_bwd:    list[Node] = field(default_factory=list)    # paper: Open2 — backward frontier
    closed_fwd:  dict[State, Node] = field(default_factory=dict)
    closed_bwd:  dict[State, Node] = field(default_factory=dict)
    incumbent:   Optional[float] = None   # paper: best solution cost found at frontier meeting

def cardinality_criterion(bidir: BidirState) -> int:
    """
    paper: "cardinality criterion (Pohl, 1971): if |Open1| ≤ |Open2| then d←1 else d←2" (§2.2.1).
    Returns search direction: 1 = forward, 2 = backward.
    """
    return 1 if len(bidir.open_fwd) <= len(bidir.open_bwd) else 2

# ── §2.2.2: Front-to-Front Evaluations (wave-shaping) ────────────────────────

def front_to_front_eval(node: Node, opposing_open: list[Node]) -> float:
    """
    paper: "front-to-front evaluations estimate the minimal cost of some path from the
    evaluated node on one search front to the nodes in the opposing front" (§2.2.2).
    Wave-shaping algorithms (de Champeaux, Politowski & Pohl) use this; it is more
    accurate but much more computationally expensive than front-to-end evaluation.
    This stub shows the interface; real implementations scan the entire opposing frontier.
    """
    if not opposing_open:
        return float("inf")
    # approximate: min distance to any node in opposing Open list
    return min(abs(hash(node.state) - hash(n.state)) for n in opposing_open) * 0.001

# ── §3: The Missile Metaphor Debunked ─────────────────────────────────────────

# paper §1: "we demonstrate that [search frontiers passing each other] conjecture is wrong".
# The real problem is NOT frontiers passing each other but rather:
#   1. BHPA's poor front selection (cardinality criterion allows this to happen anyway)
#   2. Most effort is spent AFTER first meeting: proving no better solution exists.

@dataclass
class MeetingPoint:
    """
    Recorded when forward and backward frontiers share a node (§1, §2.2.1).
    paper: "Whenever the search frontiers meet at some node n, a solution is found.
    Its cost is g1(n) + g2(n)" (§2.2.1).
    """
    node:      State
    g_fwd:     float   # g1(n) — forward path cost to n
    g_bwd:     float   # g2(n) — backward path cost from n to goal

    @property
    def solution_cost(self) -> float:
        return self.g_fwd + self.g_bwd

def termination_condition(bidir: BidirState, best_cost: float) -> bool:
    """
    paper: termination condition needed to guarantee optimal solutions (§2.2.1).
    The first meeting of frontiers does NOT guarantee optimality.
    Must continue until no node on either Open list can yield a better solution.
    """
    if not bidir.open_fwd or not bidir.open_bwd:
        return True
    lower_bound = bidir.open_fwd[0].f + bidir.open_bwd[0].f
    # paper: C* ≤ lower_bound implies current incumbent is optimal (§2.2.1)
    return lower_bound >= best_cost

# ── §3: Difference Approach — Dynamic Heuristic Improvement ──────────────────

@dataclass
class DifferenceEntry:
    """
    paper: "difference approach — utilizes differences of known costs and their
    heuristic estimates to improve other heuristic estimates" (§3, Abstract).
    Stored in a table indexed by state.
    """
    state:     State
    g_known:   float   # exact cost discovered during search
    h_static:  float   # static heuristic value h(state)

    @property
    def error(self) -> float:
        # paper: difference = actual cost − heuristic estimate
        return self.g_known - self.h_static

def improved_heuristic(
    node:       State,
    goal:       State,
    static_h:   HeuristicFn,
    diff_table: dict[State, DifferenceEntry],
) -> float:
    """
    paper: "dynamic evaluation function" — improve h(node) using cached error
    estimates from nodes whose exact costs are known (§3).
    Best improvement found among entries in diff_table.
    """
    base = static_h(node, goal)
    best_improvement = 0.0
    for entry in diff_table.values():
        # use error at known node to correct estimate at current node
        best_improvement = max(best_improvement, entry.error)
    return base + best_improvement

# ── §4: Generic Non-Traditional Bidirectional Search ──────────────────────────

@dataclass
class GenericBidirConfig:
    """
    paper: "generic approach to bidirectional heuristic search" (§4, Abstract).
    Encompasses a whole class of non-traditional bidirectional algorithms.
    Can be instantiated for sufficient memory (A*-style) or limited memory (IDA*-style).
    """
    memory_limited:    bool = False    # if True: use IDA*-style iterations (§4.2)
    use_diff_approach: bool = True     # if True: apply difference-based dynamic heuristics (§3)
    eval_mode:         str  = "front-to-end"  # or "front-to-front" (§2.2.2)

# ── §2.1: IDA* and Transposition Table (Trans, Reinefeld & Marsland 1994) ─────

@dataclass
class TranspositionEntry:
    """
    paper: "Trans uses a transposition table for two purposes: recognizing transpositions
    and caching best heuristic values acquired dynamically (back-up idea)" (§2.1).
    """
    state:        State
    best_g:       float                    # lowest g-cost seen for this node
    backed_up_h:  Optional[float] = None   # paper: H1(A) = max(h1(A), min_i(k1(A,Bi)+h1(Bi)))

def back_up(
    parent:   State,
    children: list[tuple[State, float]],  # (child_state, edge_cost)
    h_static: HeuristicFn,
    goal:     State,
) -> float:
    """
    paper: back-up idea (Fig. 1, §2.1).
    H1(A) = max( h1(A), min_i( k1(A, Bi) + h1(Bi) ) )
    Improves the stored heuristic value of A by propagating children's values upward.
    """
    static_val  = h_static(parent, goal)
    child_min   = min((cost + h_static(child, goal)) for child, cost in children) if children else float("inf")
    return max(static_val, child_min)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_astar_trivial() -> None:
    # illustrates §2.1: A* on a 3-node path s → m → t
    def successors(s: State) -> list[State]:
        return {"s": ["m"], "m": ["t"], "t": []}[s]
    def cost_fn(a: State, b: State) -> float:
        return 1.0
    def heuristic(n: State, goal: State) -> float:
        return {"s": 2.0, "m": 1.0, "t": 0.0}[n]
    result = astar("s", "t", successors, cost_fn, heuristic)
    assert result is not None
    assert result.cost == 2.0
    assert result.path == ["s", "m", "t"]

def test_example_cardinality_criterion() -> None:
    # illustrates §2.2.1: Pohl's decision rule for direction selection
    bidir = BidirState(
        open_fwd=[Node("a", 0, 1), Node("b", 1, 0)],
        open_bwd=[Node("c", 0, 2)],
    )
    # |Open1|=2 > |Open2|=1, so search backward
    assert cardinality_criterion(bidir) == 2

def test_example_meeting_point_cost() -> None:
    # illustrates §2.2.1: solution cost at frontier meeting = g1(n) + g2(n)
    mp = MeetingPoint(node="mid", g_fwd=3.0, g_bwd=4.0)
    assert mp.solution_cost == 7.0

def test_example_back_up() -> None:
    # illustrates Fig. 1: H1(A) = max(h1(A), min_i(k1(A,Bi)+h1(Bi)))
    def h(n: State, goal: State) -> float:
        return {"A": 2.0, "B1": 1.0, "B2": 0.5, "t": 0.0}[n]
    children = [("B1", 1.0), ("B2", 0.8)]  # (child, edge_cost)
    result = back_up("A", children, h, "t")
    # min(1.0+1.0, 0.8+0.5) = min(2.0, 1.3) = 1.3; max(2.0, 1.3) = 2.0
    assert result == 2.0

def test_example_difference_improved_heuristic() -> None:
    # illustrates §3: dynamic improvement via stored errors
    def static_h(n: State, goal: State) -> float:
        return 1.0
    table = {"x": DifferenceEntry(state="x", g_known=3.0, h_static=1.0)}
    improved = improved_heuristic("q", "t", static_h, table)
    assert improved >= 1.0   # must be at least as good as static

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: BS* (Kwa 1989) variant — specific rule improvements over BHPA; minor variant
# uncovered: perimeter search (Dillenburg & Nelson 1994) — memory-efficient bidirectional; tangential
# uncovered: empirical results (§5) — 15-puzzle and travelling salesman experiments; not code-amenable
# uncovered: limited-memory instantiation of generic bidirectional (§4.2) — BIDA* details; complex bookkeeping
# uncovered: wave-shaping algorithm full implementations — prohibitively complex for a concepts file
