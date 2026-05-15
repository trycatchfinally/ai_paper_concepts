"""
Nilsson (1980) — "Principles of Artificial Intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Source note: the available extracted text is Newell's book review (Contemporary Psychology,
1980), not the book itself. Concepts are derived from Newell's precise description of the
book's structure plus well-documented prior Nilsson work (STRIPS, heuristic search) cited
within it.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# ── Production system ──────────────────────────────────────────────────────────
# Newell's review: "The uniform procedural mold Nilsson chooses to call production systems."
# Tripartite structure: global data base, productions (condition-action pairs), control system.

@dataclass
class Production:
    """
    A condition-action rule (Nilsson ch. 6, cited by Newell as "productions").
    Fires when condition matches the global data base; action modifies the data base.
    """
    name:      str
    condition: Callable[[set[str]], bool]   # pattern matched against the global data base
    action:    Callable[[set[str]], None]   # modifies the global data base in place

@dataclass
class GlobalDataBase:
    """
    The shared working memory of a production system (Nilsson ch. 3-6).
    Expressed in the predicate calculus throughout the book (Newell's review).
    """
    facts: set[str] = field(default_factory=set)

    def assert_fact(self, fact: str) -> None:
        self.facts.add(fact)

    def retract_fact(self, fact: str) -> None:
        self.facts.discard(fact)

    def holds(self, fact: str) -> bool:
        return fact in self.facts

@dataclass
class ControlSystem:
    """
    The conflict-resolution strategy for selecting which production fires next.
    Nilsson covers multiple strategies (breadth-first, depth-first, heuristic).
    """
    strategy: str = "first_match"   # "first_match" | "breadth_first" | "heuristic"

    def select(self, applicable: list[Production]) -> Optional[Production]:
        if not applicable:
            return None
        return applicable[0]   # simplest conflict resolution: first applicable rule

@dataclass
class ProductionSystem:
    """
    Complete production system: global data base + productions + control system.
    Newell: "there is a tripartite division into a data structure (the global data base),
    a set of operators on that data structure... and a scheme for deciding which operators
    to apply (the control system)."
    """
    db:          GlobalDataBase
    productions: list[Production]  = field(default_factory=list)
    control:     ControlSystem     = field(default_factory=ControlSystem)

    def add_production(self, p: Production) -> None:
        self.productions.append(p)

    def step(self) -> bool:
        """Fire one production; return False if no rule is applicable."""
        applicable = [p for p in self.productions if p.condition(self.db.facts)]
        selected   = self.control.select(applicable)
        if selected is None:
            return False
        selected.action(self.db.facts)
        return True

# ── Graph search ──────────────────────────────────────────────────────────────
# Nilsson ch. 3-4 (heuristic search, AND/OR trees, game trees — cited by Newell).

@dataclass
class SearchNode:
    """A node in a state-space graph."""
    state:   str
    g_cost:  float = 0.0    # actual cost from start (Nilsson: g function)
    h_cost:  float = 0.0    # heuristic estimate to goal (Nilsson: h function)
    parent:  Optional[SearchNode] = field(default=None, repr=False)

    @property
    def f_cost(self) -> float:
        return self.g_cost + self.h_cost    # Nilsson: f = g + h* (A* evaluation function)

def a_star_search(
    start:        str,
    goal:         str,
    successors:   Callable[[str], list[tuple[str, float]]],
    heuristic:    Callable[[str], float],
) -> Optional[list[str]]:
    """
    A* graph search (Nilsson ch. 3 — heuristic search principles).
    Returns the path from start to goal, or None if no path exists.
    f(n) = g(n) + h(n); h must be admissible (never overestimates) for optimality.
    """
    open_list:   list[SearchNode] = [SearchNode(start, 0.0, heuristic(start))]
    closed_set:  set[str]         = set()

    while open_list:
        open_list.sort(key=lambda n: n.f_cost)
        current = open_list.pop(0)

        if current.state == goal:
            path: list[str] = []
            node: Optional[SearchNode] = current
            while node is not None:
                path.append(node.state)
                node = node.parent
            return list(reversed(path))

        if current.state in closed_set:
            continue
        closed_set.add(current.state)

        for next_state, step_cost in successors(current.state):
            if next_state not in closed_set:
                g = current.g_cost + step_cost
                open_list.append(SearchNode(next_state, g, heuristic(next_state), current))

    return None

# ── STRIPS planning ────────────────────────────────────────────────────────────
# Nilsson ch. 7-8 (planning, robot systems STRIPS and NOAH — cited by Newell).

@dataclass
class STRIPSOperator:
    """
    A STRIPS planning operator (Nilsson ch. 7; Fikes & Nilsson 1971).
    Defines preconditions (what must hold), delete list, add list.
    """
    name:          str
    preconditions: set[str]    # facts that must be true for the operator to apply
    delete_list:   set[str]    # facts removed from the data base after application
    add_list:      set[str]    # facts added to the data base after application

    def applicable(self, db: set[str]) -> bool:
        return self.preconditions.issubset(db)

    def apply(self, db: set[str]) -> set[str]:
        """Return a new data base after applying this operator."""
        return (db - self.delete_list) | self.add_list

@dataclass
class STRIPSPlanner:
    """
    Means-ends analysis planner in the STRIPS tradition (Nilsson ch. 7).
    Repeatedly selects an operator that reduces the difference between the current
    state and the goal state.
    """
    operators: list[STRIPSOperator] = field(default_factory=list)

    def plan(self, initial: set[str], goal: set[str],
             max_steps: int = 20) -> Optional[list[str]]:
        """
        Simple forward-chaining search. Returns list of operator names or None.
        Real STRIPS uses means-ends analysis (difference tables); this is a stub.
        """
        state:  set[str]  = set(initial)
        result: list[str] = []

        for _ in range(max_steps):
            if goal.issubset(state):
                return result
            progress = False
            for op in self.operators:
                if op.applicable(state):
                    new_state = op.apply(state)
                    if len(new_state & goal) > len(state & goal):   # moves closer to goal
                        state = new_state
                        result.append(op.name)
                        progress = True
                        break
            if not progress:
                return None

        return None

# ── Predicate calculus representation ─────────────────────────────────────────
# Newell's review: "The uniform representational mold Nilsson chooses is the predicate calculus,
# using it throughout the book to express all the knowledge in the global data base."

@dataclass
class Predicate:
    """
    A first-order predicate (Nilsson ch. 5 — predicate calculus).
    Nilsson uses the predicate calculus as the uniform knowledge representation language.
    """
    name:  str
    arity: int   # number of arguments

@dataclass
class Atom:
    """A ground atomic formula — predicate applied to constants."""
    predicate: Predicate
    args:      tuple[str, ...]   # must have len == predicate.arity

    def __post_init__(self) -> None:
        if len(self.args) != self.predicate.arity:
            raise ValueError(f"Arity mismatch: {self.predicate.name} expects {self.predicate.arity} args")

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_production_system_step() -> None:
    # illustrates tripartite production system structure (ch. 3-6)
    db = GlobalDataBase()
    db.assert_fact("block_on_table")
    db.assert_fact("gripper_empty")

    def pick_up_condition(facts: set[str]) -> bool:
        return "block_on_table" in facts and "gripper_empty" in facts

    def pick_up_action(facts: set[str]) -> None:
        facts.discard("block_on_table")
        facts.discard("gripper_empty")
        facts.add("holding_block")

    ps = ProductionSystem(db=db)
    ps.add_production(Production("pick_up", pick_up_condition, pick_up_action))

    fired = ps.step()
    assert fired
    assert "holding_block" in db.facts

def test_example_strips_operator() -> None:
    # illustrates STRIPS operator structure (ch. 7)
    pick_up = STRIPSOperator(
        name          = "PICKUP",
        preconditions = {"block_on_table", "gripper_empty"},
        delete_list   = {"block_on_table", "gripper_empty"},
        add_list      = {"holding_block"},
    )
    state = {"block_on_table", "gripper_empty"}
    assert pick_up.applicable(state)
    new_state = pick_up.apply(state)
    assert "holding_block" in new_state
    assert "block_on_table" not in new_state

def test_example_predicate_atom() -> None:
    # illustrates predicate calculus representation (ch. 5)
    on = Predicate("On", arity=2)
    fact = Atom(on, ("BlockA", "Table"))
    assert fact.args == ("BlockA", "Table")

def test_example_a_star() -> None:
    # illustrates heuristic search with f = g + h (ch. 3)
    graph: dict[str, list[tuple[str, float]]] = {
        "A": [("B", 1.0), ("C", 4.0)],
        "B": [("C", 2.0), ("D", 5.0)],
        "C": [("D", 1.0)],
        "D": [],
    }
    heuristic: dict[str, float] = {"A": 4.0, "B": 3.0, "C": 1.0, "D": 0.0}

    path = a_star_search(
        start      = "A",
        goal       = "D",
        successors = lambda s: graph.get(s, []),
        heuristic  = lambda s: heuristic.get(s, 0.0),
    )
    assert path == ["A", "B", "C", "D"]

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: AND/OR trees — ch. 4 game trees and adversarial search; full minimax would be a separate file
# uncovered: rule-based deductive systems / MYCIN-style expert systems — ch. 6; requires a full inference engine
# uncovered: NOAH hierarchical planning — ch. 8; procedural nets and critics are complex
# uncovered: semantic nets and frame systems — ch. 9 (Nilsson); covered more deeply by Minsky 1974 and KL-ONE 1985 in this topic
# uncovered: resolution theorem proving — ch. 5 detailed resolution calculus; mathematical
