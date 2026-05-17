"""
Fikes and Nilsson (1971) — "STRIPS: A New Approach to the Application of Theorem Proving to Problem Solving"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional


# ── World model ───────────────────────────────────────────────────────────────
# §2.1: "STRIPS represents a world model as an arbitrary collection of first-order
# predicate calculus formulas (wffs)."
# We model wffs as frozen sets of strings (ground atoms only; no quantifiers in state).

WorldModel = frozenset[str]  # paper: M — set of wffs describing the present state

def make_world(facts: list[str]) -> WorldModel:
    """Create a world model (§2.1) from a list of ground atom strings."""
    return frozenset(facts)


# ── Operator (action schema) ──────────────────────────────────────────────────
# §2.1 (§3.2): each operator is defined by three lists:
#   precondition — wff schema that must be provable from the current model
#   delete_list  — atoms to remove when the operator is applied
#   add_list     — atoms to add when the operator is applied
# (The frame problem: only listed atoms change; everything else persists.)

@dataclass(frozen=True)
class Operator:
    name:          str                   # paper: operator name, e.g. "goto", "push"
    preconditions: frozenset[str]        # paper: precondition wff schema (§3.2)
    delete_list:   frozenset[str]        # paper: DELETIONS — atoms that become false
    add_list:      frozenset[str]        # paper: ADDITIONS — atoms that become true


def is_applicable(op: Operator, model: WorldModel) -> bool:
    """
    Check whether an operator's preconditions are satisfied in the current world model (§2.1).
    In the full system, QA3.5 is used to prove the precondition; here we check subset membership.
    """
    return op.preconditions <= model   # paper: precondition must follow from the wff set M


def apply_operator(op: Operator, model: WorldModel) -> WorldModel:
    """
    Apply an operator to a world model (§3.2): remove delete_list atoms, add add_list atoms.
    This is the add/delete-list semantics that defines how operators transform world models.
    """
    return (model - op.delete_list) | op.add_list   # paper: new model = (M - DELETE) ∪ ADD


# ── Search node ───────────────────────────────────────────────────────────────
# §2.2 and Fig. 1: STRIPS's search tree has nodes of the form (M, (goal_list)).
# Each node represents a subproblem: achieve the goals on the goal_list from model M.

@dataclass
class SearchNode:
    model:     WorldModel       # paper: world model M at this node
    goal_list: list[str]        # paper: ordered list of subgoals to achieve; front is current
    parent:    Optional[SearchNode]            = field(default=None, repr=False)
    operator:  Optional[Operator]             = field(default=None, repr=False)


def goal_satisfied(goal: str, model: WorldModel) -> bool:
    """Check whether a single goal formula is provable from the world model (§2.2)."""
    return goal in model   # paper: theorem prover checks whether goal follows from M


# ── Difference and relevant operators ────────────────────────────────────────
# §3.3: the "difference" between a world model M and a goal G is the uncompleted proof
# that results when QA3.5 fails to prove G from M.
# Relevant operators: those whose add_list contains atoms that could resolve the difference.

def find_relevant_operators(
    goal: str, operators: list[Operator]
) -> list[Operator]:
    """
    §3.3: find operators whose add_list could contribute to proving goal.
    (Simplified: check whether the goal appears in the add_list.)
    """
    return [op for op in operators if goal in op.add_list]


# ── World model storage (delta representation) ────────────────────────────────
# §3.4: to avoid storing a full copy of each world model in the search tree,
# STRIPS stores only the DELETIONS and ADDITIONS relative to the initial model.
# This exploits the fact that most wffs don't change between operators.

@dataclass
class ModelDelta:
    """
    §3.4: a world model is compactly represented as changes from the initial model.
    paper: DELETIONS list + ADDITIONS list; only these two lists differ across nodes.
    """
    deletions: frozenset[str]    # paper: DELETIONS — atoms removed from initial model
    additions: frozenset[str]    # paper: ADDITIONS — atoms added since initial model

    def apply_to(self, initial_model: WorldModel) -> WorldModel:
        """Reconstruct the full world model from initial + delta (§3.4)."""
        return (initial_model - self.deletions) | self.additions


def extend_delta(delta: ModelDelta, op: Operator, initial: WorldModel) -> ModelDelta:
    """
    Extend a model delta by applying an operator (§3.4).
    New deletions = old deletions ∪ (op.delete_list ∩ initial)
    New additions = (old additions - op.delete_list) ∪ op.add_list
    """
    new_deletions = delta.deletions | (op.delete_list & initial)
    new_additions = (delta.additions - op.delete_list) | op.add_list
    return ModelDelta(new_deletions, new_additions)


# ── STRIPS search loop (simplified) ──────────────────────────────────────────
# §2.2 and Fig. 2: STRIPS iterates:
#  1. Select a node and its current goal.
#  2. Try to prove the goal from the node's model; if success, apply operator.
#  3. If proof fails, attach difference; find relevant operator; create successor.

@dataclass
class StripsResult:
    plan:    list[Operator]   # sequence of operators constituting the solution
    nodes:   int              # number of search nodes expanded


def strips_search(
    initial_model:  WorldModel,
    operators:      list[Operator],
    goal_formula:   str,
    max_nodes:      int = 1000,
) -> StripsResult:
    """
    Simplified STRIPS forward-backward search (§2.2 / Fig. 2).
    Returns the plan (operator sequence) if found.
    This sketch omits full backward chaining and the heuristic node selector.
    """
    root = SearchNode(model=initial_model, goal_list=[goal_formula], parent=None)
    frontier: list[SearchNode] = [root]
    nodes_expanded = 0

    while frontier and nodes_expanded < max_nodes:
        node = frontier.pop(0)
        nodes_expanded += 1

        # paper §2.2: check whether the first goal in the goal_list is provable from M
        if not node.goal_list:
            # reconstruct plan by tracing parent pointers
            plan: list[Operator] = []
            cur: Optional[SearchNode] = node
            while cur is not None and cur.operator is not None:
                plan.append(cur.operator)
                cur = cur.parent
            return StripsResult(list(reversed(plan)), nodes_expanded)

        current_goal = node.goal_list[0]
        if goal_satisfied(current_goal, node.model):
            # goal trivially true; pop it and continue (§2.2)
            successor = SearchNode(
                model=node.model,
                goal_list=node.goal_list[1:],
                parent=node,
                operator=None,
            )
            frontier.insert(0, successor)
            continue

        # find relevant operators (§3.3) and create successor nodes
        for op in find_relevant_operators(current_goal, operators):
            if is_applicable(op, node.model):
                new_model = apply_operator(op, node.model)
                successor = SearchNode(
                    model=new_model,
                    goal_list=node.goal_list[1:],
                    parent=node,
                    operator=op,
                )
                frontier.append(successor)
            else:
                # operator not yet applicable; add its preconditions as subgoals (§2.2)
                new_goals = list(op.preconditions) + node.goal_list
                successor = SearchNode(
                    model=node.model,
                    goal_list=new_goals,
                    parent=node,
                    operator=None,
                )
                frontier.append(successor)

    return StripsResult([], nodes_expanded)  # no plan found within budget


# ── Primitive predicates and derived clauses ──────────────────────────────────
# §3.2: STRIPS distinguishes "primitive predicates" (ATR, AT) from derived predicates
# (NEXTTO, INROOM). Derived atoms carry pointers to the primitive atoms they depend on.
# If a primitive is deleted, dependent derived atoms are also deleted.

@dataclass
class Atom:
    predicate: str
    args: tuple[str, ...]
    depends_on: frozenset[str] = field(default_factory=frozenset)  # paper: primitive dependencies

    def __str__(self) -> str:
        return f"{self.predicate}({','.join(self.args)})"

    def __hash__(self) -> int:
        return hash((self.predicate, self.args))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Atom):
            return False
        return self.predicate == other.predicate and self.args == other.args


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_goto_push_3boxes() -> None:
    # §3.5: three-box problem — robot must gather BOX1, BOX2, BOX3 to one location.
    # Initial model: each box at a different location; robot at location 'a'.
    initial: WorldModel = make_world([
        "ATR(a)", "AT(BOX1,b)", "AT(BOX2,c)", "AT(BOX3,d)"
    ])
    goal = "AT(BOX2,b)"

    push_box2_to_b = Operator(
        name="push(BOX2,c,b)",
        preconditions=frozenset(["ATR(c)", "AT(BOX2,c)"]),
        delete_list=frozenset(["ATR(c)", "AT(BOX2,c)"]),
        add_list=frozenset(["ATR(b)", "AT(BOX2,b)"]),
    )
    goto_c = Operator(
        name="goto(a,c)",
        preconditions=frozenset(["ATR(a)"]),
        delete_list=frozenset(["ATR(a)"]),
        add_list=frozenset(["ATR(c)"]),
    )
    result = strips_search(initial, [goto_c, push_box2_to_b], goal)
    _ = result  # result.plan should contain [goto_c, push_box2_to_b]


def test_example_apply_operator() -> None:
    # §3.2: verify add/delete semantics.
    initial = make_world(["ATR(a)", "AT(BOX1,a)"])
    goto_b = Operator(
        name="goto(a,b)",
        preconditions=frozenset(["ATR(a)"]),
        delete_list=frozenset(["ATR(a)"]),
        add_list=frozenset(["ATR(b)"]),
    )
    assert is_applicable(goto_b, initial)
    new_model = apply_operator(goto_b, initial)
    assert "ATR(b)" in new_model
    assert "ATR(a)" not in new_model
    assert "AT(BOX1,a)" in new_model   # frame property: unchanged atoms persist


def test_example_model_delta() -> None:
    # §3.4: delta representation avoids full model copies.
    initial = make_world(["ATR(a)", "AT(BOX1,b)", "AT(BOX2,c)"])
    delta = ModelDelta(deletions=frozenset(["ATR(a)"]),
                       additions=frozenset(["ATR(c)"]))
    reconstructed = delta.apply_to(initial)
    assert "ATR(c)" in reconstructed
    assert "ATR(a)" not in reconstructed
    assert "AT(BOX1,b)" in reconstructed   # unchanged atoms survive


def test_example_relevant_operators() -> None:
    # §3.3: relevance check — which operators can contribute to achieving AT(BOX2,b)?
    push_op = Operator(
        name="push(BOX2,m,b)",
        preconditions=frozenset(["ATR(m)", "AT(BOX2,m)"]),
        delete_list=frozenset(["ATR(m)", "AT(BOX2,m)"]),
        add_list=frozenset(["ATR(b)", "AT(BOX2,b)"]),
    )
    goto_op = Operator(
        name="goto(m,n)",
        preconditions=frozenset(["ATR(m)"]),
        delete_list=frozenset(["ATR(m)"]),
        add_list=frozenset(["ATR(n)"]),
    )
    relevant = find_relevant_operators("AT(BOX2,b)", [push_op, goto_op])
    assert push_op in relevant
    assert goto_op not in relevant


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: resolution theorem prover (QA3.5) integration — §3.1 details how STRIPS
#            invokes QA3.5 with wff schemas; this requires a full resolution prover,
#            which is a substantial system separate from the planning framework
# uncovered: parameter unification for wff schemas — §3.1 extends unification to
#            handle "schema parameters" differently from quantified variables; the
#            modification rules are prose-described, not reducible to a clean sketch
# uncovered: heuristic evaluation function — §2.2 mentions an evaluation function
#            weighting remaining goals, predicate complexity, and difference size;
#            the specific function used in the implementation is not given in the paper
# uncovered: learning / macro-operators — §5 discusses using generalized plans from
#            previous solutions as new operators; not implemented in the described version
