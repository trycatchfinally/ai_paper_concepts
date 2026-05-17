"""
Sacerdoti (1975) — "The Nonlinear Nature of Plans"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ── Node types ────────────────────────────────────────────────────────────────
# §III.A: the procedural net contains four node types:
#   GOAL    — a goal to be achieved
#   PHANTOM — a goal that should already be true at the time it is encountered
#   SPLIT   — single predecessor, multiple successors (fork in partial order)
#   JOIN    — multiple predecessors, single successor (re-join of subplans)

class NodeType(Enum):
    GOAL    = auto()   # paper: GOAL node
    PHANTOM = auto()   # paper: PHANTOM node — expected to already be true
    SPLIT   = auto()   # paper: SPLIT node
    JOIN    = auto()   # paper: JOIN node


# ── Procedural net node ───────────────────────────────────────────────────────
# §III.A: "the procedural net is a network of nodes, each of which contains
# procedural information, declarative information, and pointers to other nodes."
# Each node represents a particular action at some level of detail.

@dataclass
class NetNode:
    node_id:    int
    node_type:  NodeType
    goal:       Optional[str]        = None  # paper: the goal or assertion this node represents
    add_list:   list[str]            = field(default_factory=list)   # paper: effects added
    del_list:   list[str]            = field(default_factory=list)   # paper: effects deleted
    # time-ordering links (partial order)
    predecessors: list[NetNode]      = field(default_factory=list, repr=False)
    successors:   list[NetNode]      = field(default_factory=list, repr=False)
    # hierarchical links (level-of-detail expansion)
    parent:     Optional[NetNode]    = field(default=None, repr=False)
    children:   list[NetNode]        = field(default_factory=list, repr=False)


def link_sequential(a: NetNode, b: NetNode) -> None:
    """Add a time-ordering constraint: a must precede b (§III.A predecessor/successor links)."""
    a.successors.append(b)
    b.predecessors.append(a)


# ── Partial order plan ────────────────────────────────────────────────────────
# §I–II: key insight — a plan need not be a linear sequence; it is a partial ordering
# of actions with respect to time. This avoids premature commitment to a specific order
# for achieving subgoals (the root cause of the Sussman anomaly §II).

@dataclass
class PartialOrderPlan:
    """
    A plan represented as a set of nodes with a partial order.
    paper: "a partial ordering of actions with respect to time"
    """
    nodes:    list[NetNode]          = field(default_factory=list)
    # ordering constraints: (a, b) means a must precede b
    ordering: list[tuple[int, int]]  = field(default_factory=list)

    def add_ordering(self, before_id: int, after_id: int) -> None:
        """Add temporal constraint: node before_id must occur before after_id (§III.A)."""
        self.ordering.append((before_id, after_id))


def is_before(plan: PartialOrderPlan, a_id: int, b_id: int) -> bool:
    """Check whether node a is constrained to be before node b in the partial order."""
    # simple reachability in constraint graph (transitive closure not computed here)
    return (a_id, b_id) in plan.ordering


# ── Table of multiple effects ─────────────────────────────────────────────────
# §IV.A (Resolve Conflicts critic): the critic builds a "table of multiple effects"
# listing every proposition asserted or denied by more than one node in the current plan.
# This table drives conflict detection.

def build_multiple_effects_table(
    nodes: list[NetNode],
) -> dict[str, list[tuple[int, str]]]:
    """
    §IV.A: build a table mapping each proposition to the list of (node_id, effect_type)
    pairs where effect_type is 'assert' or 'deny'.
    Only propositions with more than one entry are conflicts of interest.
    """
    table: dict[str, list[tuple[int, str]]] = {}
    for node in nodes:
        for prop in node.add_list:
            table.setdefault(prop, []).append((node.node_id, "assert"))
        for prop in node.del_list:
            table.setdefault(prop, []).append((node.node_id, "deny"))
    # keep only propositions with multiple entries (§IV.A: "more than one node")
    return {k: v for k, v in table.items() if len(v) > 1}


# ── Critics ───────────────────────────────────────────────────────────────────
# §IV: NOAH applies "critics" globally after expanding each level of the plan.
# Critics are constructive — they add constraints to fix conflicts, not reject plans.
# Three general-purpose critics:

@dataclass
class Conflict:
    """§IV.A: a conflict occurs when one node's delete effect undoes another node's precondition."""
    endangered_id: int    # paper: "endangered subgoal" — the node whose precondition is at risk
    violating_id:  int    # paper: "violating step" — the node that deletes the precondition
    proposition:   str    # paper: the proposition in dispute


def resolve_conflicts_critic(
    plan: PartialOrderPlan,
    nodes: list[NetNode],
) -> list[Conflict]:
    """
    §IV.A (Resolve Conflicts critic): detect proposition conflicts and resolve by ordering.
    For each conflict: require the endangered subgoal to execute BEFORE the violating step.
    Returns the list of detected conflicts (ordering constraints are added in place).
    """
    effects_table = build_multiple_effects_table(nodes)
    detected: list[Conflict] = []

    for prop, entries in effects_table.items():
        asserts = [(nid, eff) for nid, eff in entries if eff == "assert"]
        denials = [(nid, eff) for nid, eff in entries if eff == "deny"]
        for assert_node_id, _ in asserts:
            for deny_node_id, _ in denials:
                if deny_node_id == assert_node_id:
                    continue   # a node may legally deny its own precondition (§IV.A)
                conflict = Conflict(
                    endangered_id=assert_node_id,
                    violating_id=deny_node_id,
                    proposition=prop,
                )
                detected.append(conflict)
                # resolve: require endangered node to run BEFORE the violating step (§IV.A)
                plan.add_ordering(assert_node_id, deny_node_id)
    return detected


def use_existing_objects_critic(
    nodes: list[NetNode],
    bindings: dict[str, str],  # formal_object_name → real_object_name
) -> dict[str, str]:
    """
    §IV.B (Use Existing Objects critic): replace formal (placeholder) objects with real ones.
    When a formal object can be unified with a real object already mentioned in the plan,
    the critic makes the binding, potentially merging steps from different plan branches.
    Returns updated bindings.
    """
    # stub: real implementation requires unification over object references
    return bindings


def eliminate_redundant_preconditions_critic(nodes: list[NetNode]) -> list[NetNode]:
    """
    §IV.C (Eliminate Redundant Preconditions critic): after conflict resolution, some
    precondition nodes may be duplicated (e.g., 'Get paint' appears twice in §IV example).
    Remove redundant PHANTOM nodes to keep the plan compact.
    """
    seen_goals: set[Optional[str]] = set()
    pruned: list[NetNode] = []
    for node in nodes:
        if node.node_type == NodeType.PHANTOM and node.goal in seen_goals:
            continue   # paper: "extra preconditions are eliminated" (§IV.C)
        seen_goals.add(node.goal)
        pruned.append(node)
    return pruned


# ── Planning algorithm ────────────────────────────────────────────────────────
# §III.C: NOAH's planning algorithm:
#   (1) Simulate (expand) the most detailed plan to produce a new, more detailed plan.
#   (2) Apply critics globally to the new plan.
#   (3) Repeat until no new details are uncovered.

@dataclass
class NoahState:
    plan:   PartialOrderPlan
    nodes:  list[NetNode]
    level:  int = 0   # paper: level of detail — 0 is most abstract


def simulate_level(state: NoahState) -> NoahState:
    """
    §III.C (step 1): expand the current plan by simulating each node in time order.
    Each expansion produces child nodes representing more detailed actions.
    Returns new state with expanded (more detailed) plan.
    This is a stub — real expansion invokes SOUP code bodies.
    """
    state.level += 1
    # real expansion: evaluate each node's body code, create child nodes,
    # update hypothesized world model
    return state


def apply_critics(state: NoahState) -> list[Conflict]:
    """
    §III.C (step 2): apply all critics to the newly expanded plan.
    Returns list of conflicts detected and resolved.
    """
    conflicts = resolve_conflicts_critic(state.plan, state.nodes)
    state.nodes = eliminate_redundant_preconditions_critic(state.nodes)
    return conflicts


# ── Sussman anomaly solution ──────────────────────────────────────────────────
# §II, §V: the classic motivating example.
# Initial state: C on A; B alone on table.
# Goal: A on B, B on C.
# Linear planners fail because achieving either subgoal first prevents the other.
# NOAH treats both subgoals as parallel branches (SPLIT), detects the conflict via
# Resolve Conflicts, then imposes the ordering B-on-C before A-on-B.

def build_sussman_initial_plan() -> tuple[PartialOrderPlan, list[NetNode]]:
    """
    §V: construct the initial one-step procedural net for the Sussman anomaly (§V Fig. 5a).
    The single root GOAL node represents achieving (AND (ON A B) (ON B C)).
    """
    root = NetNode(node_id=0, node_type=NodeType.GOAL,
                   goal="(AND (ON A B) (ON B C))")
    plan = PartialOrderPlan(nodes=[root])
    return plan, [root]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_conflict_detection() -> None:
    # §IV.A: the painting example — "Apply paint to ladder" deletes "Has ladder"
    # which is a precondition of "Apply paint to ceiling."
    get_ladder  = NetNode(0, NodeType.GOAL, "get-ladder",
                          add_list=["has-ladder"])
    get_paint   = NetNode(1, NodeType.GOAL, "get-paint",
                          add_list=["has-paint"])
    paint_ceil  = NetNode(2, NodeType.GOAL, "paint-ceiling",
                          add_list=["ceiling-painted"], del_list=["has-paint"])
    paint_ladr  = NetNode(3, NodeType.GOAL, "paint-ladder",
                          add_list=["ladder-painted"],
                          del_list=["has-ladder"])  # paper: deletes has-ladder
    nodes = [get_ladder, get_paint, paint_ceil, paint_ladr]
    plan  = PartialOrderPlan(nodes=nodes)
    conflicts = resolve_conflicts_critic(plan, nodes)
    # should detect that paint_ladr (deletes has-ladder) conflicts with paint_ceil
    assert any(c.proposition == "has-ladder" for c in conflicts)


def test_example_partial_order_plan() -> None:
    # §I: verify that a partial order does not force premature linearization.
    plan = PartialOrderPlan()
    n1 = NetNode(1, NodeType.GOAL, "put-B-on-C")
    n2 = NetNode(2, NodeType.GOAL, "put-A-on-B")
    # paper: initially no constraint between n1 and n2 — both are possible orderings
    assert not is_before(plan, 1, 2)
    assert not is_before(plan, 2, 1)
    # after critic: B-on-C must precede A-on-B (§V)
    plan.add_ordering(1, 2)
    assert is_before(plan, 1, 2)


def test_example_eliminate_redundant() -> None:
    # §IV.C: after conflict resolution, duplicate precondition nodes are pruned.
    get_paint_1 = NetNode(0, NodeType.PHANTOM, "get-paint")
    get_paint_2 = NetNode(1, NodeType.PHANTOM, "get-paint")   # duplicate
    other_node  = NetNode(2, NodeType.GOAL, "paint-ceiling")
    pruned = eliminate_redundant_preconditions_critic([get_paint_1, get_paint_2, other_node])
    assert len(pruned) == 2   # one "get-paint" and "paint-ceiling"


def test_example_multiple_effects_table() -> None:
    # §IV.A: build the table and verify that multiply-affected propositions appear.
    n1 = NetNode(0, NodeType.GOAL, "step-1",
                 add_list=["P"], del_list=["Q"])
    n2 = NetNode(1, NodeType.GOAL, "step-2",
                 add_list=["Q"], del_list=["P"])
    table = build_multiple_effects_table([n1, n2])
    assert "P" in table and "Q" in table   # both are affected by multiple nodes


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SOUP (Semantics of User's Problem) language — §III.B; SOUP is an extension
#            of QLISP that defines task-specific knowledge as procedural code; modeling it
#            would require a LISP interpreter embedded in Python
# uncovered: QLISP data structures — NOAH runs as compiled QLISP on a PDP-10; the actual
#            node data structures are QLISP association lists, not Python dataclasses
# uncovered: non-linearizable interactions — §VII mentions "register swap" class of
#            interactions that cannot be resolved by simple ordering; NOAH does not solve
#            these; they require a more radical plan restructuring
# uncovered: execution monitoring — the full NOAH system monitors execution and replans
#            on failure (§III intro); this paper focuses only on the planning algorithm
