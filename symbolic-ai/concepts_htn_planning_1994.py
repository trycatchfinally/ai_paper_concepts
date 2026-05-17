"""
Erol, Hendler, and Nau (1994) — "HTN Planning: Complexity and Expressivity"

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


# ── Task types ────────────────────────────────────────────────────────────────
# §Details (Overview section): HTN planning has three kinds of tasks:
#   goal task    — achieve a property (like STRIPS goal); expressed as a literal
#   primitive task — directly executable action; has an associated operator
#   compound task — complex desired change; must be decomposed via a method
#
# paper: "compound tasks allows us to represent 'desired changes' that cannot be
# represented as a single goal task or primitive task."
# The key insight: "building a house" ≠ "having a house" (goal vs. compound task).

class TaskKind(Enum):
    GOAL      = auto()   # paper: achieve(l) — make literal l true
    PRIMITIVE = auto()   # paper: do[f(x₁,…,xₖ)] — directly executable
    COMPOUND  = auto()   # paper: perform[t(x₁,…,xₖ)] — requires decomposition


@dataclass(frozen=True)
class Task:
    name: str
    args: tuple[str, ...]
    kind: TaskKind

    def __str__(self) -> str:
        arg_str = ",".join(self.args)
        if self.kind == TaskKind.GOAL:
            return f"achieve({self.name}({arg_str}))"
        elif self.kind == TaskKind.PRIMITIVE:
            return f"do[{self.name}({arg_str})]"
        else:
            return f"perform[{self.name}({arg_str})]"


# ── Task network ──────────────────────────────────────────────────────────────
# §Details: "a task network has the form ((n₁: α₁), …, (nₖ: αₖ), φ)"
# where each αᵢ is a task labeled with nᵢ, and φ is a boolean constraint formula
# composed of:
#   - variable binding constraints: v = v' or v = c
#   - temporal ordering constraints: n ← n' (n must precede n')
#   - truth constraints: (n, l), (l, n), (n, l, n') — l must be true at various points

@dataclass
class TemporalConstraint:
    """§Details: n ← n' means task labeled n must precede task labeled n'."""
    before_label: str   # paper: n
    after_label:  str   # paper: n'


@dataclass
class TruthConstraint:
    """
    §Details: (n, l), (l, n), or (n, l, n') — literal l must be true at specific times.
    (n, l)    = l must be true immediately after task n
    (l, n)    = l must be true immediately before task n
    (n, l, n') = l must be true between n and n'
    """
    kind:          str            # paper: "after", "before", or "between"
    task_label:    str            # paper: n
    literal:       str            # paper: l (ground atom)
    task_label2:   Optional[str] = None  # paper: n' for "between" constraints


@dataclass
class TaskNetwork:
    """
    §Details: a task network — the central data structure in HTN planning.
    paper: collections of labeled tasks with constraints.
    """
    tasks: dict[str, Task]              = field(default_factory=dict)   # label → Task
    temporal: list[TemporalConstraint]  = field(default_factory=list)
    truth:    list[TruthConstraint]     = field(default_factory=list)
    var_bindings: dict[str, str]        = field(default_factory=dict)   # var → const or var


def is_primitive_network(network: TaskNetwork) -> bool:
    """§Details: P is primitive if the task network contains only primitive tasks."""
    return all(t.kind == TaskKind.PRIMITIVE for t in network.tasks.values())


# ── Operators ─────────────────────────────────────────────────────────────────
# §Details: operators specify the effects of primitive tasks.
# paper: "operators of the form (f(v₁,…,vₖ), l₁,…,lₙ) where f is a primitive task
# symbol and l₁,…,lₙ are literals denoting the task's effects (postconditions)."
# Note: HTN operators do NOT contain STRIPS-style preconditions; preconditions are
# realized as goal tasks inside the task network.

@dataclass(frozen=True)
class HTNOperator:
    """
    §Details: operator for a primitive task.
    paper: preconditions are not in the operator — they appear as goal tasks in task networks.
    """
    name:    str
    params:  tuple[str, ...]
    effects: frozenset[str]    # paper: l₁,…,lₙ — ground literals (postconditions)


# ── Methods ───────────────────────────────────────────────────────────────────
# §Details: "a method is a pair (α, d) where α is a non-primitive task, and d is a
# task network. It states that one way of achieving the task α is to achieve d."
# Methods are the decomposition rules in HTN planning.

@dataclass
class Method:
    """
    §Details: one way to achieve a non-primitive task α by performing task network d.
    paper: (α, d) — α is compound or goal; d is the expansion task network.
    """
    task:    Task          # paper: α — the task being decomposed
    network: TaskNetwork   # paper: d — the expanded task network


# ── Planning domain and problem ───────────────────────────────────────────────
# §Details "Planning Domains and Problems":
#   domain = (Op, Me) — operators + methods
#   problem = (d, I, D) — initial task network d, initial state I, domain D

@dataclass
class HTNDomain:
    operators: list[HTNOperator]  # paper: Op — effects of primitive tasks
    methods:   list[Method]       # paper: Me — decomposition rules


@dataclass
class HTNProblem:
    """
    §Details: planning problem P = (d, I, D).
    paper: d is the initial task network; I is the initial state; D is the domain.
    """
    task_network: TaskNetwork          # paper: d — tasks to be planned for
    initial_state: frozenset[str]      # paper: I — set of ground atoms
    domain: HTNDomain


# ── HTN planning algorithm ────────────────────────────────────────────────────
# §Overview: planning proceeds by repeatedly:
#   1. Find a non-primitive task tᵢ in the current task network d.
#   2. Find a method m = (t, d') such that t unifies with tᵢ.
#   3. "Reduce" tᵢ: replace it with the tasks in d', incorporating d's constraints.
#   4. Repeat until no non-primitive tasks remain.
#   5. Find a totally-ordered ground instantiation of d that satisfies all constraints.

def find_applicable_method(
    task: Task,
    domain: HTNDomain,
    bindings: dict[str, str],
) -> Optional[Method]:
    """
    §Overview: find a method whose task unifies with the given task.
    paper: "find a non-primitive task tᵢ in d and a method m=(t,d') such that t unifies with u"
    """
    for method in domain.methods:
        if method.task.name == task.name and len(method.task.args) == len(task.args):
            return method   # simplified: match by name and arity only
    return None


def reduce_task(
    network: TaskNetwork,
    task_label: str,
    method: Method,
) -> TaskNetwork:
    """
    §Overview: reduce task tᵢ in network d by replacing it with method's task network d'.
    paper: "modify d by 'reducing' u (replace u with the tasks in d', incorporate d' constraints)"
    """
    new_tasks = {k: v for k, v in network.tasks.items() if k != task_label}
    # add tasks from the method's network
    for label, task in method.network.tasks.items():
        new_tasks[f"{task_label}_{label}"] = task
    new_temporal = list(network.temporal) + list(method.network.temporal)
    new_truth = list(network.truth) + list(method.network.truth)
    return TaskNetwork(tasks=new_tasks, temporal=new_temporal, truth=new_truth)


def htn_plan(problem: HTNProblem, max_depth: int = 50) -> Optional[list[Task]]:
    """
    §Overview: top-level HTN planning loop.
    Returns a totally-ordered sequence of primitive tasks (the plan), or None if no plan found.
    """
    network = problem.task_network
    bindings: dict[str, str] = {}

    for _ in range(max_depth):
        if is_primitive_network(network):
            # §Overview: "once no non-primitive tasks are left, find a totally-ordered
            # ground instantiation that satisfies all constraints"
            return list(network.tasks.values())

        # find first non-primitive task
        np_label: Optional[str] = None
        for label, task in network.tasks.items():
            if task.kind != TaskKind.PRIMITIVE:
                np_label = label
                break

        if np_label is None:
            return list(network.tasks.values())

        task = network.tasks[np_label]
        method = find_applicable_method(task, problem.domain, bindings)
        if method is None:
            return None   # no applicable method; plan fails

        network = reduce_task(network, np_label, method)

    return None   # exceeded depth limit


# ── Complexity results ────────────────────────────────────────────────────────
# §Introduction (Table 1): the paper's main contribution — how complexity varies
# with restrictions on the task network.
#
# Key results (Table 1):
#   no restrictions on non-primitive tasks, unordered: UNDECIDABLE
#   no restrictions, totally ordered:                  in EXPTIME; PSPACE-hard
#   "regularity" restriction (≤1 non-primitive task,   PSPACE-complete (no vars),
#    which must be first or last):                      EXPSPACE-complete (with vars)
#   no non-primitive tasks, unordered:                 NP-complete
#   no non-primitive tasks, totally ordered:           Polynomial (no vars), NP-complete (vars)
#
# Insight 1 (§Intro): HTN is more expressive than STRIPS — not just "efficiency hack."
# Insight 2 (§Intro): ordering restrictions matter more than allowing variables.
# Insight 3 (§Intro): to achieve decidability, restrict either non-primitive tasks OR ordering.

class ComplexityResult(Enum):
    UNDECIDABLE   = "undecidable"
    EXPTIME       = "in-EXPTIME"
    PSPACE        = "PSPACE-complete"
    EXPSPACE      = "EXPSPACE-complete"
    NP_COMPLETE   = "NP-complete"
    POLYNOMIAL    = "polynomial"


def plan_existence_complexity(
    has_non_primitive_tasks: bool,
    totally_ordered: bool,
    has_variables: bool,
    regularity: bool,   # paper: "regularity" = at most one non-primitive task, first or last
) -> ComplexityResult:
    """
    §Introduction Table 1: classify the complexity of PLAN EXISTENCE
    based on structural restrictions on the task network.
    """
    if not has_non_primitive_tasks:
        if totally_ordered:
            return ComplexityResult.NP_COMPLETE if has_variables else ComplexityResult.POLYNOMIAL
        else:
            return ComplexityResult.NP_COMPLETE

    if regularity:
        return ComplexityResult.EXPSPACE if has_variables else ComplexityResult.PSPACE

    # unrestricted non-primitive tasks
    if totally_ordered:
        return ComplexityResult.EXPTIME   # paper: "in EXPTIME; PSPACE-hard"
    else:
        return ComplexityResult.UNDECIDABLE   # paper: undecidable even without variables


# ── Critic functions ──────────────────────────────────────────────────────────
# §Overview: "in practice, HTN planning also has several other aspects. In particular,
# functions are often provided which can 'debug' partially reduced task networks to
# eliminate potential problems. These 'critic' functions are used to handle ordering
# constraints, resource limits, and to provide domain-specific guidance."
# paper: critics do not affect worst-case complexity but are important in practice.

@dataclass
class Critic:
    """
    §Overview: a domain-specific function that inspects and modifies partially reduced
    task networks to handle interaction constraints.
    paper: NOAH-style critics (Sacerdoti 1975) appear here as domain-specific hooks.
    """
    name:   str
    apply:  object   # paper: function (TaskNetwork, State) → TaskNetwork


# ── Blocks world example ──────────────────────────────────────────────────────
# §Details (Fig. 1): the paper illustrates a blocks-world task network for on(v1, v2).
# The network has three tasks: clear(v1), clear(v2), do[move(v1, v3, v2)]
# with constraints: move must be last; v1 must be clear before move; v2 must be clear before move.

def build_blocks_world_domain() -> HTNDomain:
    """§Details Fig. 1: create the blocks-world HTN domain."""
    move_op = HTNOperator(
        name="move", params=("block", "from_loc", "to_loc"),
        effects=frozenset(["on(block, to_loc)", "clear(from_loc)"]),
    )
    # method for achieve(on(v1, v2)):
    #   clear v1, clear v2, then do move(v1, location_of_v1, v2)
    achieve_on_network = TaskNetwork(
        tasks={
            "n1": Task("clear", ("v1",), TaskKind.GOAL),
            "n2": Task("clear", ("v2",), TaskKind.GOAL),
            "n3": Task("move",  ("v1", "v3", "v2"), TaskKind.PRIMITIVE),
        },
        temporal=[
            TemporalConstraint("n1", "n3"),   # clear v1 before move
            TemporalConstraint("n2", "n3"),   # clear v2 before move
        ],
        truth=[
            TruthConstraint("before", "n3", "clear(v1)"),
            TruthConstraint("before", "n3", "clear(v2)"),
        ],
    )
    on_method = Method(
        task=Task("on", ("v1", "v2"), TaskKind.GOAL),
        network=achieve_on_network,
    )
    return HTNDomain(operators=[move_op], methods=[on_method])


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_htn_vs_strips_expressivity() -> None:
    # §Intro insight 1: HTN is strictly more expressive than STRIPS.
    # The "building a house" vs "having a house" distinction (§Overview) shows
    # that compound tasks capture process structure that goal tasks cannot.
    build_house = Task("build_house", ("house",), TaskKind.COMPOUND)
    have_house  = Task("have_house",  ("house",), TaskKind.GOAL)
    # buying a house satisfies the goal task but not the compound task
    assert build_house.kind != have_house.kind


def test_example_complexity_table() -> None:
    # §Intro Table 1: verify complexity classification.
    # Totally ordered, no variables, no non-primitive tasks → polynomial
    c1 = plan_existence_complexity(
        has_non_primitive_tasks=False, totally_ordered=True,
        has_variables=False, regularity=False)
    assert c1 == ComplexityResult.POLYNOMIAL

    # No restrictions, unordered → undecidable
    c2 = plan_existence_complexity(
        has_non_primitive_tasks=True, totally_ordered=False,
        has_variables=True, regularity=False)
    assert c2 == ComplexityResult.UNDECIDABLE

    # Regular networks → PSPACE (no vars)
    c3 = plan_existence_complexity(
        has_non_primitive_tasks=True, totally_ordered=False,
        has_variables=False, regularity=True)
    assert c3 == ComplexityResult.PSPACE


def test_example_task_network_reduction() -> None:
    # §Overview: reduce a compound task using a method.
    domain = build_blocks_world_domain()
    achieve_on = Task("on", ("A", "B"), TaskKind.GOAL)
    net = TaskNetwork(tasks={"root": achieve_on})
    method = find_applicable_method(achieve_on, domain, {})
    assert method is not None
    reduced = reduce_task(net, "root", method)
    # reduced network should have the tasks from the method
    assert len(reduced.tasks) >= 1


def test_example_primitive_network_check() -> None:
    # §Details: primitive network contains only primitive tasks.
    prim_net = TaskNetwork(tasks={
        "t1": Task("move", ("A", "table", "B"), TaskKind.PRIMITIVE),
        "t2": Task("move", ("C", "table", "B"), TaskKind.PRIMITIVE),
    })
    assert is_primitive_network(prim_net)
    mixed_net = TaskNetwork(tasks={
        "t1": Task("move", ("A", "table", "B"), TaskKind.PRIMITIVE),
        "t2": Task("clear", ("A",), TaskKind.GOAL),
    })
    assert not is_primitive_network(mixed_net)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: undecidability proof (§Complexity) — the reduction from the halting problem
#            to HTN planning is a mathematical argument using context-free grammars;
#            not illuminated by code
# uncovered: formal language-theoretic analysis (§Complexity) — the paper shows that
#            task networks generate strings in formal languages and uses Chomsky hierarchy
#            results to bound complexity; this requires formal language theory
# uncovered: variable unification in task networks — the paper treats variables as
#            first-class; full unification requires an occurs check and substitution
#            machinery analogous to Prolog unification
# uncovered: plan length optimality — the paper explicitly does not address optimality
#            (§"This paper does not address plan optimality"); shortest plan analysis
#            would require a separate complexity treatment
