"""
Fikes & Nilsson (1971) — "STRIPS: A New Approach to the Application of
Theorem Proving to Problem Solving"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── World Model ────────────────────────────────────────────────────────────────
# §2.1: A world model is "an arbitrary collection of first-order predicate
# calculus formulas" (wffs). STRIPS stores all wffs in a shared memory and
# tracks which are visible for the current model via DELETIONS/ADDITIONS lists
# rather than copying the full model for each node. (§3.4)

@dataclass
class Atom:
    """A ground atom: predicate applied to constant arguments.

    Paper uses first-order predicate calculus; here we restrict to ground
    atoms (no free variables) since the world model at execution time contains
    only ground facts. Schema parameters are handled separately in OperatorSchema.
    """
    predicate: str        # e.g. "AT", "ATR", "INROOM"
    args:      tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.predicate}({', '.join(self.args)})"

    def __hash__(self) -> int:
        return hash((self.predicate, self.args))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Atom):
            return NotImplemented
        return self.predicate == other.predicate and self.args == other.args


@dataclass
class WorldModel:
    """Compact delta representation of a world model. (§3.4)

    STRIPS stores *one* initial model and represents each successor as a
    (DELETIONS, ADDITIONS) pair relative to that base — so "most wffs …
    will not be changed by the application of operators."
    """
    base:      frozenset[Atom]           # initial world model Mo (shared)
    deletions: frozenset[Atom] = field(default_factory=frozenset)  # paper: DELETIONS list
    additions: frozenset[Atom] = field(default_factory=frozenset)  # paper: ADDITIONS list

    def facts(self) -> frozenset[Atom]:
        """Materialise the visible fact set for this model."""
        return (self.base - self.deletions) | self.additions

    def contains(self, atom: Atom) -> bool:
        return atom in self.facts()


# ── Operator Schema ────────────────────────────────────────────────────────────
# §2.1, §3.2: Each operator is defined by (precondition wff schema, delete list,
# add list). Parameters (m, n, k, …) are placeholders filled by constants at
# application time. Here we represent them as strings starting with an
# uppercase letter; constants are lowercase.

@dataclass
class OperatorSchema:
    """An operator schema parameterised by placeholder strings. (§2.1, §3.2)

    push(k, m, n)
      Precondition: AT(k, m) ∧ ATR(m)
      Delete: {ATR(m), AT(k, m)}
      Add:    {ATR(n), AT(k, n)}
    """
    name:         str
    params:       tuple[str, ...]        # ordered parameter names, e.g. ("k","m","n")
    precondition: list[Atom]            # conjunctive precondition; atoms may contain params
    delete_list:  list[Atom]            # paper: delete list (§3.2)
    add_list:     list[Atom]            # paper: add list (§3.2)


@dataclass
class OperatorInstance:
    """A fully-instantiated operator: all parameters replaced by constants."""
    schema:  OperatorSchema
    binding: dict[str, str]             # param → constant

    @property
    def name(self) -> str:
        args = ", ".join(self.binding[p] for p in self.schema.params)
        return f"{self.schema.name}({args})"

    def _ground(self, atom: Atom) -> Atom:
        """Substitute binding into an atom's arguments."""
        return Atom(atom.predicate, tuple(self.binding.get(a, a) for a in atom.args))

    def ground_precondition(self) -> list[Atom]:
        return [self._ground(a) for a in self.schema.precondition]

    def ground_delete(self) -> list[Atom]:
        return [self._ground(a) for a in self.schema.delete_list]

    def ground_add(self) -> list[Atom]:
        return [self._ground(a) for a in self.schema.add_list]

    def applicable(self, model: WorldModel) -> bool:
        """Check whether all precondition atoms hold in the model. (§3.2)

        Real STRIPS uses QA3.5 resolution prover for this; here we do
        direct membership since we work only with ground atoms.
        """
        return all(model.contains(a) for a in self.ground_precondition())

    def apply(self, model: WorldModel) -> WorldModel:
        """Apply operator to produce a new world model. (§3.2, §3.4)

        The new model's DELETIONS = old DELETIONS ∪ (initial atoms removed
        by operator); ADDITIONS = old ADDITIONS (transformed) ∪ operator
        add list. We approximate 'transformed' as identity here.
        """
        new_del = model.deletions | frozenset(self.ground_delete())
        new_add = (model.additions - frozenset(self.ground_delete())) | frozenset(self.ground_add())
        return WorldModel(base=model.base, deletions=new_del, additions=new_add)


# ── Search Node ────────────────────────────────────────────────────────────────
# §2.2: "Each node of the search tree has the form (⟨world model⟩, ⟨goal list⟩)"
# The goal list is worked left-to-right; the first unsatisfied goal drives
# difference computation and operator selection.

@dataclass
class SearchNode:
    """A node in the STRIPS search tree. (§2.2, Fig. 1)"""
    model:       WorldModel
    goal_list:   list[Atom]             # remaining goals in order; paper: (G_t, G_{t+1}, …, G_0)
    parent:      Optional[SearchNode]   = field(default=None, repr=False)
    operator:    Optional[OperatorInstance] = field(default=None, repr=False)
    difference:  list[Atom]            = field(default_factory=list)   # unsatisfied goal atoms; paper: "difference P"
    depth:       int                   = 0


# ── Difference and Relevance ───────────────────────────────────────────────────
# §3.3: The "difference" between a world model M and a goal G is the set of
# atoms in ¬G that cannot be resolved against M — i.e., the atoms of G not
# yet true in M. Relevant operators are those whose add list can "resolve away"
# clauses in the difference.

def compute_difference(model: WorldModel, goal: list[Atom]) -> list[Atom]:
    """Return goal atoms not yet provable in model — the 'difference'. (§3.3)

    In real STRIPS, QA3.5 attempts a refutation of {M ∪ ¬G} and the
    incomplete proof *is* the difference. We approximate: atoms of G not in M.
    """
    return [a for a in goal if not model.contains(a)]


def relevant_operators(
    difference:  list[Atom],
    schemata:    list[OperatorSchema],
) -> list[OperatorSchema]:
    """Select candidate operators whose add list predicates match the difference.

    §3.3: "selection of candidate operators is based on a simple comparison
    of the predicates in the difference clauses with those on the add lists
    of the operator descriptions."
    """
    diff_predicates = {a.predicate for a in difference}
    return [
        op for op in schemata
        if any(a.predicate in diff_predicates for a in op.add_list)
    ]


# ── Means-Ends Analysis Core ──────────────────────────────────────────────────
# §2.2: GPS-derived strategy. STRIPS picks a relevant operator, makes its
# precondition a new subgoal, and prepends the subgoal to the current goal list.
# Nodes are (model, [subgoal, …, original_goal]).

def strips_step(
    node:     SearchNode,
    schemata: list[OperatorSchema],
    binding:  dict[str, str],         # parameter instantiation chosen externally
) -> Optional[SearchNode]:
    """One STRIPS expansion step: pick first unsatisfied goal, select a relevant
    operator, prepend its precondition as a new subgoal. (§2.2, Fig. 2)

    Returns a successor node, or None if no relevant operator can be found.
    """
    if not node.goal_list:
        return None

    current_goal = node.goal_list[0]
    if node.model.contains(current_goal):
        # goal already satisfied — should be caught before calling this
        return None

    diff = compute_difference(node.model, [current_goal])
    candidates = relevant_operators(diff, schemata)
    if not candidates:
        return None

    chosen_schema = candidates[0]                    # heuristic selection; §2.2
    op_instance   = OperatorInstance(chosen_schema, binding)

    if op_instance.applicable(node.model):
        # precondition satisfied → apply and pop goal
        new_model    = op_instance.apply(node.model)
        new_goals    = node.goal_list[1:]
    else:
        # precondition not satisfied → push precondition atoms as new subgoals
        new_subgoals = op_instance.ground_precondition()
        new_model    = node.model
        new_goals    = new_subgoals + node.goal_list

    return SearchNode(
        model      = new_model,
        goal_list  = new_goals,
        parent     = node,
        operator   = op_instance if op_instance.applicable(node.model) else None,
        depth      = node.depth + 1,
    )


# ── Solution Extraction ────────────────────────────────────────────────────────

def extract_plan(terminal: SearchNode) -> list[str]:
    """Walk parent pointers to recover the operator sequence. (§2.2)"""
    ops: list[str] = []
    node: Optional[SearchNode] = terminal
    while node is not None:
        if node.operator is not None:
            ops.append(node.operator.name)
        node = node.parent
    ops.reverse()
    return ops


# ── Primitive / Derived Predicate Split ───────────────────────────────────────
# §3.2: STRIPS distinguishes primitive predicates (AT, ATR, …) from derived
# ones (NEXTTO derived from AT). Delete lists name only primitive atoms; derived
# clauses are invalidated by checking whether their supporting primitives remain.

@dataclass
class DerivedAtom:
    """A non-primitive fact with its supporting primitive atoms. (§3.2)"""
    atom:     Atom
    supports: frozenset[Atom]           # primitive atoms this depends on

    def still_valid(self, model: WorldModel) -> bool:
        """A derived clause is valid only if all its primitives are still present."""
        return all(model.contains(p) for p in self.supports)


# ── Evaluation Function ────────────────────────────────────────────────────────
# §2.2, §5: STRIPS uses an evaluation function over nodes to guide the
# depth-first-biased search. The paper mentions: number of remaining goals,
# predicate types, difference complexity, and operator cost so far.

@dataclass
class NodeEvaluator:
    """Heuristic evaluation of a search node for node-selection ordering. (§2.2, §5)"""
    goal_weight:       float = 1.0    # weight on number of remaining goals
    diff_weight:       float = 0.5    # weight on difference set size
    operator_cost:     float = 0.1    # accumulated cost of operators applied so far

    def score(self, node: SearchNode, ops_applied: int) -> float:
        """Lower score → preferred node (cost-to-go estimate).

        Paper: "evaluation function that takes into account such factors as
        the number of remaining goals …, the number and types of predicates
        in the remaining goal formulas, and the complexity of the difference."
        """
        return (
            self.goal_weight * len(node.goal_list)
            + self.diff_weight * len(node.difference)
            + self.operator_cost * ops_applied
        )


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_world_model_delta() -> None:
    # §3.4: ADDITIONS/DELETIONS scheme — world models share a base and differ
    # only in small delta lists rather than full copies.
    base = frozenset([
        Atom("AT", ("BOX1", "b")),
        Atom("AT", ("BOX2", "c")),
        Atom("AT", ("BOX3", "d")),
        Atom("ATR", ("a",)),
    ])
    m0 = WorldModel(base=base)

    # After goto(a,c): ATR(a) deleted, ATR(c) added
    m1 = WorldModel(
        base      = base,
        deletions = frozenset([Atom("ATR", ("a",))]),
        additions = frozenset([Atom("ATR", ("c",))]),
    )
    assert not m1.contains(Atom("ATR", ("a",)))
    assert     m1.contains(Atom("ATR", ("c",)))
    assert     m1.contains(Atom("AT",  ("BOX1", "b")))   # unchanged base fact


def test_example_operator_push() -> None:
    # §3.2, §3.5: push(k,m,n) — precondition AT(k,m) ∧ ATR(m); deletes both;
    # adds AT(k,n) and ATR(n). Concrete instance: push(BOX2, c, b).
    push_schema = OperatorSchema(
        name         = "push",
        params       = ("k", "m", "n"),
        precondition = [Atom("AT", ("k", "m")), Atom("ATR", ("m",))],
        delete_list  = [Atom("AT", ("k", "m")), Atom("ATR", ("m",))],
        add_list     = [Atom("AT", ("k", "n")), Atom("ATR", ("n",))],
    )
    binding = {"k": "BOX2", "m": "c", "n": "b"}
    op = OperatorInstance(push_schema, binding)

    base = frozenset([
        Atom("AT", ("BOX2", "c")),
        Atom("ATR", ("c",)),
    ])
    m0 = WorldModel(base=base)
    assert op.applicable(m0)

    m1 = op.apply(m0)
    assert     m1.contains(Atom("AT",  ("BOX2", "b")))
    assert     m1.contains(Atom("ATR", ("b",)))
    assert not m1.contains(Atom("AT",  ("BOX2", "c")))
    assert not m1.contains(Atom("ATR", ("c",)))


def test_example_operator_goto() -> None:
    # §3.5: goto(m,n) — precondition ATR(m); deletes ATR(m); adds ATR(n).
    # Concrete instance from the paper: goto(a, c).
    goto_schema = OperatorSchema(
        name         = "goto",
        params       = ("m", "n"),
        precondition = [Atom("ATR", ("m",))],
        delete_list  = [Atom("ATR", ("m",))],
        add_list     = [Atom("ATR", ("n",))],
    )
    op = OperatorInstance(goto_schema, {"m": "a", "n": "c"})

    base = frozenset([Atom("ATR", ("a",)), Atom("AT", ("BOX1", "b"))])
    m0   = WorldModel(base=base)
    assert op.applicable(m0)

    m1 = op.apply(m0)
    assert     m1.contains(Atom("ATR", ("c",)))
    assert not m1.contains(Atom("ATR", ("a",)))
    assert     m1.contains(Atom("AT",  ("BOX1", "b")))   # unaffected


def test_example_difference_and_relevance() -> None:
    # §3.3: Difference = goal atoms not yet in model. Relevant operators are
    # those whose add-list predicates overlap the difference predicates.
    push_schema = OperatorSchema(
        name         = "push",
        params       = ("k", "m", "n"),
        precondition = [Atom("AT", ("k", "m")), Atom("ATR", ("m",))],
        delete_list  = [Atom("AT", ("k", "m")), Atom("ATR", ("m",))],
        add_list     = [Atom("AT", ("k", "n")), Atom("ATR", ("n",))],
    )
    goto_schema = OperatorSchema(
        name         = "goto",
        params       = ("m", "n"),
        precondition = [Atom("ATR", ("m",))],
        delete_list  = [Atom("ATR", ("m",))],
        add_list     = [Atom("ATR", ("n",))],
    )

    model = WorldModel(base=frozenset([Atom("ATR", ("a",)), Atom("AT", ("BOX2", "c"))]))
    goal  = [Atom("AT", ("BOX2", "b")), Atom("AT", ("BOX3", "b"))]

    diff = compute_difference(model, goal)
    assert Atom("AT", ("BOX2", "b")) in diff    # AT(BOX2,b) not in model

    relevant = relevant_operators(diff, [push_schema, goto_schema])
    assert push_schema in relevant              # push adds AT atoms — relevant
    assert goto_schema not in relevant          # goto adds only ATR — not relevant


def test_example_derived_atom_validity() -> None:
    # §3.2: Derived predicates (e.g. NEXTTO) depend on primitive atoms.
    # If a supporting primitive is deleted, the derived fact is no longer valid.
    at_b1_a = Atom("AT", ("BOX1", "a"))
    at_b2_b = Atom("AT", ("BOX2", "b"))
    nextto  = DerivedAtom(
        atom     = Atom("NEXTTO", ("BOX1", "BOX2")),
        supports = frozenset([at_b1_a, at_b2_b]),
    )

    base  = frozenset([at_b1_a, at_b2_b])
    m0    = WorldModel(base=base)
    assert nextto.still_valid(m0)

    # After pushing BOX1 away from a, NEXTTO is no longer valid
    m1 = WorldModel(base=base, deletions=frozenset([at_b1_a]))
    assert not nextto.still_valid(m1)


def test_example_search_node_goal_list() -> None:
    # §2.2: Node = (model, goal_list). When a subgoal is added, it is prepended.
    # Terminal node has empty goal_list (all goals resolved).
    base = frozenset([Atom("ATR", ("a",))])
    m0   = WorldModel(base=base)
    goal = Atom("ATR", ("b",))

    root     = SearchNode(model=m0, goal_list=[goal])
    assert len(root.goal_list) == 1
    assert root.goal_list[0] == goal

    # Simulate adding a subgoal (precondition of a relevant operator)
    subgoal  = Atom("ATR", ("a",))
    child    = SearchNode(model=m0, goal_list=[subgoal, goal], parent=root)
    assert child.goal_list[0] == subgoal      # subgoal prepended


def test_example_node_evaluator() -> None:
    # §2.2, §5: Evaluation function for node selection — lower is better.
    ev   = NodeEvaluator(goal_weight=1.0, diff_weight=0.5, operator_cost=0.1)
    base = frozenset([Atom("ATR", ("a",))])
    node = SearchNode(model=WorldModel(base=base), goal_list=[Atom("AT", ("BOX1", "b")), Atom("ATR", ("c",))], difference=[Atom("AT", ("BOX1", "b"))])

    score = ev.score(node, ops_applied=2)
    # 2 goals × 1.0 + 1 diff × 0.5 + 2 ops × 0.1 = 2.7
    assert abs(score - 2.7) < 1e-9


def test_example_three_box_plan() -> None:
    # §3.5: Paper traces the 3-box gathering problem. We verify the solution
    # sequence from §3.5: goto(a,c), push(BOX2,c,b), goto(b,d), push(BOX3,d,b).
    # We check that applying these operators in order produces a model where
    # BOX1, BOX2, BOX3 are all at the same location.
    goto_schema = OperatorSchema(
        name         = "goto",
        params       = ("m", "n"),
        precondition = [Atom("ATR", ("m",))],
        delete_list  = [Atom("ATR", ("m",))],
        add_list     = [Atom("ATR", ("n",))],
    )
    push_schema = OperatorSchema(
        name         = "push",
        params       = ("k", "m", "n"),
        precondition = [Atom("AT", ("k", "m")), Atom("ATR", ("m",))],
        delete_list  = [Atom("AT", ("k", "m")), Atom("ATR", ("m",))],
        add_list     = [Atom("AT", ("k", "n")), Atom("ATR", ("n",))],
    )

    base = frozenset([
        Atom("AT",  ("BOX1", "b")),
        Atom("AT",  ("BOX2", "c")),
        Atom("AT",  ("BOX3", "d")),
        Atom("ATR", ("a",)),
    ])
    model = WorldModel(base=base)

    ops: list[OperatorInstance] = [
        OperatorInstance(goto_schema, {"m": "a", "n": "c"}),
        OperatorInstance(push_schema, {"k": "BOX2", "m": "c", "n": "b"}),
        OperatorInstance(goto_schema, {"m": "b", "n": "d"}),
        OperatorInstance(push_schema, {"k": "BOX3", "m": "d", "n": "b"}),
    ]
    for op in ops:
        assert op.applicable(model), f"Operator {op.name} not applicable"
        model = op.apply(model)

    # All three boxes now at b
    assert model.contains(Atom("AT", ("BOX1", "b")))
    assert model.contains(Atom("AT", ("BOX2", "b")))
    assert model.contains(Atom("AT", ("BOX3", "b")))


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: resolution theorem prover (QA3.5) — STRIPS delegates all within-model
#   inference to QA3.5; modelling a resolution prover here would eclipse the
#   planning concepts and is not the paper's contribution.
# uncovered: parameter unification algorithm — §3.1 extends the standard unification
#   algorithm to handle wff-schema parameters (distinct from existential/universal
#   variables); the modification rules are prose and require the full prover to
#   demonstrate meaningfully.
# uncovered: wildcard delete patterns — §3.2 allows FACING($) on a delete list to
#   remove all FACING atoms regardless of argument; requires pattern-matching over
#   the full clause store, not just ground lookups.
# uncovered: heuristic node-selection algorithm — §2.2, §5 describe depth-first
#   bias and the multi-factor evaluation function in general terms; no pseudocode
#   is provided in the paper, so a code model would be speculation.
# uncovered: world-model schema (uninstantiated-parameter operators) — §3.2 sketches
#   a generalisation that applies operators with uninstantiated parameters to produce
#   "world model schemata"; the paper notes it "needs further study."
# uncovered: learning via operator generalisation — §5 describes the future
#   direction of having STRIPS define new operators from solved plans and
#   generalise constants to parameters; not implemented in the 1971 system.
# uncovered: automatic program synthesis — §5 notes the goal of generating programs
#   with iteration, recursion, and conditionals from STRIPS search; future work only.
