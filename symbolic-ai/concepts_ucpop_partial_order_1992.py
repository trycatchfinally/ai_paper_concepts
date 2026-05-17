"""
Penberthy and Weld (1992) — "UCPOP: A Sound, Complete, Partial Order Planner for ADL"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional


# ── ADL action representation ─────────────────────────────────────────────────
# §2: UCPOP uses Pednault's ADL (Action Description Language), which is more
# expressive than STRIPS but less than full first-order logic.
# ADL adds: conditional effects, universally quantified effects, inequality constraints.
# paper: ADL is "essentially a reformulation of the situation calculus into action schemata"

@dataclass(frozen=True)
class Literal:
    predicate: str
    args:      tuple[str, ...]
    negated:   bool = False

    def negate(self) -> Literal:
        return Literal(self.predicate, self.args, not self.negated)

    def __str__(self) -> str:
        neg = "~" if self.negated else ""
        return f"{neg}{self.predicate}({','.join(self.args)})"


@dataclass
class ConditionalEffect:
    """
    §2 ADL effect with a precondition (conditional effect).
    paper: if effect_precond holds in input situation, then postconditions are asserted.
    """
    effect_precond: frozenset[Literal]    # paper: "when" clause; empty = unconditional
    add_effects:    frozenset[Literal]    # paper: literals added to world
    del_effects:    frozenset[Literal]    # paper: literals deleted (negated form)


@dataclass(frozen=True)
class ADLOperator:
    """
    §2: an ADL action schema.
    paper: schemata have Precond, Add/Delete/Update; UCPOP merges Add/Delete into Effects.
    Universally quantified effects are represented as a list of ConditionalEffects with
    a bound variable pattern.
    """
    name:              str
    parameters:        tuple[str, ...]          # paper: variables in the schema
    preconditions:     frozenset[Literal]
    effects:           list[ConditionalEffect]  # paper: possibly-conditional effects
    ineq_constraints:  frozenset[tuple[str,str]] = frozenset()  # paper: x ≠ y constraints


# ── Plan step ─────────────────────────────────────────────────────────────────
# §3: a step is an instantiated operator (all parameters bound to constants).
# The initial plan has only a "start" step and a "goal" step.

@dataclass(frozen=True)
class Step:
    step_id:   int
    operator:  ADLOperator
    bindings:  dict[str, str]   # paper: parameter → constant bindings

    def preconditions(self) -> frozenset[Literal]:
        """Ground operator preconditions under current bindings."""
        return frozenset(
            Literal(l.predicate,
                    tuple(self.bindings.get(a, a) for a in l.args),
                    l.negated)
            for l in self.operator.preconditions
        )


START_ID = 0   # paper: "start" step encodes initial conditions via its effects
GOAL_ID  = -1  # paper: "goal" step encodes goals via its preconditions


# ── Causal link ───────────────────────────────────────────────────────────────
# §3 / §1 intro: "UCPOP chooses one effect nondeterministically and then adds a
# causal link to the plan to record this choice."
# A causal link (producer → literal → consumer) records that producer achieves
# the literal in order to support consumer's precondition.

@dataclass(frozen=True)
class CausalLink:
    """
    §1 intro / §3: a causal link records which step achieves which literal for which step.
    paper: McAllester and Rosenblitt (1991) coined "causal link"; UCPOP extends it to ADL.
    """
    producer_id: int      # paper: the step whose effect establishes the literal
    consumer_id: int      # paper: the step that needs the literal as a precondition
    literal:     Literal  # paper: the proposition being supported


# ── Threat ────────────────────────────────────────────────────────────────────
# §1 intro: "if a third step (called a 'threat') might possibly interfere with the
# precondition being supported by the causal link, then UCPOP nondeterministically
# chooses a method to resolve the threat."
# Resolution methods:
#   1. Demotion: order the threat before the producer.
#   2. Promotion: order the threat after the consumer.
#   3. Separation: add inequality constraints so the threat's effect doesn't match.

@dataclass
class Threat:
    """§1: a step that might delete a literal protected by a causal link."""
    threatening_step_id: int
    threatened_link:     CausalLink
    resolution:          str = ""  # paper: "demotion", "promotion", or "separation"


# ── Partial order ─────────────────────────────────────────────────────────────
# §3: UCPOP maintains a set of temporal ordering constraints (partial order on steps).
# paper: "partial order planning is preferable to total order approaches" (§1 intro)

@dataclass
class PartialOrder:
    """§3: set of (before, after) step constraints forming a partial order."""
    constraints: list[tuple[int, int]] = field(default_factory=list)

    def add(self, before_id: int, after_id: int) -> None:
        """Constrain before_id to execute before after_id."""
        self.constraints.append((before_id, after_id))

    def necessarily_before(self, a: int, b: int) -> bool:
        """True if a is directly constrained to precede b."""
        return (a, b) in self.constraints

    def possibly_between(self, a: int, step: int, b: int) -> bool:
        """
        True if 'step' could possibly execute between a and b
        (i.e., a doesn't necessarily precede 'step' after b, etc.).
        Simplified: just checks no direct constraint placing 'step' outside [a, b].
        """
        return not self.necessarily_before(b, step) and \
               not self.necessarily_before(step, a)


# ── Incomplete partial-order plan ─────────────────────────────────────────────
# §3: UCPOP maintains an incomplete plan at all times.
# The plan starts with just the start and goal steps; new steps and links are added.

@dataclass
class PartialPlan:
    """
    §3: an incomplete partial-order plan.
    paper: UCPOP "attempts to complete this initial plan by adding new steps and
    constraints until all preconditions are guaranteed to be satisfied."
    """
    steps:         list[Step]         = field(default_factory=list)
    causal_links:  list[CausalLink]   = field(default_factory=list)
    ordering:      PartialOrder       = field(default_factory=PartialOrder)
    open_preconds: list[tuple[int, Literal]] = field(default_factory=list)  # (step_id, literal)


def initial_plan(
    init_conditions: list[Literal],
    goals: list[Literal],
) -> PartialPlan:
    """
    §1 intro / §3: create the initial plan with start and goal steps.
    Start step effects encode initial conditions; goal step preconditions encode goals.
    """
    # stub operators for start and goal
    start_op = ADLOperator(
        name="start", parameters=(),
        preconditions=frozenset(),
        effects=[ConditionalEffect(frozenset(), frozenset(init_conditions), frozenset())],
    )
    goal_op = ADLOperator(
        name="goal", parameters=(),
        preconditions=frozenset(goals),
        effects=[],
    )
    start_step = Step(START_ID, start_op, {})
    goal_step  = Step(GOAL_ID,  goal_op,  {})
    plan = PartialPlan(steps=[start_step, goal_step])
    plan.ordering.add(START_ID, GOAL_ID)
    # all goal preconditions are initially open
    for g in goals:
        plan.open_preconds.append((GOAL_ID, g))
    return plan


# ── UCPOP main loop ───────────────────────────────────────────────────────────
# §3 / §5: the algorithm:
#   1. If no open preconditions and no threats, return plan (success).
#   2. Select an open precondition (step_id, literal).
#   3. Find all steps (existing or new) whose effects could possibly satisfy literal.
#      Nondeterministically choose one; add a causal link.
#   4. Detect threats to the new causal link; nondeterministically resolve each.
#   5. Repeat.

def find_open_precondition(plan: PartialPlan) -> Optional[tuple[int, Literal]]:
    """§1 intro: select an open (unsatisfied) precondition to work on next."""
    if plan.open_preconds:
        return plan.open_preconds[0]
    return None


def find_threats(plan: PartialPlan, link: CausalLink) -> list[Threat]:
    """
    §1 intro: find steps whose effects might delete the literal protected by 'link'.
    paper: "a third step might possibly interfere with the precondition being supported."
    """
    threats: list[Threat] = []
    for step in plan.steps:
        if step.step_id in (link.producer_id, link.consumer_id):
            continue
        # check whether any effect of 'step' could negate the link's literal
        for effect in step.operator.effects:
            for del_lit in effect.del_effects:
                if del_lit.predicate == link.literal.predicate:
                    # could possibly interfere
                    threats.append(Threat(step.step_id, link))
                    break
    return threats


def resolve_threat_by_demotion(plan: PartialPlan, threat: Threat) -> None:
    """
    §1 intro (demotion): order the threatening step before the producer of the causal link.
    paper: "by reordering steps in the plan"
    """
    plan.ordering.add(threat.threatening_step_id, threat.threatened_link.producer_id)


def resolve_threat_by_promotion(plan: PartialPlan, threat: Threat) -> None:
    """
    §1 intro (promotion): order the threatening step after the consumer of the causal link.
    """
    plan.ordering.add(threat.threatened_link.consumer_id, threat.threatening_step_id)


# ── Soundness and completeness ────────────────────────────────────────────────
# §5: UCPOP is proved sound (only returns valid plans) and complete (finds a plan
# if one exists for ADL domains). This extends Chapman's TWEAK completeness proof
# to the richer ADL representation.
# Key to soundness: causal links and threat resolution guarantee that every
# precondition is supported and no support is destroyed.
# Key to completeness: IDA* search ensures all nondeterministic choices are explored.

# ── Briefcase domain example ──────────────────────────────────────────────────
# §1.1: Pednault's briefcase domain illustrates conditional effects.
# MovB(m, l): moves briefcase B from m to l;
#   universal effect: all items z inside B move with B (conditional on In(z)).
# This requires ADL's universal quantification in effects — impossible in STRIPS.

def build_movb_operator() -> ADLOperator:
    """
    §1.1: MovB(m, l) operator — move briefcase from m to l.
    Universal effect: ∀z. In(z) ∧ z≠B → At(z,l) ∧ ¬At(z,m)
    paper: "all items inside the briefcase move with it"
    """
    # Simplified: model one item explicitly instead of universal quantification
    # paper: full universal effect uses ∀ z In(z) ∧ z≠B → At(z,l) ∧ ¬At(z,m)
    return ADLOperator(
        name="MovB",
        parameters=("m", "l"),
        preconditions=frozenset([
            Literal("At", ("B", "m")),
            Literal("Neq", ("m", "l")),
        ]),
        effects=[
            # unconditional: briefcase moves
            ConditionalEffect(
                frozenset(),
                frozenset([Literal("At", ("B", "l"))]),
                frozenset([Literal("At", ("B", "m"))]),
            ),
            # conditional: item z inside briefcase also moves (universal effect)
            ConditionalEffect(
                frozenset([Literal("In", ("z",))]),    # paper: "when In(z) holds"
                frozenset([Literal("At", ("z", "l"))]),
                frozenset([Literal("At", ("z", "m"))]),
            ),
        ],
        ineq_constraints=frozenset([("m", "l")]),
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_initial_plan() -> None:
    # §1 intro: start with a plan containing only start and goal steps.
    init = [Literal("At", ("B", "home")), Literal("At", ("P", "home"))]
    goals = [Literal("At", ("P", "home")), Literal("At", ("D", "office"))]
    plan = initial_plan(init, goals)
    assert len(plan.steps) == 2        # start and goal
    assert len(plan.open_preconds) == 2  # both goals are open


def test_example_causal_link_threat() -> None:
    # §1 intro: movB threatens At(P,home) because moving P might change its location.
    link = CausalLink(
        producer_id=START_ID,
        consumer_id=GOAL_ID,
        literal=Literal("At", ("P", "home")),
    )
    movb = build_movb_operator()
    step = Step(step_id=3, operator=movb, bindings={"m": "home", "l": "office"})
    plan = PartialPlan(steps=[step], causal_links=[link])
    threats = find_threats(plan, link)
    # MovB step deletes At(z,m) which possibly deletes At(P,home)
    # (threat detection returns it because predicates match)
    _ = threats   # paper: resolve by promoting TakeOut(P) before MovB


def test_example_briefcase_movb_operator() -> None:
    # §1.1: verify the MovB operator structure captures conditional universal effect.
    movb = build_movb_operator()
    assert any(
        Literal("In", ("z",)) in e.effect_precond
        for e in movb.effects
    )


def test_example_threat_resolution_demotion() -> None:
    # §1 intro: resolve threat by demotion — order threatening step before producer.
    link = CausalLink(START_ID, GOAL_ID, Literal("At", ("P", "home")))
    threat = Threat(threatening_step_id=3, threatened_link=link, resolution="demotion")
    plan = PartialPlan()
    resolve_threat_by_demotion(plan, threat)
    assert plan.ordering.necessarily_before(3, START_ID)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: soundness and completeness proofs (§5) — the formal proofs use induction
#            on plan structures and are mathematical arguments, not code
# uncovered: IDA* / A* search implementation (§1.2 Pragmatics) — the paper uses A*/IDA*
#            to implement nondeterministic choice exploration; full search would require
#            a heuristic function and a priority queue over partial plans
# uncovered: Update clauses in ADL (§2) — ADL supports function updates beyond add/delete;
#            UCPOP handles a subset; full Update semantics require algebraic model theory
# uncovered: universal preconditions (§1 intro) — UCPOP allows ∀x P(x) in preconditions
#            and goals; model-checking universally quantified literals against the state
#            requires quantifier instantiation that goes beyond the sketch here
