"""
McCarthy (1959) — "Programs with Common Sense"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Union


# ── Expressions and terms ──────────────────────────────────────────────────────
# §2 (1): "A class of entities called terms is defined and a term is an expression.
#  A sequence of expressions is an expression."
# Represented in the machine as list structures (Newell and Simon 1957).
# Modeled here as strings (atoms) or nested tuples.

Atom = str
Expr = Union[Atom, tuple["Expr", ...]]   # paper: term or sequence


# ── Sentence types ─────────────────────────────────────────────────────────────
# §2 (2-3): expressions may be interpreted as sentences — declarative or imperative.
# Declarative sentences have logical consequences and can be added without knowing
# the machine's internal state (§1, "advantages of declarative sentences").
# Imperative sentences trigger actions when deduced (§2 (6)).

@dataclass(frozen=True)
class Fact:
    predicate: str               # e.g. "at", "walkable", "want", "drivable"
    args:      tuple[str, ...]   # ground arguments; no variables in this model


@dataclass(frozen=True)
class Action:
    verb: str                    # e.g. "go", "observe"
    args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Imperative:                # paper: imperative sentence — "obeyed" when deduced
    action: Action               # §2 (6): "when an imperative sentence is deduced the program takes a corresponding action"


@dataclass
class Rule:                      # paper: declarative rule — a Horn clause
    premises:   tuple[Fact, ...]           # conditions that must all hold
    conclusion: Union[Fact, Imperative]    # what follows; may trigger an action


# ── Declarative vs imperative instruction (§1) ────────────────────────────────
# The paper's core design choice: facts are stored declaratively, not as procedures.
# McCarthy lists two advantages of imperatives and four of declaratives.
#
# Advantages of declaratives (§1):
#   1. Previous knowledge can be reused.
#   2. Logical consequences are derivable automatically.
#   3. Meaning is order-independent, making afterthoughts easy.
#   4. Effect is less dependent on prior system state, so less must be known to instruct it.
#
# Advantages of imperatives (§1):
#   1. Already laid out — executes faster.
#   2. Starts from a blank slate, no prior knowledge assumed.

InstructionKind = str  # "declarative" | "imperative"


def instruction_kind(sentence: Fact | Imperative | Rule) -> InstructionKind:
    """Return whether a sentence is declarative or imperative (§1)."""
    if isinstance(sentence, Imperative):
        return "imperative"
    return "declarative"


# ── Property lists ─────────────────────────────────────────────────────────────
# §2 (4): "each object has a property list in which are listed the specific things
# we have to say about it."
# An entity is an "object" when there are stored, non-derivable facts about it —
# e.g. 1776 is an object because the American Revolution start year is filed under it.
# Property lists are the heuristic that makes selective premise retrieval tractable:
# instead of applying deduction to "everything it knows," the advice taker looks up
# only the property lists of objects relevant to the current goal (§2, assembly discussion).

PropertyList = dict[str, list[Union[Fact, Rule]]]   # object-name → associated sentences


def assemble_premises(goal: Fact, prop_lists: PropertyList) -> list[Union[Fact, Rule]]:
    """
    Collect premises relevant to goal by consulting property lists at increasing
    levels of abstraction (§2, premise assembly discussion).
    First looks up the goal's full string form; then its predicate alone.
    Mirrors: want(at(I,airport)) → want(at(I,x)) → want(x).
    """
    results: list[Union[Fact, Rule]] = []
    key_specific = f"{goal.predicate}({','.join(goal.args)})"   # e.g. "want(at(I,airport))"
    results.extend(prop_lists.get(key_specific, []))
    results.extend(prop_lists.get(goal.predicate, []))           # e.g. "want" — general rules
    return results


# ── Action sequencing: prog ────────────────────────────────────────────────────
# §2, premise (16): "prog(u, v) is the program of first carrying out u and then v."
# Representing plans as data (not code) lets the deduction routine reason about
# multi-step plans as objects — a plan can be a premise, deduced, and then executed.

@dataclass(frozen=True)
class Prog:                      # paper: prog(u, v)
    first:  Union[Action, "Prog"]    # u
    second: Union[Action, "Prog"]    # v

PlanExpr = Union[Action, Prog]


# ── canachult ──────────────────────────────────────────────────────────────────
# §2, premises (15)-(16): "canachult(x, y, z)" — can achieve ultimately.
# Means: in a situation where x holds, action y can be performed and ultimately brings about z.
# Premise (15): (x → can(y)) ∧ (did(y) → z) → canachult(x, y, z)
# Premise (16): canachult(x, y, z) ∧ canachult(z, u, v) → canachult(x, prog(y, u), v)

@dataclass(frozen=True)
class Canachult:
    precondition:  Fact       # x — situation that must hold before action
    plan:          PlanExpr   # y — atomic action or prog-sequence
    postcondition: Fact       # z — situation achieved after action


def chain_canachults(first: Canachult, second: Canachult) -> Canachult | None:
    """
    Apply premise (16): if first achieves z and second requires z, return
    canachult(x, prog(y, u), v). Returns None if the postcondition of first
    does not match the precondition of second.
    """
    if first.postcondition != second.precondition:
        return None
    return Canachult(
        precondition  = first.precondition,
        plan          = Prog(first.plan, second.plan),  # paper: prog(y, u)
        postcondition = second.postcondition,
    )


# ── Airport example: the 17 premises ──────────────────────────────────────────
# §2: McCarthy works through a concrete planning problem (desk → car → airport)
# to illustrate how the advice taker assembles and applies its premises.
# Premises 1-5: at-facts; 7-8: transitivity; 9-10: feasibility rules;
# 11-12: domain facts; 13: effect of going; 14: goal; 15-17: planning schema.

# Ground at-facts (premises 1-5)
AT_I_DESK      = Fact("at", ("I",       "desk"   ))   # premise (1)
AT_DESK_HOME   = Fact("at", ("desk",    "home"   ))   # premise (2)
AT_CAR_HOME    = Fact("at", ("car",     "home"   ))   # premise (3)
AT_HOME_COUNTY = Fact("at", ("home",    "county" ))   # premise (4)
AT_AIR_COUNTY  = Fact("at", ("airport", "county" ))   # premise (5)

# Domain facts (premises 11-12)
WALKABLE_HOME   = Fact("walkable", ("home",   ))      # premise (11)
DRIVABLE_COUNTY = Fact("drivable", ("county", ))      # premise (12)

# Goal (premise 14)
WANT_AIRPORT    = Fact("want", ("at(I,airport)",))    # premise (14)

# Transitivity of "at" modeled as higher-order fact (premises 7-8).
# Paper: transitive(at) + transitive(u)→(u(x,y),u(y,z)→u(x,z))
# Ground instance captured as a rule:
TRANSITIVITY_AT = Rule(
    premises   = (Fact("at", ("I", "desk")), Fact("at", ("desk", "home"))),
    conclusion = Fact("at", ("I", "home")),   # premise (6) ground instance
)

# Feasibility rules (premises 9-10), modeled as ground instances for this problem.
# Paper (9): walkable(x) ∧ at(y,x) ∧ at(z,x) ∧ at(I,y) → can(go(y,z,walking))
CAN_WALK_DESK_TO_CAR = Rule(
    premises   = (WALKABLE_HOME, AT_I_DESK, AT_DESK_HOME, AT_CAR_HOME),
    conclusion = Fact("can", ("go(desk,car,walking)",)),   # ground of premise (9)
)
# Paper (10): drivable(x) ∧ at(y,x) ∧ at(z,x) ∧ at(car,y) ∧ at(I,car) → can(go(y,z,driving))
CAN_DRIVE_HOME_TO_AIRPORT = Rule(
    premises   = (DRIVABLE_COUNTY, AT_HOME_COUNTY, AT_AIR_COUNTY,
                  AT_CAR_HOME, Fact("at", ("I", "car"))),
    conclusion = Fact("can", ("go(home,airport,driving)",)),  # ground of premise (10)
)

# Effect of going (premise 13): did(go(x,y,z)) → at(I,y)
DID_WALK_GIVES_AT_CAR = Rule(
    premises   = (Fact("did", ("go(desk,car,walking)",)),),
    conclusion = Fact("at", ("I", "car")),                    # ground of premise (13)
)

# Planning rules (premises 15-17): canachult schema + action trigger.
# Premise (17): x ∧ canachult(x, prog(y,z), w) ∧ want(w) → do(y)
# Modeled as canachult objects and chain_canachults above.

AIRPORT_PREMISES: list[Union[Fact, Rule]] = [
    AT_I_DESK, AT_DESK_HOME, AT_CAR_HOME, AT_HOME_COUNTY, AT_AIR_COUNTY,
    WALKABLE_HOME, DRIVABLE_COUNTY, WANT_AIRPORT,
    TRANSITIVITY_AT,
    CAN_WALK_DESK_TO_CAR, CAN_DRIVE_HOME_TO_AIRPORT,
    DID_WALK_GIVES_AT_CAR,
]


# ── Immediate deduction routine ────────────────────────────────────────────────
# §2 (3): "the immediate deduction routine, when given a set of premises, will deduce
# a set of immediate conclusions."
# Applies rules one step forward; does not use semantic heuristics (§2 (3)).
# The advice taker's intelligence lies in choosing which premises to pass in —
# not in this routine itself (§2 (3): "The intelligence … will be embodied in the
# procedures which choose the lists of premises").

def apply_rule(rule: Rule, known: set[Fact]) -> Fact | Imperative | None:
    """
    If all of rule's premises are in known, return its conclusion; else None.
    Ground match only — full unification with substitution is noted as future work (§2 (2)).
    """
    if all(p in known for p in rule.premises):
        return rule.conclusion
    return None


def deduce_immediate(premises: list[Fact], rules: list[Rule]) -> list[Union[Fact, Imperative]]:
    """
    Apply each rule once against the current premise set; collect new conclusions (§2 (3)).
    Returns declarative facts and imperative commands in the order they are derived.
    """
    known: set[Fact] = set(premises)
    conclusions: list[Union[Fact, Imperative]] = []
    for rule in rules:
        result = apply_rule(rule, known)
        if result is not None and result not in conclusions:
            conclusions.append(result)
    return conclusions


# ── Advice taker execution cycle ───────────────────────────────────────────────
# §2 (6): "The immediate deduction routine is applied to a list of premises and a list
# of individuals. Some of the conclusions have the form of imperative sentences.
# These are obeyed. Included in the set of imperatives which may be obeyed is the
# routine which deduces and obeys."
# Cycle: observe main_list → assemble premises → deduce → obey imperatives → update → repeat.

@dataclass
class AdviceTaker:
    main_list:       list[Fact]          # paper: "the main list L"
    prop_lists:      PropertyList        # heuristic index of domain knowledge
    standing_orders: list[Rule]          # small, stable list of general rules (§2, last paragraph)
    executed:        list[Action] = field(default_factory=list)


def advice_taker_step(state: AdviceTaker) -> list[Action]:
    """
    One cycle of the advice taker (§2 (6)).
    Assembles relevant premises via property lists, deduces conclusions,
    and obeys any imperative conclusions.
    """
    premises: list[Fact] = list(state.main_list)
    for fact in state.main_list:
        for item in assemble_premises(fact, state.prop_lists):
            if isinstance(item, Fact) and item not in premises:
                premises.append(item)

    conclusions = deduce_immediate(premises, state.standing_orders)

    actions: list[Action] = []
    for c in conclusions:
        if isinstance(c, Imperative):
            actions.append(c.action)
            state.executed.append(c.action)
        elif isinstance(c, Fact) and c not in state.main_list:
            state.main_list.append(c)   # new facts extend the main list for the next step

    return actions


# ── Common sense criterion ─────────────────────────────────────────────────────
# §1: "We shall say that a program has common sense if it automatically deduces for
# itself a sufficiently wide class of immediate consequences of anything it is told
# and what it already knows."
# The criterion is behavioral, not structural — it makes no claim about how deduction
# is implemented, only that the deductive closure is wide enough.

def has_common_sense(
    program_conclusions: set[Fact],
    expected_consequences: set[Fact],
) -> bool:
    """
    True when program_conclusions covers all expected_consequences (§1).
    'Sufficiently wide' is deliberately informal in the paper; modeled here as
    subset coverage over a supplied reference set.
    """
    return expected_consequences.issubset(program_conclusions)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_airport_premises() -> None:
    # §2: assemble the airport problem's fact base
    facts = [f for f in AIRPORT_PREMISES if isinstance(f, Fact)]
    assert AT_I_DESK      in facts   # premise (1)
    assert WANT_AIRPORT   in facts   # premise (14) — goal
    assert WALKABLE_HOME  in facts   # premise (11)
    assert DRIVABLE_COUNTY in facts  # premise (12)


def test_example_canachult_chain() -> None:
    # §2, premise (16): chain two canachult facts into a two-step plan
    # Deduction steps 5-7 in §2 (the chain the advice taker must produce)
    step_walk = Canachult(
        precondition  = Fact("at", ("I", "desk")),
        plan          = Action("go", ("desk", "car", "walking")),
        postcondition = Fact("at", ("I", "car")),
    )
    step_drive = Canachult(
        precondition  = Fact("at", ("I", "car")),
        plan          = Action("go", ("home", "airport", "driving")),
        postcondition = Fact("at", ("I", "airport")),
    )
    combined = chain_canachults(step_walk, step_drive)
    # produces canachult(at(I,desk), prog(go_walk, go_drive), at(I,airport)) — §2 step 7
    assert combined is not None
    assert isinstance(combined.plan, Prog)
    assert combined.precondition  == Fact("at", ("I", "desk"))
    assert combined.postcondition == Fact("at", ("I", "airport"))
    assert combined.plan.first    == step_walk.plan
    assert combined.plan.second   == step_drive.plan


def test_example_chain_mismatch() -> None:
    # premise (16) requires first.postcondition == second.precondition;
    # mismatched facts must yield None
    a = Canachult(Fact("at", ("I", "desk")),
                  Action("go", ("desk", "car", "walking")),
                  Fact("at", ("I", "car")))
    b = Canachult(Fact("at", ("I", "airport")),   # wrong start — doesn't connect
                  Action("fly", ("airport", "city", "flying")),
                  Fact("at", ("I", "city")))
    assert chain_canachults(a, b) is None


def test_example_immediate_deduction() -> None:
    # §2 (3): forward-chain one step from a ground premise set
    # CAN_WALK_DESK_TO_CAR fires when all four of its premises are known
    premises = [AT_I_DESK, AT_DESK_HOME, AT_CAR_HOME, WALKABLE_HOME]
    results  = deduce_immediate(premises, [CAN_WALK_DESK_TO_CAR])
    assert Fact("can", ("go(desk,car,walking)",)) in results


def test_example_imperative_deduction() -> None:
    # §2 (6): a rule with an Imperative conclusion triggers an action when premises hold
    trigger_rule = Rule(
        premises   = (Fact("can", ("go(desk,car,walking)",)), WANT_AIRPORT),
        conclusion = Imperative(Action("go", ("desk", "car", "walking"))),
    )
    premises = [Fact("can", ("go(desk,car,walking)",)), WANT_AIRPORT]
    results  = deduce_immediate(premises, [trigger_rule])
    imperatives = [r for r in results if isinstance(r, Imperative)]
    assert len(imperatives) == 1
    assert imperatives[0].action.verb == "go"


def test_example_property_list_lookup() -> None:
    # §2 (4): look up premises for want(at(I,airport)) from property lists
    # General "want" rules (premises 15-17) are filed under "want"
    prop_lists: PropertyList = {
        "want": [
            Rule(
                premises   = (Fact("canachult", ("x", "prog_y_z", "w")),),
                conclusion = Imperative(Action("do", ("y",))),  # premise (17) schema
            ),
        ],
        "want(at(I,airport))": [],   # no specific entry yet
    }
    retrieved = assemble_premises(WANT_AIRPORT, prop_lists)
    assert len(retrieved) > 0   # finds the general "want" rules


def test_example_common_sense_criterion() -> None:
    # §1: program has common sense when its deductive output covers expected consequences
    deduced: set[Fact] = {
        Fact("at",  ("I", "home")),          # derived by transitivity
        Fact("can", ("go(desk,car,walking)",)),
        Fact("can", ("go(home,airport,driving)",)),
    }
    expected: set[Fact] = {
        Fact("at",  ("I", "home")),
        Fact("can", ("go(desk,car,walking)",)),
    }
    assert has_common_sense(deduced, expected)


def test_example_advice_taker_step() -> None:
    # §2 (6): one execution cycle — deduces and obeys a walking imperative
    trigger_rule = Rule(
        premises   = (AT_I_DESK, WALKABLE_HOME),
        conclusion = Imperative(Action("go", ("desk", "car", "walking"))),
    )
    state = AdviceTaker(
        main_list       = [AT_I_DESK],
        prop_lists      = {"at": [WALKABLE_HOME]},   # filed under "at" as domain fact
        standing_orders = [trigger_rule],
    )
    actions = advice_taker_step(state)
    assert len(actions) == 1
    assert actions[0].verb == "go"


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: variable unification / substitution — premise (2) specifies modus ponens
#            combined with substitution for variables; modeled here as ground-only
#            matching; a full unifier does not add insight beyond what chain_canachults shows
# uncovered: transitivity as a higher-order fact — premises (7)-(8) treat transitive(at)
#            as a first-class object and derive the ground instance via a meta-rule;
#            faithfully representing this requires polymorphic predicate arguments
# uncovered: observation routine — §2 describes "observations of the main list" put on
#            a separate list; the paper says it is not yet specified in detail
# uncovered: standing orders list contents — paper says "has not been worked out" (§2)
# uncovered: the five-point learning agenda — §1 lists requirements for evolving
#            human-order intelligence; the paper concentrates on point 2 and defers the rest
# uncovered: stimulus-response heuristics — §2 notes that the boundary between
#            conscious and unconscious thought may map to the boundary between
#            heuristics that must be deduced vs. those that are simply obeyed;
#            this is a conjecture, not a formal mechanism
