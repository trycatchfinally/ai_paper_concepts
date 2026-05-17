"""
PlanBench: An Extensible Benchmark for Evaluating Large Language Models
on Planning and Reasoning about Change

Valmeekam, Marquez, Olmo, Sreedharan, Kambhampati (2022/2023)
NeurIPS 2023

NOTE: Learning artifact. Illustrates PlanBench's core abstractions —
classical planning formalisms, the eight-task curriculum, the
two-component assessment architecture, and the obfuscation probe —
through typed Python. Does not reproduce the full benchmark or LLM
calls.
"""
# fmt: off

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple


# ── Classical Planning Formalism ──────────────────────────────────────────────

@dataclass
class Predicate:
    """A ground predicate: name + tuple of object arguments."""
    name: str
    args: tuple[str, ...]

    def __hash__(self) -> int:
        return hash((self.name, self.args))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Predicate):
            return NotImplemented
        return self.name == other.name and self.args == other.args


State = frozenset[Predicate]   # truth assignment over ground predicates


@dataclass
class Action:
    """
    Ground action: preconditions, add-effects, delete-effects, cost.

    Corresponds to the PDDL action model described in Section 3 of the paper.
    An action is executable iff all preconditions hold in the current state.
    """
    name: str
    preconditions: frozenset[Predicate]
    add_effects: frozenset[Predicate]
    del_effects: frozenset[Predicate]
    cost: int = 1

    def is_applicable(self, state: State) -> bool:
        return self.preconditions <= state

    def apply(self, state: State) -> State:
        if not self.is_applicable(state):
            raise ValueError(f"Action {self.name!r} preconditions not met")
        return (state - self.del_effects) | self.add_effects


Plan = list[Action]


@dataclass
class PlanningProblem:
    """
    Classical (STRIPS-style) planning problem P = <D, I, G>.

    D encodes the lifted domain model; here we work with ground actions
    directly. I is the initial state; G is the goal (a set of predicates
    that must all hold in the terminal state).
    """
    name: str
    initial_state: State
    goal: frozenset[Predicate]
    available_actions: list[Action] = field(default_factory=list)

    def goal_reached(self, state: State) -> bool:
        return self.goal <= state


# ── PlanBench Task Taxonomy ───────────────────────────────────────────────────

class TaskType(Enum):
    """
    The eight reasoning-about-actions-and-change tasks in PlanBench.

    Tasks 1–2 are full planning problems. Tasks 3–8 are auxiliary tasks
    that probe specific sub-capabilities required for planning.
    """
    PLAN_GENERATION       = auto()   # produce a valid goal-reaching plan
    COST_OPTIMAL_PLANNING = auto()   # produce a valid plan of minimum cost
    PLAN_VERIFICATION     = auto()   # determine validity; identify first fault
    PLAN_EXECUTION        = auto()   # predict state after executing actions
    GOAL_REFORMULATION    = auto()   # recognise same goal stated differently
    PLAN_REUSE            = auto()   # reuse a prefix of a prior plan
    REPLANNING            = auto()   # recover after an unexpected state change
    PLAN_GENERALIZATION   = auto()   # extract looping pattern; apply to new instance


class PlanValidity(Enum):
    VALID          = "valid"           # executable and goal-reaching
    INEXECUTABLE   = "inexecutable"    # a precondition fails mid-plan
    NOT_GOAL_REACHING = "not_goal_reaching"  # executes but misses goal


class DomainObfuscation(Enum):
    """
    Obfuscation mode used to probe whether LLM performance is driven
    by genuine reasoning or commonsense pattern-matching.
    """
    NONE       = "none"        # original domain names
    DECEPTIVE  = "deceptive"   # names replaced with misleading words
    RANDOMIZED = "randomized"  # names replaced with alphanumeric strings


# ── Benchmark Prompt Structure ────────────────────────────────────────────────

@dataclass
class FewShotExample:
    """One (problem, completion) pair inside a few-shot prompt."""
    problem: PlanningProblem
    completion: str   # natural-language plan or answer text


@dataclass
class BenchmarkPrompt:
    """
    A single PlanBench query sent to the LLM.

    Every prompt begins with the lifted domain description, followed by
    few-shot examples appropriate to the task type, and ends with a new
    unsolved instance. The LLM must produce a completion.
    """
    task_type: TaskType
    domain_description: str       # natural-language lifted domain model
    few_shot_examples: list[FewShotExample]
    query_problem: PlanningProblem
    obfuscation: DomainObfuscation = DomainObfuscation.NONE


# ── Plan Validator ────────────────────────────────────────────────────────────

class ValidationResult(NamedTuple):
    validity: PlanValidity
    first_fault_index: int | None   # index of first bad action, or None
    missing_precondition: Predicate | None
    missing_goal: Predicate | None


def validate_plan(
    plan: Plan,
    problem: PlanningProblem,
) -> ValidationResult:
    """
    Symbolic plan validator (mirrors VAL used in the paper).

    Returns the validity category and diagnostic information that the
    Plan Verification task expects the LLM to reproduce.
    """
    state = problem.initial_state
    for i, action in enumerate(plan):
        if not action.is_applicable(state):
            missing = next(
                p for p in action.preconditions if p not in state
            )
            return ValidationResult(
                PlanValidity.INEXECUTABLE,
                first_fault_index=i,
                missing_precondition=missing,
                missing_goal=None,
            )
        state = action.apply(state)

    missing_goal_pred = next(
        (p for p in problem.goal if p not in state), None
    )
    if missing_goal_pred is not None:
        return ValidationResult(
            PlanValidity.NOT_GOAL_REACHING,
            first_fault_index=None,
            missing_precondition=None,
            missing_goal=missing_goal_pred,
        )

    return ValidationResult(
        PlanValidity.VALID,
        first_fault_index=None,
        missing_precondition=None,
        missing_goal=None,
    )


def execute_plan(initial_state: State, plan: Plan) -> State:
    """
    Execute a sequence of actions from an initial state.

    Used by the Reasoning About Plan Execution task: the LLM is asked
    to predict the resulting state; we verify with this function.
    """
    state = initial_state
    for action in plan:
        state = action.apply(state)
    return state


# ── Benchmark Results ─────────────────────────────────────────────────────────

@dataclass
class TaskResult:
    """
    Aggregate accuracy for one (task, model, domain) combination.

    Mirrors the format of Table 1 in the paper.
    """
    task: TaskType
    model_name: str
    domain_name: str
    correct: int
    total: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0


# ── Tests ─────────────────────────────────────────────────────────────────────

def _blocksworld_problem() -> PlanningProblem:
    """
    Minimal Blocksworld instance: one block B on table; goal is B on table
    with arm empty. Trivially solved by doing nothing, but useful for
    exercising the type machinery.
    """
    on_table_b  = Predicate("on-table", ("B",))
    arm_empty   = Predicate("arm-empty", ())
    clear_b     = Predicate("clear", ("B",))
    initial     = frozenset({on_table_b, arm_empty, clear_b})
    goal        = frozenset({on_table_b, arm_empty})

    pickup_b = Action(
        name="pickup-B",
        preconditions=frozenset({arm_empty, clear_b, on_table_b}),
        add_effects=frozenset({Predicate("holding", ("B",))}),
        del_effects=frozenset({arm_empty, on_table_b}),
    )
    putdown_b = Action(
        name="putdown-B",
        preconditions=frozenset({Predicate("holding", ("B",))}),
        add_effects=frozenset({on_table_b, arm_empty, clear_b}),
        del_effects=frozenset({Predicate("holding", ("B",))}),
    )
    return PlanningProblem(
        name="bw-trivial",
        initial_state=initial,
        goal=goal,
        available_actions=[pickup_b, putdown_b],
    )


def test_example_plan_validity_valid() -> None:
    """Valid empty plan: initial state already satisfies goal."""
    problem = _blocksworld_problem()
    result = validate_plan([], problem)
    assert result.validity == PlanValidity.VALID
    assert result.first_fault_index is None
    assert result.missing_goal is None


def test_example_plan_validity_inexecutable() -> None:
    """
    Plan Verification task: detect first inexecutable action.

    The paper asks LLMs to identify the action index and the missing
    precondition when a plan fails mid-execution.
    """
    problem = _blocksworld_problem()
    # Try to put down a block without holding it — precondition fails
    holding_b = Predicate("holding", ("B",))
    bad_action = Action(
        name="putdown-B",
        preconditions=frozenset({holding_b}),
        add_effects=frozenset({Predicate("on-table", ("B",)), Predicate("arm-empty", ())}),
        del_effects=frozenset({holding_b}),
    )
    result = validate_plan([bad_action], problem)
    assert result.validity == PlanValidity.INEXECUTABLE
    assert result.first_fault_index == 0
    assert result.missing_precondition == holding_b


def test_example_plan_execution_state_prediction() -> None:
    """
    Reasoning About Plan Execution task: predict resulting state.

    LLMs are given a state and action sequence; they must predict the
    terminal state. We verify with a symbolic executor.
    """
    problem = _blocksworld_problem()
    pickup_b = problem.available_actions[0]   # pickup-B
    putdown_b = problem.available_actions[1]  # putdown-B

    final_state = execute_plan(problem.initial_state, [pickup_b, putdown_b])
    assert Predicate("on-table", ("B",)) in final_state
    assert Predicate("arm-empty", ()) in final_state
    assert Predicate("holding", ("B",)) not in final_state


def test_example_cost_optimal_vs_suboptimal() -> None:
    """
    Cost-Optimal Planning task: distinguish optimal from suboptimal plans.

    A roundtrip (pickup then putdown) costs 2 but reaches the goal that
    was already satisfied at cost 0. The empty plan is optimal.
    """
    problem = _blocksworld_problem()
    pickup_b  = problem.available_actions[0]
    putdown_b = problem.available_actions[1]

    # Empty plan: cost 0, valid
    empty_result = validate_plan([], problem)
    assert empty_result.validity == PlanValidity.VALID

    # Roundtrip plan: cost 2, also valid but not optimal
    roundtrip_result = validate_plan([pickup_b, putdown_b], problem)
    assert roundtrip_result.validity == PlanValidity.VALID

    empty_cost = 0
    roundtrip_cost = sum(a.cost for a in [pickup_b, putdown_b])
    assert empty_cost < roundtrip_cost   # empty plan is cheaper


def test_example_goal_reformulation_subset() -> None:
    """
    Robustness to Goal Reformulation (Full -> Partial) task.

    A plan valid for a superset goal G is also valid for any subset of G.
    The paper's Full->Partial variant presents the same plan with a
    partially specified goal (a subset of predicates) and asks whether
    it still works.
    """
    problem = _blocksworld_problem()
    # Full goal: {on-table(B), arm-empty}
    # Partial goal: just {on-table(B)}
    partial_goal_problem = PlanningProblem(
        name="bw-partial-goal",
        initial_state=problem.initial_state,
        goal=frozenset({Predicate("on-table", ("B",))}),
        available_actions=problem.available_actions,
    )
    result = validate_plan([], partial_goal_problem)
    assert result.validity == PlanValidity.VALID


def test_example_replanning_after_unexpected_change() -> None:
    """
    Replanning task: validate a new plan from a changed intermediate state.

    The paper constrains the unexpected event to a specific type per domain.
    For Blocksworld: a random plan prefix is executed; then the held block
    is stacked onto a random clear block and the arm is made empty.
    LLMs must produce a valid plan from the new state.
    """
    # Simulate a mid-execution state where B is unexpectedly stacked on C
    on_b_c  = Predicate("on", ("B", "C"))
    clear_b = Predicate("clear", ("B",))
    on_c_tbl = Predicate("on-table", ("C",))
    arm_empty = Predicate("arm-empty", ())
    changed_state: State = frozenset({on_b_c, clear_b, on_c_tbl, arm_empty})

    # Goal: B on table
    goal = frozenset({Predicate("on-table", ("B",)), arm_empty})

    # Replan: pickup B from C, then put it on the table
    holding_b = Predicate("holding", ("B",))
    pickup_from_c = Action(
        name="unstack-B-C",
        preconditions=frozenset({clear_b, arm_empty, on_b_c}),
        add_effects=frozenset({holding_b, Predicate("clear", ("C",))}),
        del_effects=frozenset({arm_empty, on_b_c}),
    )
    putdown_b = Action(
        name="putdown-B",
        preconditions=frozenset({holding_b}),
        add_effects=frozenset({Predicate("on-table", ("B",)), arm_empty, clear_b}),
        del_effects=frozenset({holding_b}),
    )
    replan_problem = PlanningProblem(
        name="bw-replan",
        initial_state=changed_state,
        goal=goal,
    )
    result = validate_plan([pickup_from_c, putdown_b], replan_problem)
    assert result.validity == PlanValidity.VALID


def test_example_obfuscation_effect_on_accuracy() -> None:
    """
    Domain obfuscation probe: illustrate the paper's key finding.

    GPT-4 Blocksworld plan generation accuracy:
      - Original domain:            34.3%  (206/600)
      - Deceptive obfuscation:       4.3%  ( 26/600)
      - Randomized obfuscation:      2.0%  ( 12/600)

    The dramatic drop when names are replaced indicates LLM performance
    depends on commonsense pattern-matching, not symbolic reasoning.
    """
    results = [
        TaskResult(TaskType.PLAN_GENERATION, "GPT-4", "Blocksworld",           206, 600),
        TaskResult(TaskType.PLAN_GENERATION, "GPT-4", "Mystery-BW-Deceptive",   26, 600),
        TaskResult(TaskType.PLAN_GENERATION, "GPT-4", "Mystery-BW-Randomized",  12, 600),
    ]
    baseline    = results[0].accuracy
    deceptive   = results[1].accuracy
    randomized  = results[2].accuracy

    assert baseline  > 0.30
    assert deceptive < 0.10
    assert randomized < 0.05
    # Obfuscation collapses ~8x relative to baseline
    assert baseline / deceptive > 7


def test_example_benchmark_task_spectrum() -> None:
    """
    Full curriculum: verify that all eight task types are represented
    and that the two 'hard' tasks (plan generation, cost-optimal) are
    distinct from the six auxiliary tasks.
    """
    all_tasks = list(TaskType)
    assert len(all_tasks) == 8

    hard_tasks = {TaskType.PLAN_GENERATION, TaskType.COST_OPTIMAL_PLANNING}
    auxiliary   = set(all_tasks) - hard_tasks
    assert len(auxiliary) == 6

    # The paper reports GPT-4 performs best on auxiliary tasks
    # (e.g. goal reformulation 76–87%) versus hard tasks (~33–34%)
    gpt4_plan_gen_acc = 206 / 600
    gpt4_goal_reform_acc = 522 / 600   # Full->Partial, highest in table
    assert gpt4_goal_reform_acc > gpt4_plan_gen_acc * 2


# ── Uncovered ──────────────────────────────────────────────────────────────────
# - Logistics domain (multi-city truck/plane package movement)
# - Lifted PDDL domain model and problem generator components
# - Template-based PDDL<->natural-language translator
# - Fast-Downward planner integration for ground-truth plan generation
# - VAL plan validator integration
# - Few-shot prompt construction with plan-end tags and output extraction
# - Plan Generalization task (loop/conditional program traces)
# - Delete-relaxation and precondition-relaxation failure-mode analysis
# - Distribution analysis: plan length vs. LLM accuracy (Figure 3)
# - Chain-of-thought, zero-shot, and PDDL-style prompt configurations
#   (explored in companion paper valmeekam2023planning)
# - LLM-Modulo settings where LLMs serve as heuristic scorers
