"""
Levy and Karpas (2022) — "Understanding Natural Language in Context"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

# ── World model and knowledge base (§Methods) ────────────────────────────────
# The paper assumes a cognitive robot that already has a knowledge-based model
# of the world.  This model is expressed in PDDL (Planning Domain Definition
# Language).  The domain is fixed; the problem file varies per task.

@dataclass
class PDDLObject:
    name: str           # unique id of an object in the scene
    obj_type: str       # type from the domain type hierarchy (e.g. "apple")

@dataclass
class Predicate:
    name: str
    args: list[str]     # ordered list of object names

    def __str__(self) -> str:
        return f"({self.name} {' '.join(self.args)})"

@dataclass
class PDDLAction:
    """An action in the PDDL domain (preconditions and effects)."""
    name: str
    parameters: list[str]         # typed parameter list
    preconditions: list[Predicate]
    add_effects: list[Predicate]  # predicates made True
    del_effects: list[Predicate]  # predicates made False

@dataclass
class PDDLDomain:
    """Fixed domain: action schemas, types, predicates (§Methods)."""
    actions: dict[str, PDDLAction]   # name → action schema
    object_types: list[str]          # type hierarchy (flattened for simplicity)
    predicate_names: list[str]       # all predicate names in the domain

@dataclass
class PDDLProblem:
    """
    Per-task PDDL problem file (§Methods).
    Unlike the domain, this varies with each household task:
      - the current scene (objects + their predicates)
      - the goal predicates we want to achieve
    """
    objects: list[PDDLObject]
    initial_state: list[Predicate]   # predicates true at start
    goal: list[Predicate]            # predicates that must be true at end

# ── Language directive types (§Methods) ──────────────────────────────────────
# The paper distinguishes three directive types the robot can receive.

class DirectiveType:
    HIGH_LEVEL  = "high_level"   # e.g. "put a slice of tomato in the fridge"
    STEP_BY_STEP = "step_by_step" # e.g. "go to the kitchen, pick up the knife…"
    WITH_RELATIONS = "with_relations"  # high-level + spatial object relations

@dataclass
class Directive:
    text: str
    directive_type: str     # one of DirectiveType constants

# ── Model inputs (§Methods) ───────────────────────────────────────────────────
# The paper's main finding: adding *Relations* (spatial context from the scene)
# to the language model input significantly improves translation accuracy.

@dataclass
class SceneRelations:
    """
    Spatial relations between objects — the 'context' of the paper's title.
    Example: ("apple", "on", "dining table").
    The paper shows that including this world context is critical: without it,
    the language model cannot resolve ambiguous references like "the table" when
    multiple tables are present (§Methods, §Results).
    """
    relations: list[tuple[str, str, str]]  # (subject, relation, object)

    def as_text(self) -> str:
        """Serialise relations into a text string for language-model input."""
        return "; ".join(f"{s} {r} {o}" for s, r, o in self.relations)

@dataclass
class ModelInput:
    """
    Full input to the translation model (§Methods).
    task:      high-level natural language directive
    relations: spatial scene context (the key experimental variable)
    """
    task: Directive
    relations: SceneRelations | None   # None → ablation without context

# ── Model outputs (§Methods, §Methods subsection Language-PDDL translation) ──
# The model produces two outputs from the same input, fed into two channels.

@dataclass
class GoalPredicates:
    """
    Desired final world state — the 'what' of the task (§Methods).
    Example for "put a slice of tomato in the fridge":
        [sliced(tomato), inFridge(tomato)]
    """
    predicates: list[Predicate]

@dataclass
class PlanTemplate:
    """
    Sequence of (action_type, parameter_types) — the 'how' of the task.
    Plan templates are *not* object-specific; they cannot be directly executed.
    The planner instantiates them with the actual unique object ids (§Methods).
    Example: [("GotoLocation", ["table"]), ("PickupObject", ["apple", "table"])]
    """
    steps: list[tuple[str, list[str]]]  # (action_name, [arg_types])

# ── PDDL plan constraints derived from a template (§Methods) ─────────────────
# The paper's core mechanism: convert a PlanTemplate into PDDL predicates that
# constrain the planner's search space, dramatically reducing plan time.

@dataclass
class LengthConstraint:
    """
    Force a plan of exactly T steps using step-counter predicates.
    Adds (next s_i s_{i+1}) for 0 ≤ i < T and goal (current_step s_T).
    (§Methods, bullet 1)
    """
    length: int                # T — number of steps

    def initial_predicates(self) -> list[Predicate]:
        preds: list[Predicate] = [Predicate("current_step", ["s0"])]
        for i in range(self.length):
            preds.append(Predicate("next", [f"s{i}", f"s{i+1}"]))
        return preds

    def goal_predicate(self) -> Predicate:
        return Predicate("current_step", [f"s{self.length}"])

@dataclass
class ActionAllowanceConstraint:
    """
    Restrict which action type is allowed at step i.
    (allowed_action s_i) predicate, §Methods bullet 2.
    """
    step: int
    action_name: str

    def predicate(self) -> Predicate:
        return Predicate(f"allowed_{self.action_name}", [f"s{self.step}"])

@dataclass
class ObjectAllowanceConstraint:
    """
    Restrict which object type may appear at argument position j of step i.
    (allowed_obj_j obj_type s_i) predicate, §Methods bullet 3.
    """
    step: int
    arg_position: int       # j — 1-indexed position in the action's parameter list
    obj_type: str

    def predicate(self) -> Predicate:
        return Predicate(
            f"allowed_arg{self.arg_position}",
            [self.obj_type, f"s{self.step}"],
        )

@dataclass
class PDDLConstraints:
    """All constraints derived from a single PlanTemplate (§Methods)."""
    length: LengthConstraint
    action_allowances: list[ActionAllowanceConstraint]
    object_allowances: list[ObjectAllowanceConstraint]

def template_to_constraints(template: PlanTemplate) -> PDDLConstraints:
    """
    Convert a predicted PlanTemplate into PDDL constraint predicates.
    This is the linchpin of the paper's method: the LLM-predicted template
    prunes the planner's search space from exponential to near-linear in T.
    """
    T = len(template.steps)
    action_cs: list[ActionAllowanceConstraint] = []
    object_cs: list[ObjectAllowanceConstraint] = []
    for step_idx, (action_name, arg_types) in enumerate(template.steps):
        action_cs.append(ActionAllowanceConstraint(step_idx, action_name))
        for arg_pos, arg_type in enumerate(arg_types, start=1):
            object_cs.append(ObjectAllowanceConstraint(step_idx, arg_pos, arg_type))
    return PDDLConstraints(
        length=LengthConstraint(T),
        action_allowances=action_cs,
        object_allowances=object_cs,
    )

# ── Full pipeline (§Methods, Figure 2) ───────────────────────────────────────
# The two-stage architecture: (1) LLM translates NL → goal + template;
# (2) PDDL planner searches for a valid plan under template constraints.

@dataclass
class NLToPDDLPipeline:
    """
    End-to-end pipeline (§Methods).
    Stage 1: T5 (or GPT-2) translates a ModelInput into GoalPredicates and a
             PlanTemplate.
    Stage 2: PDDL planner validates the template; if no valid plan exists,
             the model generates another template and retries (up to B times).
    """
    max_retries: int = 5       # paper: constant B (§Methods)

    def translate(self, model_input: ModelInput) -> tuple[GoalPredicates, PlanTemplate]:
        """Stage 1: LLM translation — returns goal predicates + plan template."""
        raise NotImplementedError

    def plan(
        self,
        domain: PDDLDomain,
        problem: PDDLProblem,
        constraints: PDDLConstraints,
    ) -> list[PDDLAction] | None:
        """Stage 2: call the PDDL planner with injected constraints."""
        raise NotImplementedError

    def run(
        self,
        model_input: ModelInput,
        domain: PDDLDomain,
        scene_objects: list[PDDLObject],
        scene_state: list[Predicate],
    ) -> list[PDDLAction] | None:
        """
        Full pipeline with retry loop (§Methods).
        Returns a grounded plan (sequence of actions with specific object ids)
        or None if no valid plan is found within max_retries attempts.
        """
        for _ in range(self.max_retries):
            goals, template = self.translate(model_input)
            constraints = template_to_constraints(template)
            problem = PDDLProblem(scene_objects, scene_state, goals.predicates)
            plan = self.plan(domain, problem, constraints)
            if plan is not None:
                return plan
        return None

# ── ALFRED dataset structure (§Introduction, §Related work) ──────────────────
# ALFRED (Action Learning from Realistic Environments and Directives) is the
# evaluation benchmark — built on the AI2-Thor simulator.

@dataclass
class ALFREDSample:
    """
    One ALFRED training/evaluation sample (§Introduction).
    The paper uses only the textual part (task description + scene relations).
    """
    task: str                       # high-level task directive
    step_by_step: list[str]         # paper uses only the high-level form
    scene_objects: list[PDDLObject]
    scene_relations: SceneRelations
    ground_truth_plan: list[str]    # reference action sequence

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_length_constraint_predicates() -> None:
    # A plan of length 2 should produce s0→s1→s2 step chain.
    lc = LengthConstraint(2)
    init = lc.initial_predicates()
    # expect: current_step(s0), next(s0,s1), next(s1,s2)
    assert len(init) == 3
    assert init[0] == Predicate("current_step", ["s0"])
    assert init[1] == Predicate("next", ["s0", "s1"])
    goal = lc.goal_predicate()
    assert goal == Predicate("current_step", ["s2"])

def test_example_template_to_constraints() -> None:
    # "go to table, pick up apple from table" — template with 2 steps
    template = PlanTemplate(steps=[
        ("goto",   ["table"]),
        ("pickup", ["apple", "table"]),
    ])
    cs = template_to_constraints(template)
    assert cs.length.length == 2
    assert cs.action_allowances[0].action_name == "goto"
    assert cs.action_allowances[1].action_name == "pickup"
    # object allowances: step 0 has 1 arg; step 1 has 2 args
    assert len(cs.object_allowances) == 3

def test_example_scene_relations_as_text() -> None:
    # Relations serialised for LLM input (§Methods)
    rels = SceneRelations([("apple", "on", "table"), ("knife", "near", "sink")])
    text = rels.as_text()
    assert "apple on table" in text
    assert "knife near sink" in text

def test_example_model_input_with_and_without_context() -> None:
    # Key ablation: paper shows that including relations (context) is critical
    directive = Directive("put a slice of tomato in the fridge", DirectiveType.HIGH_LEVEL)
    rels = SceneRelations([("tomato", "on", "counter"), ("fridge", "near", "wall")])

    with_context    = ModelInput(directive, rels)
    without_context = ModelInput(directive, None)

    assert with_context.relations is not None
    assert without_context.relations is None

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: T5 and GPT-2 fine-tuning details — hyperparameters, training setup;
#   these are empirical implementation choices, not structural contributions.
# uncovered: PDDL planner internals (Fast Downward, etc.) — standard planning
#   algorithms; the paper treats the planner as a black-box oracle.
# uncovered: ALFRED evaluation metrics (action sequence accuracy) — statistical
#   comparison tables; no structural concept to model.
# uncovered: irreversible world states in AI2-Thor — a simulator property
#   noted in the introduction; not formalised in the paper's method.
