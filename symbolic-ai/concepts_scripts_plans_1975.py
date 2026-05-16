"""
Schank and Abelson (1975) — "Scripts, Plans, and Knowledge"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# ── Conceptual Dependency primitives ──────────────────────────────────────────
# Paper §II (scripts section): script actions are specified in terms of "primitive ACTs
# of conceptual dependency theory" (Schank, 1973b).

class ACT(Enum):
    PTRANS  = "PTRANS"   # physical transfer of location (person or object moves)
    ATRANS  = "ATRANS"   # abstract transfer of possession / control
    MTRANS  = "MTRANS"   # transfer of mental information
    MBUILD  = "MBUILD"   # mental construction of new information
    ATTEND  = "ATTEND"   # focus a sense organ (eyes, ears, etc.)
    INGEST  = "INGEST"   # taking something inside (eating, drinking)
    EXPEL   = "EXPEL"    # expelling from body
    PROPEL  = "PROPEL"   # apply force to an object
    MOVE    = "MOVE"     # move a body part
    SPEAK   = "SPEAK"    # produce sound / speech
    GRASP   = "GRASP"    # grasp a physical object

@dataclass
class ConceptualAct:
    """
    A primitive action in conceptual dependency (paper §II, §III).
    Each act in a script sequence results in conditions that enable the next act.
    """
    act_type: ACT
    actor:    str
    object:   Optional[str] = None
    to:       Optional[str] = None    # destination or recipient
    from_:    Optional[str] = None    # source

# ── Script structure ───────────────────────────────────────────────────────────

@dataclass
class ScriptScene:
    """
    One scene within a script — a causally-chained sequence of actions.
    Paper §II: each act results in conditions that enable the next to occur.
    """
    name:    str
    actions: list[ConceptualAct] = field(default_factory=list)

@dataclass
class Script:
    """
    A predetermined, stereotyped sequence of actions that defines a well-known
    situation (paper §II: "Scripts").

    Key properties:
    - Made up of slots and requirements about what can fill those slots
    - Handles stylized everyday situations (restaurant, birthday party, etc.)
    - Not subject to much change
    - Does not provide apparatus for handling novel situations (plans do)
    - Objects within a script can be referred to with "the" without introduction
    """
    name:   str
    roles:  list[str]           = field(default_factory=list)    # paper: "players who assume roles"
    reason: str                 = ""                             # paper: goal motivating script entry
    scenes: dict[str, ScriptScene] = field(default_factory=dict) # paper: named scenes (entering, ordering, eating, etc.)
    # paper: a script can have "stock variations" — expected deviations and responses
    variations: dict[str, list[ConceptualAct]] = field(default_factory=dict)

    def add_scene(self, scene: ScriptScene) -> None:
        self.scenes[scene.name] = scene

    def add_variation(self, trigger: str, response: list[ConceptualAct]) -> None:
        """Register a stock variation — e.g., food arrives cold → leave small tip."""
        self.variations[trigger] = response  # paper §II para II: "stock variation"

# ── Restaurant script (paper §II) ─────────────────────────────────────────────

def build_restaurant_script() -> Script:
    """
    Sketch of the restaurant script from the customer's point of view (paper §II).
    Actions use CDT primitive ACTs.
    """
    s = Script(
        name   = "restaurant",
        roles  = ["customer", "waitress", "chef", "cashier"],
        reason = "to get food so as to go up in pleasure and down in hunger",
    )

    scene1 = ScriptScene(name="entering")
    scene1.actions = [
        ConceptualAct(ACT.PTRANS, actor="customer", to="restaurant"),  # PTRANS self into restaurant
        ConceptualAct(ACT.ATTEND, actor="customer", object="empty tables"),  # ATTEND eyes to tables
    ]
    s.add_scene(scene1)

    scene2 = ScriptScene(name="ordering")
    scene2.actions = [
        ConceptualAct(ACT.MTRANS, actor="customer", object="menu_items", to="waitress"),  # order
    ]
    s.add_scene(scene2)

    scene3 = ScriptScene(name="eating")
    scene3.actions = [
        ConceptualAct(ACT.INGEST, actor="customer", object="food"),
    ]
    s.add_scene(scene3)

    scene4 = ScriptScene(name="paying")
    scene4.actions = [
        ConceptualAct(ACT.ATRANS, actor="customer", object="money", to="cashier"),
        ConceptualAct(ACT.PTRANS, actor="customer", to="outside"),
    ]
    s.add_scene(scene4)

    # paper §II para II: stock variation when food arrives wrong
    s.add_variation(
        trigger  = "food_cold",
        response = [ConceptualAct(ACT.ATRANS, actor="customer", object="small_tip", to="waitress")],
    )
    return s

# ── Plans ──────────────────────────────────────────────────────────────────────

@dataclass
class Goal:
    """
    A goal that a plan is constructed to achieve (paper §V: "Plans").
    Plans handle novel situations; scripts handle stylized ones.
    """
    description: str
    satisfied:   bool = False

@dataclass
class PlanStep:
    """
    One step in a plan — an action chosen to advance toward a goal.
    Unlike script actions, plan steps are generated dynamically for novel situations.
    """
    act:          ConceptualAct
    precondition: Optional[str] = None   # condition that must hold before this step
    effect:       Optional[str] = None   # condition produced by this step

@dataclass
class Plan:
    """
    General knowledge about novel situations (paper §V: "Plans").
    Plans are generated when a script does not cover the situation.
    Scripts handle routine; plans handle exceptions and new goals.
    """
    goal:  Goal
    steps: list[PlanStep] = field(default_factory=list)

    def add_step(self, step: PlanStep) -> None:
        self.steps.append(step)

# ── Script/plan interaction ────────────────────────────────────────────────────

class KnowledgeUnderstandingSystem:
    """
    High-level sketch of the SAM-like system described in the paper (§I preface).
    Understanding = fitting new information into a previously organized view of the world.
    Starts 'bottom up' until enough information to make predictions, then 'top down'.
    """
    def __init__(self) -> None:
        self.active_scripts:  list[Script] = []   # paper: can be in more than one script at a time
        self.active_plans:    list[Plan]   = []

    def invoke_script(self, script: Script) -> None:
        """Paper §II: stories invoke scripts; understanding bridges implicit event gaps."""
        self.active_scripts.append(script)

    def invoke_plan(self, plan: Plan) -> None:
        """Paper §V: novel situations trigger plan-based reasoning."""
        self.active_plans.append(plan)

    def is_script_active(self, name: str) -> bool:
        return any(s.name == name for s in self.active_scripts)

    def handle_deviation(self, script_name: str, deviation: str) -> Optional[list[ConceptualAct]]:
        """
        Paper §II para III: when something outside the normal script range occurs,
        the deviation takes over the narrative until resolved; the original script
        remains available for resumption.
        """
        for script in self.active_scripts:
            if script.name == script_name and deviation in script.variations:
                return script.variations[deviation]
        return None   # no registered response — plan-based reasoning would activate

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_restaurant_script_invocation() -> None:
    # illustrates paper's paragraph I — unmodified script execution (§II)
    sys = KnowledgeUnderstandingSystem()
    rs  = build_restaurant_script()
    sys.invoke_script(rs)
    assert sys.is_script_active("restaurant")
    assert "entering" in rs.scenes
    assert "paying" in rs.scenes

def test_example_stock_variation() -> None:
    # illustrates paper's paragraph II — restaurant script with cold food deviation (§II)
    rs = build_restaurant_script()
    response = rs.variations.get("food_cold")
    assert response is not None
    assert response[0].object == "small_tip"

def test_example_script_deviation_plaster() -> None:
    # illustrates paper's paragraph III — plaster falls from ceiling; script suspended (§II)
    sys  = KnowledgeUnderstandingSystem()
    party = Script(name="birthday_party", roles=["guest", "host"])
    sys.invoke_script(party)
    # deviation has no registered variation → returns None → plan-based reasoning
    response = sys.handle_deviation("birthday_party", "plaster_falls")
    assert response is None

def test_example_inadmissible_script_mixing() -> None:
    # illustrates paper's paragraph IV — absurdity when actions from one script
    # are arbitrarily inserted into another (§II): scripts are in inadmissible competition
    rs    = build_restaurant_script()
    party = Script(name="birthday_party", roles=["guest", "host"])
    # Both scripts have a "tip" concept, but party has no tip variation — mixing them is absurd
    assert "food_cold" not in party.variations

def test_example_plan_for_novel_situation() -> None:
    # illustrates §V — plans handle goals that scripts do not cover
    goal = Goal(description="obtain a book from the library")
    plan = Plan(goal=goal)
    plan.add_step(PlanStep(
        act          = ConceptualAct(ACT.PTRANS, actor="agent", to="library"),
        precondition = "library is open",
        effect       = "agent is at library",
    ))
    plan.add_step(PlanStep(
        act          = ConceptualAct(ACT.ATRANS, actor="agent", object="book", to="agent"),
        precondition = "agent is at library",
        effect       = "agent has book",
    ))
    assert len(plan.steps) == 2

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: MARGIE system integration — mentioned as the working understander target; separate system
# uncovered: belief systems — Abelson's prior work referenced but not detailed here
# uncovered: causal chain representation of paragraphs — earlier Schank (1975b) work; not fully laid out in this paper
# uncovered: vignettes — Abelson's small sub-scripts (e.g., "falling plaster" vignette); briefly mentioned §II
# uncovered: SAM program details — parsing and inference engine; engineering not the paper's main contribution
