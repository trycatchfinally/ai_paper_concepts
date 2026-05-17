"""
Laird (2022) — "Introduction to the Soar Cognitive Architecture"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── Memory Architecture: Three Long-Term Stores ───────────────────────────────
# §1: "long-term symbolic knowledge is stored in three memories."
# PROCEDURAL: rules (if-then productions); drives all operator propose/select/apply.
# SEMANTIC:   facts about the world and self; retrieved by deliberate cue.
# EPISODIC:   memories of the agent's own past experiences; retrieved by cue.
# Working memory holds the agent's current situational awareness — goals,
# perceptual input, intermediate reasoning, and module buffers.

class LTMKind(str, Enum):
    PROCEDURAL = "procedural"   # rules — how-to knowledge; drives behavior
    SEMANTIC   = "semantic"     # facts — world/agent knowledge; accessed by cue
    EPISODIC   = "episodic"     # experiences — what happened; accessed by cue


@dataclass
class SymbolicGraph:
    """
    Graph-structured representation used by semantic and episodic memories (§6).
    Same symbolic format as working memory — attribute-value edges on nodes.
    Differs from procedural memory (rules) in how knowledge is accessed.
    """
    root_id:    str
    edges:      dict[str, str] = field(default_factory=dict)  # attr → value

@dataclass
class WorkingMemory:
    """
    Short-term global state: goals, perceptual input, intermediate reasoning,
    and module buffers (§1). The decision cycle tests rules against WM.
    Organized into states; each state can spawn a substate via impasse (§3).
    """
    elements: list[dict[str, Any]] = field(default_factory=list)

    def add(self, elem: dict[str, Any]) -> None:
        """Productions can ADD to working memory; elaborations also retract (§2.2)."""
        self.elements.append(elem)

    def match(self, pattern: dict[str, Any]) -> list[dict[str, Any]]:
        """Return WM elements satisfying all pattern attribute-value pairs."""
        return [e for e in self.elements if all(e.get(k) == v for k, v in pattern.items())]


# ── Operator-Centric Processing ───────────────────────────────────────────────
# §2: "Soar organizes knowledge about conditional action and reasoning into
# operators."
# Rules are NOT alternative actions — they are units of context-dependent
# knowledge that contribute to operator proposal, evaluation, and application.
# Three separate rule sets fire in parallel for each function:
#   1. Operator proposal rules  — create acceptable preferences
#   2. Operator evaluation rules — create evaluative preferences (best/worst/etc.)
#   3. Operator application rules — execute the selected operator

class PreferenceKind(str, Enum):
    ACCEPTABLE  = "acceptable"   # operator is a candidate for selection
    BEST        = "best"         # preferred over all others in set
    WORST       = "worst"        # least preferred
    INDIFFERENT = "indifferent"  # equally good as others marked indifferent
    REJECT      = "reject"       # must not be selected
    NUMERIC     = "numeric"      # Q-value for RL (§5)

@dataclass
class Preference:
    """
    Data structure created by evaluation rules and placed into preference memory
    (§2 and §2.2.3). The fixed decision procedure reads preference memory, not
    individual rules — this is the separation between knowledge and control.
    """
    operator_id: str
    kind:        PreferenceKind
    value:       float = 0.0   # used for numeric/RL preferences

@dataclass
class Operator:
    """
    Named action or reasoning step (§2). Operators are first-class WM structures:
    they can be abstract (requiring substates for decomposition) or primitive
    (applied directly by application rules in one cycle).
    """
    identifier: str
    name:       str
    params:     dict[str, str] = field(default_factory=dict)


# ── Decision Procedure ────────────────────────────────────────────────────────
# §2.3: "a fixed decision procedure processes the contents of preference memory
# to choose the current operator."
# If preferences are insufficient or in conflict → impasse → substate (§3).

def fixed_decision_procedure(preferences: list[Preference]) -> str | None:
    """
    Architecture-level operator selection (§2.3 — Operator Selection Phase).
    Returns selected operator_id or None (triggering an impasse).
    The procedure is FIXED — no user control; prevents infinite meta-regress.
    """
    acceptable = {p.operator_id for p in preferences if p.kind == PreferenceKind.ACCEPTABLE}
    rejected   = {p.operator_id for p in preferences if p.kind == PreferenceKind.REJECT}
    best       = {p.operator_id for p in preferences if p.kind == PreferenceKind.BEST}

    candidates = acceptable - rejected
    if not candidates:
        return None   # state no-change impasse — no operators proposed
    if best & candidates:
        candidates = best & candidates
    if len(candidates) == 1:
        return next(iter(candidates))
    return None       # tie or conflict impasse — multiple equally preferred


# ── Impasses and Substates ────────────────────────────────────────────────────
# §3: "Soar embraces a philosophy that additional relevant knowledge can be
# obtained through additional deliberate reasoning."
# Three impasse types in modern Soar (§3):
#   1. State no-change  — no operators proposed (old: no-change)
#   2. Operator tie/conflict — preferences insufficient to select (old: tie/conflict)
#   3. Operator no-change   — same operator stays selected (old: no-change on op)
# On impasse: substate created in working memory, linked to superstate.
# Substate terminates when impasse resolves (new decision possible in superstate).

class ImpasKind(str, Enum):
    STATE_NO_CHANGE    = "state-no-change"     # no operators proposed
    OPERATOR_TIE       = "operator-tie"         # tie preferences
    OPERATOR_CONFLICT  = "operator-conflict"    # conflicting preferences
    OPERATOR_NO_CHANGE = "operator-no-change"   # operator selected but not applied

@dataclass
class State:
    """
    A working-memory context that localizes reasoning (§3).
    The topstate is the initial state; substates are created on impasse.
    Substates have their own preference memory but share superstate visibility.
    """
    identifier:  str
    superstate:  State | None = None   # None for topstate; set for substates
    impasse:     ImpasKind | None = None
    local_wm:    WorkingMemory = field(default_factory=WorkingMemory)

    def is_substate(self) -> bool:
        return self.superstate is not None

def create_substate(
    superstate:   State,
    impasse_kind: ImpasKind,
    new_id:       str,
) -> State:
    """
    Architecture-level response to impasse: create a new state (§3).
    Substate inherits visibility of superstate via the superstate link.
    'Going meta' — Soar's uniform mechanism for deliberation and meta-reasoning.
    """
    return State(
        identifier=new_id,
        superstate=superstate,
        impasse=impasse_kind,
    )


# ── Chunking: Converting Deliberation into Rules ──────────────────────────────
# §4: "chunking compiles the processing in a substate into rules that create
# the substate results, eliminating future impasses and substate processing."
# Chunking is automatic and always on (when enabled).
# Back-traces through the rule instantiation history to find which superstate
# WM elements were necessary for creating the substate result.
# EBBS (explanation-based behavior summarization) is the current reimplementation
# that ensures correctness and generality (§4, Assanie 2022).
# What can chunking learn? (§4):
#   - Elaboration rules (monotonic entailments)
#   - Operator proposal rules (from state no-change impasses)
#   - Operator evaluation rules (from tie/conflict impasses; may become RL rules)
#   - Operator application rules (from operator no-change impasses)

@dataclass
class Chunk:
    """
    A production learned by chunking a resolved substate (§4).
    Conditions = superstate WM elements that had to exist for the result.
    Actions = the result structures the substate created in the superstate.
    Future encounters with the same conditions skip the substate entirely.
    """
    name:       str
    conditions: list[dict[str, Any]]  # summary of necessary superstate context
    actions:    list[dict[str, Any]]  # what the substate produced in the superstate
    # paper: chunks are as general as possible without being over-general (EBBS)


# ── Reinforcement Learning in Soar ───────────────────────────────────────────
# §5: RL rules are operator evaluation rules that create numeric preferences.
# Q-value (numeric preference value) updated after each operator application:
#   Q(s,a) ← Q(s,a) + α(r + γ·max_a' Q(s',a') − Q(s,a))   (Q-learning)
# RL applies in EVERY active substate independently → hierarchical RL.
# RL interacts only when non-RL preferences are insufficient (§5) — safe fallback.

@dataclass
class RLRule:
    """
    An operator evaluation rule with a learnable numeric preference (§5).
    The rule's conditions define the state-operator feature space;
    the value is the Q-value tuned by reward signal.
    Can be initialized by chunking from planning in a substate (§5).
    """
    name:       str
    conditions: list[dict[str, Any]]
    operator_id: str
    q_value:    float = 0.0   # expected future reward

def rl_update(rule: RLRule, reward: float, next_q: float,
              alpha: float = 0.1, gamma: float = 0.9) -> RLRule:
    """
    TD learning update for a RL rule after the operator is applied (§5).
    Returns a new RLRule with updated Q-value.
    """
    delta = alpha * (reward + gamma * next_q - rule.q_value)
    return RLRule(
        name=rule.name,
        conditions=rule.conditions,
        operator_id=rule.operator_id,
        q_value=rule.q_value + delta,
    )


# ── Semantic and Episodic Memory ──────────────────────────────────────────────
# §6: Semantic memory — "facts that an agent 'knows' about itself and the world."
#     Accessed by deliberate cue → activation search → retrieved into SM buffer.
#     Base-level activation (recency/frequency) + spreading activation (WM context).
# §7: Episodic memory — "what [the agent] 'remembers' about its experiences."
#     Automatic storage: episodic memory records WM snapshots continuously.
#     Retrieved by recency/content cue → most recent matching episode retrieved.

@dataclass
class EpisodicMemory:
    """
    Automatic recorder of agent experience (§7).
    Stores WM snapshots indexed by time; retrieved by content + recency cue.
    'Episodic' because it encodes what happened, not just what is true.
    """
    episodes: list[tuple[int, WorkingMemory]] = field(default_factory=list)
    _tick:    int = 0

    def record(self, wm: WorkingMemory) -> None:
        """Automatically record a WM snapshot (§7 — episodic memory stores continuously)."""
        self.episodes.append((self._tick, wm))
        self._tick += 1

    def retrieve_most_recent(self, pattern: dict[str, Any]) -> WorkingMemory | None:
        """
        Return the most recent WM snapshot matching the cue (§7).
        Recency bias: later episodes are preferred.
        """
        for tick, wm in reversed(self.episodes):
            if wm.match(pattern):
                return wm
        return None


# ── Spatial Visual System (SVS) ───────────────────────────────────────────────
# §8: SVS = Spatial Visual System — non-symbolic interface between perception
# and working memory. Supports mental imagery: imagining, rotating, projecting
# objects. Represents objects with 3D properties, spatial relations.
# Productions interact with SVS via a dedicated SVS buffer.
# Symbol pointers in semantic/episodic memory can reference SVS structures.

@dataclass
class SVSNode:
    """
    A spatial object in SVS (§8 — Spatial Visual System).
    Properties: position, rotation, scale. Can be real (from perception) or
    hypothetical (imagined by the agent via SVS commands from productions).
    """
    label:      str
    position:   tuple[float, float, float] = (0.0, 0.0, 0.0)
    hypothetical: bool = False  # True = imagined, not perceived


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_operator_proposal_and_selection() -> None:
    # §2: proposal rules create acceptable preferences; decision procedure selects
    prefs = [
        Preference("op-move-forward", PreferenceKind.ACCEPTABLE),
        Preference("op-turn-left",    PreferenceKind.ACCEPTABLE),
        Preference("op-move-forward", PreferenceKind.BEST),
    ]
    selected = fixed_decision_procedure(prefs)
    assert selected == "op-move-forward"


def test_example_impasse_creates_substate() -> None:
    # §3: tie → no selection → impasse → substate for deliberate reasoning
    prefs = [
        Preference("op-a", PreferenceKind.ACCEPTABLE),
        Preference("op-b", PreferenceKind.ACCEPTABLE),
    ]
    selected = fixed_decision_procedure(prefs)
    assert selected is None   # tie impasse
    topstate = State("top", superstate=None, impasse=None)
    sub = create_substate(topstate, ImpasKind.OPERATOR_TIE, "sub-1")
    assert sub.is_substate()
    assert sub.superstate is topstate


def test_example_rl_q_update_positive_reward() -> None:
    # §5: positive reward → Q-value increases; negative → decreases
    rule = RLRule("move-close", [], "op-move", q_value=0.0)
    updated = rl_update(rule, reward=1.0, next_q=0.0)
    assert updated.q_value > 0.0   # reward increases Q


def test_example_episodic_memory_recency() -> None:
    # §7: most recent matching episode is retrieved
    em = EpisodicMemory()
    wm1 = WorkingMemory()
    wm1.add({"room": "kitchen"})
    wm2 = WorkingMemory()
    wm2.add({"room": "kitchen"})
    wm2.add({"object": "trash-can"})
    em.record(wm1)
    em.record(wm2)
    result = em.retrieve_most_recent({"room": "kitchen"})
    assert result is wm2   # more recent episode returned


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: explanation-based behavior summarization (EBBS, §4) — the correct
#            back-chaining algorithm for chunking; structural point is captured
#            by Chunk.conditions/actions; the algorithm is a separate publication
# uncovered: WOW/MOM worked example (§1) — the verbal rotation mental imagery
#            example illustrating SVS; narrative, not a new concept
# uncovered: SVS detailed API (§8) — filter, project, action-on-SVS commands;
#            SVSNode captures the representation; the command API is not new concept
# uncovered: Common Model of Cognition (§1) — abstract specification shared with
#            ACT-R and Sigma; reference only, not Soar-specific architecture
