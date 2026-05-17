"""
Newell (1992) — "Précis of Unified Theories of Cognition"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Systems Levels and Time Bands ─────────────────────────────────────────────
# Chapter 3: Human cognitive architecture is organized in bands, each ~10× slower
# than the level below. The real-time constraint (genuine cognition in ~1 sec)
# forces exactly two levels above neural circuits: deliberation (~100 ms)
# and simple operations (~1 s).

class Band(str, Enum):
    BIOLOGICAL  = "biological"    # neural / organelle / circuit: 0.1–10 ms
    COGNITIVE   = "cognitive"     # deliberate acts: 100 ms – 10 s
    RATIONAL    = "rational"      # goal-directed sequences: minutes to hours
    SOCIAL      = "social"        # multi-person / distributed: days to years

@dataclass
class SystemLevel:
    """
    One level in the hierarchy of systems that make up an intelligent agent
    (Chapter 3 — systems levels and time scale of human action).
    Each level is ~10× slower than the level below.
    """
    name:         str
    band:         Band
    min_time_ms:  float   # approximate lower bound on processing time at this level
    max_time_ms:  float

    def is_cognitive(self) -> bool:
        return self.band == Band.COGNITIVE

# Paper's approximate time-scale breakdown (Chapter 3):
NEURAL_CIRCUIT   = SystemLevel("neural-circuit",   Band.BIOLOGICAL, 1.0,    10.0)
ELEMENTARY_DELIB = SystemLevel("elementary-deliberation", Band.COGNITIVE, 100.0, 100.0)
SIMPLE_OPERATION = SystemLevel("simple-operation", Band.COGNITIVE, 1000.0, 1000.0)
COMPOSED_OP      = SystemLevel("composed-operation", Band.RATIONAL, 10000.0, 60000.0)

REALTIME_CONSTRAINT_MS = 1000.0  # "Only about 100 operation times available" (Chapter 3)


# ── Knowledge Level ───────────────────────────────────────────────────────────
# Chapter 2: The knowledge level is the highest descriptive level.
# A system is described as having GOALS and KNOWLEDGE; behavior is predicted
# by a principle of rationality (knowledge is used in service of goals).
# This level does not specify mechanism — it describes what the system 'wants' and 'knows'.

@dataclass
class KnowledgeLevel:
    """
    Teleological description of an agent (Chapter 2 — knowledge systems).
    The system acts to achieve goals using the knowledge it has.
    Contrast with the symbol level below, which specifies mechanism.
    """
    goals:     list[str]         # what the system is trying to achieve
    knowledge: dict[str, str]    # beliefs (paper: knowledge = belief, not justified truth)

    def rational_step(self, situation: str) -> str | None:
        """
        Principle of rationality: use knowledge to pick an action serving goals
        (Chapter 2 — 'a system is intelligent to the degree it approximates a
        knowledge-level system').
        """
        for goal in self.goals:
            if goal in self.knowledge:
                return self.knowledge[goal]
        return None


# ── Symbol Level ──────────────────────────────────────────────────────────────
# Chapter 2: Symbol systems implement knowledge-level behavior.
# A symbol provides DISTAL ACCESS: a pattern that designates another structure
# elsewhere in memory, enabling a finite volume to encode vast knowledge.

@dataclass
class SymbolStructure:
    """
    A physical symbol — provides distal access to other structures (Chapter 2).
    The 'great move' is using composable transformations to represent anything.
    """
    token:     str                        # the symbol pattern itself
    designates: str | None = None         # address of the designated structure
    parts:     list[SymbolStructure] = field(default_factory=list)  # constituent symbols

def distal_access(symbol: SymbolStructure, memory: dict[str, SymbolStructure]) -> SymbolStructure | None:
    """
    Retrieve the designated structure from memory (Chapter 2 — distal access).
    Symbols spread knowledge through memory without requiring it all in one place.
    """
    if symbol.designates is None:
        return None
    return memory.get(symbol.designates)


# ── SOAR as the Exemplar Architecture ─────────────────────────────────────────
# Chapter 4: SOAR embodies the unified theory.
# Decision cycle: elaborate → decide → apply → (if impasse) → subgoal → chunk.

class ImpasKind(str, Enum):
    TIE       = "tie"
    NO_CHANGE = "no-change"
    CONFLICT  = "conflict"

@dataclass
class DecisionCycle:
    """
    One iteration of SOAR's control loop (Chapter 4 — central architecture).
    Elaboration phase: LTM productions fire freely into WM.
    Decision procedure: process preferences → select operator.
    If no unique selection → impasse → subgoal creation.
    """
    working_memory:   list[str]        # current WM elements
    preferences:      dict[str, int]   # operator → preference score
    selected_operator: str | None = None
    impasse:          ImpasKind | None = None

    def elaborate(self, new_elements: list[str]) -> None:
        """LTM recognition fires → new WM elements (Chapter 4 — decision cycle)."""
        self.working_memory.extend(new_elements)

    def decide(self) -> None:
        """
        Fixed decision procedure: select the maximally preferred operator (Chapter 4).
        If tie or no candidates → set impasse.
        """
        if not self.preferences:
            self.impasse = ImpasKind.NO_CHANGE
            self.selected_operator = None
            return
        max_score = max(self.preferences.values())
        top = [op for op, s in self.preferences.items() if s == max_score]
        if len(top) == 1:
            self.selected_operator = top[0]
            self.impasse = None
        else:
            self.impasse = ImpasKind.TIE
            self.selected_operator = None


# ── Chunking: Impasse-Driven Learning ─────────────────────────────────────────
# Chapter 4: "Chunking provides this function … converts goal-based problem
# solving into long-term memory." Chunks are new productions created from
# the context that led to a subgoal result.

@dataclass
class Chunk:
    """
    A production compiled from subgoal processing (Chapter 4 — chunking).
    On later encounters with the same supergoal context, the chunk fires
    immediately, bypassing the subgoal (§ power law of practice connection).
    """
    conditions: list[str]   # supergoal WM elements that triggered the subgoal
    actions:    list[str]   # WM additions that were the subgoal's result

class ChunkStore:
    """LTM collection of learned chunks (Chapter 4)."""
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def add(self, chunk: Chunk) -> None:
        self._chunks.append(chunk)

    def applicable(self, wm: list[str]) -> list[Chunk]:
        """Return chunks whose conditions are all in WM (Chapter 4)."""
        return [c for c in self._chunks if all(cond in wm for cond in c.conditions)]


# ── Representation Law ────────────────────────────────────────────────────────
# Chapter 2: A representation maps external X via transformation T to Y;
# the encoding uses an internal medium where an internal transformation t
# produces an internal entity matching Y.
# The 'great move': freely composable internal transformations → universal representation.

class RepresentationLaw(NamedTuple):
    """
    The abstract pattern of representation (Chapter 2).
    External: entity X under transformation T → result Y.
    Internal: encoded x under internal transformation t → encoded y.
    """
    external_entity:     str   # X
    internal_encoding:   str   # x (in the representational medium)
    external_transform:  str   # T
    internal_transform:  str   # t (the representation of T)
    internal_result:     str   # t(x) that corresponds to T(X)


# ── Intelligence = Approximating the Knowledge Level ─────────────────────────
# Chapter 2: "A system is intelligent to the degree that it approximates a
# knowledge-level system."
# Intelligence uses what the system KNOWS; adding knowledge cannot be 'intelligence'.

def intelligence_score(
    knowledge: dict[str, str],
    goals: list[str],
    task_situation: str,
) -> float:
    """
    Approximate measure of how well a system exploits its knowledge (Chapter 2).
    Perfect score = system picks the best action for every known goal-situation pair.
    Zero = system ignores all knowledge it possesses.
    """
    relevant = sum(1 for g in goals if g in knowledge)
    if not goals:
        return 0.0
    return relevant / len(goals)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_decision_cycle_unique_selection() -> None:
    # Chapter 4: one operator dominates → selected without impasse
    cycle = DecisionCycle(
        working_memory=["goal:solve-arithmetic"],
        preferences={"op-add": 3, "op-multiply": 1},
    )
    cycle.elaborate(["context:arithmetic"])
    cycle.decide()
    assert cycle.selected_operator == "op-add"
    assert cycle.impasse is None


def test_example_tie_impasse() -> None:
    # Chapter 4: tie → no selection, impasse set
    cycle = DecisionCycle(
        working_memory=["goal:move"],
        preferences={"op-left": 2, "op-right": 2},
    )
    cycle.decide()
    assert cycle.impasse == ImpasKind.TIE
    assert cycle.selected_operator is None


def test_example_chunk_retrieval() -> None:
    # Chapter 4: previously learned chunk fires immediately when context recurs
    store = ChunkStore()
    store.add(Chunk(
        conditions=["goal:eight-puzzle", "blank-at:center"],
        actions=["preference:op-slide-left:best"],
    ))
    wm = ["goal:eight-puzzle", "blank-at:center", "other-element"]
    hits = store.applicable(wm)
    assert len(hits) == 1


def test_example_knowledge_level_rationality() -> None:
    # Chapter 2: system uses knowledge in service of goal
    agent = KnowledgeLevel(
        goals=["find-exit"],
        knowledge={"find-exit": "move-right", "find-food": "move-up"},
    )
    action = agent.rational_step("unknown-situation")
    assert action == "move-right"  # goal is served by known action


def test_example_distal_access() -> None:
    # Chapter 2: symbol token → designates → retrieves structure from memory
    sym = SymbolStructure("cat-token", designates="cat-structure")
    mem: dict[str, SymbolStructure] = {
        "cat-structure": SymbolStructure("cat-def", parts=[SymbolStructure("animal")])
    }
    retrieved = distal_access(sym, mem)
    assert retrieved is not None and retrieved.token == "cat-def"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: mapping SOAR to specific cognitive data (Chapters 5-9) — Sternberg
#            paradigm, transcription typing, cryptarithmetic — these are empirical
#            validations; the architecture is captured above
# uncovered: intentionality resolution (Chapter 2) — how symbols are 'about' the
#            world; the paper's answer is via the knowledge-level description;
#            this is philosophical prose, not a structural concept
# uncovered: balance beam task development (Chapter 9) — Siegler's developmental
#            data modeled in SOAR; pedagogical example, not an architectural novelty
# uncovered: the time-scale argument's biological layer (Chapter 3) — the argument
#            that only 2 system levels are possible in 1 s given 10 ms components
#            is a calculation, not a data structure
