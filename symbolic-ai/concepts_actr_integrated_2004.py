"""
Anderson, Bothell, Byrne, Douglass, Lebiere & Qin (2004) — "An Integrated Theory of the Mind"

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


# ── Modules: Specialized Encapsulated Processors ──────────────────────────────
# §"The ACT–R 5.0 Architecture": each module is "devoted to processing a
# different kind of information." Modules communicate only through buffers —
# their internal computations are encapsulated (Fodor 1983 sense).
# Each module maps to a distinct cortical region.

class ModuleKind(str, Enum):
    VISUAL      = "visual"      # ventral ('what') + dorsal ('where') paths
    MANUAL      = "manual"      # motor + somatosensory cortex
    DECLARATIVE = "declarative" # long-term memory; buffer ↔ VLPFC
    GOAL        = "goal"        # current goals/intentions; buffer ↔ DLPFC
    PROCEDURAL  = "procedural"  # production system; ↔ basal ganglia loop


# ── Buffer System: The Only Interface ────────────────────────────────────────
# §"The ACT–R 5.0 Architecture": "modules place chunks in buffers where they
# can be detected by a production system that responds to patterns of
# information in the buffers."
# Serial bottleneck 1: each buffer holds exactly ONE chunk at a time.
# Key cortical associations:
#   goal buffer      ↔ DLPFC (dorsolateral prefrontal cortex)
#   retrieval buffer ↔ VLPFC (ventrolateral prefrontal cortex)
#   manual buffer    ↔ adjacent motor and somatosensory cortex
#   visual-where     ↔ dorsal parietal path (spatial location)
#   visual-what      ↔ ventral temporal path (object identity)

@dataclass
class Chunk:
    """
    A declarative unit of knowledge — the atomic contents of a buffer
    (§"The ACT–R 5.0 Architecture": "single declarative unit … called a chunk").
    Chunks encode facts, goals, perceptual objects, retrieved memories, etc.
    """
    name:   str
    slots:  dict[str, str]   # slot-value pairs; all chunk content is explicit

@dataclass
class Buffer:
    """
    A one-chunk working interface between a module and the production system
    (§"The ACT–R 5.0 Architecture").
    Productions can only read from and write to buffers — never into modules.
    This encapsulation implements 'limited capacity' at the interface level.
    """
    module: ModuleKind
    chunk:  Chunk | None = None   # None = buffer is empty

    def deposit(self, chunk: Chunk) -> None:
        """Module deposits new chunk — overwrites the previous one (§Architecture)."""
        self.chunk = chunk

    def is_occupied(self) -> bool:
        return self.chunk is not None


# ── Production System: Central Integration ────────────────────────────────────
# §"The ACT–R 5.0 Architecture": "central production system … responds to
# patterns of information in the buffers."
# Serial bottleneck 2: exactly ONE production fires per 50 ms cycle.
# Unlike Soar (parallel), ACT-R 5.0 selects a single winner per cycle.

@dataclass
class Production:
    """
    Condition-action rule that operates on buffer contents (§Procedural System).
    Conditions match chunk slot patterns in any buffer;
    actions modify buffer contents or issue requests to modules.
    """
    name:       str
    conditions: list[tuple[ModuleKind, str, str]]  # (buffer, slot, value) triples
    actions:    list[tuple[ModuleKind, str, str]]   # (buffer, slot, new-value) triples

    def matches(self, buffers: dict[ModuleKind, Buffer]) -> bool:
        """
        Test whether all conditions are satisfied by current buffer contents
        (§Procedural System — production selection).
        """
        for mod, slot, val in self.conditions:
            buf = buffers.get(mod)
            if buf is None or buf.chunk is None:
                return False
            if buf.chunk.slots.get(slot) != val:
                return False
        return True


# ── Basal Ganglia Loop: The Neural Implementation ────────────────────────────
# §"The ACT–R 5.0 Architecture": "basal ganglia … implement production rules."
# The cortico-striatal-thalamic loop:
#   1. Striatum     — pattern recognition: receives cortical buffer activations
#   2. Pallidum     — conflict resolution: "winner-lose-all" (Graybiel & Kimura 1995)
#                     active striatal projections strongly inhibit pallidal cells
#                     representing the selected action
#   3. Thalamus     — action selection: disinhibited by pallidum → fires to cortex
#   4. Frontal cortex — executes the selected production's action
# Five frontal regions receive thalamic projections (Middleton & Strick 2000).

class BasalGangliaPhase(str, Enum):
    STRIATUM_MATCH      = "striatum-pattern-recognition"  # multiple rules compete
    PALLIDUM_RESOLVE    = "pallidum-winner-lose-all"      # one winner selected
    THALAMUS_EXECUTE    = "thalamus-cortex-action"        # action fires to cortex

@dataclass
class ProductionCycle:
    """
    One 50 ms cortico-striatal-thalamic cycle (§"The ACT–R 5.0 Architecture").
    The 50 ms estimate appears across Soar, 3CAPS, and EPIC architectures.
    Each cycle: buffers → striatum match → pallidum resolve → thalamus → cortex update.
    """
    CYCLE_TIME_MS: int = 50   # paper: "this cycle takes about 50 ms to complete"
    phase: BasalGangliaPhase = BasalGangliaPhase.STRIATUM_MATCH
    selected_production: Production | None = None

    def run(self, candidates: list[Production]) -> Production | None:
        """
        Select one production from all matching candidates (§Procedural System).
        The pallidum implements winner-take-all; only one fires per cycle.
        """
        if not candidates:
            return None
        # paper: conflict resolution selects the most useful production
        # (subsymbolic utility values guide selection; simplified to first match here)
        self.phase = BasalGangliaPhase.PALLIDUM_RESOLVE
        self.selected_production = candidates[0]
        self.phase = BasalGangliaPhase.THALAMUS_EXECUTE
        return self.selected_production


# ── Declarative Memory: Activation-Based Retrieval ──────────────────────────
# §"The Declarative Module": chunks in long-term memory are retrieved into the
# retrieval buffer. Retrieval time and probability depend on activation.
# Base-level activation: ln(sum of t^(-d)) where t = time since past uses.
# Spreading activation: from current goal and WM context.
# Paper: activation(chunk i) = base-level + spreading + noise.

@dataclass
class DeclarativeMemory:
    """
    Long-term knowledge store; retrieval goes through the retrieval buffer ↔ VLPFC
    (§"The Declarative Module": HERA theory — VLPFC for retrieval).
    All retrieval is serial (one chunk at a time) due to the buffer bottleneck.
    """
    chunks:             list[Chunk] = field(default_factory=list)
    activation_by_name: dict[str, float] = field(default_factory=dict)

    def store(self, chunk: Chunk, initial_activation: float = 0.0) -> None:
        """Add chunk to long-term declarative memory (§Declarative Module)."""
        self.chunks.append(chunk)
        self.activation_by_name[chunk.name] = initial_activation

    def retrieve(self, slot: str, value: str) -> Chunk | None:
        """
        Retrieve the highest-activation chunk matching the cue (§Declarative Module).
        Returns None if activation falls below retrieval threshold.
        """
        candidates = [c for c in self.chunks if c.slots.get(slot) == value]
        if not candidates:
            return None
        # paper: highest activation wins; activation omitted for clarity
        return max(
            candidates,
            key=lambda c: self.activation_by_name.get(c.name, 0.0),
        )


# ── Subsymbolic Layer: Utility and Learning ──────────────────────────────────
# §"The ACT–R 5.0 Architecture": "subsymbolic processes serve to guide the
# selection of rules to fire as well as the internal operations of some modules.
# Much of learning involves tuning of these subsymbolic processes."
# Utility U = P*G - C: probability of success (P), goal value (G), cost (C).

class SubsymbolicParams(NamedTuple):
    """
    Parameters governing one production's subsymbolic utility (§Procedural System).
    Utility learning: ΔU = α(R − U) after task completion (§Procedural System).
    """
    utility:         float   # current expected value (P*G - C)
    success_prob:    float   # P: probability this production leads to goal
    goal_value:      float   # G: value of achieving the goal
    expected_cost:   float   # C: expected time cost

def compute_utility(p: SubsymbolicParams) -> float:
    """
    Production utility estimate (§Procedural System: U = P*G - C).
    The procedural system selects the production with highest utility.
    """
    return p.success_prob * p.goal_value - p.expected_cost


# ── Parallel Within / Serial Across ──────────────────────────────────────────
# §"The ACT–R 5.0 Architecture": "mixture of parallel and serial processing."
# Parallelism:  modules run simultaneously and asynchronously; e.g., visual
#               system scans the whole field while declarative retrieval proceeds.
# Serialism (two bottlenecks):
#   1. Only one chunk per buffer at a time.
#   2. Only one production fires per cycle.
# This differs from EPIC (parallel production firing) and CAPS (parallel activation).

class ProcessingMode(str, Enum):
    PARALLEL_MODULE   = "parallel-within-module"   # visual, motor, memory in parallel
    SERIAL_PRODUCTION = "serial-bottleneck"         # one production per 50ms cycle
    SERIAL_BUFFER     = "serial-buffer-one-chunk"   # one chunk per buffer slot


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_buffer_deposit_and_read() -> None:
    # §Architecture: module deposits chunk → production reads it from buffer
    goal_buf = Buffer(module=ModuleKind.GOAL)
    task_chunk = Chunk("task-1", {"state": "start", "goal": "solve"})
    goal_buf.deposit(task_chunk)
    assert goal_buf.is_occupied()
    assert goal_buf.chunk is not None
    assert goal_buf.chunk.slots["goal"] == "solve"


def test_example_production_matches_buffer() -> None:
    # §Procedural System: production fires when buffer conditions are satisfied
    prod = Production(
        name="retrieve-fact",
        conditions=[(ModuleKind.GOAL, "state", "start")],
        actions=[(ModuleKind.DECLARATIVE, "isa", "query")],
    )
    goal_buf = Buffer(ModuleKind.GOAL, Chunk("g1", {"state": "start"}))
    buffers: dict[ModuleKind, Buffer] = {ModuleKind.GOAL: goal_buf}
    assert prod.matches(buffers)


def test_example_basal_ganglia_cycle_selects_one() -> None:
    # §Architecture: one production per 50ms cycle (winner-lose-all pallidum)
    p1 = Production("attend-visual", [], [])
    p2 = Production("retrieve-memory", [], [])
    cycle = ProductionCycle()
    winner = cycle.run([p1, p2])
    assert winner is p1   # exactly one selected; not both


def test_example_declarative_retrieval_by_activation() -> None:
    # §Declarative Module: highest-activation chunk matching cue is retrieved
    mem = DeclarativeMemory()
    mem.store(Chunk("fact-low",  {"concept": "dog", "detail": "barks"}), 0.1)
    mem.store(Chunk("fact-high", {"concept": "dog", "detail": "mammal"}), 0.9)
    result = mem.retrieve("concept", "dog")
    assert result is not None and result.name == "fact-high"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: base-level activation formula (§Declarative Module) —
#            ln(∑ t^(-d)) + noise; a mathematical model, not a new structural concept
# uncovered: VLPFC/DLPFC brain-imaging predictions (§Neuroscience section) —
#            fMRI BOLD predictions from buffer activations; empirical calibration
# uncovered: Adaptive Control of Thought skill acquisition task (§Applications) —
#            empirical fits of ACT-R to multi-session learning data; not new architecture
# uncovered: visual attention modeling (§Perceptual-Motor System) —
#            the visual module implements Posner-style spotlight attention;
#            fits are empirical, not new concepts beyond the module/buffer scheme
