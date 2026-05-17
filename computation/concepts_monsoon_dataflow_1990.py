"""
Papadopoulos & Culler (1990) — "Monsoon: An Explicit Token-Store Architecture"
(retrospective, IEEE Computer Architecture News)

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
import numpy as np

# ── Token-Store model ──────────────────────────────────────────────────────────
# ETS = Explicit Token Store; paper §"Evolution of Instruction Sets"
# A token carries a value and a tag that identifies the destination instruction slot.

@dataclass
class Tag:
    frame_id:    int   # identifies the activation frame (paper: "frame slot")
    instruction: int   # which instruction slot within the frame
    port:        int   # 0 = left operand, 1 = right operand (paper: "input arc")


@dataclass
class Token:
    tag:   Tag
    value: int | float | bool   # the data carried along the dataflow arc


# ── Frame (activation record) ──────────────────────────────────────────────────
# Paper: "The Monsoon machine demonstrated that the dataflow firing rule was captured
# by a simple mechanism: state-dependent instruction completion."
# Each slot within a frame holds one token waiting for its partner.

class SlotState(Enum):
    EMPTY    = auto()   # no token has arrived yet
    WAITING  = auto()   # one token present; waiting for its partner (paper: "not yet present")
    READY    = auto()   # both tokens present; instruction can fire


@dataclass
class FrameSlot:
    state:       SlotState = SlotState.EMPTY
    stored_val:  Optional[int | float | bool] = None   # value waiting for its partner


@dataclass
class Frame:
    slots: list[FrameSlot]   # one slot per instruction that needs synchronization

    @classmethod
    def allocate(cls, n_slots: int) -> "Frame":
        return cls(slots=[FrameSlot() for _ in range(n_slots)])


# ── ETS firing rule (state-dependent instruction completion) ───────────────────
# Paper: "The Explicit Token Store model established a simple correspondence
# between dataflow graphs and the spectrum of conventional instruction sets."
# An instruction fires when both its input tokens arrive.

def deposit_token(frame: Frame, token: Token) -> Optional[tuple[int | float | bool, int | float | bool]]:
    """Deposit a token into the matching frame slot.

    Returns (left_val, right_val) when the slot transitions to READY — i.e. when
    the instruction can fire.  Returns None if still waiting for the partner.

    paper: "state-dependent instruction completion" — slot state drives dispatch.
    """
    slot = frame.slots[token.tag.instruction]
    if slot.state == SlotState.EMPTY:
        slot.state      = SlotState.WAITING
        slot.stored_val = token.value
        return None
    elif slot.state == SlotState.WAITING:
        assert slot.stored_val is not None
        partner = slot.stored_val
        # Determine left/right ordering by port number
        left, right = (partner, token.value) if token.tag.port == 1 else (token.value, partner)
        slot.state      = SlotState.READY
        slot.stored_val = None   # consumed; slot can be recycled
        return (left, right)
    else:
        raise RuntimeError("Slot already READY — duplicate token (dataflow violation)")


# ── Dataflow instruction set (ETS opcodes) ─────────────────────────────────────
# Paper §"Evolution of Instruction Sets": ETS is accumulator-style at the per-thread
# level but multiplexes many threads.  Fork and rendezvous are the key thread ops.

class Opcode(Enum):
    ADD    = auto()
    MUL    = auto()
    FORK   = auto()      # paper: "fork" — spawn a new thread/continuation
    REND   = auto()      # paper: "rendezvous" — join two threads at a synchronization point
    LOAD   = auto()      # paper: split-phase load — issue phase
    STORE  = auto()      # split-phase store — issue phase
    BRANCH = auto()


@dataclass
class Instruction:
    opcode:       Opcode
    dest_tags:    list[Tag]   # each output arc sends a token to one or more destinations


# ── Split-phase memory transactions ───────────────────────────────────────────
# Paper §"Program the Memory": ETS treats every memory reference as two instructions:
# an *issue* and a *completion* separated by arbitrary computation in between.
# This is the predecessor to Active Messages and fine-grained latency hiding.

@dataclass
class MemIssue:
    """Issue phase of a split-phase load/store (paper: "explicit point where reference issued")."""
    address:       int
    dest_tag:      Tag    # where the completion token will be delivered
    is_store:      bool
    store_val:     Optional[int | float | bool] = None


@dataclass
class MemCompletion:
    """Completion event (paper: "point where [reference] completed").

    In Monsoon, the memory module executes local instructions for coherence/sync
    before emitting this completion token back to the processor.
    """
    dest_tag:  Tag
    value:     int | float | bool   # data returned (for loads) or acknowledgment


def issue_load(addr: int, dest_tag: Tag) -> MemIssue:
    """Compiler lowers a load into an async issue; completion arrives later."""
    return MemIssue(address=addr, dest_tag=dest_tag, is_store=False)


def issue_store(addr: int, val: int | float | bool, dest_tag: Tag) -> MemIssue:
    return MemIssue(address=addr, dest_tag=dest_tag, is_store=True, store_val=val)


# ── Thread as first-class entity ───────────────────────────────────────────────
# Paper §"Evolution of Instruction Sets": threads should have first-class status,
# not be "merely a state multiplexing mechanism for latency tolerance."
# Monsoon dynamically spawned/terminated threads at 5–10M messages/second.

@dataclass
class Thread:
    thread_id:    int
    frame:        Frame           # compiler-managed register storage (paper: "compiler manages storage")
    ip:           int = 0         # instruction pointer within the dataflow graph
    pending_ops:  list[MemIssue] = field(default_factory=list)   # outstanding split-phase ops


def fork_thread(parent: Thread, new_id: int, n_slots: int) -> Thread:
    """Instantiate a new thread with a fresh frame — O(n_slots), not OS overhead."""
    return Thread(thread_id=new_id, frame=Frame.allocate(n_slots))


def terminate_thread(t: Thread) -> None:
    """Return frame storage; compiler-managed so reclamation is deterministic."""
    t.frame.slots.clear()   # paper: "compiler manages the storage in which threads operate"


# ── Scheduler exposure (Program the Scheduler) ─────────────────────────────────
# Paper §"Program the Scheduler": Monsoon used state-based instruction execution but
# did not expose scheduling state to the compiler.  Future idea: let the compiler
# emit nondeterministic branches that inspect scheduling data structures.

@dataclass
class SchedulingSlot:
    """Hypothetical exposed scheduling entry (paper: TAM idea extended)."""
    thread_id:    int
    ready:        bool   # True if both tokens arrived (paper: "register reservation bits exposed")


class SchedulerState:
    """A compiler-visible scheduling data structure.

    Paper: "an executing thread could adjust the scheduling of threads by modifying
    the scheduling data structure."
    """
    def __init__(self, capacity: int) -> None:
        self._slots: list[Optional[SchedulingSlot]] = [None] * capacity

    def enqueue(self, slot: SchedulingSlot, idx: int) -> None:
        self._slots[idx] = slot

    def branch_on_ready(self, idx: int) -> bool:
        """Compiler-generated conditional on slot readiness — paper's 'not yet present' branch."""
        s = self._slots[idx]
        return s is not None and s.ready


# ── Instruction set axes (two-dimensional design space) ───────────────────────
# Paper §"Evolution of Instruction Sets": instruction sets evolve along two orthogonal axes.
# Monsoon sits at one extreme (many threads, weak per-thread operations).

StatePerOp  = int   # axis 1: registers per instruction (1=accumulator … 128=VLIW)
ThreadCount = int   # axis 2: number of concurrently live threads

def design_point(state_per_op: StatePerOp, thread_count: ThreadCount) -> str:
    """Classify an architecture in the two-axis space described in the paper."""
    if state_per_op <= 1 and thread_count > 1000:
        return "Monsoon/ETS: low state-per-op, massively multithreaded"
    elif state_per_op >= 32 and thread_count == 1:
        return "conventional superscalar: high state-per-op, single thread"
    elif state_per_op >= 32 and thread_count > 1:
        return "Tera-style: high state-per-op, multithreaded (paper's predicted future)"
    else:
        return "intermediate design point"


# ── Dataflow graph representation ──────────────────────────────────────────────
# A dataflow program is a directed graph; nodes are instructions, edges are arcs.
# Tokens travel along arcs and trigger firing when all inputs are present.

@dataclass
class DataflowGraph:
    instructions: list[Instruction]
    # Adjacency: instruction index → list of (dest_instruction, dest_port)
    arcs: list[list[tuple[int, int]]]

    @classmethod
    def build(cls, ops: list[Opcode], arcs: list[list[tuple[int, int]]]) -> "DataflowGraph":
        instrs = [Instruction(op, []) for op in ops]
        return cls(instructions=instrs, arcs=arcs)


# ── Throughput model ───────────────────────────────────────────────────────────
# Paper: "A Monsoon processor was able to process 5 to 10 million messages per second."
# Simple steady-state throughput with pipelined token processing.

def monsoon_throughput_messages_per_sec(
    pipeline_stages:   int,
    cycle_time_ns:     float,
) -> float:
    """Paper's headline figure: ~5–10M messages/sec.

    In steady state, one token can complete per cycle (fully pipelined).
    """
    cycles_per_message = 1.0   # ideal pipeline: one message per cycle
    ns_per_message     = cycles_per_message * cycle_time_ns
    return 1e9 / ns_per_message   # convert ns → messages/sec


# ── Concurrency model (thread count at scale) ─────────────────────────────────
# Paper: "Routinely, several thousand threads executed concurrently."
# numpy used to illustrate the token matrix across many concurrent frames.

def active_token_matrix(n_threads: int, n_slots: int) -> "np.ndarray[tuple[int, int], np.dtype[np.int8]]":
    """Return a (n_threads × n_slots) matrix of slot states (0=EMPTY, 1=WAITING, 2=READY).

    Illustrates that Monsoon's state is distributed across many frames simultaneously.
    """
    rng = np.random.default_rng(seed=42)
    return rng.integers(0, 3, size=(n_threads, n_slots), dtype=np.int8)


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_token_deposit_and_fire() -> None:
    # Illustrates the ETS firing rule: two tokens arriving at the same slot trigger dispatch.
    frame = Frame.allocate(n_slots=4)
    tag   = Tag(frame_id=0, instruction=2, port=0)
    t1    = Token(tag=tag, value=10)
    t2    = Token(tag=Tag(frame_id=0, instruction=2, port=1), value=32)

    result1 = deposit_token(frame, t1)
    assert result1 is None, "one token: slot should be WAITING, not ready"

    result2 = deposit_token(frame, t2)
    assert result2 is not None, "two tokens: slot should fire"
    left, right = result2
    assert left == 10 and right == 32


def test_example_fork_and_terminate() -> None:
    # Shows compiler-managed thread lifecycle: fork is cheap (frame allocation only).
    parent  = Thread(thread_id=0, frame=Frame.allocate(8))
    child   = fork_thread(parent, new_id=1, n_slots=8)
    assert child.thread_id == 1
    assert len(child.frame.slots) == 8
    terminate_thread(child)
    assert len(child.frame.slots) == 0


def test_example_split_phase_load() -> None:
    # Illustrates split-phase memory: issue and completion are separate events.
    dest   = Tag(frame_id=5, instruction=0, port=0)
    issue  = issue_load(addr=0xDEAD_BEEF, dest_tag=dest)
    assert not issue.is_store
    # Simulated memory module sends back a completion token after latency.
    completion = MemCompletion(dest_tag=dest, value=42)
    assert completion.dest_tag.frame_id == 5


def test_example_design_space() -> None:
    # Classifies architectures along the two instruction-set evolution axes.
    assert "Monsoon"        in design_point(state_per_op=1,  thread_count=4096)
    assert "superscalar"    in design_point(state_per_op=64, thread_count=1)
    assert "Tera"           in design_point(state_per_op=64, thread_count=128)


def test_example_throughput_estimate() -> None:
    # Reproduces the paper's ~5–10 M messages/sec headline.
    mps = monsoon_throughput_messages_per_sec(pipeline_stages=8, cycle_time_ns=100.0)
    assert 5_000_000 <= mps <= 15_000_000, f"expected ~5–10M, got {mps:.0f}"


def test_example_concurrent_frame_matrix() -> None:
    # Shows that Monsoon state is a 2-D structure: threads × frame slots.
    mat = active_token_matrix(n_threads=4096, n_slots=16)
    assert mat.shape == (4096, 16)
    assert mat.dtype == np.int8
    assert set(np.unique(mat)).issubset({0, 1, 2})


def test_example_scheduler_readiness_branch() -> None:
    # Illustrates "Program the Scheduler": compiler-visible readiness flag.
    sched = SchedulerState(capacity=16)
    sched.enqueue(SchedulingSlot(thread_id=7, ready=False), idx=3)
    assert not sched.branch_on_ready(3), "thread not yet ready"
    sched.enqueue(SchedulingSlot(thread_id=7, ready=True), idx=3)
    assert sched.branch_on_ready(3), "thread now ready; branch taken"


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: ETS machine code encoding — paper gives a conceptual description; full
#   binary encoding would require reverse-engineering unreleased hardware docs.
# uncovered: Id language compilation to ETS — the Id→ETS compiler is a large research
#   artifact; the paper only sketches the mapping at a high level.
# uncovered: TAM (Threaded Abstract Machine) scheduler internals — described in a
#   companion paper (Culler et al. 1991); only referenced here.
# uncovered: Active Messages protocol — introduced in a 1992 follow-on paper; this
#   paper only anticipates the concept ("messages today").
# uncovered: storage reclamation / garbage collection for frames — the paper notes it
#   was implemented but gives no algorithmic detail beyond "compiler manages storage".
# uncovered: multi-processor interconnect topology (16-node Los Alamos system) — no
#   topology data given in this retrospective.
# uncovered: nondeterministic scheduling proofs — paper raises the idea but does not
#   formalize it; code would not add insight without the formal model.
