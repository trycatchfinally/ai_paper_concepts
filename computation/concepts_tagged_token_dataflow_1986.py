"""
Arvind & Culler (1986) — "Dataflow Architectures"
(MIT Laboratory for Computer Science, Computation Structures Group Memo 278)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, NamedTuple
from enum import Enum, auto
import numpy as np
from numpy.typing import NDArray

# ── Core Philosophy ────────────────────────────────────────────────────────────

# Von Neumann bottleneck (Backus 1978): a single shared memory connected to CPU
# by a narrow "tube" serializes all computation. The program counter is a global
# state that forces sequential scheduling even when operations are independent.
#
# Dataflow alternative: schedule instructions by *data availability*, not by
# program counter position. An instruction fires as soon as all its inputs arrive.
# No program counter; no centralized sequencer; no shared mutable state.
#
# Static dataflow (Dennis & Misunas 1974): one token per arc at a time; handles
# only single-invocation programs. Cannot support recursion or parallel loops.
#
# Dynamic / tagged-token dataflow (Arvind & Culler 1986): tags on tokens
# distinguish *which activation* a value belongs to, allowing multiple concurrent
# invocations of the same function graph. Enables general recursion and parallelism.

# ── Token ─────────────────────────────────────────────────────────────────────

# A token is the carrier of a value between instructions.
# Paper §2: token = (value, tag, port)
# tag = (context_id, instruction_address)
# context_id identifies the activation / call frame (paper: "context label")
# instruction_address is the destination node in the dataflow graph
# port distinguishes left vs. right input of a two-input operator

ContextID   = int               # paper: context label c — identifies an activation frame
InstrAddr   = int               # paper: instruction address s — node in the graph
PortID      = int               # paper: port p — which input slot (0=left, 1=right)

class Tag(NamedTuple):
    context: ContextID          # paper: c
    address: InstrAddr          # paper: s

@dataclass
class Token:
    value:   object             # paper: v — the data value carried
    tag:     Tag                # paper: tag = (c, s) — specifies destination and activation
    port:    PortID             # paper: p — input port on destination instruction

# ── Dataflow Graph Nodes ───────────────────────────────────────────────────────

# The program is stored as a dataflow graph, not as sequential instructions.
# Each node (instruction) encodes:
#   - the operation to perform (opcode)
#   - for each output arc: the destination instruction address and port
#   - optional constant operands (immediate values)
#
# Crucially, there is NO program counter in the instruction. Execution is triggered
# entirely by token arrival. Paper §3: "dataflow graph as program representation."

class Opcode(Enum):
    ADD     = auto()            # arithmetic
    SUB     = auto()
    MUL     = auto()
    DIV     = auto()
    EQ      = auto()            # comparison
    BRANCH  = auto()            # conditional: routes value token to true or false arc
    MERGE   = auto()            # paper: select — picks one of two inputs based on control
    SWITCH  = auto()            # paper: switch — steers value based on boolean control token
    IDENTITY = auto()           # fan-out / copy; used to route one value to many consumers
    TRIGGER = auto()            # paper: trigger arc — fire when token arrives, ignore value
    APPLY   = auto()            # function application: creates a new context for callee graph

@dataclass
class Successor:
    """One output arc of a node: target instruction address and target port."""
    address: InstrAddr          # paper: t — address of consuming node
    port:    PortID             # paper: p — which input port on consuming node

@dataclass
class GraphNode:
    address:    InstrAddr                     # paper: s — this node's address
    opcode:     Opcode
    successors: list[Successor]               # paper: output arcs (one per result)
    const_left:  object | None = None         # immediate operand for left port
    const_right: object | None = None         # immediate operand for right port

# ── Dataflow Graph ─────────────────────────────────────────────────────────────

# A complete dataflow program is a dict from instruction address to GraphNode.
# There is no implicit ordering; the graph is the program.

DataflowGraph = dict[InstrAddr, GraphNode]   # paper: the program graph G

# ── Context / Activation Frame ─────────────────────────────────────────────────

# Each function call creates a new context (paper: context label c).
# A context acts exactly like a stack frame in conventional languages, but
# there is no stack: frames are allocated in a context space and can coexist
# concurrently. This is what enables overlapping recursive invocations.

@dataclass
class Context:
    context_id: ContextID
    parent:     ContextID | None   # paper: parent context — who called us
    callee_graph: InstrAddr        # paper: entry point of the function body

# ── Matching Store ─────────────────────────────────────────────────────────────

# For two-input operators, tokens from the two input arcs arrive independently
# (possibly from different processors at different times). They must be *matched*
# before the instruction can fire: both tokens must carry the same tag (context +
# address) before the operation executes.
#
# Paper §4: "The matching store" is the key hardware structure that buffers waiting
# tokens and detects when both ports of an instruction have a token with matching tags.

WaitingToken = Token | None

@dataclass
class MatchingStoreEntry:
    """Slot in the matching store for one tag (instruction + context)."""
    tag:        Tag
    left_token:  WaitingToken = None
    right_token: WaitingToken = None

    def is_matched(self) -> bool:
        """Paper: enabled condition — both input ports have a token with the same tag."""
        return self.left_token is not None and self.right_token is not None

@dataclass
class MatchingStore:
    """
    The matching store (paper §4): a content-addressable memory keyed by tag.
    On token arrival: if the partner token for this tag is already present,
    the pair is removed and forwarded to the execution unit. Otherwise, the
    arriving token waits.

    In hardware: implemented as a hash table on the tag bits.
    """
    entries: dict[Tag, MatchingStoreEntry] = field(default_factory=dict)

    def deposit(self, token: Token) -> tuple[Token, Token] | None:
        """
        Deposit a token. Returns a matched pair (left, right) when both
        ports have arrived; otherwise returns None and waits.
        Paper §4: 'match' operation.
        """
        key = token.tag
        if key not in self.entries:
            self.entries[key] = MatchingStoreEntry(tag=key)

        entry = self.entries[key]
        if token.port == 0:
            entry.left_token = token
        else:
            entry.right_token = token

        if entry.is_matched():
            left  = entry.left_token
            right = entry.right_token
            assert left is not None and right is not None
            del self.entries[key]
            return left, right

        return None   # still waiting for partner

# ── Firing Rule ────────────────────────────────────────────────────────────────

# Paper §3 firing rule: an instruction is *enabled* when tokens carrying the
# same tag are present on ALL its input ports. For two-input instructions, this
# means the matching store has found a pair. For one-input instructions, arrival
# of any token enables immediately.
#
# When fired:
#   - consume input tokens
#   - perform the designated operation
#   - produce one result token per output arc, tagging each with (context, successor_address)

def fire(
    node:   GraphNode,
    left:   object,          # value from left input (or const_left if unary)
    right:  object | None,   # value from right input (None for unary)
    ctx:    ContextID,
) -> list[Token]:
    """
    Execute one dataflow instruction. Returns outbound tokens.
    Paper §3: 'firing' a node.
    """
    op = node.opcode
    lv = node.const_left  if node.const_left  is not None else left
    rv = node.const_right if node.const_right is not None else right

    if op == Opcode.ADD:      result: object = lv + rv  # type: ignore[operator]
    elif op == Opcode.SUB:    result = lv - rv           # type: ignore[operator]
    elif op == Opcode.MUL:    result = lv * rv           # type: ignore[operator]
    elif op == Opcode.DIV:    result = lv / rv           # type: ignore[operator]
    elif op == Opcode.EQ:     result = lv == rv
    elif op == Opcode.IDENTITY: result = lv
    else:                     result = None              # BRANCH/MERGE handled separately

    return [
        Token(value=result, tag=Tag(ctx, s.address), port=s.port)
        for s in node.successors
    ]

# ── BRANCH and MERGE (Conditional Routing) ─────────────────────────────────────

# Paper §3: BRANCH routes a data token to one of two arcs based on a boolean
# control token. MERGE (paper: 'select') picks one of two inputs based on control.
# These are the primitives for if-then-else and loop exit in the dataflow model.

def fire_branch(
    value_token:   Token,
    control_token: Token,
    true_succ:     Successor,
    false_succ:    Successor,
    ctx:           ContextID,
) -> Token:
    """
    Route value token to true or false successor based on boolean control.
    Paper §3: BRANCH node (also called SWITCH in some formulations).
    """
    chosen = true_succ if bool(control_token.value) else false_succ
    return Token(value=value_token.value, tag=Tag(ctx, chosen.address), port=chosen.port)

def fire_merge(
    arriving_token: Token,
    control_bool:   bool,
    succ:           Successor,
    ctx:            ContextID,
) -> Token:
    """
    Nondeterministic merge: forward whichever token arrives first.
    Paper §3: MERGE (or nondeterministic select). Used to reconverge branches.
    """
    return Token(value=arriving_token.value, tag=Tag(ctx, succ.address), port=succ.port)

# ── Context Allocation (Dynamic Activation) ────────────────────────────────────

# Static dataflow cannot handle recursion: a single graph copy means re-entrant
# calls overwrite in-flight tokens. Tagged-token dataflow solves this by creating
# a fresh context (activation label) for each function call, so multiple activations
# of the same graph coexist in the matching store under different context IDs.
# Paper §5: "dynamic dataflow" vs. "static dataflow."

@dataclass
class ContextAllocator:
    """
    Allocates unique context IDs for new function activations.
    Paper §5: context creation / frame allocation.
    In hardware the MIT TTDA used a free-list of context slots.
    """
    _next: ContextID = 0
    _free: list[ContextID] = field(default_factory=list)

    def alloc(self, parent: ContextID | None = None) -> ContextID:
        """Create a new context (activation record label)."""
        if self._free:
            cid = self._free.pop()
        else:
            cid = self._next
            self._next += 1
        return cid                     # paper: new context label c'

    def free(self, cid: ContextID) -> None:
        """Reclaim context when activation completes. Paper §5: frame deallocation."""
        self._free.append(cid)

# ── The Five-Stage Dataflow Pipeline ──────────────────────────────────────────

# Paper §4 describes the MIT TTDA (Tagged-Token Dataflow Architecture) pipeline:
#
#   1. Token Queue       — incoming tokens wait here (network or local)
#   2. Matching Store    — pair tokens with the same tag; buffer singles
#   3. Instruction Fetch — read the instruction at the tag's address
#   4. Execution         — perform the operation; produce result token(s)
#   5. Token Store       — route output tokens back into the Token Queue
#                          or across the network to other processing elements
#
# The pipeline is self-timed: no global clock drives which instruction fires next.
# Throughput is limited by matching-store bandwidth, not instruction latency.

class PipelineStage(Enum):
    TOKEN_QUEUE     = auto()   # paper: token queue — holding area for arriving tokens
    MATCHING        = auto()   # paper: matching store — detect enabled pairs
    FETCH           = auto()   # paper: instruction fetch — retrieve node from code store
    EXECUTE         = auto()   # paper: ALU / execute unit
    TOKEN_STORE     = auto()   # paper: token store / network — route result tokens

# ── I-Structures (Parallel Data Structures) ───────────────────────────────────

# I-structures (Arvind & Nikhil, developed from this work) are arrays whose
# elements start *empty* and can be written at most once. Readers that arrive
# before the write are deferred (they wait as *presence bits* in the slot).
# This eliminates read-write races without locks, allowing arrays to be returned
# from functions before all elements are computed.
#
# Paper §6 / follow-on work: I-structures allow producer-consumer parallelism
# across array elements without any explicit synchronization.

class ISlotState(Enum):
    EMPTY    = auto()   # paper: slot not yet written
    FULL     = auto()   # paper: slot has a value; readers can proceed
    DEFERRED = auto()   # paper: one or more readers arrived before the write

@dataclass
class ISlot:
    state: ISlotState = ISlotState.EMPTY
    value: object     = None
    waiting_readers: list[Token] = field(default_factory=list)  # paper: deferred reads

@dataclass
class IStructure:
    """
    An I-structure array. Elements are write-once; reads block until the write occurs.
    Paper §6: 'I-structures' — the key data-structuring mechanism enabling nonstrict arrays.
    """
    slots: list[ISlot] = field(default_factory=list)

    @classmethod
    def allocate(cls, size: int) -> "IStructure":
        return cls(slots=[ISlot() for _ in range(size)])

    def write(self, index: int, value: object) -> list[Token]:
        """
        Write once. Returns deferred-reader tokens that can now be released.
        Paper §6: 'I-store write'; multiple writes to the same slot are an error.
        A DEFERRED slot has pending readers but no value yet — writing to it is valid.
        """
        slot = self.slots[index]
        assert slot.state in (ISlotState.EMPTY, ISlotState.DEFERRED), \
            "I-structure: multiple writes to same slot"
        slot.value = value
        slot.state = ISlotState.FULL
        released = list(slot.waiting_readers)
        slot.waiting_readers.clear()
        return released    # paper: resume deferred readers

    def read(self, index: int, reader: Token) -> object | None:
        """
        Read slot. Returns value immediately if FULL; otherwise defers the reader.
        Paper §6: 'I-fetch'; returns None to indicate the reader was deferred.
        """
        slot = self.slots[index]
        if slot.state == ISlotState.FULL:
            return slot.value
        slot.waiting_readers.append(reader)  # paper: deferred read — suspend token
        slot.state = ISlotState.DEFERRED
        return None

# ── Parallelism Extraction: Static vs. Dynamic ─────────────────────────────────

# Static dataflow (Dennis & Misunas 1974): at most one token per arc at any time.
# Enables safe execution but limits parallelism to *loop-level* coarse grain.
# Enforced by an 'acknowledge' arc that prevents a new token from entering an arc
# until the previous one has been consumed. Paper §5: "static dataflow graphs."
#
# Dynamic dataflow (this paper): remove the acknowledge arc; use context tags instead.
# Tokens from different activations can be in-flight simultaneously through the same
# graph nodes. Parallelism is limited only by true data dependencies.
# Cost: matching-store space grows with the number of simultaneous activations.

def count_in_flight_tokens(store: MatchingStore) -> int:
    """Count tokens currently waiting in the matching store across all contexts."""
    return len(store.entries)   # paper: 'matching store occupancy' — key resource pressure

# ── Loop Parallelism ──────────────────────────────────────────────────────────

# A loop in the Id language (Arvind's functional language targeting the TTDA)
# is 'unrolled' into a pipeline: all iterations begin before earlier ones finish,
# limited only by loop-carried dependencies. For a loop with no loop-carried deps,
# all iterations can execute in parallel (paper: "full loop parallelism").
#
# The 'loop manager' creates a fresh context for each iteration, launches it,
# and waits for the result. Contexts for different iterations coexist.

def loop_iteration_contexts(n_iters: int, allocator: ContextAllocator) -> list[ContextID]:
    """
    Allocate one context per loop iteration for full parallel unrolling.
    Paper §5: loop contexts — each iteration is a separate dynamic activation.
    """
    return [allocator.alloc() for _ in range(n_iters)]

# ── Simple Worked Example: Dot Product ────────────────────────────────────────

# Dataflow graph for  result = a[0]*b[0] + a[1]*b[1] + ... (partial, 2-element)
#
# Tokens for a[0], b[0], a[1], b[1] arrive independently.
# MUL nodes fire as soon as their pair arrives.
# ADD node fires when both MUL results are ready.
# No program counter; all parallelism is automatic.
#
# Paper §2 example: "the dataflow graph makes data dependencies explicit and
# exploits all available parallelism without the programmer specifying scheduling."

def build_dot_product_graph() -> DataflowGraph:
    """
    Addresses:
      0: MUL(left=a[0], right=b[0]) → ADD port 0
      1: MUL(left=a[1], right=b[1]) → ADD port 1
      2: ADD(left=result0, right=result1) → output (no successor here)
    """
    return {
        0: GraphNode(address=0, opcode=Opcode.MUL, successors=[Successor(2, 0)]),
        1: GraphNode(address=1, opcode=Opcode.MUL, successors=[Successor(2, 1)]),
        2: GraphNode(address=2, opcode=Opcode.ADD, successors=[]),   # output node
    }

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_token_matching() -> None:
    # Show that two tokens with the same tag are matched and cleared from the store.
    store  = MatchingStore()
    ctx    = 42                          # context 42, instruction address 2
    t_left  = Token(value=3.0,  tag=Tag(ctx, 2), port=0)
    t_right = Token(value=4.0,  tag=Tag(ctx, 2), port=1)

    result1 = store.deposit(t_left)      # first token — no match yet
    assert result1 is None
    result2 = store.deposit(t_right)     # second token — match!
    assert result2 is not None
    left_out, right_out = result2
    assert left_out.value  == 3.0
    assert right_out.value == 4.0
    assert len(store.entries) == 0       # pair consumed from store

def test_example_different_contexts_no_cross_match() -> None:
    # Tokens from different activations (contexts) must NOT match each other.
    store  = MatchingStore()
    t0 = Token(value=1.0, tag=Tag(context=0, address=5), port=0)   # activation 0
    t1 = Token(value=2.0, tag=Tag(context=1, address=5), port=0)   # activation 1 (same instr)

    store.deposit(t0)
    store.deposit(t1)
    # Both are waiting in the store independently; they did not match each other.
    assert len(store.entries) == 2       # two distinct entries, one per context

def test_example_fire_add_node() -> None:
    # Fire an ADD node; verify output tokens carry correct tags for successors.
    node = GraphNode(
        address=10,
        opcode=Opcode.ADD,
        successors=[Successor(address=20, port=0)],
    )
    out_tokens = fire(node, left=3.0, right=4.0, ctx=99)
    assert len(out_tokens) == 1
    tok = out_tokens[0]
    assert tok.value == 7.0
    assert tok.tag   == Tag(99, 20)      # result tagged for destination instruction 20
    assert tok.port  == 0

def test_example_context_alloc_free() -> None:
    # Each function call allocates a fresh context; releasing it makes the ID reusable.
    alloc = ContextAllocator()
    c0 = alloc.alloc(parent=None)
    c1 = alloc.alloc(parent=None)
    assert c0 != c1                      # distinct activations have distinct IDs
    alloc.free(c0)
    c2 = alloc.alloc(parent=None)
    assert c2 == c0                      # reclaimed slot reused (free-list behavior)

def test_example_istructure_write_before_read() -> None:
    # Normal case: write then read immediately returns the value.
    arr = IStructure.allocate(3)
    released = arr.write(1, 42)
    assert released == []                # no deferred readers
    val = arr.read(1, Token(None, Tag(0, 0), 0))
    assert val == 42

def test_example_istructure_deferred_read() -> None:
    # Read before write: reader is suspended; write releases it.
    arr    = IStructure.allocate(3)
    reader = Token(value=None, tag=Tag(context=7, address=99), port=0)
    val    = arr.read(0, reader)
    assert val is None                   # reader deferred — slot not yet written
    assert arr.slots[0].state == ISlotState.DEFERRED

    released = arr.write(0, "hello")
    assert len(released) == 1            # deferred reader now released
    assert released[0] is reader         # same token object returned
    assert arr.slots[0].state == ISlotState.FULL  # type: ignore[comparison-overlap]

def test_example_dot_product_graph_tokens() -> None:
    # Simulate the matching and firing of a 2-element dot product graph.
    graph = build_dot_product_graph()
    store = MatchingStore()
    ctx   = 0

    # Tokens for a[0]=2, b[0]=3, a[1]=4, b[1]=5
    inputs = [
        Token(2.0, Tag(ctx, 0), port=0),   # a[0] → MUL node 0 left port
        Token(3.0, Tag(ctx, 0), port=1),   # b[0] → MUL node 0 right port
        Token(4.0, Tag(ctx, 1), port=0),   # a[1] → MUL node 1 left port
        Token(5.0, Tag(ctx, 1), port=1),   # b[1] → MUL node 1 right port
    ]

    fired_results: list[float] = []
    for tok in inputs:
        pair = store.deposit(tok)
        if pair is not None:
            l, r = pair
            node = graph[l.tag.address]
            out_toks = fire(node, left=l.value, right=r.value, ctx=ctx)
            fired_results.append(float(out_toks[0].value))  # type: ignore[arg-type]

    # Both MUL results should be available; ADD not yet fired (still in store)
    assert sorted(fired_results) == [6.0, 20.0]   # 2*3=6, 4*5=20

def test_example_loop_parallel_contexts() -> None:
    # 10-iteration loop creates 10 independent contexts.
    alloc   = ContextAllocator()
    parent  = alloc.alloc()
    iters   = loop_iteration_contexts(10, alloc)
    assert len(iters)    == 10
    assert len(set(iters)) == 10              # all distinct
    assert parent not in iters                # parent context is separate

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: U-Interpreter — the MIT software simulator for tagged-token execution
#            used before TTDA hardware existed; simulation details don't add insight
# uncovered: code store organization — how instruction graphs are laid out in memory
#            and fetched; implementation detail, not the paper's contribution
# uncovered: token format bit-level encoding — hardware register layout (16+32+1 bits)
#            shown in paper; a Python int suffices to convey the concept
# uncovered: network topology for multi-PE TTDA — routing between processing elements
#            is an engineering concern; the logical model is captured above
# uncovered: Id language semantics and compiler — Id is Arvind's companion language;
#            only the graph representation (the paper's focus) is modeled here
# uncovered: garbage collection / context reclamation protocol — complex protocol for
#            detecting when all tokens in a context have been consumed; not the core idea
# uncovered: performance measurements and benchmarks — numerical results from
#            simulations; no code adds insight beyond the architectural model above
