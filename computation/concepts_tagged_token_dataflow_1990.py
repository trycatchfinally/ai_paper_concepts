"""
Arvind and Nikhil (1990) — "Executing a Program on the MIT Tagged-Token Dataflow Architecture"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Union
from collections import deque
import numpy as np

# ── §II. Programming in Id ─────────────────────────────────────────────────────

# Id's determinacy guarantee: results depend only on inputs, not schedule (§II).
# The Church-Rosser property of functional languages ensures this automatically.

class IStructureState(Enum):
    """Presence-bit states for each cell in I-structure memory (§III-C1)."""
    ABSENT  = auto()   # paper: 'absent' — location initialized but unwritten
    WAITING = auto()   # paper: 'waiting' — one or more deferred reads queued
    PRESENT = auto()   # paper: 'present' — value has been written exactly once

@dataclass
class IStructureCell:
    """
    One cell of I-structure storage (§III-C1, Fig. 7).
    Write-once semantics: writing to a PRESENT cell is a run-time error.
    """
    state:         IStructureState = IStructureState.ABSENT
    value:         Optional[int]   = None
    deferred_tags: list[int]       = field(default_factory=list)
    # paper: 'deferred read requests area' — linked list of tags waiting for the value

@dataclass
class IStructure:
    """
    A parallel array whose elements can be read before all elements are written (§II-B).
    The paper calls this 'nonstrict' data structure semantics.
    Tokens carry only a descriptor (pointer) to the structure, never the whole array (§III-C).
    """
    cells:       list[IStructureCell]
    lower_bound: int   # paper: index bound 'l'
    upper_bound: int   # paper: index bound 'u'

    @classmethod
    def allocate(cls, lower: int, upper: int) -> IStructure:
        """Corresponds to Id: '{ A = array(l,u) ... }'. All cells start ABSENT."""
        size = upper - lower + 1
        return cls(cells=[IStructureCell() for _ in range(size)],
                   lower_bound=lower, upper_bound=upper)

    def i_fetch(self, index: int, continuation_tag: int) -> Optional[int]:
        """
        Split-phase read (§III-C2, §IV-B2).
        If PRESENT: return value immediately.
        If ABSENT/WAITING: defer — queue the continuation tag and return None.
        The processor can execute other instructions during the 'memory fetch' interval.
        """
        cell = self.cells[index - self.lower_bound]
        if cell.state == IStructureState.PRESENT:
            return cell.value
        # Transition ABSENT -> WAITING; append deferred reader
        cell.state = IStructureState.WAITING
        cell.deferred_tags.append(continuation_tag)
        return None   # caller must handle the deferral

    def i_store(self, index: int, value: int) -> list[int]:
        """
        Write-once store (§III-C3).
        Returns the list of continuation tags that were waiting (to be sent the value).
        Raises on a second write — I-structure semantics disallow multiple writes.
        """
        cell = self.cells[index - self.lower_bound]
        if cell.state == IStructureState.PRESENT:
            raise RuntimeError("I-structure write-once violation")
        waiting = list(cell.deferred_tags)
        cell.value = value
        cell.state = IStructureState.PRESENT
        cell.deferred_tags.clear()
        return waiting   # caller forwards value to each waiting tag

# ── §III-A. Tokens and the Basic Firing Rule ───────────────────────────────────

@dataclass(frozen=True)
class Tag:
    """
    The tag on a token (§III-B1).
    context: identifies the function activation (paper: 'c') — analogous to a frame pointer.
    address: instruction address within the code block (paper: 's').
    Together c.s is the 'tag' that the wait-match unit uses for rendezvous (§IV-B2).
    """
    context: int   # paper: 'c' — activation / frame identifier
    address: int   # paper: 's' — instruction offset within the code block

@dataclass
class Token:
    """
    The unit of data flow between operators (§III-A).
    format: (context c, destination s, datum u, port p) — see §III-B1.
    port distinguishes left vs. right input of a dyadic operator.
    """
    tag:   Tag
    datum: Union[int, float, None]
    port:  int = 0   # paper: 'p' — 0 = left, 1 = right

# ── §III-B1. Context and the Tagged-Token Firing Rule ─────────────────────────

@dataclass
class WaitMatchUnit:
    """
    The rendezvous point for pairs of tokens destined for dyadic operators (§IV-B2).
    Semantically an associative memory keyed by tag; implemented with hashing.
    A monadic token bypasses this unit entirely and goes straight to instruction fetch.
    """
    pool: dict[Tag, Token] = field(default_factory=dict)

    def match(self, incoming: Token) -> Optional[tuple[Token, Token]]:
        """
        Insert the incoming token and check for its partner.
        Returns a matched (left, right) pair when both operands for a dyadic op arrive
        with the same tag. The context component of the tag ensures tokens from different
        activations are never confused — the core invariant of tagged-token dataflow.
        """
        if incoming.tag in self.pool:
            partner = self.pool.pop(incoming.tag)
            left, right = (incoming, partner) if incoming.port == 0 else (partner, incoming)
            return (left, right)
        self.pool[incoming.tag] = incoming
        return None   # token deposited to wait

# ── §III-B2. Function Linkage: Contexts, Change-tag, Extract-tag ───────────────

@dataclass
class Instruction:
    """
    Encoded instruction in program memory (§IV-B1, Fig. 19).
    opcode:       the operation (add, mul, switch, i-fetch, …)
    literal:      immediate constant or offset into constant area
    destinations: list of (offset_from_current_address, port) pairs for output tokens
    """
    opcode:       str
    literal:      Optional[int]         = None
    destinations: list[tuple[int, int]] = field(default_factory=list)

@dataclass
class Context:
    """
    A specific invocation of a code block (§IV-B1).
    CBR: code block register — base address in program memory.
    DBR: database register  — base address in constant memory.
    Together the CBR/DBR pair IS the context identifier in the TTDA.
    The Monsoon successor (§V-C) replaces CBR/DBR with a single frame pointer.
    """
    cbr: int   # code block register; paper: 'code block register (CBR)'
    dbr: int   # database register;   paper: 'database register (DBR)'

def extract_tag(context: int, return_address: int) -> Tag:
    """
    Extract-tag_r (§III-B2): monadic; produces a return continuation tag c.r.
    Used by a caller to construct the token the callee sends results back to.
    """
    return Tag(context=context, address=return_address)

def change_tag(value: Union[int, float], callee_context: int,
               target_address: int) -> Token:
    """
    Change-tag_j (§III-B2): dyadic; re-addresses a token to a different context.
    Used to send arguments from caller to callee, and results from callee to caller.
    destination is callee's base + j for the jth argument.
    """
    return Token(tag=Tag(context=callee_context, address=target_address), datum=value)

# ── §III-C. I-Structure Allocation via the Storage Manager ────────────────────

@dataclass
class ManagerRequest:
    """
    One entry in the serializing queue (§III-I, Fig. 15).
    Clients atomically append to the tail via an 'exchange' operation on the
    indirection cell m (the paper's atomic swap on an I-structure cell).
    """
    request_type:      str              # 'allocate' | 'deallocate'
    callee_name:       Optional[str]    # for context allocation requests
    return_tag:        Optional[Tag]    # continuation for the manager's response
    size:              Optional[int]    # for storage allocation requests
    extra_info:        dict[str, int]   = field(default_factory=dict)

@dataclass
class ManagerQueue:
    """
    The serializing input queue shared by all clients of a resource manager (§III-I).
    The manager processes requests in FIFO order, suspending automatically when the
    queue is empty (reading the absent slot at the tail blocks until a client enqueues).
    Nondeterministic client enqueue order preserves determinacy because the manager
    only processes one request at a time — no interleaved mutations of shared state.
    """
    _q: deque[ManagerRequest] = field(default_factory=deque)

    def enqueue(self, req: ManagerRequest) -> None:
        self._q.append(req)

    def dequeue(self) -> Optional[ManagerRequest]:
        return self._q.popleft() if self._q else None   # None models the 'absent' suspension

# ── §III-D. Well-Behaved Graphs and Signals ───────────────────────────────────

@dataclass
class SyncTree:
    """
    A binary tree of dyadic synchronization operators (§III-D).
    Each node emits a signal token after receiving tokens on both inputs.
    Used to detect termination of a composite graph so its context can be reclaimed.
    Signals carry no meaningful value — they are purely a liveness certificate.
    """
    arity: int   # number of leaf signals to merge

    def depth(self) -> int:
        """Tree depth = ceil(log2(arity)); controls the synchronization latency."""
        import math
        return math.ceil(math.log2(max(self.arity, 1)))

# ── §III-E. Code Blocks and Triggers ──────────────────────────────────────────

@dataclass
class CodeBlock:
    """
    The unit of dynamic work distribution on the TTDA (§III-E).
    A code block corresponds to one user-defined function or inner loop.
    Allocation decisions (which PE to run on) are taken per code block, not per
    instruction — refuting the misconception that TTDA schedules at instruction level.
    trigger_port: the designated input that starts computation (often the return continuation).
    termination_signal_port: the designated output that signals the block is done.
    """
    name:                   str
    instructions:           list[Instruction]
    trigger_port:           int = 0
    termination_signal_port: int = 0

# ── §III-F. Closures and Higher-Order Functions ────────────────────────────────

@dataclass
class Closure:
    """
    Representation of a partially-applied function value (§III-F, Fig. 10).
    Partial application of a function of arity n to j arguments produces a closure
    with n-j arguments remaining. Full application triggers a real function call.
    Closures are themselves implemented using I-structures so the argument list
    can be built nonstrict: the closure cell is returned before all args are present.
    """
    entry_address:     int          # paper: 'entry address of the function f'
    arity:             int          # paper: 'arity n'
    args_remaining:    int          # paper: 'n - j'
    collected_args:    list[int]    # paper: 'list of j argument values collected so far'

def apply(closure: Closure, next_arg: int) -> Union[Closure, str]:
    """
    The dyadic 'apply schema' (§III-F).
    Returns a new (more saturated) closure for partial applications,
    or the string 'INVOKE' signalling that a full call should be performed.
    New closure cells share the first j collected args — no copying.
    """
    if closure.args_remaining > 1:
        return Closure(
            entry_address=closure.entry_address,
            arity=closure.arity,
            args_remaining=closure.args_remaining - 1,
            collected_args=closure.collected_args + [next_arg],
        )
    return "INVOKE"   # caller dispatches via the call/return linkage of §III-B2

# ── §III-G. Conditionals: Switch and Merge Operators ──────────────────────────

def switch(condition: bool, value: int) -> tuple[Optional[int], Optional[int]]:
    """
    The switch operator (§III-G, Fig. 12).
    Routes the token to the T output if condition is True, F output otherwise.
    Not well-behaved in isolation (produces on only one output) but well-behaved
    within the structured conditional schema together with the merge (θ) operator.
    """
    if condition:
        return (value, None)   # T output carries the token
    return (None, value)       # F output carries the token

def merge(t_token: Optional[int], f_token: Optional[int]) -> Optional[int]:
    """
    The θ (merge) operator (§III-G).
    Passes whichever arm produced a token; exactly one arm fires per conditional.
    θ is a notational device — in the encoding, outputs from both arms go
    directly to the appropriate destination without an actual θ node.
    """
    assert (t_token is None) != (f_token is None), "exactly one arm must fire"
    return t_token if t_token is not None else f_token

# ── §III-H. Loops: Circulating Variables, Constants, Throttling ───────────────

@dataclass
class LoopContext:
    """
    Per-iteration context for a loop (§III-H2).
    The TTDA pre-allocates a contiguous block of contexts c0..c_{k-1} for the loop
    so that up to k iterations can be in flight simultaneously (loop throttling, §III-H3).
    D operator: increments iteration number from c_i to c_{i+1}.
    D-reset operator: resets iteration number back to c_0.
    """
    base_context:    int   # c_0 — the context for iteration 0
    iteration:       int   # current iteration index i
    max_iterations:  int   # k — the throttle bound (number of pre-allocated contexts)

    def d_advance(self) -> LoopContext:
        """D operator: context tag incremented modulo k (§III-H3)."""
        return LoopContext(self.base_context,
                           (self.iteration + 1) % self.max_iterations,
                           self.max_iterations)

    def d_reset(self) -> LoopContext:
        """D-reset operator: return to c_0 context (§III-H2)."""
        return LoopContext(self.base_context, 0, self.max_iterations)

@dataclass
class ConstantArea:
    """
    The loop's constant area in its frame (§III-H1).
    Loop constants (invariant values like array descriptors) are stored here by the
    loop prelude graph before the body executes. Within the body, each reference to
    a loop constant is compiled to a memory fetch from the constant area — avoiding
    the overhead of circulating them as tokens on each iteration.
    """
    values: dict[str, int] = field(default_factory=dict)

    def store(self, name: str, value: int) -> None:
        self.values[name] = value

    def fetch(self, name: str) -> int:
        return self.values[name]

# ── §IV-A/B. Processing Element Pipeline ──────────────────────────────────────

@dataclass
class PipelineStage:
    """
    Conceptual stages of the TTDA main pipeline (§IV-B2, Fig. 18).
    Each token flows through these stages in order; stages share no state so
    there are no reservation bits or pipeline hazards.

    wait_match   — rendezvous dyadic operands by tag (associative lookup / hashing)
    instr_fetch  — load instruction from program memory using CBR + offset
    alu          — execute the opcode; compute-tag unit re-addresses output tokens
    form_tokens  — package (datum, tag) pairs into result tokens
    route        — send to: same PE | I-structure unit | remote PE (via n-cube network)
    """
    wait_match:  WaitMatchUnit = field(default_factory=WaitMatchUnit)

    def execute_monadic(self, token: Token, instr: Instruction) -> list[Token]:
        """Monadic tokens skip wait-match; go straight to fetch/ALU/form (§IV-B2)."""
        return self._execute(token.datum, None, token.tag.context, instr)

    def execute_dyadic(self, left: Token, right: Token, instr: Instruction) -> list[Token]:
        """Matched pair from wait-match unit; forwarded to fetch/ALU/form (§IV-B2)."""
        return self._execute(left.datum, right.datum, left.tag.context, instr)

    def _execute(self, left_val: object, right_val: object,
                 context: int, instr: Instruction) -> list[Token]:
        """Stub: real ALU + compute-tag + form-tokens logic."""
        result: object = None
        if instr.opcode == "add" and isinstance(left_val, (int, float)) and isinstance(right_val, (int, float)):
            result = left_val + right_val
        elif instr.opcode == "mul" and isinstance(left_val, (int, float)) and isinstance(right_val, (int, float)):
            result = left_val * right_val
        # compute-tag: re-address outputs using CBR + destination offsets
        typed_result: Union[int, float, None] = result if isinstance(result, (int, float)) else None
        return [Token(tag=Tag(context=context, address=dest_offset), datum=typed_result, port=port)
                for (dest_offset, port) in instr.destinations]

# ── §IV-C. Multiprocessor Distribution and the MAP Register ───────────────────

@dataclass
class MAPRegister:
    """
    Per-code-block hash function controlling token routing across PE's (§IV-C).
    Loaded at procedure activation time alongside the CBR and DBR.
    Allows a single code block to be spread across a group of PE's:
    different iterations of a loop go to different PE's based on a tag hash.
    The program does not need recompilation for different machine configurations
    because the dataflow graph is independent of the mapping scheme.
    """
    num_pes:    int
    hash_shift: int = 4   # implementation-defined bit shift for the hash

    def route(self, tag: Tag) -> int:
        """Determine which PE should receive a token based on its tag (§IV-C)."""
        return (tag.context ^ (tag.address >> self.hash_shift)) % self.num_pes

# ── §V-C. Monsoon: Frame-Based Evolution of the TTDA ─────────────────────────

@dataclass
class MonsoonToken:
    """
    Token format for the Monsoon successor architecture (§V-C).
    Format: (S, R, u, p) replacing the TTDA's (c, s, u, p).
    S: instruction pointer in program memory (not an offset from a CBR).
    R: frame pointer — directly addresses the wait-match storage for this activation.
    This eliminates CBR/DBR registers and makes wait-match a fast directly-addressed
    memory rather than the TTDA's potentially slow associative memory.
    """
    S:    int                    # instruction address (paper: 'S')
    R:    int                    # frame pointer (paper: 'R')
    u:    Union[int, float]      # datum
    p:    int = 0                # port (0=left, 1=right)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_istructure_read_write() -> None:
    """Illustrates write-once semantics and deferred read (§III-C1)."""
    arr = IStructure.allocate(1, 3)
    # Read before write: deferred
    result = arr.i_fetch(index=1, continuation_tag=42)
    assert result is None
    assert arr.cells[0].state == IStructureState.WAITING
    assert 42 in arr.cells[0].deferred_tags
    # Write: wakes deferred readers
    woken = arr.i_store(index=1, value=99)
    assert woken == [42]
    assert arr.cells[0].value == 99
    # Second write must raise
    try:
        arr.i_store(index=1, value=0)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass

def test_example_wait_match_rendezvous() -> None:
    """
    Illustrates that tokens from different activations (contexts) never match (§III-B1).
    Two tokens for the same instruction address but different contexts stay separate.
    """
    wm = WaitMatchUnit()
    t1 = Token(tag=Tag(context=1, address=10), datum=3, port=0)
    t2 = Token(tag=Tag(context=2, address=10), datum=7, port=1)   # different context
    assert wm.match(t1) is None   # deposited
    assert wm.match(t2) is None   # different context; also deposited, no match
    # Same context matches
    t3 = Token(tag=Tag(context=1, address=10), datum=5, port=1)
    pair = wm.match(t3)
    assert pair is not None
    left, right = pair
    assert left.datum == 3
    assert right.datum == 5

def test_example_closure_partial_application() -> None:
    """
    Shows partial application building a closure and eventual full-arity invocation (§III-F).
    Mirrors the Id expression 'vsum d' that produces a move-point function (§II-C).
    """
    # vsum has arity 2; apply d as the first argument
    vsum_closure = Closure(entry_address=100, arity=2, args_remaining=2, collected_args=[])
    result = apply(vsum_closure, next_arg=5)   # partial application
    assert isinstance(result, Closure)
    assert result.args_remaining == 1
    assert result.collected_args == [5]
    # Apply second argument: full invocation
    result2 = apply(result, next_arg=7)
    assert result2 == "INVOKE"

def test_example_loop_throttle_context() -> None:
    """
    Illustrates how D and D-reset manage loop iteration contexts (§III-H2/H3).
    With k=4, iteration contexts cycle 0->1->2->3->0.
    """
    ctx = LoopContext(base_context=10, iteration=0, max_iterations=4)
    ctx1 = ctx.d_advance()
    ctx2 = ctx1.d_advance()
    ctx3 = ctx2.d_advance()
    ctx_wrap = ctx3.d_advance()   # wraps back to iteration 0
    assert ctx_wrap.iteration == 0
    reset = ctx3.d_reset()
    assert reset.iteration == 0

def test_example_switch_merge_conditional() -> None:
    """
    Shows the switch/merge schema for a conditional (§III-G).
    Exactly one arm fires; the other produces None.
    """
    # True branch fires
    t_out, f_out = switch(condition=True, value=42)
    assert t_out == 42
    assert f_out is None
    merged = merge(t_out, f_out)
    assert merged == 42
    # False branch fires
    t_out2, f_out2 = switch(condition=False, value=99)
    assert t_out2 is None
    merged2 = merge(t_out2, f_out2)
    assert merged2 == 99

def test_example_map_register_routing() -> None:
    """
    Shows that the MAP register distributes different tags across PE's (§IV-C).
    Tags with different contexts route to different PE's (load balancing).
    """
    mapper = MAPRegister(num_pes=4)
    destinations = {mapper.route(Tag(context=c, address=0)) for c in range(16)}
    # With 16 different contexts and 4 PEs, all 4 should be reachable
    assert len(destinations) == 4

def test_example_manager_serializing_queue() -> None:
    """
    Illustrates the manager's serializing queue (§III-I, Fig. 15).
    Multiple clients enqueue requests; manager processes in FIFO order.
    """
    mq = ManagerQueue()
    req1 = ManagerRequest("allocate", "ip", Tag(1, 20), None)
    req2 = ManagerRequest("allocate", "vsum", Tag(2, 30), None)
    mq.enqueue(req1)
    mq.enqueue(req2)
    out1 = mq.dequeue()
    out2 = mq.dequeue()
    assert out1 is req1
    assert out2 is req2
    # Empty queue: manager suspends (returns None, modeling absent I-structure slot)
    assert mq.dequeue() is None

def test_example_monsoon_token_format() -> None:
    """
    Illustrates the Monsoon token format vs. TTDA (§V-C).
    S is a direct instruction pointer; R is a frame pointer to wait-match storage.
    No CBR/DBR registers needed — the frame pointer IS the context.
    """
    tok = MonsoonToken(S=1024, R=512, u=3.14, p=0)
    # R + instruction-encoded offset r directly addresses the wait-match location
    r_offset = 8   # encoded in the instruction (§V-C)
    wait_match_address = tok.R + r_offset
    assert wait_match_address == 520

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Id language syntax and rewrite-rule semantics — code adds no insight beyond what text explains
# uncovered: dataflow graph compilation of inner-product For-loop — figure-level detail; pseudocode would duplicate the paper figures without adding conceptual clarity
# uncovered: loop throttling deadlock analysis — a reachability argument, not a data structure or algorithm
# uncovered: get-context / get-storage operator expansion into manager calls — protocol detail; sufficiently captured by ManagerQueue
# uncovered: n-cube packet network routing between PE's and I-structure units — network topology engineering detail outside the paper's main contribution
# uncovered: ETL Sigma-1 and Manchester machine comparisons — historical survey; no model needed
# uncovered: SISAL / Lucid / Id language comparisons — prose comparison; no code structure to capture
# uncovered: mathematical well-behavedness inductive proof — existence argument; graph construction rules convey the idea without code
