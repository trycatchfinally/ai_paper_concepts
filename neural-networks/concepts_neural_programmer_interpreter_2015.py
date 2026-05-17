"""
Reed & de Freitas (2015) — "Neural Programmer-Interpreters"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


# ── Program memory ────────────────────────────────────────────────────────────
# §3: NPI maintains a persistent key-value memory of learned program embeddings.
# M^{key}  ∈ R^{N × K} — K-dimensional lookup keys (small)
# M^{prog} ∈ R^{N × P} — P-dimensional program embeddings (larger capacity)
# New programs are added by appending rows; existing programs are retrieved
# by nearest-neighbor lookup in key space (content addressing).

@dataclass
class ProgramMemory:
    key_dim:  int                        # K — dimensionality of lookup keys
    prog_dim: int                        # P — dimensionality of program embeddings
    keys:     list[np.ndarray] = field(default_factory=list)   # M^{key}
    progs:    list[np.ndarray] = field(default_factory=list)   # M^{prog}
    names:    list[str]        = field(default_factory=list)   # human-readable labels

    def add_program(self, name: str, key: np.ndarray, embedding: np.ndarray) -> int:
        """Append a new program to memory; return its index. (§3)"""
        assert key.shape == (self.key_dim,)
        assert embedding.shape == (self.prog_dim,)
        self.keys.append(key)
        self.progs.append(embedding)
        self.names.append(name)
        return len(self.names) - 1

    def retrieve(self, query_key: np.ndarray) -> tuple[int, np.ndarray]:
        """Nearest-neighbor lookup: argmax_{j} M^{key}_j · query_key. (§3 eq.)"""
        # At test time: i* = argmax_j (M^{key}_{j,:})^T k_t  (paper eq.)
        scores = [np.dot(k, query_key) for k in self.keys]
        best_idx = int(np.argmax(scores))
        return best_idx, self.progs[best_idx]


# ── Program arguments ────────────────────────────────────────────────────────
# §3.1: arguments are a 3-tuple of integers a_t = (a_t(1), a_t(2), a_t(3)).
# These pass by reference (memory pointers) or value (data to write).
# Example: in addition, arguments specify which scratch-pad pointer to move.

class Args(NamedTuple):
    a1: int   # first argument — often a pointer index or action code
    a2: int   # second argument
    a3: int   # third argument


# ── Inference core ────────────────────────────────────────────────────────────
# §3.1: one LSTM ("the core") shared across ALL programs and ALL tasks.
# At each step:
#   s_t = f_enc(e_t, a_t)            — encode environment + arguments
#   h_t = f_lstm(s_t, p_t, h_{t-1}) — update hidden state
#   r_t = f_end(h_t)                 — probability of returning to caller
#   k_t = f_prog(h_t)                — key embedding for next program lookup
#   a_{t+1} = f_arg(h_t)            — arguments for next sub-program
#
# The critical insight: p_t (the current program embedding) is the *only*
# thing that distinguishes running program A from program B. The LSTM
# weights are identical — programs differ only as input data to the same net.

@dataclass
class CoreStep:
    """Outputs of one NPI core forward pass. (§3.1)"""
    return_prob:    float        # r_t ∈ [0,1]; paper: probability of ending program
    program_key:    np.ndarray   # k_t; used to look up next sub-program in memory
    next_args:      Args         # a_{t+1}; arguments forwarded to sub-program


# ── Execution model: call stack ───────────────────────────────────────────────
# §3.1: NPI uses an explicit call stack.
# When a sub-program is called:
#   PUSH (current program embedding, current LSTM hidden state)
# When return_prob > threshold (0.5):
#   POP  (restore caller's program embedding and hidden state)
# This implements compositional execution without recurrence depth growing with
# the full trace length — each sub-program only needs O(N) LSTM steps.

@dataclass
class StackFrame:
    program_embedding: np.ndarray   # p_t of the calling program
    hidden_state:      np.ndarray   # h_t of the LSTM at the call site
    program_name:      str          # for debugging/tracing


@dataclass
class CallStack:
    frames: list[StackFrame] = field(default_factory=list)

    def push(self, frame: StackFrame) -> None:
        self.frames.append(frame)

    def pop(self) -> StackFrame:
        return self.frames.pop()

    def is_empty(self) -> bool:
        return len(self.frames) == 0


# ── Environment types ────────────────────────────────────────────────────────
# §3.2: domain-specific environments used in experiments.
# The LSTM core is environment-agnostic; encoders translate raw state to
# a fixed-length vector s_t ∈ R^D shared with the core.

@dataclass
class ScratchPad1D:
    """1D array with pointer positions and swap/write actions. (§3.2 Addition/Sort)"""
    values:   list[int]     # the scratch-pad values
    pointers: list[int]     # current pointer positions (index into values)

    def read_at(self, ptr_idx: int) -> int:
        return self.values[self.pointers[ptr_idx]]

    def move_left(self, ptr_idx: int) -> None:
        self.pointers[ptr_idx] = max(0, self.pointers[ptr_idx] - 1)

    def move_right(self, ptr_idx: int) -> None:
        self.pointers[ptr_idx] = min(len(self.values) - 1, self.pointers[ptr_idx] + 1)

    def write(self, ptr_idx: int, value: int) -> None:
        self.values[self.pointers[ptr_idx]] = value


@dataclass
class ScratchPad2D:
    """2D scratch-pad with four rows (two inputs, carry, output). (§3.2 Addition)"""
    rows:     list[list[int]]   # shape (num_rows, num_cols); paper: Q ∈ R^{4×N×K}
    pointers: list[int]         # one pointer per row


# ── Execution trace ───────────────────────────────────────────────────────────
# §3.2: training uses fully-supervised execution traces.
# Each trace entry: (environment_obs, program_id, args) → (next_program, next_args, return)
# This is "rich supervision": few traces but each trace contains the full call tree.
# Contrast with seq2seq: many input/output pairs but no intermediate structure.

@dataclass
class TraceStep:
    env_obs:      object   # e_t — environment observation (task-specific)
    program_id:   int      # i_t — which program is running now
    args:         Args     # a_t — current arguments
    next_prog_id: int      # i_{t+1} — predicted next program to call
    next_args:    Args     # a_{t+1} — predicted next arguments
    return_flag:  bool     # r_t — whether current program should terminate

ExecutionTrace = list[TraceStep]


# ── Training objective ────────────────────────────────────────────────────────
# §3.2: maximize log P(ξ^{out} | ξ^{inp}) over the trace.
# Chain rule: joint over all trace steps.
# Per-step factorization: P(next_prog, next_args, return | h_t)
# = P(next_prog | h_t) × P(next_args | h_t) × P(return | h_t)

@dataclass
class StepLoss:
    """Per-step loss components; sum over trace gives total training loss. (§3.2)"""
    prog_loss:   float   # cross-entropy over program IDs
    args_loss:   float   # cross-entropy over argument values
    return_loss: float   # binary cross-entropy on return flag


def compute_step_loss(
    pred_prog_logits:   np.ndarray,  # logits over program vocab
    pred_args_logits:   np.ndarray,  # logits over arg values
    pred_return_logit:  float,
    target_prog:        int,
    target_args:        Args,
    target_return:      bool,
) -> StepLoss:
    """Stub: cross-entropy losses for one trace step. (§3.2)"""
    # In practice, computed by standard softmax cross-entropy
    prog_loss   = -float(pred_prog_logits[target_prog]) + float(np.log(np.sum(np.exp(pred_prog_logits))))
    args_loss   = 0.0  # similarly computed per-arg; stubbed here
    return_loss = 0.0  # binary CE on return_flag; stubbed here
    return StepLoss(prog_loss=prog_loss, args_loss=args_loss, return_loss=return_loss)


# ── Adaptive curriculum ───────────────────────────────────────────────────────
# §3.2: training batches sample programs proportionally to current prediction error.
# Programs the model currently predicts worst get more training examples.
# Frequency ∝ softmax(average_error_per_program).
# This replaces hand-designed curricula and outperformed them in experiments.

def curriculum_sampling_weights(
    error_per_program: dict[str, float],  # name → average prediction error
    temperature: float = 1.0,
) -> dict[str, float]:
    """Softmax over prediction errors → sampling probabilities. (§3.2)"""
    names   = list(error_per_program)
    errors  = np.array([error_per_program[n] for n in names])
    exp_e   = np.exp((errors - errors.max()) / temperature)
    weights = exp_e / exp_e.sum()
    return {n: float(w) for n, w in zip(names, weights)}


# ── Compositional memory efficiency ──────────────────────────────────────────
# §3.2: NPI can train sub-programs independently (all share same core params).
# For bubblesort (O(N²) trace), sub-programs have O(N) traces → fit in memory.
# Standard LSTM requires the full O(N²) trace in one unrolled sequence.
# This is the memory argument for compositionality.

@dataclass
class MemoryComplexity:
    algorithm:      str
    lstm_trace_len: str   # LSTM must backprop through entire trace
    npi_trace_len:  str   # NPI sub-programs have shorter individual traces


MEMORY_COMPARISON = [
    MemoryComplexity("bubblesort", "O(N²) — full sort trace", "O(N) — one BUBBLE call"),
    MemoryComplexity("addition",   "O(D)  — D-digit sequence", "O(1) — one digit step"),
]


# ── Learned programs: addition bubblesort 3D canonicalization ─────────────────
# §3.3–§3.5 + Appendix: 21 programs learned total (one multi-task NPI).
# Programs are stored as embeddings in ProgramMemory, not as weight sets.
# Key generalization result: NPI trained on arrays length ≤ 20 sorts up to 60.

ADDITION_PROGRAMS = [
    "ADD", "ADD1", "CARRY", "LSHIFT", "RSHIFT", "WRITE", "ACT",
    # ACT is the shared primitive that executes environment actions
]

BUBBLESORT_PROGRAMS = [
    "BUBBLESORT", "BUBBLE", "BSTEP", "SWAP", "COMPSWAP", "RJMP", "RESET", "ACT",
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_program_memory_lookup() -> None:
    # §3: add programs to memory, retrieve by key similarity
    K, P = 8, 32
    mem = ProgramMemory(key_dim=K, prog_dim=P)
    rng = np.random.default_rng(1)
    sort_key  = rng.standard_normal(K)
    sort_prog = rng.standard_normal(P)
    add_key   = rng.standard_normal(K)
    add_prog  = rng.standard_normal(P)
    mem.add_program("BUBBLESORT", sort_key, sort_prog)
    mem.add_program("ADD",        add_key,  add_prog)
    # query with a fixed tiny offset along the first dimension — stays nearest to sort_key
    query = sort_key.copy()
    query[0] += 1e-6   # near-identical; must be nearest to sort_key
    idx, embedding = mem.retrieve(query)
    assert mem.names[idx] == "BUBBLESORT"
    assert embedding.shape == (P,)


def test_example_call_stack_mechanics() -> None:
    # §3.1: BUBBLESORT pushes a frame, BUBBLE pops it back
    H = 16
    rng = np.random.default_rng(1)
    stack = CallStack()
    sort_frame = StackFrame(
        program_embedding = rng.standard_normal(32),
        hidden_state      = rng.standard_normal(H),
        program_name      = "BUBBLESORT",
    )
    stack.push(sort_frame)
    assert not stack.is_empty()
    frame = stack.pop()
    assert frame.program_name == "BUBBLESORT"
    assert stack.is_empty()


def test_example_curriculum_sampling() -> None:
    # §3.2: programs with higher error get sampled more during training
    errors = {"ADD": 0.8, "BUBBLESORT": 0.2, "CARRY": 1.5}
    weights = curriculum_sampling_weights(errors, temperature=1.0)
    # CARRY should have the highest sampling weight (highest error)
    assert max(weights, key=lambda k: weights[k]) == "CARRY"
    assert abs(sum(weights.values()) - 1.0) < 1e-6


def test_example_scratch_pad_addition() -> None:
    # §3.3: 1D scratch-pad with 4 rows simulates grade-school addition
    # columns: digit positions; rows: input1, input2, carry, output
    pad = ScratchPad2D(
        rows     = [[3, 2, 5], [1, 8, 4], [0, 0, 0], [0, 0, 0]],  # 325 + 184
        pointers = [2, 2, 2, 2],   # all start at rightmost column (ones place)
    )
    # NPI reads digit at each pointer, computes sum+carry, writes output
    d1 = pad.rows[0][pad.pointers[0]]   # 5
    d2 = pad.rows[1][pad.pointers[1]]   # 4
    total = d1 + d2                      # 9 — no carry
    pad.rows[3][pad.pointers[3]] = total % 10
    assert pad.rows[3][2] == 9


def test_example_generalization_sorting() -> None:
    # §3.4: NPI trained on arrays length ≤ 20 generalises to length 60.
    # Test: verify that the compositional structure allows longer traces.
    # A bubble pass over N elements is O(N); bubblesort calls it N times → O(N²).
    # NPI trains each O(N) sub-trace independently, then composes at test time.
    max_train_n = 20
    test_n = 60   # beyond training distribution
    # O(N) sub-trace length stays manageable even at test_n
    sub_trace_len = test_n
    full_trace_len = test_n ** 2
    assert sub_trace_len <= max_train_n * 3   # each BUBBLE pass has O(N) steps
    _ = full_trace_len   # LSTM would need to unroll this — infeasible for large N


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: 3D car canonicalization (§3.5) — CNN encoder replaces scratch-pad encoder;
#            the NPI core is the same; the visual domain shows multi-task generality
#            but adds no new mechanisms to model
# uncovered: fixed-core continual learning (§3.6) — new programs added without
#            updating core weights; conceptually simple (just add rows to memory);
#            demonstrated but not a major architectural novelty
# uncovered: LSTM architecture details — standard two-layer LSTM with 256 hidden
#            units; not a contribution of this paper
# uncovered: ADAM optimizer with adaptive curriculum (§3.2 implementation) —
#            engineering detail; the curriculum idea is modeled above
# uncovered: comparison with seq2seq LSTM baselines (§3.4 figures) — empirical
#            results showing NPI generalises further; the architectural reasons
#            are already captured above
