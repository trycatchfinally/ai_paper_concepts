"""
Graves, Wayne & Danihelka (2014) — "Neural Turing Machines"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


# ── Memory matrix ─────────────────────────────────────────────────────────────
# §3: "N × M memory matrix" where N = number of locations, M = vector size
# Unlike a Turing tape, the NTM memory is a matrix of continuous vectors,
# not discrete symbols. This enables gradient flow through read/write ops.

@dataclass
class Memory:
    N: int                                  # number of memory locations (rows)
    M: int                                  # size of each memory vector (cols)
    matrix: np.ndarray = field(init=False)  # shape (N, M); paper: M_t

    def __post_init__(self) -> None:
        self.matrix = np.zeros((self.N, self.M))


# ── Weighting vector ──────────────────────────────────────────────────────────
# §3: each head produces a weighting w_t over N locations.
# Constraints: sum(w) = 1, all elements in [0, 1].
# "Blurry" addressing: a head reads/writes at ALL locations with varying degree.

def normalize_weighting(raw: np.ndarray) -> np.ndarray:
    """Softmax normalization to produce a valid weighting (sums to 1)."""
    exp = np.exp(raw - raw.max())            # numerically stable softmax
    return exp / exp.sum()  # type: ignore[no-any-return]  # paper: w_t(i) ≥ 0, Σ w_t(i) = 1


# ── Read head ────────────────────────────────────────────────────────────────
# §3.1: read vector r_t = Σ_i w_t(i) * M_t(i)
# A convex combination of memory rows — differentiable by construction.

def read(memory: Memory, weighting: np.ndarray) -> np.ndarray:
    """Convex combination of memory rows using the read weighting. (§3.1)"""
    # weighting shape (N,), memory.matrix shape (N, M) → result shape (M,)
    return weighting @ memory.matrix  # type: ignore[no-any-return]  # paper: r_t = Σ w_t(i) M_t(i)


# ── Write head ────────────────────────────────────────────────────────────────
# §3.2: two-step write inspired by LSTM gates: erase then add.
# Erase: M̃_t(i) = M_{t-1}(i) [1 - w_t(i) e_t]   (element-wise reset)
# Add:   M_t(i)  = M̃_t(i) + w_t(i) a_t

def write(
    memory: Memory,
    weighting: np.ndarray,   # w_t, shape (N,)
    erase:    np.ndarray,    # e_t in (0,1)^M; paper: erase vector
    add:      np.ndarray,    # a_t in R^M;     paper: add vector
) -> None:
    """In-place erase-then-add write to memory. (§3.2)"""
    for i in range(memory.N):
        # erase step: reset elements proportional to weighting × erase
        memory.matrix[i] = memory.matrix[i] * (1 - weighting[i] * erase)
        # add step: accumulate new content
        memory.matrix[i] = memory.matrix[i] + weighting[i] * add


# ── Cosine similarity ────────────────────────────────────────────────────────
# §3.3.1 (Focusing by Content): similarity measure K[u, v] = cos(u, v)
# Content-based addressing queries memory by value similarity.

def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Cosine similarity between two vectors. (§3.3.1)"""
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    if denom == 0.0:
        return 0.0
    return float(np.dot(u, v) / denom)


# ── Content addressing ────────────────────────────────────────────────────────
# §3.3.1: w^c_t(i) = softmax(β_t · K[k_t, M_t(i)])
# key k_t: query vector emitted by head; β_t: focus sharpness (key strength)

def content_addressing(
    memory:  Memory,
    key:     np.ndarray,  # k_t — query emitted by controller
    beta:    float,       # β_t ≥ 1; higher = sharper focus
) -> np.ndarray:
    """Content-based weighting via cosine similarity. (§3.3.1)"""
    scores = np.array([
        beta * cosine_similarity(key, memory.matrix[i])
        for i in range(memory.N)
    ])
    return normalize_weighting(scores)       # paper: w^c_t


# ── Interpolation gate ────────────────────────────────────────────────────────
# §3.3.2: blend content weighting with previous weighting via scalar gate g_t
# w^g_t = g_t * w^c_t + (1 - g_t) * w_{t-1}
# gate=1: pure content-based; gate=0: carry previous weighting unchanged.

def interpolate(
    content_weighting:  np.ndarray,  # w^c_t from content addressing
    prev_weighting:     np.ndarray,  # w_{t-1} from last timestep
    gate:               float,       # g_t ∈ (0, 1); paper: interpolation gate
) -> np.ndarray:
    """Interpolation between content and previous weightings. (§3.3.2)"""
    return gate * content_weighting + (1 - gate) * prev_weighting  # w^g_t


# ── Location-based shift ──────────────────────────────────────────────────────
# §3.3.2: circular convolution with a shift weighting s_t.
# s_t defines a distribution over allowed shifts (e.g., −1, 0, +1).
# Shift by +1 moves focus to the next memory location → iterating through memory.

def shift_weighting(
    gated:  np.ndarray,   # w^g_t, shape (N,)
    shift:  np.ndarray,   # s_t, shape (num_shifts,); sums to 1
    N:      int,
) -> np.ndarray:
    """Circular convolution rotation of gated weighting. (§3.3.2 eq. rotation)"""
    # shift has length = 2*max_shift+1; centered at index max_shift (no shift)
    result = np.zeros(N)
    half = len(shift) // 2
    for i in range(N):
        for j, s_val in enumerate(shift):
            src = (i - (j - half)) % N       # circular index arithmetic mod N
            result[i] += s_val * gated[src]
    return result


# ── Sharpening ────────────────────────────────────────────────────────────────
# §3.3.2: w_t = (w̃_t)^γ / Σ (w̃_t)^γ  where γ ≥ 1.
# Counteracts blurring from convolution; high γ → near one-hot weighting.

def sharpen(w: np.ndarray, gamma: float) -> np.ndarray:
    """Sharpen a weighting using exponent γ ≥ 1. (§3.3.2)"""
    powered = np.power(np.maximum(w, 1e-10), gamma)  # avoid 0^γ issues
    return powered / powered.sum()  # type: ignore[no-any-return]  # §3.3.2 sharpen


# ── Full addressing pipeline ──────────────────────────────────────────────────
# §3.3: content → interpolate → shift → sharpen
# Three modes enabled by this sequence:
#   (1) pure content jump (g=1, no shift)
#   (2) content jump + location offset (g=1, shift ≠ 0)
#   (3) pure location iteration (g=0, shift ≠ 0)

class HeadOutputs(NamedTuple):
    key:     np.ndarray  # k_t — query for content addressing
    beta:    float       # β_t — key strength / focus sharpness
    gate:    float       # g_t — interpolation gate ∈ (0, 1)
    shift:   np.ndarray  # s_t — shift distribution (sums to 1)
    gamma:   float       # γ_t ≥ 1 — sharpening exponent


def address(
    memory:        Memory,
    head:          HeadOutputs,
    prev_weighting: np.ndarray,  # w_{t-1}
) -> np.ndarray:
    """Complete addressing pipeline: content → interpolate → shift → sharpen."""
    wc = content_addressing(memory, head.key, head.beta)   # §3.3.1
    wg = interpolate(wc, prev_weighting, head.gate)        # §3.3.2 gate
    ws = shift_weighting(wg, head.shift, memory.N)         # §3.3.2 circular conv
    wt = sharpen(ws, head.gamma)                           # §3.3.2 sharpen
    return wt


# ── Controller ────────────────────────────────────────────────────────────────
# §3.4: the controller is a neural network (LSTM or feedforward) that:
#   - receives external input x_t
#   - receives read vectors from previous timestep
#   - emits head parameters (key, beta, gate, shift, gamma, erase, add)
#   - emits output y_t
# Analogy: controller ≈ CPU; memory matrix ≈ RAM; read vectors ≈ registers.

@dataclass
class ControllerOutputs:
    """All outputs emitted by the controller at one timestep."""
    output:      np.ndarray          # y_t — external output
    read_heads:  list[HeadOutputs]   # one HeadOutputs per read head
    write_heads: list[tuple[HeadOutputs, np.ndarray, np.ndarray]]
    # each write head: (HeadOutputs, erase_vector, add_vector)


# ── NTM state ─────────────────────────────────────────────────────────────────
# Complete state at time t: memory + all head weightings + controller state.
# Unlike a Turing machine, state is fully continuous and differentiable.

@dataclass
class NTMState:
    memory:      Memory
    read_weights:  list[np.ndarray]   # one per read head; shape (N,)
    write_weights: list[np.ndarray]   # one per write head; shape (N,)


# ── Copy task algorithm (discovered, not programmed) ─────────────────────────
# §4.1: after training, the NTM learns to copy by:
#   PHASE 1 (input): write each input vector to successive memory locations
#   PHASE 2 (recall): read from those same locations in order
# The network uses location-based shifts to iterate through memory linearly.
# NTM generalises to sequences longer than training (up to length 120 in paper).

def pseudocode_copy_algorithm() -> None:
    """Pseudocode of the copy algorithm inferred from §4.1 memory usage plots."""
    # move write head to start location (content-based jump to anchor)
    # while input delimiter not seen:
    #     receive input_vector
    #     write input_vector at current write_head_location
    #     shift write_head by +1
    # return write head to start location (content-based jump)
    # while True:
    #     read output_vector from current read_head_location
    #     emit output_vector
    #     shift read_head by +1
    ...


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_content_addressing() -> None:
    # §3.3.1: query memory with a key; sharper focus at similar locations
    mem = Memory(N=5, M=4)
    mem.matrix[2] = np.array([1.0, 0.0, 0.0, 0.0])   # one hot-ish entry
    key = np.array([0.9, 0.0, 0.0, 0.0])              # similar to location 2
    weighting = content_addressing(mem, key, beta=5.0)
    assert weighting.shape == (5,)
    # location 2 should have highest weight
    assert int(np.argmax(weighting)) == 2


def test_example_read_write_cycle() -> None:
    # §3.1–3.2: write a vector, read it back; differentiable through both ops
    mem = Memory(N=4, M=3)
    w = np.array([0.0, 1.0, 0.0, 0.0])          # sharp focus on location 1
    erase = np.ones(3)                            # erase everything at location 1
    add   = np.array([0.5, -0.3, 0.8])           # add new content
    write(mem, w, erase, add)
    result = read(mem, w)
    np.testing.assert_allclose(result, add, atol=1e-6)


def test_example_shift_iteration() -> None:
    # §3.3.2: shift by +1 moves the focus to the next location (iteration)
    N = 6
    w_start = np.zeros(N)
    w_start[0] = 1.0                              # focus entirely on location 0
    s = np.array([0.0, 0.0, 1.0])                # shift distribution: +1 only
    # s[j] = probability of shift (j - half); half=1 → s[2] = shift by +1
    w_after = shift_weighting(w_start, s, N)
    # after +1 shift, focus should be entirely on location 1
    np.testing.assert_allclose(w_after[1], 1.0, atol=1e-6)


def test_example_full_address_pipeline() -> None:
    # §3.3: full pipeline produces a normalized weighting for a read/write head
    mem = Memory(N=8, M=4)
    prev_w = np.ones(8) / 8.0                    # uniform previous weighting
    head = HeadOutputs(
        key   = np.array([1.0, 0.0, 0.0, 0.0]),
        beta  = 3.0,
        gate  = 0.8,
        shift = np.array([0.1, 0.8, 0.1]),       # mostly no shift
        gamma = 2.0,
    )
    wt = address(mem, head, prev_w)
    assert abs(wt.sum() - 1.0) < 1e-6            # valid probability distribution
    assert all(wt >= 0)


def test_example_associative_recall_indirection() -> None:
    # §4.3: content-based lookup followed by +1 location shift implements
    # pointer indirection — look up "key" item, then read "value" at next slot.
    mem = Memory(N=10, M=4)
    # store key-value pair: key at location 3, value at location 4
    mem.matrix[3] = np.array([1.0, 0.0, 0.0, 0.0])   # key
    mem.matrix[4] = np.array([0.0, 1.0, 0.0, 0.0])   # value (next location)
    query = np.array([0.95, 0.0, 0.0, 0.0])           # similar to stored key
    w_key = content_addressing(mem, query, beta=10.0)  # finds location 3
    # shift by +1 to retrieve value at location 4; s[2]=1.0 means shift by +1
    s = np.array([0.0, 0.0, 1.0])
    w_val = shift_weighting(w_key, s, mem.N)
    value_read = read(mem, w_val)
    # should approximate the value stored at location 4
    assert value_read[1] > 0.5


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: LSTM controller internals — the paper uses LSTM as controller option;
#            LSTM itself (§2) is standard and well-documented elsewhere
# uncovered: RMSprop training details — optimizer choice (§4 experimental details)
#            not the core architectural contribution
# uncovered: N-gram and priority-sort tasks — similar structure to copy task above;
#            the addressing pipeline is the same; only the learned program differs
# uncovered: multi-head concurrency — paper uses multiple parallel heads;
#            the single-head model above captures all the key mechanisms
# uncovered: biological working memory motivation (§2.1) — psychology background,
#            not computationally illustrative in Python
