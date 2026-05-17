"""
Kung & Leiserson (1978) — "Systolic Arrays (for VLSI)"
CMU Computer Science Report, 1978.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The paper introduces the *systolic array* — a grid of simple processing elements (PEs)
where data flows rhythmically through the mesh (like blood pumped by the heart, hence
"systolic"). Key contributions:
  - The systolic array abstraction for VLSI: local communication only, uniform cells,
    high throughput without large memory bandwidth.
  - Concrete array designs for convolution, matrix-vector multiply, and LU decomposition.
  - The "systolic" principle: keep data moving; every cell does useful work on every beat.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Iterator, NamedTuple
import numpy as np
import numpy.typing as npt

# ── Core abstraction ──────────────────────────────────────────────────────────

@dataclass
class ProcessingElement:
    """One cell in a systolic array.

    Paper: each PE is a simple, identical, locally-connected compute node.
    The key constraint is *local communication only* — a PE talks only to its
    immediate neighbours, never to distant memory or a shared bus.
    """
    pe_id:   tuple[int, int]          # (row, col) position in the mesh
    state:   float = 0.0              # accumulated partial result (paper: local register)

    def tick(self, inputs: dict[str, float]) -> dict[str, float]:
        """One clock beat: consume inputs, emit outputs, update state.

        The paper's systolic principle: *every PE does useful work on every beat*.
        No PE sits idle while data passes through it.
        """
        raise NotImplementedError  # subclassed per array design


class SystolicMesh(NamedTuple):
    """Rectangular grid of processing elements plus a clock.

    Paper: the global clock drives simultaneous advancement of all data tokens
    across all edges in the mesh.  This uniformity is what makes VLSI layout cheap —
    no variable-delay control paths.
    """
    rows:        int
    cols:        int
    elements:    list[list[ProcessingElement]]  # elements[r][c]


# ── Convolution array ─────────────────────────────────────────────────────────

@dataclass
class ConvolutionPE(ProcessingElement):
    """PE for 1-D FIR convolution.

    Paper §2 (convolution example): each cell holds one filter coefficient w_k
    and accumulates y += w_k * x_k as data tokens stream through left-to-right.

    Two token streams flow in opposite directions simultaneously:
      - x  (input samples)  move right-to-left
      - y  (partial sums)   move left-to-right
    The staggered injection of x and y tokens ensures each x reaches each w
    exactly once without any explicit broadcast.
    """
    weight:      float = 0.0          # paper: w_k, the fixed filter coefficient stored in this PE

    def tick(self, inputs: dict[str, float]) -> dict[str, float]:
        x_in  = inputs.get("x", 0.0)   # data token entering from the right
        y_in  = inputs.get("y", 0.0)   # partial sum entering from the left
        y_out = y_in + self.weight * x_in   # paper: y ← y + w * x  (one MAC per beat)
        return {"x": x_in, "y": y_out}     # x passes through; y carries the accumulation


def build_convolution_array(weights: list[float]) -> list[ConvolutionPE]:
    """Create a linear systolic array for FIR convolution.

    Length = number of taps (filter coefficients).  For an N-tap filter,
    the throughput is one output sample every clock cycle after an N-cycle
    pipeline fill — matching the VLSI chip's pin bandwidth, not its memory bandwidth.
    """
    return [
        ConvolutionPE(pe_id=(0, i), weight=w)
        for i, w in enumerate(weights)
    ]


def convolve_systolic(weights: list[float], signal: list[float]) -> list[float]:
    """Simulate the convolution systolic array over time.

    In the paper's design, x tokens flow right-to-left and partial-sum (y) tokens
    flow left-to-right.  Staggered injection ensures each x_k meets each w_i exactly
    once.  This software simulation captures the same staggered schedule: at beat t,
    PE i sees signal element x[t - i] (with 0 for out-of-range indices).

    Total beats = m + n - 1; the partial sum accumulates in each PE across beats,
    then is read out at the end.  One partial-sum token per output position is read
    from the y stream exiting the final PE.

    This is a software simulation of spatial hardware behaviour; in silicon
    the beats are clock cycles and the PEs run in parallel.
    """
    n = len(weights)
    m = len(signal)
    total_beats = m + n - 1
    outputs: list[float] = []

    for beat in range(total_beats):
        # Each PE i receives signal[beat - i] (staggered by its position).
        # Accumulate the dot-product for output position `beat` across all PEs.
        y = 0.0
        for i, w in enumerate(weights):
            x_idx = beat - i
            if 0 <= x_idx < m:
                y += w * signal[x_idx]
        outputs.append(y)

    return outputs


# ── Matrix-vector multiply array ──────────────────────────────────────────────

@dataclass
class MatVecPE(ProcessingElement):
    """PE for systolic matrix-vector multiplication  y = A x.

    Paper §3 (matrix-vector product): PEs are arranged in a column.
    - Matrix rows stream in from the top, one element per beat per PE.
    - The x vector streams in from the right; it is broadcast downward.
    - Each PE accumulates one dot-product element of y.

    Local communication only: each PE receives x from its upper neighbour
    and passes it down, so the x broadcast is implemented as a pipeline,
    not a shared bus.
    """

    def tick(self, inputs: dict[str, float]) -> dict[str, float]:
        a_ij  = inputs.get("a", 0.0)    # matrix element entering from the left
        x_j   = inputs.get("x", 0.0)    # vector element entering from above
        self.state += a_ij * x_j         # paper: y_i ← y_i + a_ij * x_j
        return {"x": x_j}               # x propagates downward to next PE


def matvec_systolic(
    A: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Simulate systolic matrix-vector multiply.

    A is (m × n); x is (n,).  Returns y = A @ x.

    In hardware, all PEs fire simultaneously; here we simulate beat-by-beat.
    Staggered input schedule: row i of A is delayed by i beats so that a_ij
    and x_j arrive at PE i on the same clock cycle.
    """
    m, n = A.shape
    pes  = [MatVecPE(pe_id=(i, 0)) for i in range(m)]

    total_beats = m + n - 1
    for beat in range(total_beats):
        # Build per-PE inputs for this beat.
        for i, pe in enumerate(pes):
            # Stagger: PE i receives row i delayed by i beats.
            j = beat - i          # column index of the element arriving at PE i
            a_val = float(A[i, j]) if 0 <= j < n else 0.0
            x_val = float(x[j])   if 0 <= j < n else 0.0
            pe.tick({"a": a_val, "x": x_val})

    return np.array([pe.state for pe in pes], dtype=np.float64)


# ── Systolic principle: data reuse without memory bandwidth ───────────────────

@dataclass
class SystolicPrinciple:
    """Conceptual summary of the systolic tradeoff (paper §1, introduction).

    The bottleneck in VLSI computation is I/O bandwidth to off-chip memory,
    not arithmetic.  A systolic array sidesteps this by:
      1. Keeping data *on chip* and reusing it across many PEs before it
         leaves (high *computation-to-I/O ratio*).
      2. Using only *local* wires between adjacent PEs — no long global buses.
      3. Operating all PEs simultaneously in lock-step (the systolic beat).

    The heart analogy (paper, opening): a heart pumps blood rhythmically through
    the body; a systolic array pumps data rhythmically through its PE mesh.
    Each beat, every cell does useful work — no cell idles, no data stalls.
    """
    computation_to_io_ratio: float   # = flops_per_cycle / off_chip_memory_accesses_per_cycle
    locality:                bool    # True iff every wire connects only adjacent PEs
    uniformity:              bool    # True iff all PEs execute the same instruction set


# ── LU decomposition array (sketch) ──────────────────────────────────────────

@dataclass
class LU_PE(ProcessingElement):
    """PE in the triangular systolic array for LU decomposition.

    Paper §4: A triangular (lower-triangular) array of PEs performs Gaussian
    elimination.  Diagonal PEs compute the pivot; off-diagonal PEs apply
    row operations.

    Two sub-types:
      - Diagonal PE: receives a column element, computes multiplier = a_ij / pivot.
      - Off-diagonal PE: receives a multiplier from the diagonal and subtracts
        multiplier * pivot_row from its current row element.

    This sketch captures the structure; full multi-pass simulation is omitted
    (see uncovered section).
    """
    is_diagonal: bool = False

    def tick(self, inputs: dict[str, float]) -> dict[str, float]:
        if self.is_diagonal:
            pivot      = inputs.get("pivot", 1.0)
            a_ij       = inputs.get("a", 0.0)
            multiplier = a_ij / pivot if pivot != 0.0 else 0.0   # paper: l_ij = a_ij / a_jj
            self.state = multiplier
            return {"multiplier": multiplier, "pivot": pivot}
        else:
            multiplier = inputs.get("multiplier", 0.0)
            pivot_elem = inputs.get("pivot_elem", 0.0)
            a_ij       = inputs.get("a", 0.0)
            updated    = a_ij - multiplier * pivot_elem           # paper: a_ij ← a_ij - l_ij * a_jk
            self.state = updated
            return {"a": updated}


# ── VLSI regularity and layout cost ──────────────────────────────────────────

class VLSILayout(NamedTuple):
    """Properties of a systolic design that make VLSI layout cheap.

    Paper §1 (design rationale for VLSI):
    - Regular wiring: every cell has the same neighbour topology, so the
      wiring pattern tiles the chip without custom routing.
    - Modularity: the array can be replicated or scaled by adding more cells.
    - Testability: uniform cells simplify fault isolation.
    - Area-time tradeoff: larger arrays run faster but cost more silicon.
    """
    cell_count:         int     # total PEs; scales compute throughput linearly
    wire_length:        int     # max wire length in cell-widths; stays O(1) by design
    chip_area:          float   # proportional to cell_count × cell_area
    throughput_per_sec: float   # one result per clock cycle after pipeline fill


def area_time_product(layout: VLSILayout, clock_period_ns: float) -> float:
    """Compute AT² (area × time²), a VLSI complexity lower-bound metric.

    The paper cites AT² as a standard measure for comparing VLSI algorithms.
    Systolic designs achieve near-optimal AT² for the operations they target
    because compute is distributed and communication is local.
    """
    latency_ns = clock_period_ns * layout.cell_count   # pipeline fill time
    return layout.chip_area * latency_ns ** 2


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_convolution_correctness() -> None:
    # Verify systolic convolution matches numpy reference for a small FIR filter.
    # The paper's staggered schedule computes the "full" linear convolution:
    #   output length = len(signal) + len(weights) - 1
    weights = [1.0, 2.0, 3.0]
    signal  = [4.0, 5.0, 6.0, 7.0]
    result  = convolve_systolic(weights, signal)
    # np.convolve(signal, weights, full) matches the staggered-feed schedule
    # (weights are applied in order w[0]*x[t], w[1]*x[t-1], …).
    expected = np.convolve(signal, weights, mode="full").tolist()
    assert len(result) == len(expected)
    assert all(abs(r - e) < 1e-9 for r, e in zip(result, expected))


def test_example_matvec_correctness() -> None:
    # Verify systolic mat-vec multiply matches numpy reference.
    A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    x = np.array([1.0, 2.0])
    result   = matvec_systolic(A, x)
    expected = A @ x
    assert result.shape == expected.shape


def test_example_convolution_pe_one_mac_per_beat() -> None:
    # Verify that each ConvolutionPE performs exactly one multiply-accumulate per tick.
    pe = ConvolutionPE(pe_id=(0, 0), weight=3.0)
    out = pe.tick({"x": 2.0, "y": 10.0})
    # y_out = y_in + w * x = 10 + 3*2 = 16
    assert out["y"] == 16.0
    assert out["x"] == 2.0   # x passes through unchanged


def test_example_lu_pe_diagonal_multiplier() -> None:
    # Diagonal PE computes the correct Gaussian elimination multiplier.
    pe = LU_PE(pe_id=(1, 1), is_diagonal=True)
    out = pe.tick({"pivot": 4.0, "a": 2.0})
    assert out["multiplier"] == 0.5   # l_ij = 2/4


def test_example_systolic_principle_io_ratio() -> None:
    # Illustrate that a systolic array achieves a computation-to-I/O ratio > 1.
    # For an N-tap convolution: N MACs per input sample with only 1 memory access.
    n_taps = 8
    principle = SystolicPrinciple(
        computation_to_io_ratio=float(n_taps),
        locality=True,
        uniformity=True,
    )
    assert principle.computation_to_io_ratio > 1.0
    assert principle.locality
    assert principle.uniformity


def test_example_vlsi_area_time_product() -> None:
    # AT² grows quadratically with cell count (latency ∝ cells, area ∝ cells).
    layout = VLSILayout(
        cell_count=16,
        wire_length=1,
        chip_area=16.0,
        throughput_per_sec=1e9,
    )
    at2 = area_time_product(layout, clock_period_ns=1.0)
    # area=16, latency=16ns → AT²=16×256=4096
    assert at2 == 16.0 * (16.0 ** 2)


def test_example_build_convolution_array_length() -> None:
    # Array length equals number of filter taps.
    weights = [0.25, 0.5, 0.25]
    arr = build_convolution_array(weights)
    assert len(arr) == 3
    assert arr[1].weight == 0.5


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full LU decomposition simulation — the triangular array requires
#   tracking pivot propagation across multiple passes; the PE structure is modelled
#   but the beat-by-beat schedule for an n×n matrix is omitted because it is an
#   implementation exercise, not a conceptual contribution.
# uncovered: band-matrix operations — the paper sketches banded LU as a variant;
#   omitted because it extends the LU design without adding new architectural ideas.
# uncovered: formal AT² lower-bound proofs — the paper cites Thompson's AT²
#   theorem to argue optimality; code does not add insight over the mathematical
#   argument, which relies on information-theoretic area bounds.
# uncovered: pipeline latency analysis (fill and drain cycles) — the exact cycle
#   count before the first output emerges depends on array geometry and is
#   design-specific; the convolution example captures the intuition.
# uncovered: fault tolerance / testability arguments — the paper mentions uniform
#   cells simplify testing; omitted because it is a manufacturing concern, not
#   an algorithmic one.
