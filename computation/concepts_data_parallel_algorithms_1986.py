"""
Hillis and Steele (1986) — "Data Parallel Algorithms"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from typing import Callable, TypeVar

import numpy as np

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Model of the machine
# ---------------------------------------------------------------------------
# The Connection Machine is abstracted as N virtual processors, each holding
# one data element.  A "context flag" (boolean) selects which processors
# are active.  Unit-time operations:
#   - any word-at-a-time op applied to all (or selected) elements
#   - broadcast from the front end to all processors
#   - a single SEND from each processor to any other processor
# (§"Model of the Machine")


def parallel_apply(
    data: list[object],
    context: list[bool],
    fn: Callable[[object], object],
) -> list[object]:
    """
    Execute fn on every *selected* processor (context flag = True).
    Deselected processors leave their local memory unchanged.
    Models the SIMD conditional instruction (§"Model of the Machine").
    """
    return [fn(v) if ctx else v for v, ctx in zip(data, context)]


def broadcast(value: object, n: int) -> list[object]:
    """Broadcast a scalar from the front end to all n processors."""
    return [value] * n


def send(
    data: list[object],
    destinations: list[int | None],
    combine: Callable[[object, object], object] | None = None,
) -> list[object | None]:
    """
    SEND instruction: each processor at index k sends data[k] to
    destinations[k].  If two messages arrive at the same place, combine
    resolves the conflict (sum, max, etc.); without combine, last write wins.
    Models the parallel store-indirect / general communication (§"Model").
    """
    n = len(data)
    result: list[object | None] = [None] * n
    for k, (val, dst) in enumerate(zip(data, destinations)):
        if dst is None:
            continue
        if result[dst] is None or combine is None:
            result[dst] = val
        else:
            result[dst] = combine(result[dst], val)
    return result


# ---------------------------------------------------------------------------
# Parallel reduction: sum in O(log n) time
# ---------------------------------------------------------------------------

def parallel_sum(xs: list[float]) -> float:
    """
    Tree-structured summation in O(log n) steps (Fig. 1, §"Sum of an Array").
    For all k in parallel: if ((k+1) mod 2^j) == 0 then x[k] += x[k - 2^(j-1)].
    Requires len(xs) to be a power of two.
    """
    arr = list(xs)
    n = len(arr)
    assert n > 0 and (n & (n - 1)) == 0, "length must be a power of two"
    j = 1
    while (1 << (j - 1)) < n:
        step = 1 << j          # 2^j
        half = step >> 1       # 2^(j-1)
        prev = list(arr)       # snapshot for this step
        for k in range(n):
            if (k + 1) % step == 0:
                arr[k] = prev[k] + prev[k - half]
        j += 1
    return float(arr[n - 1])


# ---------------------------------------------------------------------------
# Parallel prefix (scan): all partial sums in O(log n) time
# ---------------------------------------------------------------------------

def parallel_prefix(
    xs: list[T],
    combine: Callable[[T, T], T],
) -> list[T]:
    """
    Prefix (scan) with an associative combine in O(log n) steps (Fig. 2,
    §"All Partial Sums of an Array").

    After step j, element k holds combine(x[max(0, k-2^j+1)], ..., x[k]).
    Works for any associative operator — sum, product, max, matrix multiply,
    function composition (§"Parsing a Regular Language").
    """
    arr = list(xs)
    n = len(arr)
    j = 1
    while (1 << (j - 1)) < n:
        half = 1 << (j - 1)   # 2^(j-1)
        prev = list(arr)       # snapshot — each step reads from the previous step's values
        for k in range(n):
            if k >= half:
                arr[k] = combine(prev[k - half], prev[k])   # order matters for non-commutative ops
        j += 1
    return arr


# ---------------------------------------------------------------------------
# Count and enumerate active processors
# ---------------------------------------------------------------------------

def count_active(context: list[bool]) -> int:
    """Count selected processors using summation (§"Counting and Enumerating")."""
    return sum(1 for c in context if c)


def enumerate_active(context: list[bool]) -> list[int]:
    """
    Assign distinct integers 0..m-1 to selected processors via sum-prefix
    on indicator values (§"Counting and Enumerating Active Processors").
    Deselected processors receive -1 (ignored by subsequent conditional ops).
    """
    indicators = [1 if c else 0 for c in context]
    prefix = parallel_prefix(indicators, lambda a, b: a + b)
    # selected processors subtract 1 so indices start at 0
    return [p - 1 if c else -1 for p, c in zip(prefix, context)]


# ---------------------------------------------------------------------------
# Radix sort using count + enumerate
# ---------------------------------------------------------------------------

def radix_sort(xs: list[int]) -> list[int]:
    """
    LSD radix sort using enumerate for stable bit-level partitioning
    (§"Radix Sort").  Requires non-negative integers.
    """
    if not xs:
        return []
    max_val = max(xs)
    n_bits = math.floor(math.log2(max_val)) + 1 if max_val > 0 else 1
    arr = list(xs)
    n = len(arr)

    for j in range(1, n_bits + 1):
        bit_weight = 1 << (j - 1)                    # 2^(j-1)
        zeros_ctx = [(v % (bit_weight << 1)) < bit_weight for v in arr]   # bit j-1 is 0
        ones_ctx  = [not c for c in zeros_ctx]

        c = count_active(zeros_ctx)                  # count of zeros — ones go after

        zero_enum = enumerate_active(zeros_ctx)      # 0 .. c-1
        one_enum  = enumerate_active(ones_ctx)       # 0 .. (n-c-1), then +c

        new_arr = [0] * n
        for k in range(n):
            if zeros_ctx[k]:
                new_arr[zero_enum[k]] = arr[k]
            else:
                new_arr[c + one_enum[k]] = arr[k]
        arr = new_arr
    return arr


# ---------------------------------------------------------------------------
# Parsing a regular language via parallel-prefix function composition
# ---------------------------------------------------------------------------

# Each character maps to a function State -> State, represented as a
# lookup table over the finite state set.  Composing two such tables is
# associative — enabling parallel prefix (§"Parsing a Regular Language").

StateTable = list[int]   # index = old state, value = new state


def compose_tables(f: StateTable, g: StateTable) -> StateTable:
    """
    Compose state-to-state functions: apply f first, then g.
    (f ; g)(s) = g(f(s)).  Used as the combine function in parallel prefix so
    that the left substring's function is applied before the right substring's.
    """
    return [g[f[s]] for s in range(len(f))]


def parallel_lex(
    char_tables: list[StateTable],
    initial_state: int,
) -> list[int]:
    """
    Determine the automaton state after each character in O(log n) time
    (§"Parsing a Regular Language").

    char_tables: one StateTable per input character.
    initial_state: the automaton's start state.
    Returns the automaton state after each character.
    """
    # Step 1: each character is already a state-to-state function.
    # Step 2: parallel prefix by function composition.
    composed = parallel_prefix(char_tables, combine=compose_tables)
    # Step 3: apply initial state to each prefix result.
    return [table[initial_state] for table in composed]


# ---------------------------------------------------------------------------
# Linked-list algorithms: finding the end in O(log n) time
# ---------------------------------------------------------------------------

def linked_list_end(
    nxt: list[int | None],
) -> list[int | None]:
    """
    For each cell, find the last cell of its list in O(log n) steps
    (§"Finding the End of a Linked List", Fig. 4).

    nxt[k] = index of the next cell (None if k is the last cell).
    Returns chum[k] = index of the last cell reachable from k (None if k is last).
    """
    n = len(nxt)
    chum = list(nxt)    # chum[k] := next[k] initially

    # While any processor still has a non-null chum whose chum is also non-null,
    # advance: chum[k] := chum[chum[k]]  (but stop if chum's chum would be null).
    changed = True
    while changed:
        changed = False
        new_chum = list(chum)
        for k in range(n):
            if chum[k] is not None and chum[chum[k]] is not None:   # type: ignore[index]
                new_chum[k] = chum[chum[k]]                          # type: ignore[index]
                changed = True
        chum = new_chum
    return chum


def linked_list_prefix_sums(
    values: list[float],
    nxt: list[int | None],
) -> list[float]:
    """
    Compute partial sums along a linked list in O(log n) steps
    (§"All Partial Sums of a Linked List", Fig. 5).
    Each cell accumulates the sum of all cells preceding (and including) it.
    """
    n = len(values)
    vals = list(values)
    chum = list(nxt)

    changed = True
    while changed:
        changed = False
        new_vals = list(vals)
        new_chum = list(chum)
        for k in range(n):
            c = chum[k]
            if c is not None:
                new_vals[c] = float(vals[k]) + float(vals[c])
                new_chum[k] = chum[c]
                changed = True
        vals = new_vals
        chum = new_chum
    return vals


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_parallel_sum() -> None:
    """O(log n) tree summation equals serial sum."""
    xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert parallel_sum(xs) == sum(xs)


def test_example_parallel_prefix_sum() -> None:
    """Prefix sum produces all partial sums."""
    xs = [1, 2, 3, 4]
    result = parallel_prefix(xs, lambda a, b: a + b)
    assert result == [1, 3, 6, 10]


def test_example_parallel_prefix_noncommutative() -> None:
    """
    Parallel prefix works with non-commutative operators
    (§ note on preserving order for non-commutative combining).
    """
    strs = ["a", "b", "c", "d"]
    result = parallel_prefix(strs, lambda a, b: a + b)
    assert result == ["a", "ab", "abc", "abcd"]


def test_example_enumerate() -> None:
    """Enumerate assigns distinct 0-based indices to selected processors."""
    context = [True, False, True, True, False]
    indices = enumerate_active(context)
    assert indices == [0, -1, 1, 2, -1]


def test_example_radix_sort() -> None:
    xs = [3, 1, 4, 1, 5, 9, 2, 6]
    assert radix_sort(xs) == sorted(xs)


def test_example_parallel_lex() -> None:
    """
    Two-state automaton: state 0 (initial), state 1 (seen an 'a').
    Character 'a' maps state 0->1, 1->1.  Character 'b' maps 0->0, 1->0.
    """
    # StateTable: index = current state, value = next state
    char_a: StateTable = [1, 1]   # 'a' leads to state 1 from any state
    char_b: StateTable = [0, 0]   # 'b' resets to state 0

    string = [char_a, char_b, char_a, char_a]   # a b a a
    states = parallel_lex(string, initial_state=0)
    # After 'a': 1, after 'b': 0, after 'a': 1, after 'aa': 1
    assert states == [1, 0, 1, 1]


def test_example_linked_list_end() -> None:
    """
    List: 0 -> 1 -> 2 -> 3 (None).
    Every non-last cell should find cell 3 as its chum.
    """
    nxt: list[int | None] = [1, 2, 3, None]
    chum = linked_list_end(nxt)
    assert chum[0] == 3
    assert chum[1] == 3
    assert chum[2] == 3
    assert chum[3] is None


def test_example_linked_list_prefix_sums() -> None:
    """Prefix sums along a 4-element linked list."""
    values: list[float] = [1.0, 2.0, 3.0, 4.0]
    nxt: list[int | None] = [1, 2, 3, None]
    result = linked_list_prefix_sums(values, nxt)
    assert result == [1.0, 3.0, 6.0, 10.0]


# uncovered: combinator reduction resource management — glossed over in the paper itself; scheduling heuristics not formalised
# uncovered: region labeling algorithm — builds on linked-list primitives already illustrated; adds image-specific detail
# uncovered: recursive data parallelism / matrix chain multiplication — applies parallel_prefix already modelled above
# uncovered: processor-cons (dynamic allocation via rendezvous) — hardware abstraction detail; the enumerate primitive it builds on is covered
# uncovered: virtual processor multiplexing — microcode / hardware layer below the abstraction boundary
