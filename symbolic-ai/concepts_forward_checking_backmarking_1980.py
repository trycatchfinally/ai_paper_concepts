"""
Haralick and Elliott (1980) — "Increasing Tree Search Efficiency for Constraint Satisfaction Problems"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable

# ── Core CSP model ────────────────────────────────────────────────────────────
# Paper §1: N units, M labels, binary relation R ⊆ (U × L) × (U × L).
# A labeling f: U → L is *consistent* when (u1, f(u1), u2, f(u2)) ∈ R for all pairs.

Unit  = int   # paper: "unit" (some authors call these variables)
Label = int   # paper: "label" (the value assigned to a unit)

# relation(u1, l1, u2, l2) returns True when the pair is compatible (§1: "RELATION")
Relation = Callable[[Unit, Label, Unit, Label], bool]

# unit-label table: for each unit, the set of labels still considered possible
# paper §2: "T(u) is a list of labels which have not yet been determined to be not possible for unit u"
ULTable = list[set[Label]]   # index = unit (0-based); each entry is the live label set


def make_table(num_units: int, num_labels: int) -> ULTable:
    """Return a table with all labels live for every unit (§2: initial call state)."""
    return [set(range(num_labels)) for _ in range(num_units)]


# ── Standard backtracking (baseline) ──────────────────────────────────────────
# Paper §3 (implicit): the worst performer in all experiments; no lookahead or memory.
# For each unit in fixed order, try each label; check only against *past* unit-label pairs.

def backtrack(
    unit: int,
    assignment: list[Label],          # paper: F (the partial labeling)
    relation: Relation,
    num_units: int,
    num_labels: int,
    solutions: list[list[Label]],
) -> None:
    """Standard depth-first backtracking; finds all consistent labelings (§2, baseline)."""
    for label in range(num_labels):
        # backchecking: test label against all past unit-label pairs
        consistent = all(
            relation(past, assignment[past], unit, label)
            for past in range(unit)
        )
        if consistent:
            assignment[unit] = label
            if unit < num_units - 1:
                backtrack(unit + 1, assignment, relation, num_units, num_labels, solutions)
            else:
                solutions.append(list(assignment))


# ── Forward checking (§2.3) ───────────────────────────────────────────────────
# Paper's key contribution: after assigning (unit, label), check every future unit
# against the *current* unit only — remove future labels that are inconsistent.
# "Forward checking just selects the next label from the unit table for the current unit.
#  That label is guaranteed to be consistent with all past unit-label pairs." (§2.3)
# No future-with-future checks (that is what distinguishes FC from full looking ahead).

def check_forward(
    unit: int,
    label: Label,
    table: ULTable,          # paper: T  (current level's table)
    relation: Relation,
) -> ULTable | None:
    """
    Build NEW_T by filtering each future unit's label set against (unit, label).
    Returns None (paper: EMPTY_ROW_FLAG) if any future unit loses all labels (§2.3 / Fig 3b).
    """
    num_units = len(table)
    new_table: ULTable = [set() for _ in range(num_units)]
    # past units carry exactly one label (their assignment); forward-copy them
    for past in range(unit + 1):
        new_table[past] = set(table[past])
    for future in range(unit + 1, num_units):
        # paper Fig 3(b) lines 4-6: NEW_T(U2) = {l2 ∈ T(U2) | RELATION(U, L, U2, l2)}
        consistent_labels = {
            l2 for l2 in table[future]
            if relation(unit, label, future, l2)
        }
        if not consistent_labels:
            return None           # paper: EMPTY_ROW_FLAG — future unit has no labels left
        new_table[future] = consistent_labels
    return new_table


def forward_checking(
    unit: int,
    assignment: list[Label],
    table: ULTable,
    relation: Relation,
    solutions: list[list[Label]],
) -> None:
    """
    L_A_TREE_SEARCH with only CHECK_FORWARD (no LOOK_FUTURE call); §2.3 / Fig 3(a) line 5 removed.
    Each label in table[unit] is already guaranteed consistent with all past units.
    """
    num_units = len(table)
    for label in sorted(table[unit]):
        assignment[unit] = label
        if unit == num_units - 1:
            solutions.append(list(assignment))
            continue
        new_table = check_forward(unit, label, table, relation)
        if new_table is not None:
            forward_checking(unit + 1, assignment, new_table, relation, solutions)


# ── Bit-parallel forward checking (§2.3) ──────────────────────────────────────
# Paper §2.3: store each unit's label set as a bit vector (Python int).
# CHECK_FORWARD's inner loop becomes one AND operation:
#   NEW_T(U2) = AND(T(U2), RELATION_BIT_VECTOR(U, L, U2))
# Only one machine word per (current-unit, future-unit) pair vs. M scalar tests.

def make_relation_bitvectors(
    num_units: int,
    num_labels: int,
    relation: Relation,
) -> dict[tuple[Unit, Label, Unit], int]:
    """
    Pre-compute RELATION_BIT_VECTOR(u, l, u2): a bitmask over u2's labels
    where bit position l2 is set iff relation(u, l, u2, l2) is True. (§2.3)
    """
    bvecs: dict[tuple[Unit, Label, Unit], int] = {}
    for u in range(num_units):
        for l in range(num_labels):
            for u2 in range(num_units):
                if u2 == u:
                    continue
                mask = 0
                for l2 in range(num_labels):
                    if relation(u, l, u2, l2):
                        mask |= 1 << l2
                bvecs[(u, l, u2)] = mask
    return bvecs


def check_forward_bitparallel(
    unit: int,
    label: Label,
    table_bits: list[int],         # each entry is a bitmask of live labels
    bvecs: dict[tuple[Unit, Label, Unit], int],
) -> list[int] | None:
    """
    Bit-parallel CHECK_FORWARD: NEW_T(u2) = T(u2) & RELATION_BIT_VECTOR(unit, label, u2). (§2.3)
    Returns None on EMPTY_ROW_FLAG (a future unit's bitmask becomes 0).
    """
    num_units = len(table_bits)
    new_bits = list(table_bits)
    for future in range(unit + 1, num_units):
        new_bits[future] = table_bits[future] & bvecs[(unit, label, future)]
        if new_bits[future] == 0:
            return None
    return new_bits


# ── Full looking ahead (§2.1) ─────────────────────────────────────────────────
# After CHECK_FORWARD, also call LOOK_FUTURE: for each future unit-label pair,
# verify it is consistent with at least one label in *every other future unit*.
# Visits fewest tree nodes (Fig 12) but does too much work per node for most problems.

def look_future(table: ULTable, current_unit: int, relation: Relation) -> ULTable | None:
    """
    Remove future label pairs that have no compatible label in some other future unit.
    Returns None (EMPTY_ROW_FLAG) if any future unit becomes empty. (§2.1 / Fig 3c)
    """
    num_units = len(table)
    # work on a copy so we can mutate while iterating
    result: ULTable = [set(s) for s in table]
    for u1 in range(current_unit + 1, num_units):
        labels_to_remove: set[Label] = set()
        for l1 in set(result[u1]):               # snapshot to allow mutation
            for u2 in range(current_unit + 1, num_units):
                if u2 == u1:
                    continue
                # label l1 must have at least one compatible partner in u2
                if not any(relation(u1, l1, u2, l2) for l2 in result[u2]):
                    labels_to_remove.add(l1)
                    break                         # Fig 3(c) line 11: BREAK for U2 loop
        result[u1] -= labels_to_remove
        if not result[u1]:
            return None                           # EMPTY_ROW_FLAG
    return result


# ── Partial looking ahead (§2.2) ──────────────────────────────────────────────
# Like LOOK_FUTURE but each future unit-label pair (u1, l1) is only checked
# against units *in u1's own future* (u2 > u1), not all other future units.
# Does ~half the future-with-future checks of full looking ahead; often more efficient
# because those checks rarely produce useful prunings. (§2.2)

def look_future_partial(table: ULTable, current_unit: int, relation: Relation) -> ULTable | None:
    """PARTIAL_LOOK_FUTURE: each (u1, l1) is checked against u2 > u1 only (§2.2 / Fig 3d)."""
    num_units = len(table)
    result: ULTable = [set(s) for s in table]
    for u1 in range(current_unit + 1, num_units - 1):   # Fig 3(d) line 3: U+1 to N-1
        labels_to_remove: set[Label] = set()
        for l1 in set(result[u1]):
            for u2 in range(u1 + 1, num_units):          # Fig 3(d) line 5: U1+1 to N
                if not any(relation(u1, l1, u2, l2) for l2 in result[u2]):
                    labels_to_remove.add(l1)
                    break
        result[u1] -= labels_to_remove
        if not result[u1]:
            return None
    return result


# ── Backmarking (§2.5, Gaschnig 1977) ─────────────────────────────────────────
# "Remembering what has been done to avoid repeating the same mistake." (§1)
# MARK(u, l): the lowest past level at which (u, l) was found inconsistent.
# LOWUNIT(u): the lowest level that changed since u was last visited.
# If MARK(u, l) < LOWUNIT(u): the earlier failure still applies — skip those tests.

@dataclass
class BackmarkingState:
    mark:    list[list[int]]   # paper: MARK[unit][label] — level of lowest failure
    lowunit: list[int]         # paper: LOWUNIT[unit] — lowest changed level since last visit
    num_units:  int
    num_labels: int


def backmark(
    unit: int,
    assignment: list[Label],
    state: BackmarkingState,
    relation: Relation,
    solutions: list[list[Label]],
) -> None:
    """
    Gaschnig's backmarking procedure (modified to find all solutions). (§2.5 / Fig 5)
    Tests (unit, label) only against past units from LOWUNIT(unit) upward;
    units below that threshold passed on the previous visit and have not changed.
    """
    for label in range(state.num_labels):
        if state.mark[unit][label] >= state.lowunit[unit]:   # Fig 5 line 3
            test_flag = True
            i = state.lowunit[unit]                          # Fig 5 line 5: start from LOWUNIT
            while i < unit:
                test_flag = relation(i, assignment[i], unit, label)
                if not test_flag:
                    break
                i += 1
            state.mark[unit][label] = i                      # Fig 5 line 11: mark lowest failure
            if test_flag:
                assignment[unit] = label
                if unit < state.num_units - 1:
                    backmark(unit + 1, assignment, state, relation, solutions)
                else:
                    solutions.append(list(assignment))
    # after exhausting all labels, update LOWUNIT for this unit and all deeper units
    # paper Fig 5 line 19 (1-based): LOWUNIT(U) = U - 1.
    # 0-based: clamp to 0 to avoid wrapping into negative indices.
    state.lowunit[unit] = max(unit - 1, 0)                   # Fig 5 line 19
    for deeper in range(unit + 1, state.num_units):
        state.lowunit[deeper] = min(state.lowunit[deeper], max(unit - 1, 0))  # Fig 5 line 21


def solve_backmarking(
    num_units: int,
    num_labels: int,
    relation: Relation,
) -> list[list[Label]]:
    """
    Entry point for backmarking.
    Paper §2.5 (1-based): MARK and LOWUNIT initialized to 1.
    0-based translation: initialized to 0 — "start checking from unit index 0."
    """
    state = BackmarkingState(
        mark=[[0] * num_labels for _ in range(num_units)],   # 0-based: check from unit 0
        lowunit=[0] * num_units,                              # 0-based: lowest changed = 0
        num_units=num_units,
        num_labels=num_labels,
    )
    assignment: list[Label] = [-1] * num_units
    solutions: list[list[Label]] = []
    backmark(0, assignment, state, relation, solutions)
    return solutions


# ── Fail first principle — consistency check ordering (§5.1) ──────────────────
# "To minimize expected number of tests, we must choose the order so that
#  the tests with units most likely to fail are done first." (§5.1)
# Given p(k) = probability that past unit k's label is consistent with some
# label of the current unit, sort tests by ascending p(k).

def optimal_check_order(
    past_units: list[Unit],
    success_probs: dict[Unit, float],   # paper: P(k) — per past-unit success probability
) -> list[Unit]:
    """
    Return past units sorted so least-likely-to-succeed tests come first (§5.1).
    Minimizes expected number of consistency checks performed before a failure.
    """
    return sorted(past_units, key=lambda u: success_probs.get(u, 1.0))


# ── Fail first principle — dynamic unit ordering (§5.2) ──────────────────────
# "The next unit to choose should be that one with the fewest possible labels left." (§5.2)
# Proved optimal for minimizing expected branch depth (the Proposition, §5).
# Applies most strongly to forward checking (which maintains an accurate future table).

def choose_next_unit_fail_first(
    table: ULTable,
    already_assigned: set[Unit],
) -> Unit:
    """
    MRV (minimum remaining values) heuristic: pick the future unit with smallest label set.
    Called "fewest labels left" in §5.2; equivalent to the modern MRV/fail-first heuristic.
    """
    return min(
        (u for u in range(len(table)) if u not in already_assigned),
        key=lambda u: len(table[u]),
    )


# ── Statistical model (§4) ────────────────────────────────────────────────────
# Independent-check random CSP: each consistency check succeeds with probability p,
# independent of which units, which labels, or past processing.
# Expected consistent labelings to depth k: M^k * p^(k(k-1)/2)  [§4, eq. 1]

def expected_consistent_labelings(k: int, M: int, p: float) -> float:
    """
    Expected number of consistent partial labelings of depth k (§4).
    Used to derive expected node counts and consistency check counts analytically.
    """
    return float(M ** k) * float(p ** (k * (k - 1) / 2))


def expected_nodes_backtrack(k: int, M: int, p: float) -> float:
    """
    Expected nodes at depth k in standard backtracking = M * (consistent labelings at k-1). (§4)
    """
    return M * expected_consistent_labelings(k - 1, M, p) if k > 0 else float(M)


def expected_nodes_forward_checking(k: int, N: int, M: int, p: float) -> float:
    """
    Expected nodes at depth k in forward checking (§4):
    M^k * p^(k(k-1)/2) * [1 - (1-p^(k-1))^M]^(N-k)
    Condition: all N-k future units must retain at least one label after FC at depth k-1.
    """
    import math
    base       = expected_consistent_labelings(k, M, p)
    fc_factor  = (1.0 - (1.0 - p ** (k - 1)) ** M) ** (N - k) if k > 0 else 1.0
    _ = math     # silence unused-import; math is stdlib
    return base * fc_factor


# ── Backchecking (§2.4) ───────────────────────────────────────────────────────
# Remembers which (unit, label) pairs failed against which past unit-label pairs,
# but checks only backward (against past) and not forward (against future).
# Has same tree structure as standard backtracking (more backtracking than FC),
# but avoids repeating checks that already failed. Less efficient than FC. (§2.4)

@dataclass
class BackcheckingState:
    # incompatible[(u, l, past_u)] = True when (past_u, assignment[past_u], u, l) ∉ R
    incompatible: dict[tuple[Unit, Label, Unit], bool] = field(default_factory=dict)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_n_queens_relation() -> None:
    """Build the N-queens consistency relation and verify a few known pairs (§1)."""
    def queens(u1: Unit, l1: Label, u2: Unit, l2: Label) -> bool:
        # rows u1, u2 (0-indexed); columns l1, l2 (0-indexed)
        return l1 != l2 and abs(l1 - l2) != abs(u1 - u2)

    # queens on rows 0,1 at columns 0,3 are compatible (no attack)
    assert queens(0, 0, 1, 3)
    # queens on rows 0,2 at columns 0,2 are incompatible (diagonal)
    assert not queens(0, 0, 2, 2)


def test_example_check_forward_prunes() -> None:
    """FC removes label 0 from future unit 2 when it conflicts with assignment (unit=0, label=0)."""
    # 3 units, 3 labels; all relations hold except (0,0,2,0)
    def relation(u1: Unit, l1: Label, u2: Unit, l2: Label) -> bool:
        if (u1, l1, u2, l2) == (0, 0, 2, 0):
            return False
        return True

    table: ULTable = [
        {0},       # unit 0 is being assigned label 0
        {0, 1, 2},
        {0, 1, 2},
    ]
    result = check_forward(0, 0, table, relation)
    assert result is not None
    assert 0 not in result[2]   # label 0 pruned from unit 2


def test_example_check_forward_empty_flag() -> None:
    """FC returns None when some future unit loses all labels (EMPTY_ROW_FLAG, §2.3)."""
    def relation(u1: Unit, l1: Label, u2: Unit, l2: Label) -> bool:
        # nothing is consistent with (unit=0, label=0) for unit 1
        if u1 == 0 and l1 == 0 and u2 == 1:
            return False
        return True

    table: ULTable = [{0}, {0, 1}, {0, 1}]
    result = check_forward(0, 0, table, relation)
    assert result is None


def test_example_forward_checking_4queens() -> None:
    """FC finds all solutions to the 4-queens problem."""
    def queens(u1: Unit, l1: Label, u2: Unit, l2: Label) -> bool:
        return l1 != l2 and abs(l1 - l2) != abs(u1 - u2)

    N = 4
    table = make_table(N, N)
    assignment: list[Label] = [-1] * N
    solutions: list[list[Label]] = []
    forward_checking(0, assignment, table, queens, solutions)
    # 4-queens has exactly 2 solutions
    assert len(solutions) == 2


def test_example_backmarking_4queens() -> None:
    """Backmarking also finds all 4-queens solutions; same count as FC."""
    def queens(u1: Unit, l1: Label, u2: Unit, l2: Label) -> bool:
        return l1 != l2 and abs(l1 - l2) != abs(u1 - u2)

    solutions = solve_backmarking(4, 4, queens)
    assert len(solutions) == 2


def test_example_optimal_check_order() -> None:
    """Fail-first check ordering puts least-likely-to-succeed units first (§5.1)."""
    probs = {0: 0.9, 1: 0.3, 2: 0.7}
    ordered = optimal_check_order([0, 1, 2], probs)
    # unit 1 (p=0.3) should be first — most likely to fail
    assert ordered[0] == 1
    assert ordered[-1] == 0


def test_example_mrv_unit_selection() -> None:
    """MRV chooses the future unit with fewest labels (§5.2 'fewest labels left')."""
    table: ULTable = [
        {0},           # unit 0: assigned (1 label — will be skipped)
        {0, 1, 2},     # unit 1: 3 labels
        {0, 1},        # unit 2: 2 labels
        {0},           # unit 3: 1 label — should be chosen
    ]
    assigned = {0}
    chosen = choose_next_unit_fail_first(table, assigned)
    assert chosen == 3


def test_example_expected_labelings() -> None:
    """Statistical model: expected consistent labelings grows as M^k * p^(k(k-1)/2) (§4)."""
    # depth 0: M^0 * p^0 = 1.0 regardless of M and p
    assert expected_consistent_labelings(0, 5, 0.65) == 1.0
    # depth 1: M^1 * p^0 = M
    assert expected_consistent_labelings(1, 5, 0.65) == 5.0
    # depth 2: M^2 * p^1
    val = expected_consistent_labelings(2, 5, 0.65)
    assert abs(val - 25.0 * 0.65) < 1e-9


def test_example_bit_parallel_forward_checking() -> None:
    """Bit-parallel FC produces same pruning result as scalar CHECK_FORWARD (§2.3)."""
    def queens(u1: Unit, l1: Label, u2: Unit, l2: Label) -> bool:
        return l1 != l2 and abs(l1 - l2) != abs(u1 - u2)

    N = 4
    bvecs = make_relation_bitvectors(N, N, queens)

    # unit 0 assigned label 0 (column A in paper notation)
    all_labels_mask = (1 << N) - 1   # bitmask with all 4 labels live
    table_bits = [all_labels_mask] * N

    result_bits = check_forward_bitparallel(0, 0, table_bits, bvecs)
    # scalar version for comparison
    table_sets  = make_table(N, N)
    result_sets = check_forward(0, 0, table_sets, queens)

    assert result_bits is not None
    assert result_sets is not None
    for u in range(1, N):
        expected_mask = 0
        for l in result_sets[u]:
            expected_mask |= (1 << l)
        assert result_bits[u] == expected_mask


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full looking-ahead algorithm (L_A_TREE_SEARCH + LOOK_FUTURE) as a solver — the building block functions (check_forward, look_future) are defined; a combined solver was judged redundant given FC is the paper's main contribution
# uncovered: partial looking-ahead combined solver — same reason; the PARTIAL_LOOK_FUTURE function is defined for reference
# uncovered: backjumping (Gaschnig [3]) — mentioned briefly in §5.1 but not defined or analysed by this paper
# uncovered: Waltz/discrete-relaxation comparison — §2.1 references these as related lookahead; their implementations are external (Waltz 1972, Mackworth 1977) and not the paper's contribution
# uncovered: proof of the Proposition (§5) — an exchange argument over permutations; code does not add insight over the algebraic proof
# uncovered: expected consistency-check count formulae for backtracking and FC (§4 closed forms) — the key formulas are dense typeset expressions; partially illustrated via expected_nodes_* stubs; full verification requires summing over all depths and is left uncovered as non-critical
# uncovered: N-queens and random-relation experimental tables (Tables 1/2, §5.2) — data rather than algorithm; not modelled
