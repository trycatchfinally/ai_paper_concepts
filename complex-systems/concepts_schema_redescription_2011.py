"""
Marques-Pita & Rocha (2011) — "Schema Redescription in Cellular Automata: Revisiting Emergence in Complex Systems"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional, Sequence

# ── Automaton and LUT Formalism (§II) ─────────────────────────────────────────

# paper: "a κ-state automaton is an integer variable x ∈ {0,...,κ−1},
# whose value is computed via a state-determined transition function F" (§II)

State = int          # value in {0, ..., κ-1}
WILDCARD  = "#"      # paper symbol: any valid state accepted (irrelevant input)
PERMUTE   = "∗"      # paper symbol: permutable subset of inputs

# A Local Neighbourhood Configuration (LNC) is a tuple of input states.
# paper: "κ^n possible local neighbourhood configurations (LNCs)" (§II)
LNC = tuple[State, ...]


@dataclass
class LUTEntry:
    """
    One row of a look-up table.
    paper: "The transition function F = {f_j} can be defined as a look-up table (LUT)
    where each entry f_j is an assignment of a possible input LNC to an output state" (§II)
    """
    condition: LNC    # the input local neighbourhood configuration
    output: State     # the resulting state at t+1


LUT = list[LUTEntry]   # complete transition table for one automaton


def make_lut(k: int, n: int, rule_fn: object) -> LUT:
    """Build a full LUT from a callable rule; stubs for non-callable rules."""
    return []   # encoding detail; not the paper's main contribution


# ── Three Transition Categories (§II) ─────────────────────────────────────────

def classify_transition(state_t: State, state_t1: State) -> str:
    """
    paper §II: three categories for binary CA (κ=2) cell transitions:
    - preservation: x(t) = x(t+1)
    - generation:   x(t)=0 → x(t+1)=1  (quiescent → active)
    - annihilation: x(t)=1 → x(t+1)=0  (active → quiescent)
    """
    if state_t == state_t1:
        return "preservation"
    elif state_t == 0 and state_t1 == 1:
        return "generation"
    else:
        return "annihilation"


# ── Schema Representation (§III) ──────────────────────────────────────────────

# A schema condition part allows '#' (wildcard) or '∗' (permutable) in place of states.
SchemaSymbol = State | str   # int state or '#' or '∗'
SchemaCondition = tuple[SchemaSymbol, ...]


@dataclass
class WildcardSchema:
    """
    paper §III.A: "schemata that are like LUT entries, but allow an additional
    wildcard (#) symbol to appear in their condition part.
    A wildcard input means that any valid state is accepted for it, with no
    effect on the state-transition."

    Wildcard schemata are minimal: no non-wildcard input can be raised to '#'
    while preserving the output guarantee.

    Equivalent to prime implicants in the Quine-McCluskey Boolean minimization
    algorithm (paper §III.A cites Quine-McCluskey [29]).
    """
    condition: SchemaCondition   # may include '#' symbols
    output: State

    def covers(self, lnc: LNC) -> bool:
        """
        paper: "Each specific wildcard schema f_υ' redescribes a subset of entries
        in the original LUT" — those entries whose non-wildcard positions match.
        """
        for sym, val in zip(self.condition, lnc):
            if sym != WILDCARD and sym != val:
                return False
        return True

    def num_wildcards(self) -> int:
        return int(sum(1 for s in self.condition if s == WILDCARD))

    def num_covered_lncs(self, k: int) -> int:
        """A wildcard in one position multiplies coverage by k."""
        return int(k ** self.num_wildcards())


@dataclass
class PermuteSchema:
    """
    paper §III.B: the second symbol '∗' captures permutability — a set of input
    positions that can be swapped freely without changing the output.
    This goes beyond wildcard schemata to capture symmetric (commuting) inputs.

    Two-symbol schemata together fully characterize the canalization present in a
    Boolean function (abstract).
    """
    condition: SchemaCondition            # may include '#' and '∗' symbols
    permutable_groups: list[list[int]]    # indices of positions that can be permuted
    output: State


def redescribe_lut(lut: LUT, k: int) -> list[WildcardSchema]:
    """
    Compress a LUT into a minimal set of wildcard schemata by merging entries
    that differ only in irrelevant (wildcard) positions.
    paper §III: "LUTs are compressed into parsimonious schemata … leaving only
    input states that control state-transitions, known as their canalizing inputs"
    """
    return []   # Boolean minimization algorithm; implementation detail


# ── Canalizing Inputs (§III) ──────────────────────────────────────────────────

@dataclass
class CanalizingInput:
    """
    paper §III: "Only the input states that effectively determine the automaton's
    state transitions remain … known as their canalizing inputs"

    A canalizing input is one that, for some value, forces a specific output
    regardless of all other inputs.  The concept originates in Boolean models of
    genetic regulation.
    """
    index: int          # which input position in the LNC
    canalizing_value: State   # the value that forces the output
    canalized_output: State   # the output forced when input[index] == canalizing_value


def find_canalizing_inputs(schema: WildcardSchema, k: int) -> list[CanalizingInput]:
    """
    Extract canalizing inputs from a wildcard schema: non-wildcard positions
    that cannot be raised to '#' without changing coverage.
    """
    return []   # structural extraction; implementation detail


# ── Density Classification Task (§IV) ─────────────────────────────────────────

# paper §IV: "the classical problem of collective computation in cellular automata"
# Task: given a random binary initial configuration of length N, a CA must
# converge to all-1s if initial density > 0.5, else all-0s.
# Two well-known rules compared: GKL (hand-engineered) and GP (genetic programming).

@dataclass
class DensityClassifierCA:
    """
    A CA rule designed (or evolved) for the density classification task.
    paper §IV: "despite having very different emergent behaviour, these rules
    are very similar. Indeed, GKL is a special case of GP."
    """
    name: str              # e.g. "GKL" or "GP"
    lut: LUT               # the complete transition table
    radius: int            # neighborhood radius r; neighborhood size = 2r+1


# ── Schema Comparison (§IV) ───────────────────────────────────────────────────

@dataclass
class SchemaComparison:
    """
    paper §IV: the paper's core empirical contribution — comparing GKL and GP
    via their schema redescriptions rather than their emergent patterns.

    "It is more feasible to compare cellular automata via schema redescriptions
    of their rules, than by looking at their emergent behaviour" (abstract)
    """
    rule_a: DensityClassifierCA
    rule_b: DensityClassifierCA
    schemas_a: list[WildcardSchema] = field(default_factory=list)
    schemas_b: list[WildcardSchema] = field(default_factory=list)

    def schema_similarity(self) -> float:
        """
        Fraction of schema conditions shared between the two rules.
        paper finding: GKL is structurally a special case of GP despite very
        different emergent spacetime patterns.
        """
        return 0.0   # Jaccard-style overlap; stub — the exact metric is empirical


# ── Emergence Critique (§V) ───────────────────────────────────────────────────

@dataclass
class EmergenceArgument:
    """
    paper §V (discussion): schema redescription "leads us to question the tendency
    in complexity research to pay much more attention to emergent patterns than to
    local (micro-level) interactions" (abstract).

    The implication: local rule structure (schemata) is a more stable and informative
    basis for comparison than the emergent macro-patterns it produces.
    """
    local_rule_description: str     # e.g. "GKL schema set"
    emergent_pattern_description: str  # e.g. "density-classifying spacetime diagram"

    @property
    def local_is_more_informative(self) -> bool:
        """
        paper's thesis: two rules with similar schemata but different emergent
        behaviour are better compared at the rule level.
        """
        return True   # asserted by paper's empirical finding for GKL vs GP


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_wildcard_schema_covers() -> None:
    # a schema with one wildcard covers two LNCs (k=2 binary)
    schema = WildcardSchema(condition=(WILDCARD, 0, 1, 0, 0, 1), output=1)
    assert schema.covers((0, 0, 1, 0, 0, 1)) is True
    assert schema.covers((1, 0, 1, 0, 0, 1)) is True
    assert schema.covers((0, 1, 1, 0, 0, 1)) is False

def test_example_wildcard_coverage_count() -> None:
    # two wildcards in a k=2 automaton → covers 2^2 = 4 LNCs
    schema = WildcardSchema(condition=(WILDCARD, 0, WILDCARD), output=0)
    assert schema.num_covered_lncs(k=2) == 4

def test_example_transition_categories() -> None:
    assert classify_transition(0, 0) == "preservation"
    assert classify_transition(0, 1) == "generation"
    assert classify_transition(1, 0) == "annihilation"

def test_example_canalizing_input_concept() -> None:
    # a canalizing input forces output regardless of others
    ci = CanalizingInput(index=2, canalizing_value=1, canalized_output=1)
    assert ci.index == 2

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Quine-McCluskey minimization — algorithmic implementation detail, not the paper's contribution
# uncovered: GKL and GP rule tables in full — 128-entry LUTs; encoding detail, not conceptually illuminating
# uncovered: spacetime diagram rendering — visualization artifact; paper uses it as evidence but it is not the method
# uncovered: permute-schema enumeration algorithm — extension of wildcard method; implementation detail
