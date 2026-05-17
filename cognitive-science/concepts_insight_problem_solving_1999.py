"""
Knoblich, Ohlsson, Haider, and Rhenius (1999) — "Constraint Relaxation and Chunk
Decomposition in Insight Problem Solving"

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

# ── Core Taxonomy ─────────────────────────────────────────────────────────────

class ConstraintScope(Enum):
    """Hierarchy of constraint scopes in matchstick arithmetic (§ General Theory).

    Wider scope → lower probability of relaxation → harder problems.
    Maps onto three representational levels: numeral, functional-term, equation.
    """
    NARROW  = auto()   # value constraint: applies at the numeral level
    MEDIUM  = auto()   # operator constraint: applies at the functional-term level
    WIDE    = auto()   # tautology constraint: applies at the equation level


class ChunkTightness(Enum):
    """Tightness of a perceptual chunk (§ Chunk Decomposition).

    Tight chunks have components that are NOT themselves meaningful chunks.
    Loose chunks have components that ARE themselves meaningful chunks.
    Intermediate chunks sit between the two extremes.

    Tight → lower probability of decomposition → harder problems.
    """
    LOOSE        = auto()   # composite Roman numerals (VII = V + I + I)
    INTERMEDIATE = auto()   # plus sign (+), equal sign (=)
    TIGHT        = auto()   # primitive symbols: I, V, X, minus sign


# ── Constraint Model ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Constraint:
    """An implicit rule that restricts the problem solver's solution space.

    Paper calls these "constraints" (§ Constraint Relaxation).  Active constraints
    define which moves the solver considers possible; relaxing one expands the space.
    """
    name:  str             # human label, e.g. "value", "operator", "tautology"
    scope: ConstraintScope # determines how hard the constraint is to relax

    def relaxation_difficulty(self) -> int:
        """Ordinal difficulty of relaxing this constraint.

        Paper: "constraints are more difficult to relax the higher the level
        at which they apply" (§ Constraint Relaxation > Task difficulty).
        """
        return self.scope.value   # NARROW=1, MEDIUM=2, WIDE=3


# Standard constraints operative in matchstick arithmetic (§ Application)
VALUE_CONSTRAINT     = Constraint("value",     ConstraintScope.NARROW)
OPERATOR_CONSTRAINT  = Constraint("operator",  ConstraintScope.MEDIUM)
TAUTOLOGY_CONSTRAINT = Constraint("tautology", ConstraintScope.WIDE)


# ── Chunk Model ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Chunk:
    """A perceptual pattern encoded in long-term memory (§ Chunk Decomposition).

    Expert problem solving builds large chunk repertoires.  When a chunk is active
    but unhelpful, an impasse results; insight requires decomposing the chunk into
    its component features (Ohlsson, 1990).
    """
    symbol:    str           # surface representation, e.g. "VII", "V", "+"
    tightness: ChunkTightness

    def decomposition_difficulty(self) -> int:
        """Ordinal difficulty of decomposing this chunk.

        Paper: chunk decomposition begins with loose chunks; tight chunks resist
        decomposition because their sub-components lack meaning in context
        (§ Chunk Decomposition > Task difficulty).
        """
        return self.tightness.value   # LOOSE=1, INTERMEDIATE=2, TIGHT=3


# Representative chunks from the matchstick domain
CHUNK_VII  = Chunk("VII", ChunkTightness.LOOSE)        # composite numeral
CHUNK_IV   = Chunk("IV",  ChunkTightness.LOOSE)        # composite numeral
CHUNK_V    = Chunk("V",   ChunkTightness.TIGHT)        # primitive symbol
CHUNK_X    = Chunk("X",   ChunkTightness.TIGHT)        # primitive symbol
CHUNK_I    = Chunk("I",   ChunkTightness.TIGHT)        # primitive symbol
CHUNK_PLUS = Chunk("+",   ChunkTightness.INTERMEDIATE) # two meaningful parts: | and —
CHUNK_EQ   = Chunk("=",   ChunkTightness.INTERMEDIATE) # two parts; one is a minus sign


# ── Problem Type ──────────────────────────────────────────────────────────────

@dataclass
class ProblemType:
    """A category of matchstick arithmetic problems sharing the same sources of
    difficulty (§ Problem Types).

    Four types (A–D) define a difficulty ordering based on which constraints must be
    relaxed and which chunks must be decomposed.
    """
    label:               str                    # "A", "B", "C", or "D"
    constraints_needed:  list[Constraint]       # constraints that block the solution
    chunks_to_decompose: list[Chunk]            # chunks that must be broken apart

    # ── worked examples from §Problem Types ──
    example_problem:  str = ""   # e.g. "VI = VII + I"
    example_solution: str = ""   # e.g. "VII = VI + I"

    def predicted_difficulty(self) -> int:
        """Composite ordinal difficulty score.

        Derived from: max constraint scope + max chunk tightness (paper does not
        define an interval scale, so this is an ordinal proxy only — see §Problem
        Types: "Without an interval scale for measuring amount of difficulty…").
        """
        constraint_score = max(
            (c.relaxation_difficulty() for c in self.constraints_needed),
            default=0,
        )
        chunk_score = max(
            (ch.decomposition_difficulty() for ch in self.chunks_to_decompose),
            default=0,
        )
        return constraint_score + chunk_score


# Instantiate the four canonical problem types (§ Problem Types)
TYPE_A = ProblemType(
    label="A",
    constraints_needed=[VALUE_CONSTRAINT],
    chunks_to_decompose=[CHUNK_VII, CHUNK_IV],   # both loose
    example_problem="VI = VII + I",
    example_solution="VII = VI + I",
)

TYPE_B = ProblemType(
    label="B",
    constraints_needed=[VALUE_CONSTRAINT, OPERATOR_CONSTRAINT],
    chunks_to_decompose=[CHUNK_PLUS, CHUNK_IV],  # intermediate + loose
    example_problem="I = II + II",
    example_solution="I = III - II",
)

TYPE_C = ProblemType(
    label="C",
    constraints_needed=[OPERATOR_CONSTRAINT, TAUTOLOGY_CONSTRAINT],
    chunks_to_decompose=[CHUNK_PLUS, CHUNK_EQ],  # both intermediate
    example_problem="III = III + III",
    example_solution="III = III = III",
)

TYPE_D = ProblemType(
    label="D",
    constraints_needed=[VALUE_CONSTRAINT],       # narrow — same as Type A
    chunks_to_decompose=[CHUNK_X, CHUNK_V],      # both tight — harder than A
    example_problem="XI = III + III",
    example_solution="VI = III + III",
)


# ── Impasse and Representational Change ───────────────────────────────────────

@dataclass
class ProblemState:
    """Snapshot of the solver's problem representation at one moment in time.

    Paper (§ General Theory): "past experience biases the initial representation…
    The initial representation activates potentially useful knowledge elements…
    [which] implicitly define a space of possible solutions."
    """
    active_constraints:  set[Constraint]   # constraints currently blocking search
    active_chunks:       set[Chunk]        # chunks currently parsed in the scene
    solution_found:      bool = False

    def in_impasse(self) -> bool:
        """True when the current space of possibilities contains no solution.

        Paper: impasse = state of mind where the thinker "does not know what to
        do next" (§ Abstract).  Here modelled as: active constraints block every
        move and no solution has been found.
        """
        return not self.solution_found and len(self.active_constraints) > 0

    def relax_constraint(self, c: Constraint) -> "ProblemState":
        """Return new state with one constraint removed (§ Constraint Relaxation).

        Relaxation is NOT deliberate: "one of the mind's responses to persistent
        failure" (§ Constraint Relaxation).
        """
        return ProblemState(
            active_constraints=self.active_constraints - {c},
            active_chunks=self.active_chunks,
            solution_found=self.solution_found,
        )

    def decompose_chunk(self, ch: Chunk) -> "ProblemState":
        """Return new state with one chunk replaced by its components (§ Chunk Decomposition).

        Decomposition alters the perceptual parse, potentially revealing moves
        previously invisible to the solver.
        """
        return ProblemState(
            active_constraints=self.active_constraints,
            active_chunks=self.active_chunks - {ch},
            solution_found=self.solution_found,
        )


# ── Transfer Model ────────────────────────────────────────────────────────────

@dataclass
class SolverMemory:
    """Persistent record of representational changes across problems (§ Transfer).

    Paper: "Once a problem representation has been changed, the change persists
    and so should transfer to all relevant subsequent problems."  Transfer here is
    mechanism-based (relaxed constraints stay relaxed; decomposed chunks stay
    decomposed), not merely surface-similarity-based.
    """
    relaxed_constraints:   set[Constraint] = field(default_factory=set)
    decomposed_chunks:     set[Chunk]      = field(default_factory=set)

    def update_from_state(self, before: ProblemState, after: ProblemState) -> None:
        """Record any new relaxations or decompositions that occurred."""
        self.relaxed_constraints  |= (before.active_constraints - after.active_constraints)
        self.decomposed_chunks    |= (before.active_chunks       - after.active_chunks)

    def effective_initial_state(self, base: ProblemState) -> ProblemState:
        """Return initial state for a new problem, pre-populated with past changes.

        Implements the transfer prediction: a solver who has already relaxed
        OPERATOR_CONSTRAINT starts a new problem with that constraint absent,
        collapsing difficulty differences among problem types (§ Transfer).
        """
        return ProblemState(
            active_constraints=base.active_constraints - self.relaxed_constraints,
            active_chunks=base.active_chunks           - self.decomposed_chunks,
            solution_found=False,
        )


# ── Similarity vs. Representational-Change Transfer ───────────────────────────

class TransferSource(Enum):
    """Two orthogonal sources of transfer examined in Experiment 2 (§ Experiment 2).

    Similarity transfer (Thorndike's identical-elements hypothesis) and
    representational-change transfer are separately manipulable in the matchstick
    domain by independently varying numeral identity and equation order.
    """
    SIMILARITY             = auto()  # same numerals and/or same order
    REPRESENTATIONAL_CHANGE = auto() # same constraint/chunk type, different surface


@dataclass(frozen=True)
class TransferProblemPair:
    """An acquisition problem paired with a transfer problem (§ Experiment 2).

    Four similarity conditions (same-same, same-numerals, same-order, different-
    different) crossed with representational-change (same type vs. different type)
    allow teasing apart the two transfer mechanisms.
    """
    acquisition:    str   # e.g. "IV = V - III"
    transfer:       str   # e.g. "V - III = IV"
    same_numerals:  bool
    same_order:     bool
    same_type:      bool  # True when both require the same constraint/chunk changes

    def transfer_source(self) -> TransferSource:
        """Predict the dominant source of transfer.

        Paper finding: representational-change transfer operates independently of
        surface similarity (§ Experiment 2 > Discussion).
        """
        if self.same_type:
            return TransferSource.REPRESENTATIONAL_CHANGE
        return TransferSource.SIMILARITY


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_difficulty_ordering() -> None:
    """Verify the predicted difficulty ordering A < B < C; A < D (§ Problem Types)."""
    assert TYPE_A.predicted_difficulty() < TYPE_B.predicted_difficulty()
    assert TYPE_B.predicted_difficulty() < TYPE_C.predicted_difficulty()
    assert TYPE_A.predicted_difficulty() < TYPE_D.predicted_difficulty()


def test_example_impasse_and_relaxation() -> None:
    """Illustrate how relaxing a constraint breaks an impasse (§ Constraint Relaxation)."""
    initial = ProblemState(
        active_constraints={VALUE_CONSTRAINT, OPERATOR_CONSTRAINT},
        active_chunks={CHUNK_PLUS, CHUNK_IV},
    )
    assert initial.in_impasse()

    # relax the narrower constraint first (higher probability per the theory)
    after_value_relax = initial.relax_constraint(VALUE_CONSTRAINT)
    assert VALUE_CONSTRAINT not in after_value_relax.active_constraints
    assert after_value_relax.in_impasse()   # still stuck — need to relax operator too

    after_both_relax = after_value_relax.relax_constraint(OPERATOR_CONSTRAINT)
    # now no constraints block; assume solution can be found
    solved = ProblemState(
        active_constraints=after_both_relax.active_constraints,
        active_chunks=after_both_relax.active_chunks,
        solution_found=True,
    )
    assert not solved.in_impasse()


def test_example_chunk_tightness_ordering() -> None:
    """Verify that tight chunks are harder to decompose than loose/intermediate ones."""
    assert CHUNK_VII.decomposition_difficulty()  < CHUNK_PLUS.decomposition_difficulty()
    assert CHUNK_PLUS.decomposition_difficulty() < CHUNK_V.decomposition_difficulty()


def test_example_transfer_via_memory() -> None:
    """Show that a solved problem deposits changes that ease the next problem (§ Transfer)."""
    memory = SolverMemory()

    # Solver encounters a Type B problem and relaxes value + operator constraints
    before = ProblemState(
        active_constraints={VALUE_CONSTRAINT, OPERATOR_CONSTRAINT},
        active_chunks={CHUNK_PLUS, CHUNK_IV},
    )
    after = ProblemState(
        active_constraints=set(),
        active_chunks={CHUNK_IV},
        solution_found=True,
    )
    memory.update_from_state(before, after)

    # Next Type C problem starts with a head-start: value + operator already relaxed
    type_c_base = ProblemState(
        active_constraints={OPERATOR_CONSTRAINT, TAUTOLOGY_CONSTRAINT},
        active_chunks={CHUNK_PLUS, CHUNK_EQ},
    )
    effective = memory.effective_initial_state(type_c_base)
    assert OPERATOR_CONSTRAINT not in effective.active_constraints   # transferred
    assert TAUTOLOGY_CONSTRAINT in effective.active_constraints      # not yet relaxed


def test_example_transfer_source_classification() -> None:
    """Illustrate the two-source transfer model from Experiment 2 (§ Experiment 2)."""
    same_same = TransferProblemPair(
        acquisition="IV = V - III",
        transfer="IV = V - III",
        same_numerals=True,
        same_order=True,
        same_type=True,
    )
    diff_diff = TransferProblemPair(
        acquisition="IV = V - III",
        transfer="X - III = IX",
        same_numerals=False,
        same_order=False,
        same_type=True,    # same problem type → representational-change transfer
    )
    assert same_same.transfer_source() == TransferSource.REPRESENTATIONAL_CHANGE
    assert diff_diff.transfer_source() == TransferSource.REPRESENTATIONAL_CHANGE


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: matchstick arithmetic visual parse tree — paper sketches a three-level
#   representation (numeral / functional-term / equation) but provides no formal
#   grammar; modelling the parser adds no insight beyond what ConstraintScope captures
# uncovered: Experiments 1A/1B statistical analysis (ANOVA, Wilcoxon tests) —
#   numerical replication requires the raw data; the ordinal predictions are
#   fully covered by predicted_difficulty()
# uncovered: Experiment 3 (set effects / fixation) — tests a third mechanism
#   (mental set / Einstellung) that the paper treats as complementary, not central
# uncovered: Experiment 4 (individual differences, verbal reports) — qualitative
#   protocol analysis; does not add to the structural model captured here
# uncovered: mathematical proofs for scope/tightness ordering — paper argues by
#   analogy to parse-tree node height; proof does not add insight in code form
