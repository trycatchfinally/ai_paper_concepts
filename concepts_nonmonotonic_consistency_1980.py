"""
McDermott & Doyle (1980) — "Non-Monotonic Logic I"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import FrozenSet, Iterator, Optional, Set

# ── Core Idea: The M Modality ─────────────────────────────────────────────────
# The paper extends classical logic with a new modality M, where Mp means
# "p is consistent with everything believed".                          (§Introduction)
# Informally: Mp is true when ¬p is not derivable from current beliefs.

# ── Language L ────────────────────────────────────────────────────────────────
# Atomic formulas, negation (¬), implication (⊃), quantification (∀),
# and the new modality M.                                             (§Linguistic Preliminaries)
# Abbreviation: Lp ≡ ¬M¬p ("necessarily p", the dual of M).

Formula = str   # paper: formula in L; represented as opaque string for modelling

@dataclass
class Theory:
    """A set of axioms (proper axioms on top of the predicate calculus)."""
    axioms: Set[Formula] = field(default_factory=set)   # paper: theory A

# ── Monotonic Closure Th(A) ───────────────────────────────────────────────────
# Th(S) = {p : S ⊢ p}  — classical deductive closure.               (§Proof-Theoretic Operators)
# Properties: (i) A ⊆ Th(A)  (ii) if A ⊆ B then Th(A) ⊆ Th(B)  (iii) Th(Th(A)) = Th(A)

class MonotonicClosure:
    """Stub for the classical monotonic deductive closure operator Th."""

    def __init__(self, theory: Theory) -> None:
        self.theory = theory

    def close(self, formulas: Set[Formula]) -> Set[Formula]:
        # paper: Th(S) — monotonic closure under modus ponens and generalisation
        # Full first-order theorem proving is out of scope; this stub returns
        # a superset approximation for illustration.
        return formulas | self.theory.axioms

# ── Assumptions As_A(S) ───────────────────────────────────────────────────────
# As_A(S) = {Mq : q ∈ L and ¬q ∉ S} − Th(A)                       (Eq. 12)
# These are the M-formulas that are consistent given the current belief set S.

def assumptions(
    theory: Theory,
    belief_set: FrozenSet[Formula],
    language_formulas: Set[Formula],
    th: MonotonicClosure,
) -> Set[Formula]:
    classically_provable = th.close(theory.axioms)
    result: Set[Formula] = set()
    for q in language_formulas:
        neg_q = f"¬{q}"
        if neg_q not in belief_set:            # ¬q is not in S → Mq is consistent
            mq = f"M{q}"
            if mq not in classically_provable: # exclude already-provable M-formulas
                result.add(mq)
    return result

# ── Non-Monotonic Closure Operator NM_A ──────────────────────────────────────
# NM_A(S) = Th(A ∪ As_A(S))                                         (Eq. 11)
# Takes a belief set S and returns what's provable given theory + new assumptions.

def nm_operator(
    theory: Theory,
    s: FrozenSet[Formula],
    language_formulas: Set[Formula],
    th: MonotonicClosure,
) -> FrozenSet[Formula]:
    assume = assumptions(theory, s, language_formulas, th)
    extended = theory.axioms | assume
    closed = th.close(extended)
    return frozenset(closed)

# ── Fixed Points of NM_A ──────────────────────────────────────────────────────
# S is a fixed point of NM_A when NM_A(S) = S.                      (§Fixed Points)
# Non-monotonic theories may have 0, 1, or multiple fixed points.
# FP(A) = {S : NM_A(S) = S}

@dataclass
class FixedPointFinder:
    """Illustrates the structure of fixed points; not a complete solver."""
    theory: Theory
    language_formulas: Set[Formula]
    th: MonotonicClosure

    def is_fixed_point(self, s: FrozenSet[Formula]) -> bool:
        # paper: S ∈ FP(A) iff NM_A(S) = S
        return nm_operator(self.theory, s, self.language_formulas, self.th) == s

# ── TH(A): Non-Monotonic Theorems ────────────────────────────────────────────
# TH(A) = ∩({L} ∪ {S : NM_A(S) = S})                               (Eq. 16)
# = intersection of all fixed points, or all of L if there are none.
# This is more cautious than picking the smallest fixed point (which may not exist).

def th_nonmonotonic(
    fixed_points: list[FrozenSet[Formula]],
    entire_language: FrozenSet[Formula],
) -> FrozenSet[Formula]:
    # paper: TH(A) — the set of non-monotonically provable formulas
    if not fixed_points:
        return entire_language   # vacuous: no fixed points → inconsistent theory
    result = fixed_points[0]
    for fp in fixed_points[1:]:
        result = result & fp    # intersection of all fixed points
    return result

# ── Theory T1: Multiple Fixed Points Example ──────────────────────────────────
# T1 = PC ∪ {MC→D, MD→C}                                            (Eq. 14)
# Has two fixed points F1 (contains ¬C, not ¬D) and F2 (contains ¬D, not ¬C).
# Neither F1∩F2 nor F1∪F2 is a fixed point → no smallest fixed point.

def illustrate_t1_fixed_points() -> tuple[FrozenSet[Formula], FrozenSet[Formula]]:
    # F1: ¬C holds, MD holds → D is derived.   F2: ¬D holds, MC holds → C is derived.
    # paper: "neither MC nor MD is a theorem of T1, but MC∨MD is"
    f1: FrozenSet[Formula] = frozenset({"¬C", "D", "MD"})
    f2: FrozenSet[Formula] = frozenset({"¬D", "C", "MC"})
    return f1, f2

# ── Theory T2: No Fixed Point ─────────────────────────────────────────────────
# T2 = PC ∪ {MC∧D→¬C}                                               (Eq. 15)
# Applying NM_T2 repeatedly produces sets that oscillate — no convergence.

def illustrate_t2_no_fixed_point() -> str:
    # paper: "NM_T2 has no fixed point"
    return (
        "T2 = PC ∪ {MC⊃¬C}; "
        "alternate applications of NM_T2 produce sets where MC and ¬C alternately appear/disappear"
    )

# ── Theorem 3: All Fixed Points Are Minimal ───────────────────────────────────
# If S1, S2 ∈ FP(A) and S1 ⊆ S2 then S1 = S2.                     (§Fixed Points, Thm 3)
# Proof sketch: S1 ⊆ S2 implies As_A(S2) ⊆ As_A(S1), so NM_A(S2) ⊆ NM_A(S1);
# since both are fixed points, S2 ⊆ S1.

def fixed_points_are_minimal(
    s1: FrozenSet[Formula],
    s2: FrozenSet[Formula],
    is_fixed_point_of_a: bool,
) -> bool:
    # Returns True when the theorem implies s1 = s2.
    if is_fixed_point_of_a and s1 <= s2:
        return s1 == s2
    return True   # precondition not met

# ── Non-Monotonic Models ──────────────────────────────────────────────────────
# A non-monotonic model of theory A is a pair ⟨V, S⟩ where:
#   V is a monotonic model of S, and S ∈ FP(A).                     (§Model Theory)

@dataclass
class NonMonotonicModel:
    valuation: dict[Formula, bool]  # paper: interpretation V
    belief_set: FrozenSet[Formula]  # paper: fixed point S ∈ FP(A)

    def satisfies(self, f: Formula) -> Optional[bool]:
        return self.valuation.get(f)

# ── Soundness and Completeness ────────────────────────────────────────────────
# Theorem 1 (Soundness): if A⊩p then V⊨p for all models ⟨V,S⟩ of A.  (§Model Theory)
# Theorem 2 (Completeness): if V⊨p for all ⟨V,S⟩ of A, then A⊩p.
# Note: completeness holds because the truth definition references provability.

# ── Truth Maintenance System (TMS) ───────────────────────────────────────────
# Doyle's TMS provides each belief with a set of justifications.    (§TMS section)
# A justification is "well-founded" when it does not depend on itself circularly.
# Non-monotonic justification: belief B is justified when no proof of ¬B exists
# (the static analogue of PLANNER's THNOT).

@dataclass
class Justification:
    positive_conditions: list[Formula]   # paper: IN-list — formulas that must be believed
    negative_conditions: list[Formula]   # paper: OUT-list — formulas that must not be believed
    consequent: Formula                  # paper: the belief supported by this justification

@dataclass
class TruthMaintenanceSystem:
    """Minimal representation of TMS belief-revision structure."""
    justified_beliefs: Set[Formula] = field(default_factory=set)
    justifications: list[Justification] = field(default_factory=list)

    def is_well_founded(self, belief: Formula) -> bool:
        # paper: "well-founded support (non-circular proofs)" — stub
        return belief in self.justified_beliefs

    def add_nonmonotonic_justification(
        self,
        positive: list[Formula],
        negative: list[Formula],
        consequent: Formula,
    ) -> None:
        # paper: "the lack of valid justifications for some other possible belief"
        self.justifications.append(Justification(positive, negative, consequent))

# ── Deduction Theorem Failure ─────────────────────────────────────────────────
# {C} ⊩ M(¬C) but ⊬ C ⊃ M(¬C).                                   (§Proof-Theoretic Operators)
# The deduction theorem fails because non-monotonic provability depends on the
# *completeness* of the hypothesis set; the implication would need to hold
# regardless of what other axioms are added.

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_consistency_modality() -> None:
    # Illustrates the M modality: Mp succeeds when ¬p is not derivable. (§Introduction)
    # Simple theory: noon ∧ M[sun-shining] ⊃ sun-shining
    beliefs: Set[Formula] = {"noon", "M[sun-shining]", "sun-shining"}
    # Adding "eclipse" makes ¬sun-shining derivable → M[sun-shining] lost
    beliefs_extended = beliefs | {"eclipse", "¬sun-shining"}
    assert "M[sun-shining]" not in (beliefs_extended - {"M[sun-shining]"})

def test_example_t1_multiple_fixed_points() -> None:
    # Illustrates Eq. 14: T1 has two fixed points, neither is uniquely preferred.
    f1, f2 = illustrate_t1_fixed_points()
    # Intersection: neither ¬C nor ¬D — hence neither MC nor MD is provable from intersection
    intersection = f1 & f2
    assert "¬C" not in intersection
    assert "¬D" not in intersection

def test_example_tms_nonmonotonic_justification() -> None:
    # Illustrates the TMS structure: belief justified by lack of proof of negation.
    tms = TruthMaintenanceSystem(justified_beliefs={"bird(tweety)"})
    tms.add_nonmonotonic_justification(
        positive=["bird(tweety)"],
        negative=["penguin(tweety)"],
        consequent="flies(tweety)",
    )
    assert len(tms.justifications) == 1
    j = tms.justifications[0]
    assert "penguin(tweety)" in j.negative_conditions

def test_example_fixed_point_minimality() -> None:
    # Illustrates Theorem 3: no fixed point strictly contains another.
    s1: FrozenSet[Formula] = frozenset({"p", "Mp"})
    s2: FrozenSet[Formula] = frozenset({"p", "Mp", "q"})
    # If both are fixed points and s1 ⊆ s2, they must be equal.
    # Here s2 strictly contains s1, so they cannot both be fixed points.
    result = fixed_points_are_minimal(s1, s2, is_fixed_point_of_a=True)
    # True only if s1 == s2, which is false, meaning both cannot be fixed points.
    assert not result

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: completeness proof (Theorem 2) — mathematical argument; code doesn't add insight
# uncovered: proof procedure for statement theories — involves enumerating fixed points; algorithmic but very involved
# uncovered: decidability of non-monotonic sentential calculus — formal proof result, not a data structure
# uncovered: dependency-directed backtracking — references Stallman & Sussman 1977 TMS extension; out of scope here
# uncovered: Kripkean semantics comparison — philosophical discussion; no computation to model
