"""
Corcoran (1972) — "Completeness of an Ancient Logic"

Proves strong completeness of Aristotle's syllogistic: every valid argument
formable in the categorical language is demonstrable by a formal deduction in
Aristotle's natural deduction system D. The paper formalises the language,
semantics, and deductive system, then constructs a canonical "natural"
interpretation for any maximally consistent set.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import FrozenSet, Optional, Set

# ── §1 The Language ───────────────────────────────────────────────────────────

# V: nonempty set of "categorical term" characters (nonlogical constants)
Term = str                  # paper: member of V, e.g. "x", "y", "n", "m"

class Connective(Enum):
    """The four logical constants of L (§1)."""
    A = auto()   # Axy  — "All X's are Y's"  (universal affirmative)
    N = auto()   # Nxy  — "No X's are Y's"   (universal negative)
    S = auto()   # Sxy  — "Some X's are Y's" (particular affirmative)
    D = auto()   # $xy  — "Some X's are not Y's" (particular negative); '$' in paper

@dataclass(frozen=True)
class Sentence:
    """
    A member of L: a logical constant followed by two *distinct* nonlogical
    constants (§1). Aristotle systematically avoids Axx, Sxx, etc.
    """
    conn: Connective
    subject: Term    # paper: first nonlogical constant
    predicate: Term  # paper: second nonlogical constant

    def __post_init__(self) -> None:
        if self.subject == self.predicate:
            raise ValueError("Aristotelian sentences require two distinct terms")

    def __str__(self) -> str:
        sym = {Connective.A: "A", Connective.N: "N",
               Connective.S: "S", Connective.D: "$"}
        return f"{sym[self.conn]}{self.subject}{self.predicate}"

def contradictory(d: Sentence) -> Sentence:
    """
    C(d) — the contradictory of sentence d (§1).
    Axy ↔ $xy  and  Nxy ↔ Sxy.
    """
    pairs = {
        Connective.A: Connective.D,
        Connective.D: Connective.A,
        Connective.N: Connective.S,
        Connective.S: Connective.N,
    }
    return Sentence(pairs[d.conn], d.subject, d.predicate)

def is_universal(d: Sentence) -> bool:
    """True when d is Axy or Nxy (§3.2)."""
    return d.conn in (Connective.A, Connective.N)

def is_particular(d: Sentence) -> bool:
    """True when d is Sxy or $xy (§3.2)."""
    return d.conn in (Connective.S, Connective.D)

@dataclass(frozen=True)
class Argument:
    """An ordered pair (P, d) of premises and conclusion (§1)."""
    premises: FrozenSet[Sentence]
    conclusion: Sentence

# ── §2 The Semantics ──────────────────────────────────────────────────────────

# An interpretation i assigns a nonempty set to each term in V.
# For general use, objects are strings; for natural interpretations (§4) objects
# are subsets of V (FrozenSet[Term]), captured by NaturalInterpretation below.
Interpretation = dict[Term, FrozenSet[str]]   # term → nonempty set of string "objects"
NaturalInterpretation = dict[Term, FrozenSet[FrozenSet[Term]]]  # term → set of subsets of V (§4)

def evaluate_natural(i: NaturalInterpretation, d: Sentence) -> bool:
    """
    Truth of sentence d under a natural interpretation (§2, §4).
    Same semantics as evaluate() but over sets of subsets-of-V as objects.
    """
    ix, iy = i[d.subject], i[d.predicate]
    if d.conn == Connective.A:
        return ix <= iy
    elif d.conn == Connective.N:
        return ix.isdisjoint(iy)
    elif d.conn == Connective.S:
        return not ix.isdisjoint(iy)
    else:  # Connective.D
        return not ix <= iy

def evaluate(i: Interpretation, d: Sentence) -> bool:
    """
    Truth of sentence d under interpretation i (§2).
    - iAxy = t  iff  i(x) ⊆ i(y)
    - iNxy = t  iff  i(x) ∩ i(y) = ∅
    - iSxy = t  iff  i(x) ∩ i(y) ≠ ∅
    - i$xy = t  iff  i(x) ⊄ i(y)  (some x not in y)
    """
    ix, iy = i[d.subject], i[d.predicate]
    if d.conn == Connective.A:
        return ix <= iy
    elif d.conn == Connective.N:
        return ix.isdisjoint(iy)
    elif d.conn == Connective.S:
        return not ix.isdisjoint(iy)
    else:  # Connective.D
        return not ix <= iy

def is_true_interpretation_of(i: Interpretation, premises: Set[Sentence]) -> bool:
    """i is a true interpretation of P when i makes every sentence in P true (§2)."""
    return all(evaluate(i, s) for s in premises)

def is_logical_consequence(premises: Set[Sentence], conclusion: Sentence,
                           interpretations: list[Interpretation]) -> bool:
    """
    P ⊨ d: every true interpretation of P is a true interpretation of d (§2).
    In practice we check a finite list of candidate interpretations; the paper's
    proof works over all possible interpretations.
    """
    for i in interpretations:
        if is_true_interpretation_of(i, premises) and not evaluate(i, conclusion):
            return False
    return True

# ── §2.1 Semantic Principles (the eight laws used in completeness proof) ──────

class SemanticLaw(Enum):
    """
    Enumerated for reference; proofs are in §2.1.
    These laws are stated as semantic entailments, not inference rules.
    """
    LAW_OF_CONTRADICTION = "For all i, i(d) ≠ i(C(d))"
    C1 = "Nxy ⊨ Nyx"          # Conversion of universal negatives
    C2 = "Axy ⊨ Syx"          # Conversion of universal affirmatives to particular
    C3 = "Sxy ⊨ Syx"          # Conversion of particular affirmatives
    PS1 = "Azy,Axz ⊨ Axy"    # Barbara (perfect syllogism 1)
    PS2 = "Nzy,Axz ⊨ Nxy"    # Celarent (perfect syllogism 2)
    PS3 = "Azy,Sxz ⊨ Sxy"    # Datisi (perfect syllogism 3)
    PS4 = "Nzy,Sxz ⊨ $xy"   # Ferio (perfect syllogism 4)
    REDUCTIO = "P ⊨ d  if  P∪{C(d)} ⊨ e  and  P∪{C(d)} ⊨ C(e)"

# ── §3 Aristotle's Deductive System D ────────────────────────────────────────

class LineTag(Enum):
    """Annotation tags for deduction lines (§3, annotation scheme)."""
    PREMISE        = "+"   # assume as premise
    CONCLUSION_Q   = "?"   # what we want to show
    HYPOTHESIS     = "h"   # reductio hypothesis (negation of goal)
    REPEAT         = "a"   # accepted / repeated line
    CONVERSION     = "c"   # obtained by a conversion rule
    SYLLOGISM      = "s"   # obtained by a perfect syllogism rule
    CONTRADICTION  = "B"   # "but" — last line of indirect deduction (prefixed to another tag)

@dataclass
class DeductionLine:
    """One annotated line in a deduction (§3, annotation scheme)."""
    tag: LineTag
    sentence: Sentence
    reductio_flag: bool = False   # paper's "B" prefix (§3, annotation 6)
    justification: str = ""       # e.g. "PS1 from lines 1,2"

@dataclass
class DirectDeduction:
    """
    A direct deduction of d from P (§3):
    a finite list beginning with premises from P, ending with d, where each
    subsequent line after the premises is a repetition, D-conversion, or
    D-inference from two previous lines.
    """
    premises: list[Sentence]        # subset of P used
    conclusion: Sentence
    lines: list[DeductionLine] = field(default_factory=list)

@dataclass
class IndirectDeduction:
    """
    An indirect deduction (reductio ad absurdum) of d from P (§3):
    begins with premises, then C(d) as hypothesis, each subsequent line is a
    repetition / conversion / syllogism, ends with a contradictory pair e, C(e).
    Note: d itself does NOT appear as a usable line (§3.1).
    """
    premises: list[Sentence]        # subset of P used
    conclusion: Sentence
    hypothesis: Sentence            # = C(conclusion)
    lines: list[DeductionLine] = field(default_factory=list)
    # last two lines must be contradictories

def apply_conversion(s: Sentence) -> Optional[Sentence]:
    """
    Apply one of the three D-conversion rules (§3, rules C1–C3):
    C1: Nxy → Nyx
    C2: Axy → Syx
    C3: Sxy → Syx
    Returns None if no rule applies (i.e. $ sentences cannot be converted).
    """
    if s.conn == Connective.N:                           # C1
        return Sentence(Connective.N, s.predicate, s.subject)
    elif s.conn == Connective.A:                         # C2
        return Sentence(Connective.S, s.predicate, s.subject)
    elif s.conn == Connective.S:                         # C3
        return Sentence(Connective.S, s.predicate, s.subject)
    return None

def apply_perfect_syllogism(major: Sentence, minor: Sentence) -> Optional[Sentence]:
    """
    Apply one of the four D-inference rules (§2.1, §3, rules PS1–PS4).
    All rules have the form:  A?z + B?z → C?? where 'z' is the middle term.
    Returns the conclusion if a rule fires, else None.
    """
    # PS1: Azy + Axz → Axy  (Barbara)
    if (major.conn == Connective.A and minor.conn == Connective.A
            and major.subject == minor.predicate):
        return Sentence(Connective.A, minor.subject, major.predicate)
    # PS2: Nzy + Axz → Nxy  (Celarent)
    if (major.conn == Connective.N and minor.conn == Connective.A
            and major.subject == minor.predicate):
        return Sentence(Connective.N, minor.subject, major.predicate)
    # PS3: Azy + Sxz → Sxy  (Datisi)
    if (major.conn == Connective.A and minor.conn == Connective.S
            and major.subject == minor.predicate):
        return Sentence(Connective.S, minor.subject, major.predicate)
    # PS4: Nzy + Sxz → $xy  (Ferio)
    if (major.conn == Connective.N and minor.conn == Connective.S
            and major.subject == minor.predicate):
        return Sentence(Connective.D, minor.subject, major.predicate)
    return None

# ── §3.1 The Reduced System RD ───────────────────────────────────────────────

# RD is D without rules C3, PS3, PS4 (particular-sentence rules).
# Aristotle noticed (but did not prove) that RD ≡ D.
# The paper's key step is proving Lemmas M1 and M2 for RD, then lifting to D.

RULES_OF_RD = {SemanticLaw.C1, SemanticLaw.C2, SemanticLaw.PS1, SemanticLaw.PS2}
# Omitted from RD: C3 (Sxy→Syx), PS3 (Datisi), PS4 (Ferio)

# ── §3.2 Properties of RD ────────────────────────────────────────────────────

# Key structural observation (§3.2): particular sentences (S, $) in a direct
# deduction cannot generate new lines — they can only be repeated. Therefore
# all particular sentences except the conclusion may be deleted from a direct
# deduction without breaking it.

def delete_particular_premises(lines: list[DeductionLine],
                                conclusion: Sentence) -> list[DeductionLine]:
    """
    Strip all particular sentences from a direct deduction except when they are
    the conclusion (§3.2). Returns a valid shorter deduction list.
    """
    return [
        ln for ln in lines
        if not is_particular(ln.sentence) or ln.sentence == conclusion
    ]

# ── §3.2 Lemma M1 ────────────────────────────────────────────────────────────

# Lemma M1 (§3.2):
#   Let e be universal and let P be an indirect deduction of e from S ∪ {d}.
#   Then either there is an indirect deduction of C(d) from S, or else there
#   is a direct deduction of e from S ∪ {d}.
#
# Intuition: if C(e) (which is particular) is not the contradiction witness
# in P, it can be erased, collapsing P into a direct deduction. If it IS the
# witness, erasing it yields an indirect deduction of C(d).
# (Proof is purely structural manipulation of deduction lists; not modelled here.)

# ── §3.2 Lemma M2 ────────────────────────────────────────────────────────────

# Lemma M2 (§3.2):
#   If  S ∪ {d} ⊢ e  and  S ∪ {d} ⊢ C(e)  then  S ⊢ C(d).
#
# This is the key lemma that shows *nested* reductio is unnecessary —
# a single level of indirect deduction is sufficient for the whole system.

# ── §3 Lemma A — Maximally Consistent Sets ───────────────────────────────────

@dataclass
class MaximallyConsistentSet:
    """
    A consistent set of sentences that has no consistent proper superset (§3).
    Used in the canonical model construction for the completeness proof.
    """
    sentences: Set[Sentence]

    def contains(self, d: Sentence) -> bool:
        return d in self.sentences

def lemma_a_properties(S: MaximallyConsistentSet, x: Term, y: Term) -> None:
    """
    Lemma A (§3): properties of a maximally consistent set S.
    (0) d ∈ S  iff  S ⊢ d                           (completeness of MCS)
    (1) exactly one of Axy, $xy ∈ S
    (2) exactly one of Sxy, Nxy ∈ S
    (3) at least one of Sxy, $xy ∈ S
    (4) at most one of Axy, Nxy ∈ S
    These follow from Lemma M2 and the Law of Contradiction.
    (Proof is metalogical; illustrated here as documented assertions.)
    """
    Axy = Sentence(Connective.A, x, y)
    Nxy = Sentence(Connective.N, x, y)
    Sxy = Sentence(Connective.S, x, y)
    Dxy = Sentence(Connective.D, x, y)  # $xy

    # (1) Axy ∈ S  xor  $xy ∈ S  (they are contradictories)
    assert S.contains(Axy) != S.contains(Dxy)
    # (2) Sxy ∈ S  xor  Nxy ∈ S
    assert S.contains(Sxy) != S.contains(Nxy)
    # (3) Sxy or $xy (at least one particular sentence with these terms)
    assert S.contains(Sxy) or S.contains(Dxy)
    # (4) not both Axy and Nxy
    assert not (S.contains(Axy) and S.contains(Nxy))

# ── §4 The Completeness Proof — Natural Interpretations ──────────────────────

# A "natural" interpretation is built from a class U of subsets of V (§4).
# For each term x, the natural function f maps x to the class of sets in U that
# contain x:  f(x) = { u ∈ U | x ∈ u }.
# This is nonempty whenever every term appears in at least one set in U.

SubsetOfV = FrozenSet[Term]

def natural_function(U: Set[SubsetOfV], vocab: Set[Term]) -> NaturalInterpretation:
    """
    Build the natural interpretation from universe U and vocabulary V (§4).
    f(x) = { u ∈ U | x ∈ u }  for each x in V.
    Requires each x ∈ V to appear in at least one set in U.
    Objects in this interpretation are subsets of V (hence FrozenSet[Term]).
    """
    result: NaturalInterpretation = {}
    for x in vocab:
        fx: FrozenSet[FrozenSet[Term]] = frozenset(u for u in U if x in u)
        if not fx:
            raise ValueError(f"Term '{x}' has empty extension — not a valid interpretation")
        result[x] = fx
    return result

def compute_U_S(S: MaximallyConsistentSet, vocab: Set[Term]) -> Set[SubsetOfV]:
    """
    U(S): start with P(V) (all subsets of V) and delete subsets "excluded by"
    universal sentences in S (§4):
    - Axy excludes sets containing x but lacking y  ([xŷ] sets)
    - Nxy excludes sets containing both x and y     ([xy] sets)
    """
    PV: Set[SubsetOfV] = {
        frozenset(subset)
        for r in range(len(vocab) + 1)
        for subset in _powerset(vocab, r)
    }
    excluded: Set[SubsetOfV] = set()
    for sent in S.sentences:
        if sent.conn == Connective.A:
            x, y = sent.subject, sent.predicate
            # exclude [xŷ]: subsets containing x but lacking y
            excluded |= {u for u in PV if x in u and y not in u}
        elif sent.conn == Connective.N:
            x, y = sent.subject, sent.predicate
            # exclude [xy]: subsets containing both x and y
            excluded |= {u for u in PV if x in u and y in u}
    return PV - excluded

def _powerset(s: Set[Term], r: int) -> list[tuple[Term, ...]]:
    """Helper: all r-subsets of s (used only in compute_U_S)."""
    import itertools
    return list(itertools.combinations(sorted(s), r))

# Theorem (§4): If S is maximally consistent then the natural function based on
# U(S) is a true interpretation of S.
# Proved via Lemma B below.

# Lemma B (§4): Let S be maximally consistent. Then:
# (0) for each x ∈ V, U(S) contains at least one set with x
#       → natural function is actually an interpretation
# (1) Axy ∈ S  iff  U(S) contains no [xŷ] sets
# (2) Nxy ∈ S  iff  U(S) contains no [xy] sets
# (3) Sxy ∈ S  iff  U(S) contains an [xy] set
# (4) $xy ∈ S  iff  U(S) contains an [xŷ] set
#
# Clause (0) proof sketch (§4): if no [x] ∈ U(S) then {x} ∉ U(S), so some
# Axy' ∈ S. Let Y = {y : Axy ∈ S}. If x+Y ≠ V, then for z ∉ x+Y, Ayz and
# Axy both in S force Axz ∈ S by maximality, so z ∈ Y — contradiction.
# Hence x+Y = V and S contains all Axy (y ≠ x), but then V itself (excluded by
# no sentence) would be removed, and S must contain some Nuv — contradicting
# consistency. ∎

# ── §5 Comments and Corollaries ───────────────────────────────────────────────

# Key observations from §5:
# 1. No logical truths: if P = ∅, no sentence d satisfies ∅ ⊨ d in this system.
#    Aristotle avoids self-predication (Axx), so there are no tautologies.
# 2. Existential import belongs to *terms*, not sentences: nonempty sets assigned
#    to terms encode Aristotle's metaphysical requirement that universals hold of
#    at least one particular.
# 3. Decision procedures for monadic predicate logic adapt directly (referee note).

NO_LOGICAL_TRUTHS: bool = True  # paper §5: ∅ ⊭ d for any sentence d in L

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sentence_formation() -> None:
    # Illustrates the language L: forming and printing categorical sentences (§1)
    Anm = Sentence(Connective.A, "n", "m")   # "All N's are M's"
    Nnm = Sentence(Connective.N, "n", "m")   # "No N's are M's"
    Snm = Sentence(Connective.S, "n", "m")   # "Some N's are M's"
    Dnm = Sentence(Connective.D, "n", "m")   # "Some N's are not M's"
    assert str(Anm) == "Anm"
    assert str(Nnm) == "Nnm"
    assert str(Snm) == "Snm"
    assert str(Dnm) == "$nm"

def test_example_contradictory() -> None:
    # C(Axy) = $xy and C(Nxy) = Sxy (§1, §2)
    Axy = Sentence(Connective.A, "x", "y")
    assert contradictory(Axy) == Sentence(Connective.D, "x", "y")
    Nxy = Sentence(Connective.N, "x", "y")
    assert contradictory(Nxy) == Sentence(Connective.S, "x", "y")
    # Double negation: C(C(d)) = d
    assert contradictory(contradictory(Axy)) == Axy

def test_example_truth_evaluation() -> None:
    # Evaluate the four sentence types under a concrete interpretation (§2)
    i: Interpretation = {
        "x": frozenset({"a", "b"}),
        "y": frozenset({"a", "b", "c"}),
        "z": frozenset({"d"}),
    }
    # All x's are y's (x ⊆ y) → True
    assert evaluate(i, Sentence(Connective.A, "x", "y")) is True
    # No x's are z's (x ∩ z = ∅) → True
    assert evaluate(i, Sentence(Connective.N, "x", "z")) is True
    # Some y's are x's (y ∩ x ≠ ∅) → True
    assert evaluate(i, Sentence(Connective.S, "y", "x")) is True
    # Some y's are not z's ($yz: y ⊄ z) → True
    assert evaluate(i, Sentence(Connective.D, "y", "z")) is True

def test_example_conversion_rules() -> None:
    # C1: Nxy → Nyx; C2: Axy → Syx; C3: Sxy → Syx (§3)
    Nxy = Sentence(Connective.N, "x", "y")
    assert apply_conversion(Nxy) == Sentence(Connective.N, "y", "x")
    Axy = Sentence(Connective.A, "x", "y")
    assert apply_conversion(Axy) == Sentence(Connective.S, "y", "x")
    Sxy = Sentence(Connective.S, "x", "y")
    assert apply_conversion(Sxy) == Sentence(Connective.S, "y", "x")
    # $ sentences have no conversion rule
    Dxy = Sentence(Connective.D, "x", "y")
    assert apply_conversion(Dxy) is None

def test_example_barbara_syllogism() -> None:
    # PS1 (Barbara): Azy + Axz → Axy (§2.1, §3)
    # "All z are y" + "All x are z" → "All x are y"
    Azy = Sentence(Connective.A, "z", "y")
    Axz = Sentence(Connective.A, "x", "z")
    result = apply_perfect_syllogism(Azy, Axz)
    assert result == Sentence(Connective.A, "x", "y")

def test_example_celarent_syllogism() -> None:
    # PS2 (Celarent): Nzy + Axz → Nxy (§2.1)
    Nzy = Sentence(Connective.N, "z", "y")
    Axz = Sentence(Connective.A, "x", "z")
    result = apply_perfect_syllogism(Nzy, Axz)
    assert result == Sentence(Connective.N, "x", "y")

def test_example_annotated_direct_deduction() -> None:
    # Reproduce paper Example (1) §3: from +Nnm, +Axm deduce Nxn
    # Line 1: +Nnm (premise)
    # Line 2: +Axm (premise)
    # Line 3: cNmn  (C1 conversion of Nnm)
    # Line 4: aAxm  (repeat of premise 2)
    # Line 5: sNxn  (PS2 from Nmn and Axm)
    Nnm = Sentence(Connective.N, "n", "m")
    Axm = Sentence(Connective.A, "x", "m")
    Nxn = Sentence(Connective.N, "x", "n")
    Nmn = apply_conversion(Nnm)
    assert Nmn is not None
    result = apply_perfect_syllogism(Nmn, Axm)
    assert result == Nxn

def test_example_indirect_deduction_structure() -> None:
    # Illustrate the structure of an indirect deduction (§3, Example 3)
    # Goal: from {Asr, $sp} deduce $rp
    # Hypothesis (h): Arp (the contradictory of $rp)
    # Lines: aAsr, sAsp, B contradiction with $sp
    Asr   = Sentence(Connective.A, "s", "r")
    Dsp   = Sentence(Connective.D, "s", "p")   # $sp
    Drp   = Sentence(Connective.D, "r", "p")   # $rp  (conclusion)
    hyp   = contradictory(Drp)                 # Arp  (reductio hypothesis)
    assert hyp == Sentence(Connective.A, "r", "p")
    # sAsp comes from Barbara: Arp + Asr → Asp
    Asp = apply_perfect_syllogism(hyp, Asr)
    assert Asp == Sentence(Connective.A, "s", "p")
    # Asp and $sp are contradictories → deduction is complete
    assert contradictory(Asp) == Dsp

def test_example_natural_interpretation_construction() -> None:
    # Small example of U(S) construction from §4
    # V = {"x", "y"}, S contains only Axy
    # Axy excludes subsets containing x but lacking y
    # PV = {∅, {x}, {y}, {x,y}}
    # excluded by Axy = {{x}}
    # U(S) = {∅, {y}, {x,y}}  — each term appears: x in {x,y}, y in {y} and {x,y}
    vocab: Set[Term] = {"x", "y"}
    Axy_sent = Sentence(Connective.A, "x", "y")
    S = MaximallyConsistentSet(sentences={Axy_sent})
    U = compute_U_S(S, vocab)
    # {x} alone (x without y) should be excluded
    assert frozenset({"x"}) not in U
    # both {y} and {x,y} remain
    assert frozenset({"y"}) in U
    assert frozenset({"x", "y"}) in U
    # natural function gives x → {u ∈ U | x ∈ u} = {{x,y}}, y → {{y},{x,y}}
    interp = natural_function(U, vocab)
    assert evaluate_natural(interp, Axy_sent)   # Axy is true under natural interpretation

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Lemma M1 proof — purely structural manipulation of deduction list indices; code adds no insight over the text
# uncovered: Lemma M2 proof — three-case case split over deduction types; metalogical, not algorithmic
# uncovered: Lemma A proof — follows from M2 and Law of Contradiction; no algorithmic content
# uncovered: Lemma B clause (0) proof — cardinality/consistency argument in metalanguage; pseudocode would obscure rather than illuminate
# uncovered: decision procedure for this fragment — referee remark only, not developed in the paper
# uncovered: comparison with Smiley (1973) — mentioned in "Added in Proof"; that system is slightly stronger but not described here
