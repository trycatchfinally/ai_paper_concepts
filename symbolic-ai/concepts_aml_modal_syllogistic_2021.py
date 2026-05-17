"""
Protin (2021) — "A Logic for Aristotle's Modal Syllogistic"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

AML (Aristotelic Modal Logic) is a fragment of minimal propositional logic built over a
modal term calculus. Its key ideas:
  - Terms are built from atomic terms by complement (c), box (□), and binecessity (⊔).
  - Diamond (◇) and bicontingency (⊖) are derived: ◇A = (□Aᶜ)ᶜ, ⊖A = (⊔A)ᶜ.
  - Atomic formulas are universal (A→B) or particular (A⟿B) predications.
  - Complex formulas use minimal-logic & and ⇒ (no negation, no classical disjunction).
  - Models are pairs (I, V): individuals I, set V of possible states-of-affairs (valuations).
  - Soundness is proven; completeness is an open problem (§2, Conclusion).
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Mapping, Set

# ── Term language ──────────────────────────────────────────────────────────────

# paper §2 Definition 2.1: terms are atomic, Aᶜ, □A, or ⊔A
# We represent terms as an algebraic data type rather than using archaic symbols.

@dataclass(frozen=True)
class Atom:
    name: str                                # e.g. Atom("Man"), Atom("Horse")

@dataclass(frozen=True)
class Complement:
    inner: "Term"                            # paper: Aᶜ  (term negation / complement)

@dataclass(frozen=True)
class Box:
    inner: "Term"                            # paper: □A  (necessity / apodeictic)

@dataclass(frozen=True)
class BiNecessity:
    inner: "Term"                            # paper: ⊔A  (binecessity)

Term = Atom | Complement | Box | BiNecessity


def diamond(t: Term) -> Term:
    """◇A = (□Aᶜ)ᶜ  — possibility; paper §2 notation block."""
    return Complement(Box(Complement(t)))


def bicontingency(t: Term) -> Term:
    """⊖A = (⊔A)ᶜ  — bicontingency; paper §2 notation block.
    ⊖ expresses 'bidirectional possibility' — the term's extension varies across worlds."""
    return Complement(BiNecessity(t))


# ── Atomic formula types ───────────────────────────────────────────────────────

# paper §2: universal A→B ('all A is B') and particular A⟿B ('some A is B')
# These are Aristotle's categorical forms; the paper's notation uses → and ⟿.

@dataclass(frozen=True)
class Universal:
    subject: Term
    predicate: Term                          # paper: A → B

@dataclass(frozen=True)
class Particular:
    subject: Term
    predicate: Term                          # paper: A ⟿ B

AtomicFormula = Universal | Particular


def star(t: Term) -> Particular:
    """★A = A⟿A — non-empty extension assertion; paper §2 notation.
    The weakening rule (→W) requires ★A to convert a universal to a particular.
    Reflects the classical problem: 'all unicorns …' does not entail a unicorn exists."""
    return Particular(t, t)


# ── Predication categories ─────────────────────────────────────────────────────

# paper §2: the AEIO square — A, E, I, O combined with modal operators X, Y
# A = XA' → YB', E = XA' → YBᶜ, I = XA' ⟿ YB', O = XA' ⟿ YBᶜ

class PredType:
    A = "A"   # universal affirmative  (all A is B)
    E = "E"   # universal negative     (no A is B)
    I = "I"   # particular affirmative (some A is B)
    O = "O"   # particular negative    (some A is not B)


def predication(
    subject: Term,
    predicate: Term,
    pred_type: str,
) -> AtomicFormula:
    """Construct an AEIO predication.  paper §2 notation just before Definition 2.2."""
    if pred_type == PredType.A:
        return Universal(subject, predicate)
    elif pred_type == PredType.E:
        return Universal(subject, Complement(predicate))
    elif pred_type == PredType.I:
        return Particular(subject, predicate)
    elif pred_type == PredType.O:
        return Particular(subject, Complement(predicate))
    else:
        raise ValueError(f"unknown predication type: {pred_type!r}")


# ── Eight kinds of contingent predication ─────────────────────────────────────

# paper §2: up to 8 contingent predication kinds depending on which operators
# wrap the subject and predicate.  Only contingent1–6 are used in practice,
# and primarily contingent1–4.

def contingent(kind: int, subject: Term, predicate: Term) -> Term:
    """Return the subject-side term modifier for a contingent predication kind.

    The actual formula is predication(modified_subject, modified_predicate, A_or_I).
    This helper returns (modified_subject, modified_predicate) conceptually; the
    caller picks the arrow type (→ or ⟿).

    contingent1: A ○ ◇B'   — subject plain, predicate wrapped in ◇
    contingent2: A ○ ⊖B'   — subject plain, predicate wrapped in ⊖ (bicontingency)
    contingent3: ◇A ○ ◇B'  — both wrapped in ◇
    contingent4: ⊖A ○ ⊖B'  — both wrapped in ⊖    (used extensively in third-figure)
    contingent5: ⊖A ○ ◇B'
    contingent6: ◇A ○ ⊖B'
    contingent7: ◇A ○ B'   — subject ◇, predicate plain
    contingent8: ⊖A ○ B'   — subject ⊖, predicate plain
    paper §2 (after BiNecessity definition).
    """
    map_: dict[int, tuple[Term, Term]] = {
        1: (subject,                   diamond(predicate)),
        2: (subject,                   bicontingency(predicate)),
        3: (diamond(subject),          diamond(predicate)),
        4: (bicontingency(subject),    bicontingency(predicate)),
        5: (bicontingency(subject),    diamond(predicate)),
        6: (diamond(subject),          bicontingency(predicate)),
        7: (diamond(subject),          predicate),
        8: (bicontingency(subject),    predicate),
    }
    if kind not in map_:
        raise ValueError(f"contingent kind must be 1–8, got {kind}")
    return map_[kind][0]   # caller compares subject side; this is illustrative


# ── Syllogism structure ────────────────────────────────────────────────────────

# paper §2 (end): a syllogism is P1(X1,X2) & P2(X3,X4) ⇒ P3(X5,X6)
# Three figures differ in which of {A,B,C} plays major/minor/middle term.

@dataclass(frozen=True)
class Syllogism:
    """Structural shell for a three-term syllogism.

    major:     first premise  (major premise)
    minor:     second premise (minor premise)
    conclusion: the derived predication
    figure:    1, 2, or 3 — determines which term is the middle

    First figure:  P1(B,A) & P2(C,B) ⇒ P3(C,A)   — §'First Figure'
    Second figure: P1(B,A) & P2(C,A) ⇒ P3(B,C)   — §'Second Figure'
    Third figure:  P1(C,A) & P2(C,B) ⇒ P3(A,B)   — §'Third Figure'
    """
    major: AtomicFormula
    minor: AtomicFormula
    conclusion: AtomicFormula
    figure: int


# ── Extensional model ──────────────────────────────────────────────────────────

# paper §2 Definition 2.2: M = (I, V) with I non-empty set of individuals,
# V non-empty set of valuations v: T → P(I).
# Each v ∈ V is a 'possible state-of-affairs'.

Valuation = Mapping[str, frozenset[str]]   # atomic name → set of individual names

@dataclass
class ExtensionalModel:
    """M = (I, V) — possible-states-of-affairs semantics.  paper §2 Definition 2.2."""
    individuals: frozenset[str]            # I — non-empty
    valuations: tuple[Valuation, ...]      # V — non-empty, each maps atom names → subsets of I

    def extension(self, term: Term, v: Valuation) -> frozenset[str]:
        """E_v(A) — semantic extension of term A under valuation v.  paper §2."""
        if isinstance(term, Atom):
            return frozenset(v.get(term.name, frozenset()))
        elif isinstance(term, Complement):
            return self.individuals - self.extension(term.inner, v)   # I / E_v(A)
        elif isinstance(term, Box):
            # □A: intersection over ALL valuations — necessary across all states
            result: Set[str] = set(self.individuals)
            for w in self.valuations:
                result &= self.extension(term.inner, w)
            return frozenset(result)
        elif isinstance(term, BiNecessity):
            # ⊔A: {a ∈ I : ∀v. a∈E_v(A)  OR  ∀v. a∉E_v(A)}
            # i.e. individuals whose membership is uniform (always in or always out)
            always_in  = set(self.individuals)
            always_out = set(self.individuals)
            for w in self.valuations:
                ext = self.extension(term.inner, w)
                always_in  &= ext
                always_out &= (self.individuals - ext)
            return frozenset(always_in | always_out)
        else:
            raise TypeError(f"unknown term type: {type(term)}")

    def satisfies_universal(self, a: Term, b: Term) -> bool:
        """M ⊨ A→B  iff  ∀v∈V. E_v(A) ⊆ E_v(B).  paper §2."""
        return all(
            self.extension(a, v) <= self.extension(b, v)
            for v in self.valuations
        )

    def satisfies_particular(self, a: Term, b: Term) -> bool:
        """M ⊨ A⟿B  iff  ∀v∈V. E_v(A) ∩ E_v(B) ≠ ∅.  paper §2."""
        return all(
            bool(self.extension(a, v) & self.extension(b, v))
            for v in self.valuations
        )

    def satisfies_star(self, a: Term) -> bool:
        """M ⊨ ★A  iff  ∀v∈V. E_v(A) ≠ ∅.  paper §2 (notation block)."""
        return all(
            bool(self.extension(a, v))
            for v in self.valuations
        )

    def satisfies(self, formula: AtomicFormula) -> bool:
        if isinstance(formula, Universal):
            return self.satisfies_universal(formula.subject, formula.predicate)
        elif isinstance(formula, Particular):
            # ★A is encoded as Particular(A,A); separate path not needed
            return self.satisfies_particular(formula.subject, formula.predicate)
        else:
            raise TypeError(f"unknown formula type: {type(formula)}")


# ── Derived semantic facts about ◇ and ⊖ ──────────────────────────────────────

# paper §2 (note after Definition 2.2):
# E_v(◇A) = {x ∈ I : ∃w∈V. x ∈ E_w(A)}   — possible in some state
# E_v(⊖A) = {x ∈ I : ∃u∈V. x∈E_u(A)  AND  ∃w∈V. x∉E_w(A)}  — genuinely contingent

def diamond_extension(model: ExtensionalModel, t: Term) -> frozenset[str]:
    """Direct computation of ◇A extension (verifies the derived definition)."""
    result: Set[str] = set()
    for v in model.valuations:
        result |= model.extension(t, v)
    return frozenset(result)


def bicontingency_extension(model: ExtensionalModel, t: Term) -> frozenset[str]:
    """Direct computation of ⊖A extension — individuals that are 'genuinely contingent'."""
    sometimes_in:  Set[str] = set()
    sometimes_out: Set[str] = set()
    for v in model.valuations:
        ext = model.extension(t, v)
        sometimes_in  |= ext
        sometimes_out |= (model.individuals - ext)
    return frozenset(sometimes_in & sometimes_out)


# ── Key AML inference rules (schematic) ───────────────────────────────────────

# The deductive system is presented in natural deduction style (paper §2).
# Rules are expressed here as Python functions that check or produce formulas
# at the meta-level, not as a full proof checker.

def rule_transitivity(
    p: Universal, q: Universal,
) -> Universal | None:
    """→T: A→B, B→C ⊢ A→C.  paper §2 rule →T."""
    # The paper uses syntactic matching; we check structural equality of terms.
    if p.predicate == q.subject:
        return Universal(p.subject, q.predicate)
    return None


def rule_contraposition(p: Universal) -> Universal:
    """cC: A→Bᶜ ⊢ B→Aᶜ.  paper §2 rule cC.  Used heavily in second figure proofs."""
    # Requires p.predicate to be a Complement; we encode structurally.
    if isinstance(p.predicate, Complement):
        return Universal(p.predicate.inner, Complement(p.subject))
    # If predicate is not already a complement we wrap: A→B becomes Bᶜ→Aᶜ
    return Universal(Complement(p.predicate), Complement(p.subject))


def rule_weakening(non_empty: Particular, univ: Universal) -> Particular | None:
    """→W: ★A, A→B ⊢ A⟿B.  paper §2 derived rule.
    Bridges the A-to-I gap requiring non-empty extension of subject.
    This is the formal solution to 'all A is B' entailing 'some A is B' only when A exists."""
    # Check that non_empty encodes ★A (i.e., Particular(A, A))
    if non_empty.subject == non_empty.predicate == univ.subject:
        return Particular(univ.subject, univ.predicate)
    return None


def rule_K(univ: Universal) -> Universal:
    """K: A→B ⊢ □A→□B.  paper §2 rule K.
    The modal distribution axiom — necessity distributes over term inclusion.
    Aristotle 'seems to have explicitly acknowledged K' (Conclusion §)."""
    return Universal(Box(univ.subject), Box(univ.predicate))


# ── Modal axioms (S, T, 4) ─────────────────────────────────────────────────────

# paper §2, after rule K:
#   S:  □A → ⊔A
#   T:  □A → A
#   4:  □A → □□A

# These mirror the S4 axioms of standard modal logic.
# S5 axiom (◇A → □◇A) is NOT derivable from AML; some syllogisms require AML^S5.

class ModalAxiom:
    """Schematic modal axioms of AML.  paper §2 (axiom list after rule K)."""

    @staticmethod
    def S(a: Term) -> Universal:
        """□A → ⊔A  — necessity implies binecessity."""
        return Universal(Box(a), BiNecessity(a))

    @staticmethod
    def T(a: Term) -> Universal:
        """□A → A  — necessity implies truth (reflexivity)."""
        return Universal(Box(a), a)

    @staticmethod
    def four(a: Term) -> Universal:
        """□A → □□A  — necessity is positively introspectable (transitivity)."""
        return Universal(Box(a), Box(Box(a)))

    @staticmethod
    def S5(a: Term) -> Universal:
        """◇A → □◇A  — AML^S5 extension; NOT derivable from base AML.
        Required for negative necessary universal conversion and a few second-figure
        syllogisms (e.g. E^n A^c E in first figure, B3 in second figure)."""
        return Universal(diamond(a), Box(diamond(a)))


# ── Assertoric vs. weak/strong assertoric vs. necessary predication ────────────

# paper §2 Remark 2.7 and §First Figure (A9 analysis):
# Three distinct readings of 'assertoric' (A→B):
#   strong assertoric:  A→B  (all states; our default reading)
#   weak assertoric:    ◆(A→B)  — holds in SOME state (AML^◆ extension)
#   necessary:          A→□B
# Many of Aristotle's apparent errors trace to conflating strong and weak assertoric.

@dataclass(frozen=True)
class WeakAssertoric:
    """◆(A→B): the formula A→B holds in at least one state-of-affairs.
    Encoded via the AML^◆ extension (paper §2, last paragraph before Lemma 2.4)."""
    formula: Universal     # the underlying universal whose truth is merely possible


# ── Counter-example model: contingent universal negatives do not convert ───────

# paper §2 Lemma 2.5: ⊭ A→⊖Bᶜ ⇒ B→⊖Aᶜ
# Aristotle's own example (Prior Analytics 36a4-10): Man, Snow, White.

def make_white_counterexample() -> ExtensionalModel:
    """Construct Aristotle's model from Prior Analytics 36a4-10.
    Individuals: m (man), s (snow).
    v0: White = {s}          (man is not white in this state)
    v1: White = {s, m}       (man is white in this state)
    Man is always {m}, Snow is always {s}.
    Shows: Man→⊖Whiteᶜ holds but White→⊖Manᶜ does not.  paper §2 Lemma 2.5."""
    v0: Valuation = {"Man": frozenset({"m"}), "Snow": frozenset({"s"}), "White": frozenset({"s"})}
    v1: Valuation = {"Man": frozenset({"m"}), "Snow": frozenset({"s"}), "White": frozenset({"s", "m"})}
    return ExtensionalModel(
        individuals=frozenset({"m", "s"}),
        valuations=(v0, v1),
    )


# ── Counter-example model: second-figure, two contingent premises ──────────────

# paper §'Second Figure' A17: no syllogism from Man→⊖White & Horse→⊖White.
# Aristotle's example (37a1-10): four valuations on {m, h}.

def make_second_figure_counterexample() -> ExtensionalModel:
    """Man→⊖White, Horse→⊖White do not yield Man→⊖Horse.  paper §Second Figure A17."""
    base: dict[str, frozenset[str]] = {
        "Man": frozenset({"m"}), "Horse": frozenset({"h"})
    }
    valuations: list[Valuation] = [
        {**base, "White": frozenset({"m", "h"})},   # v1: both white
        {**base, "White": frozenset({"m"})},          # v2: only man white
        {**base, "White": frozenset({"h"})},          # v3: only horse white
        {**base, "White": frozenset()},               # v4: neither white
    ]
    return ExtensionalModel(
        individuals=frozenset({"m", "h"}),
        valuations=tuple(valuations),
    )


# ── Three syllogistic figures ──────────────────────────────────────────────────

# paper §§ 'First Figure', 'Second Figure', 'Third Figure':
# Schematic validities A1–A8 (first), B1–B4 (second), C1–C2, N1–N7 (third).
# These are the core 'validity schemas' the paper proves in AML.

@dataclass(frozen=True)
class ValiditySchema:
    """Named validity schema from the paper, e.g. A1, B3, N2.
    Stores the figure and a plain-English gloss; full proof is in the paper."""
    name: str
    figure: int
    gloss: str

VALIDITY_SCHEMAS: list[ValiditySchema] = [
    # First figure
    ValiditySchema("A1", 1, "B→□A & C○□B ⊢ C○□A  (apodeictic both premises, §A8)"),
    ValiditySchema("A2", 1, "B→□A & C○B ⊢ C○□A   (major apodeictic, minor assertoric, §A9)"),
    ValiditySchema("A3", 1, "B→⊖A & C○⊖B ⊢ C○⊖A  (both contingent2, §A14)"),
    ValiditySchema("A4", 1, "B→◇A & C○◇B ⊢ C○◇A  (both contingent1, §A14)"),
    ValiditySchema("A5", 1, "B→A & C○⊖B ⊢ C○◇A   (assertoric major, contingent2 minor, §A15)"),
    ValiditySchema("A6", 1, "B→⊖A & C○B ⊢ C○⊖A   (contingent2 major, assertoric minor, §A15)"),
    ValiditySchema("A7", 1, "B→□A & C○⊖B ⊢ C○◇A  (apodeictic major, contingent minor, §A16)"),
    ValiditySchema("A8", 1, "B→⊖A & C○□B ⊢ C○⊖A  (contingent major, apodeictic minor, §A16)"),
    # Second figure
    ValiditySchema("B1", 2, "B→□A & C→□Aᶜ ⊢ B→□Cᶜ  (both apodeictic E-type, §A8)"),
    ValiditySchema("B2", 2, "B→□Aᶜ & C→□A ⊢ B→□Cᶜ  (apodeictic premises, §A8)"),
    ValiditySchema("B3", 2, "B→□Aᶜ & C→A ⊢ B→□Cᶜ   (needs AML^S5, §A10)"),
    ValiditySchema("B4", 2, "B→A & C→□Aᶜ ⊢ B→□Cᶜ   (assertoric + apodeictic, §A10)"),
    ValiditySchema("D1", 2, "B○◇A & C→Aᶜ ⊢ B○◇Cᶜ   (contingent1, §A18)"),
    ValiditySchema("D2", 2, "B○⊖A & C→Aᶜ ⊢ B○◇Cᶜ   (contingent2, §A18)"),
    ValiditySchema("E1", 2, "B→⊖A & C→□Aᶜ ⊢ B→Cᶜ   (contingent + apodeictic, §A19)"),
    ValiditySchema("E2", 2, "B→□Aᶜ & C○⊖A ⊢ C○Bᶜ   (§A19)"),
    # Third figure
    ValiditySchema("C1", 3, "C→◇A & C→◇B ⊢ ◇A⟿◇B   (both contingent1, §A20)"),
    ValiditySchema("C2", 3, "C→◇Aᶜ & C→⊖Bᶜ ⊢ ◇B⟿◇Aᶜ (mixed contingency, §A20)"),
    ValiditySchema("N1", 3, "C→□A & ⊖C→⊖B ⊢ ◇A⟿⊖B  (apodeictic + contingent4, §A22)"),
    ValiditySchema("N2", 3, "C→□A & C→◇B ⊢ A⟿◇B    (apodeictic + contingent1, §A22)"),
    ValiditySchema("N3", 3, "C→□Aᶜ & C→◇B ⊢ ◇B⟿◇Aᶜ (§A22)"),
    ValiditySchema("N4", 3, "C→◇Aᶜ & C→□B ⊢ B⟿◇Aᶜ  (§A22)"),
    ValiditySchema("N5", 3, "⊖C→⊖Aᶜ & C→□B ⊢ ◇B⟿⊖Aᶜ (contingent4 + apodeictic, §A22)"),
]


# ── Assertoric syllogisms in AML: three-figure proofs ─────────────────────────

# paper §'Preliminaries on Aristotle's Theory of the Syllogism':
# All 14 purely assertoric valid moods follow from straightforward AML derivations.
# Example derivation for AAI-3 (third figure): ★C, C→A, C→B ⊢ A⟿B

def derive_AAI_third_figure(
    star_c: Particular,   # ★C  (non-empty extension of middle term C)
    c_to_a: Universal,    # C → A   (major premise)
    c_to_b: Universal,    # C → B   (minor premise)
) -> Particular | None:
    """AAI in the third figure: ★C & C→A & C→B ⊢ A⟿B.
    Uses weakening (→W) then particular conversion (⟿C) then transitivity (⟿T).
    paper §'Preliminaries', proof of AAI-3."""
    # Step 1: C⟿A by weakening (★C + C→A)
    c_leadsq_a = rule_weakening(star_c, c_to_a)
    if c_leadsq_a is None:
        return None
    # Step 2: A⟿C by conversion (⟿C rule: A⟿B ⊢ B⟿A)
    a_leadsq_c = Particular(c_leadsq_a.predicate, c_leadsq_a.subject)
    # Step 3: A⟿B by particular transitivity (⟿T: A⟿B, B→C ⊢ A⟿C)
    #         A⟿C, C→B ⊢ A⟿B
    if a_leadsq_c.predicate == c_to_b.subject:
        return Particular(a_leadsq_c.subject, c_to_b.predicate)
    return None


# ── AML^◆ extension ────────────────────────────────────────────────────────────

# paper §2 (end): AML^◆ adds formulas ◆φ ('φ holds in some state of affairs').
# Used to model Aristotle's 'weak assertoric': ◆(A→B) — inclusion in one world only.
# Semantics: M ⊨ ◆(A→B)  iff  ∃v∈V. E_v(A) ⊆ E_v(B).

@dataclass(frozen=True)
class WeakHolds:
    """◆φ — formula φ holds in at least one state-of-affairs.  paper §2 AML^◆."""
    inner: AtomicFormula


def satisfies_weak_holds(model: ExtensionalModel, f: WeakHolds) -> bool:
    """M ⊨ ◆φ check.  paper §2 semantics of AML^◆."""
    inner = f.inner
    if isinstance(inner, Universal):
        return any(
            model.extension(inner.subject, v) <= model.extension(inner.predicate, v)
            for v in model.valuations
        )
    elif isinstance(inner, Particular):
        return any(
            bool(model.extension(inner.subject, v) & model.extension(inner.predicate, v))
            for v in model.valuations
        )
    return False


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_white_counterexample() -> None:
    """Verify Lemma 2.5: Man→⊖Whiteᶜ holds but White→⊖Manᶜ does not.
    Illustrates the non-conversion of universal contingent negatives. paper §2."""
    model = make_white_counterexample()
    man   = Atom("Man")
    white = Atom("White")

    # Man → ⊖Whiteᶜ:  should hold
    subj = man
    pred = bicontingency(Complement(white))   # ⊖Whiteᶜ
    assert model.satisfies(Universal(subj, pred))

    # White → ⊖Manᶜ: should NOT hold (s is always non-Man, never contingent)
    subj2 = white
    pred2 = bicontingency(Complement(man))    # ⊖Manᶜ
    assert not model.satisfies(Universal(subj2, pred2))


def test_example_box_semantics() -> None:
    """Verify □A computes intersection over all valuations. paper §2 Definition 2.2."""
    v0: Valuation = {"A": frozenset({"x", "y"}), "B": frozenset({"x"})}
    v1: Valuation = {"A": frozenset({"x"}),      "B": frozenset({"x", "y"})}
    model = ExtensionalModel(
        individuals=frozenset({"x", "y"}),
        valuations=(v0, v1),
    )
    a_term = Atom("A")
    box_a  = Box(a_term)
    # □A = ∩_v E_v(A) = {x,y} ∩ {x} = {x}
    ext = model.extension(box_a, v0)
    assert ext == frozenset({"x"})


def test_example_binecessity_semantics() -> None:
    """Verify ⊔A: individuals whose membership is uniform across all worlds. paper §2."""
    v0: Valuation = {"A": frozenset({"x", "y"})}
    v1: Valuation = {"A": frozenset({"x"})}
    model = ExtensionalModel(
        individuals=frozenset({"x", "y"}),
        valuations=(v0, v1),
    )
    a_term     = Atom("A")
    binec_a    = BiNecessity(a_term)
    ext = model.extension(binec_a, v0)
    # x is always in A (uniform-in); y is not always in and not always out → not in ⊔A
    # actually v0 has y in A, v1 does not → y is not uniform → not in ⊔A
    # x: in both → uniform-in → x ∈ ⊔A
    assert "x" in ext
    assert "y" not in ext


def test_example_weakening_rule() -> None:
    """Verify →W: ★A, A→B ⊢ A⟿B.  Requires non-empty extension of subject. paper §2."""
    a = Atom("A")
    b = Atom("B")
    star_a = star(a)             # ★A = A⟿A
    a_to_b = Universal(a, b)    # A→B
    result = rule_weakening(star_a, a_to_b)
    assert result is not None
    assert result == Particular(a, b)


def test_example_AAI_third_figure() -> None:
    """Derive AAI in the third figure: ★C & C→A & C→B ⊢ A⟿B. paper §Preliminaries."""
    c = Atom("C")
    a = Atom("A")
    b = Atom("B")
    result = derive_AAI_third_figure(
        star_c=star(c),
        c_to_a=Universal(c, a),
        c_to_b=Universal(c, b),
    )
    assert result == Particular(a, b)


def test_example_rule_K() -> None:
    """Verify rule K: A→B ⊢ □A→□B.  paper §2."""
    a = Atom("A")
    b = Atom("B")
    result = rule_K(Universal(a, b))
    assert result == Universal(Box(a), Box(b))


def test_example_second_figure_no_syllogism() -> None:
    """A17: two contingent2 premises do not yield a conclusion.  paper §Second Figure."""
    model = make_second_figure_counterexample()
    man   = Atom("Man")
    horse = Atom("Horse")
    white = Atom("White")

    # Man→⊖White and Horse→⊖White both hold in the model
    assert model.satisfies(Universal(man,   bicontingency(white)))
    assert model.satisfies(Universal(horse, bicontingency(white)))

    # But Man→⊖Horse does not hold
    assert not model.satisfies(Universal(man, bicontingency(horse)))


def test_example_diamond_bicontingency_relationship() -> None:
    """⊖A implies ◇A and ◇Aᶜ (Lemma 2.3 (iii) and (i)).  paper §2."""
    # Check semantically: if x ∈ ⊖A then x is sometimes in A and sometimes not,
    # so x ∈ ◇A (sometimes in) and x ∈ ◇Aᶜ (sometimes not in).
    v0: Valuation = {"A": frozenset({"x"})}
    v1: Valuation = {"A": frozenset()}
    model = ExtensionalModel(
        individuals=frozenset({"x"}),
        valuations=(v0, v1),
    )
    a = Atom("A")
    # x ∈ ⊖A (contingent membership)?
    bic_ext = bicontingency_extension(model, a)
    dia_ext = diamond_extension(model, a)
    dia_c_ext = diamond_extension(model, Complement(a))
    assert "x" in bic_ext    # ⊖A contains x
    assert "x" in dia_ext    # ◇A contains x (sometimes in A)
    assert "x" in dia_c_ext  # ◇Aᶜ contains x (sometimes not in A)


def test_example_modal_axiom_T() -> None:
    """Axiom T: □A → A — necessity implies truth.  paper §2."""
    a = Atom("A")
    axiom = ModalAxiom.T(a)
    assert axiom == Universal(Box(a), a)


def test_example_weak_assertoric_semantics() -> None:
    """◆(A→B) holds iff A→B is true in at least one valuation.  paper §2 AML^◆."""
    v0: Valuation = {"A": frozenset({"x"}), "B": frozenset()}        # A→B fails
    v1: Valuation = {"A": frozenset({"x"}), "B": frozenset({"x"})}   # A→B holds
    model = ExtensionalModel(
        individuals=frozenset({"x"}),
        valuations=(v0, v1),
    )
    a = Atom("A")
    b = Atom("B")
    wf = WeakHolds(Universal(a, b))
    assert satisfies_weak_holds(model, wf)   # true in v1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: completeness proof — open problem in the paper (§2, Conclusion item 3)
# uncovered: independence of S5 from AML — open problem (Conclusion item 3/4)
# uncovered: full natural-deduction proof checker — the paper's deductive system
#            has ~15 rules; mechanising them requires substantial infrastructure
#            and the rules themselves are the point, not the checker machinery
# uncovered: sqcup-introduction rule (⊔I) formal derivation — the derivable lemmas
#            in Lemma 2.3 follow from ⊔I but encoding each proof step adds boilerplate
#            without additional insight beyond what the rule definitions capture
# uncovered: AML^S5 syllogisms (B3, E^n A^c E^n, etc.) — require S5 axiom;
#            structurally identical to other schemas but not derivable in base AML;
#            the distinction is already noted in ValiditySchema entries
# uncovered: relational syllogistic extension (Conclusion item 10) — quantales,
#            binary predicates, Galen's logic; not developed in this paper
# uncovered: classical negation extension (Conclusion item 6) — reductio ad
#            impossibile arguments require classical ¬; AML is minimal logic
# uncovered: algebraic / lattice interpretation (Conclusion item 7/8) — Boolean
#            algebras with operators; separate representation theorem not developed here
