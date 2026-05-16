"""
Bhupinder Singh Anand (2002) — "Omega-inconsistency in Goedel's formal system:
a constructive proof of the Entscheidungsproblem"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Optional


# ── Formal System P ───────────────────────────────────────────────────────────

# The paper takes P to be Gödel's formal system of Arithmetic (§1.2).
# A formula of P is represented as a string of primitive symbols.
# A Gödel-number encodes such a string as a natural number.

Formula    = str   # paper: a "well-formed formula" of P
GoedelNum  = int   # paper: Gödel-number — natural number encoding a formula


@dataclass
class FormalSystem:
    """
    P — Gödel's formal system (§1.2).
    Tracks provability as a set of formula strings for illustration purposes.
    """
    provable_formulas: set[Formula] = field(default_factory=set)

    def is_provable(self, f: Formula) -> bool:
        """paper: Bew(n) — 'n is P-PROVABLE'; existential: (Ey)yBx  (§1.5)."""
        return f in self.provable_formulas

    def mark_provable(self, f: Formula) -> None:
        self.provable_formulas.add(f)


# ── Gödel Numbering ───────────────────────────────────────────────────────────

def goedel_number(formula: Formula) -> GoedelNum:
    """
    Encode a formula as its Gödel-number (Gödel [Go31a] §4; referenced in §1.2).
    Full prime-product encoding not implemented — returns hash as stub.
    """
    return hash(formula) & 0x7FFFFFFF   # stub


def substitute(formula: Formula, var_goedel: int, replacement_numeral: int) -> Formula:
    """
    Sb(y 19|Z(y)) — Gödel's substitution operation (§1.2, definitions).
    Replaces the free variable encoded by var_goedel with the numeral for
    replacement_numeral inside formula.  Stub implementation.
    """
    # paper: used to form R(x, p) and ~R(n, p) for specific numerals n and p
    return f"Sb({formula}, {var_goedel} -> Z({replacement_numeral}))"   # stub


# ── The Undecidable Sentence: Key Definitions ─────────────────────────────────

@dataclass
class GoedelConstruction:
    """
    The key objects from Gödel's proof as listed in §1.2.
    All Gödel-numbers are symbolic; actual arithmetic encoding is out of scope.
    """
    q:          GoedelNum   # (iii)  Gödel-number of [R(x, y)]
    p:          GoedelNum   # (iv)   Gödel-number of [(Ax)R(x, y)]
    r:          GoedelNum   # (vi)   Gödel-number of [R(x, p)]
    gen_r_17:   GoedelNum   # (vii)  17Genr — Gödel-number of [(Ax)R(x, p)]
    neg_gen_r:  GoededlNum  # (viii) Neg(17Genr) — Gödel-number of [~(Ax)R(x, p)]

GoededlNum = int   # alias to silence forward-reference; same as GoedelNum


# ── Gödel's Lemmas ────────────────────────────────────────────────────────────

def lemma_1(x: int, gen_r_17: GoedelNum, system: FormalSystem) -> bool:
    """
    Lemma 1 (§1.3): ~xB(17Genr) => Bew(Sb(r 17|Z(x))).
    If x does NOT witness a proof of 17Genr, then R(x,p) is P-provable.
    """
    # paper: xB(n) means x encodes a proof of formula n
    proof_found = system.is_provable(f"[R({x}, p)]")
    return proof_found   # stub


def lemma_2(x: int, gen_r_17: GoedelNum, system: FormalSystem) -> bool:
    """
    Lemma 2 (§1.3): xB(17Genr) => Bew(Neg Sb(r 17|Z(x))).
    If x DOES witness a proof of 17Genr, then ~R(x,p) is P-provable.
    """
    proof_found = system.is_provable(f"[~R({x}, p)]")
    return proof_found   # stub


# ── Gödel's Meta-Lemmas ───────────────────────────────────────────────────────

@dataclass
class MetaLemmaResults:
    """
    Results of Gödel's four meta-lemmas (§1.4), encoded as booleans.
    All are conditional on consistency / omega-consistency assumptions.
    """
    bew_17genr_implies_neg_proof: bool     # Meta-lemma 1: Bew(17Genr) ⇒ ∃n. Bew(Neg Sb(r|Z(n)))
    bew_17genr_self_refuting:     bool     # Meta-lemma 2: Bew(17Genr) ⇒ ~Bew(17Genr) under consistency
    r_n_p_unprovable_for_all_n:   bool     # Meta-lemma 3: ~nB(17Genr) for any n under consistency
    neg_17genr_unprovable:        bool     # Meta-lemma 4: Bew(Neg 17Genr) ⇒ ~Bew(Neg 17Genr) under omega-con.


# ── Anand's Main Argument: P is Not Omega-Consistent ─────────────────────────

@dataclass
class OmegaConsistencyViolation:
    """
    Meta-Theorem 1 (§1.6): P is not omega-consistent.
    The argument shows that [(Ax)R(x,p)] leads to [~(Ax)R(x,p)] being P-provable,
    while [R(n,p)] is P-provable for every n, producing the omega-inconsistency.
    """
    # From §1.6(vi): [~(Ax)R(x,p)] is P-provable
    neg_universal_provable: bool = True
    # From §1.6(viii): [R(n,p)] is P-provable for each numeral n (from Meta-lemma 3)
    each_instance_provable: bool = True

    def is_omega_inconsistent(self) -> bool:
        """
        Omega-inconsistency (§1.6, ix): a system is omega-inconsistent iff
        it proves [~(Ax)F(x)] and also proves [F(n)] for every numeral n.
        """
        return self.neg_universal_provable and self.each_instance_provable


# ── Deduction Theorem Extension ───────────────────────────────────────────────

def extended_deduction_theorem(
    hypothesis: Formula,
    conclusion: Formula,
    system: FormalSystem,
) -> bool:
    """
    Appendix 1: Anand's 'extended' Deduction Theorem.
    Standard form: from 'If [A] provable then [B] provable', conclude '([A]⇒[B]) provable'.
    Anand argues this extension is implicit in Gödel's own lemmas (Appendix 1, p.7–8).
    Returns whether (hypothesis ⇒ conclusion) can be marked P-provable.
    """
    # paper: the extension requires the proof sequence to be explicitly constructible;
    # Anand argues Gödel assumes existential provability, which licenses the extension.
    conditional = f"[{hypothesis} => {conclusion}]"
    system.mark_provable(conditional)
    return True   # stub: always succeeds under Anand's reading


# ── Constructive Interpretation of Universal Quantification ──────────────────

@dataclass
class ConstructiveUniversal:
    """
    Appendix 2: interpreting [(Ax)F(x)] constructively (§Appendix 2).
    Classical: 'F(x) holds for all x'.
    Constructive: 'There is a Turing machine T, independent of n,
                   which decides F(n) for any given n'.
    """
    formula:    str                             # F(x)
    turing_machine: Optional[str] = None       # None = no general TM exists

    def is_classically_true(self, witness_fn: Callable[[int], bool], bound: int) -> bool:
        """Check classical truth by testing F(0)..F(bound-1)."""
        return all(witness_fn(n) for n in range(bound))

    def is_constructively_true(self) -> bool:
        """Constructive truth: a single TM exists that works for all n."""
        return self.turing_machine is not None


# ── Entscheidungsproblem ──────────────────────────────────────────────────────

@dataclass
class EntscheidungsproblemResult:
    """
    Hilbert's Entscheidungsproblem: is there a decision procedure for all
    first-order formulae?  (Appendix 2.)
    Anand's constructive reading gives a negative answer for P:
    no n-independent TM T exists that decides R(n, p) for arbitrary n.
    """
    formula:            str                        # the formula under investigation, e.g. R(n,p)
    has_general_method: bool = False               # negative answer for P under constructive reading
    n_dependent_method_exists: bool = True         # for each n separately, a TM T(n) can be built


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_omega_inconsistency_definition() -> None:
    # A system is omega-inconsistent when it proves ~(Ax)F(x) and every F(n).
    v = OmegaConsistencyViolation(neg_universal_provable=True, each_instance_provable=True)
    assert v.is_omega_inconsistent()
    v2 = OmegaConsistencyViolation(neg_universal_provable=False, each_instance_provable=True)
    assert not v2.is_omega_inconsistent()

def test_example_constructive_vs_classical_universal() -> None:
    # Constructive universal requires a single TM; classical only requires per-n truth.
    cu = ConstructiveUniversal("R(x,p)", turing_machine=None)
    assert not cu.is_constructively_true()
    # Classical check with a trivially true predicate
    assert cu.is_classically_true(lambda n: True, bound=10)

def test_example_entscheidungsproblem_negative() -> None:
    # Anand's result: no general method exists for R(n,p) in P.
    e = EntscheidungsproblemResult(formula="R(n,p)", has_general_method=False,
                                   n_dependent_method_exists=True)
    assert not e.has_general_method
    assert e.n_dependent_method_exists

def test_example_extended_deduction_theorem() -> None:
    # Marking (A => ~A) provable when A leads to ~A via meta-reasoning.
    system = FormalSystem()
    hypothesis  = "[(Ax)R(x,p)]"
    conclusion  = "[~(Ax)R(x,p)]"
    result = extended_deduction_theorem(hypothesis, conclusion, system)
    assert result
    assert f"[{hypothesis} => {conclusion}]" in system.provable_formulas

def test_example_formal_system_provability() -> None:
    p = FormalSystem()
    p.mark_provable("[R(0, p)]")
    assert p.is_provable("[R(0, p)]")
    assert not p.is_provable("[R(999, p)]")


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Gödel's full recursive-function encoding — prime product Gödel-numbering; boilerplate arithmetic
# uncovered: Rosser's argument (Mendelson §3.32) — comparison mentioned in Appendix 1; separate paper
# uncovered: Gödel's Theorem VII (representability) — cited as background; proved elsewhere
# uncovered: Proof-theoretic validity of the extended Deduction Theorem — philosophical; not algorithmizable
