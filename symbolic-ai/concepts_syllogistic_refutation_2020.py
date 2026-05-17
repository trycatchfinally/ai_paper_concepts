"""
Kulicki (2020) — "Aristotle's Syllogistic as a Deductive System"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

# ── §2 Categorical propositions ───────────────────────────────────────────────
# Aristotle's four categorical sentence forms, formalised by Łukasiewicz with
# two primitive operators `a` and `i`; `e` and `o` are derived via negation (§5).

class Quantifier(Enum):
    A = auto()   # SaP: "every S is P"   — universal affirmative
    I = auto()   # SiP: "some S is P"    — particular affirmative
    E = auto()   # SeP: "no S is P"      — universal negative   (derived: ¬SiP)
    O = auto()   # SoP: "some S is not P"— particular negative  (derived: ¬SaP)

@dataclass(frozen=True)
class Atom:
    """A categorical sentence atom, e.g. SaP or MiS (§5 language definition)."""
    subject:    str          # name variable, e.g. "S", "M"
    quantifier: Quantifier
    predicate:  str          # name variable, e.g. "P", "M"

    def __str__(self) -> str:
        return f"{self.subject}{self.quantifier.name.lower()}{self.predicate}"

    @staticmethod
    def a(s: str, p: str) -> "Atom":
        return Atom(s, Quantifier.A, p)   # "every s is p"

    @staticmethod
    def i(s: str, p: str) -> "Atom":
        return Atom(s, Quantifier.I, p)   # "some s is p"

    @staticmethod
    def e(s: str, p: str) -> "Atom":
        return Atom(s, Quantifier.E, p)   # "no s is p" — defined as ¬SiP

    @staticmethod
    def o(s: str, p: str) -> "Atom":
        return Atom(s, Quantifier.O, p)   # "some s is not p" — defined as ¬SaP


# ── §2 Axiomatic system meta-structure ───────────────────────────────────────
# Bocheński's reconstruction of Aristotle's three meta-rules (Posterior Analytics):
#   1. Some claims are axioms; others are derived theorems.          (72b)
#   2. Axioms must be intuitively evident.                           (99b)
#   3. Proofs have finitely many steps.                              (81b)
# Łukasiewicz's 20th-century formalisation relaxes rule 2: axioms
# need only be undemonstrated, not self-evident.

@dataclass
class DeductiveSystem:
    """Skeleton of a Hilbert-style axiomatic system for syllogistic (§3.2)."""
    axioms:          list[str]         # accepted axioms (propositional-logic formulae)
    rejected_axioms: list[str]         # formulae known to be non-valid (refutation §5)
    theorems:        set[str]          # formulae derivable by MP + Sub
    rejected:        set[str]          # formulae derivable by MP⁻¹ + Sub⁻¹ + Comp⁻¹


# ── §5 Łukasiewicz's four specific axioms ─────────────────────────────────────
# Over the classical propositional calculus; name variables: S, P, M, N, …
# Each axiom is given as a string matching the paper's notation.

LUKASIEWICZ_AXIOMS: list[str] = [
    "SaS",                              # (1) reflexivity of a
    "SiS",                              # (2) reflexivity of i
    "MaP ∧ SaM → SaP",                 # (3) Barbara / transitivity of a
    "MaP ∧ MiS → SiP",                 # (4) Darii
]

# Single rejected axiom for the Łukasiewicz system:
LUKASIEWICZ_REJECTED_AXIOM = "PaM ∧ SaM → SiP"  # (5): "undistributed middle"


# ── §5.1 Derivation rules ─────────────────────────────────────────────────────

class Derivation(NamedTuple):
    """One step in an accepted or refutation proof (§5 rule schemas)."""
    step:       int
    formula:    str
    justification: str   # e.g. "axiom (4)", "Sub: 1 (M/P)", "MP: 3, 5"
    accepted:   bool     # True → theorem side; False → rejected side (marked ⊣)


def apply_modus_ponens(major: str, minor: str) -> str:
    """
    Modus Ponens (MP): from ⊢ α → β and ⊢ α, derive ⊢ β.
    The inverse rule MP⁻¹ (rejection by detachment): from ⊢ α → β and ⊣ β, derive ⊣ α.
    Both are sound given their respective side constraints (§5).
    """
    # Actual formula manipulation would require a full parser; stubbed here.
    return f"MP({major!r}, {minor!r})"


def apply_substitution(formula: str, mapping: dict[str, str]) -> str:
    """
    Substitution rule (Sub): replace name variables uniformly throughout a formula.
    Sub⁻¹ lifts substitution to the rejection side: ⊣ e(α) implies ⊣ α (§5).
    """
    result = formula
    for var, val in mapping.items():
        result = result.replace(var, val)
    return result


def apply_comp_inverse(implications: list[str]) -> str:
    """
    Decomposition rule Comp⁻¹ (§5, variant from [45]):
    Given ⊣ α → β₁, …, ⊣ α → βₙ  (each βᵢ an atom, α a conjunction of atoms),
    conclude ⊣ α → β₁ ∨ … ∨ βₙ.
    Reflects that syllogisms are single-conclusion schemata (§5.4).
    The modified Comp2⁻¹ used in Shepherdson's system weakens this to pairs (i,j)
    because axiom (10) allows exactly two alternative conclusions (§5.3).
    """
    # Combine rejected singleton conclusions into a disjunctive consequent.
    premises = [imp.split("→")[0].strip() for imp in implications]
    conclusions = [imp.split("→")[1].strip() for imp in implications]
    antecedent = premises[0] if premises else "α"
    consequent = " ∨ ".join(conclusions)
    return f"{antecedent} → {consequent}"


# ── §5.1 Sample proof: SeP → PeS (conversion of negative universals) ──────────
# Fourteen steps in the paper; modelled here as a typed sequence.

PROOF_NEG_CONVERSION: list[Derivation] = [
    Derivation(1, "MaP ∧ MiS → SiP",   "axiom (4)",          True),
    Derivation(2, "PaP ∧ PiS → SiP",   "Sub: 1 (M/P)",       True),
    Derivation(3, "PaP → (PiS → SiP)", "PC: 2",              True),
    Derivation(4, "MaM",                "axiom (1)",          True),
    Derivation(5, "PaP",                "Sub: 4 (M/P)",       True),
    Derivation(6, "PiS → SiP",          "MP: 3, 5",           True),
    Derivation(7, "¬SiP → ¬PiS",        "PC: 6",              True),
    Derivation(8, "SeP → PeS",          "definition of SeP: 7", True),
]


# ── §5.1 Refutation proof: SaP → PaS is rejected ─────────────────────────────
# Mixes accepted (⊢) and rejected (⊣) lines; a classic negative derivation.

REFUTATION_POS_CONVERSION: list[Derivation] = [
    Derivation(1,  "MaP ∧ SaM → SaP",               "axiom (3)",           True),
    Derivation(2,  "MaP ∧ MiS → SiP",               "axiom (4)",           True),
    Derivation(3,  "SiS",                            "axiom (2)",           True),
    Derivation(4,  "SaP ∧ SiS → SiP",               "Sub: 2 (M/S)",        True),
    Derivation(5,  "SiS → (SaP → SiP)",             "PC: 4",               True),
    Derivation(6,  "SaP → SiP",                     "MP: 5, 3",            True),
    Derivation(7,  "MaP ∧ SaM → SiP",              "PC: 1, 6",            True),
    Derivation(8,  "(MaP ∧ SaM → SiP) → ((PaM → MaP) → (SaM ∧ PaM → SiP))", "PC", True),
    Derivation(9,  "(PaM → MaP) → (SaM ∧ PaM → SiP)", "MP: 8, 7",         True),
    Derivation(10, "PaM ∧ SaM → SiP",               "rejected axiom (5)",  False),
    Derivation(11, "PaM → MaP",                     "MP⁻¹: 9, 10",        False),
    Derivation(12, "SaP → PaS",                     "Sub⁻¹: 11 (S/P,P/M)", False),
]


# ── §5 Refutational completeness ─────────────────────────────────────────────
# A system is refutationally complete when every formula is either a theorem or
# a rejected formula — the two sets are exhaustive AND disjoint (§4, §5).

@dataclass
class RefutationalSystem:
    """
    Łukasiewicz-style syllogistic with both accepted and rejected derivations.
    Refutational completeness: theorems ∪ rejected = all formulae,
                               theorems ∩ rejected = ∅  (§5.4).
    """
    axioms:          list[str]
    rejected_axioms: list[str]

    def is_refutationally_complete(self) -> bool:
        """
        Proof strategy (paper §5.1): for Horn formulae α → SaP, a formula is
        a theorem iff α contains a chain connecting S to P; otherwise rejected.
        The result extends to all formulae via propositional calculus on the
        accepted side and MP⁻¹ / Comp⁻¹ on the rejected side.
        """
        raise NotImplementedError  # proof is non-constructive; see paper §5.1


# ── §5.1 Chain connectivity criterion ────────────────────────────────────────
# For Horn formulae α → SaP (α = conjunction of atoms), theoremhood is
# equivalent to α containing a chain from S to P (paper §5.1).
# A chain: SaM₁ ∧ M₁aM₂ ∧ … ∧ MₙaP  (n ≥ 0).

def has_chain(conjunction: list[Atom], start: str, end: str) -> bool:
    """
    Return True iff `conjunction` contains an `a`-chain from `start` to `end`.
    Used to decide whether α → SaP is a theorem of Łukasiewicz's system.
    A chain of length 0 means start == end (reflexivity axiom SaS covers it).
    """
    # Simple BFS over the `a`-edges in the conjunction.
    reachable: set[str] = {start}
    changed = True
    while changed:
        changed = False
        for atom in conjunction:
            if atom.quantifier == Quantifier.A and atom.subject in reachable:
                if atom.predicate not in reachable:
                    reachable.add(atom.predicate)
                    changed = True
    return end in reachable


# ── §5.2 Lemmon's system (strong interpretation of a) ─────────────────────────
# Allows empty names; SaP entails S is non-empty ("strong a").
# Adds two axioms beyond the Łukasiewicz base (3) and (4):

LEMMON_EXTRA_AXIOMS: list[str] = [
    "SaP → SiP",    # (6) existential import of a — non-empty S
    "PiS → SaS",    # (7) existential commitment of i implies SaS
]

LEMMON_REJECTED_AXIOMS: list[str] = [
    "PaM ∧ SaM → SiP",  # (5) shared with Łukasiewicz
    "PaP → SiS",         # (8) cats exist doesn't imply unicorns exist
]


# ── §5.3 Shepherdson's system (weak interpretation of a) ──────────────────────
# `a` (weak): SaP true even when S is empty; only requires S ⊆ P set-theoretically.
# Extra axioms beyond the Łukasiewicz base (1), (3), (4):

SHEPHERDSON_EXTRA_AXIOMS: list[str] = [
    "SiP → SiS",    # (9) existential import flows from i to subject
    "SaP ∨ SiS",    # (10) S is either empty (then SaP) or non-empty (then SiS)
]

# Shepherdson's rejected axiom is complex (§5.3, eq. 13):
SHEPHERDSON_REJECTED_AXIOM = (
    "MaS ∧ MaP ∧ MaQ ∧ SaR ∧ PaR ∧ RaN ∧ QaN ∧ SiS ∧ PiP ∧ QiQ → SiP ∨ RiQ"
)
# Counterexample: M=unicorn, S=cat, P=dog, R=mammal, Q=parrot, N=animal (§5.4)

# Equivalence between strong (Lemmon) and weak (Shepherdson) operators (§5.3):
#   SaˢP  ≡  SaˡP ∨ ¬(SiS)     — Shepherdson `a` in terms of Lemmon `a`
#   SaˡP  ≡  SaˢP ∧ SiS        — Lemmon `a` in terms of Shepherdson `a`


# ── §4 Soundness and completeness (adequacy) ──────────────────────────────────

class AdequacyCriterion(Enum):
    """
    Definitions of completeness surveyed in §4.
    All share the intuition: every accepted formula is provable (completeness)
    and every provable formula is accepted (soundness).
    """
    AJDUKIEWICZ  = "every true sentence provable by the system's means"
    BORKOWSKI    = "every true expression of S is a thesis of S"
    GRZEGORCZYK  = "system contains all logical methods of correct inference"
    POGORZELSKI  = "all reliable ways of reasoning are based on formal laws"
    MODEL_THEORETIC = "all sentences true in every model are derivable from axioms"


@dataclass
class AdequacyResult:
    """
    Outcome of an adequacy check for one axiomatic system.
    Kulicki's main claim (§5.4): refutational completeness implies adequacy
    without needing a set-theoretical model at all.
    """
    system:           str
    is_sound:         bool   # all theorems are intuitively valid
    is_refut_complete: bool  # every formula is a theorem or rejected
    # If both hold, the system is adequate (sound + complete) in Łukasiewicz's sense.

    @property
    def is_adequate(self) -> bool:
        return self.is_sound and self.is_refut_complete


SYSTEM_RESULTS: list[AdequacyResult] = [
    AdequacyResult("Łukasiewicz",  is_sound=True, is_refut_complete=True),
    AdequacyResult("Lemmon",       is_sound=True, is_refut_complete=True),
    AdequacyResult("Shepherdson",  is_sound=True, is_refut_complete=True),
    # Shepherdson's refutation system is much more complex (needs Comp2⁻¹ and
    # a six-variable rejected axiom), but the result holds (§5.3, §6).
]


# ── §3.3 Name admissibility ───────────────────────────────────────────────────

class NameKind(Enum):
    """
    Semiotic taxonomy of names relevant to syllogistic (§3.3).
    Two orthogonal distinctions:
      reference-type:   common vs. individual (proper)
      denotation-count: empty, particular (exactly one), general (more than one)
    """
    COMMON_EMPTY      = auto()   # "unicorn", "square circle"
    COMMON_PARTICULAR = auto()   # a name happening to pick out one thing
    COMMON_GENERAL    = auto()   # "animal", "man", "white"
    PROPER_EMPTY      = auto()   # "Pegasus", "Santa Claus"
    PROPER_PARTICULAR = auto()   # "Socrates"


# Name-admissibility policies across the three systems (§3.3, §5):
#   Łukasiewicz: only non-empty names; individual names excluded.
#   Lemmon:      allows empty names (strong a enforces non-emptiness via axiom 6).
#   Shepherdson: allows empty names (weak a vacuously true for empty subject).
#   Aristotle:   allows empty names (empty-subject atoms are simply false).


# ── §2 Aristotle's three rules of inference ───────────────────────────────────
# Bocheński (§2) identifies three proof methods used in Prior Analytics:

class AristotelianRule(Enum):
    DIRECT_REDUCTION  = "strengthening a premise"           # modern: premiss strengthening
    REDUCTIO_AD_IMPOSSIBILE = "transposition / contraposition"  # modern: transposition
    ECTHESIS          = "reasoning by example / instantiation"  # modern: instantiation


# ── §3.2 Proposition–rule duality ─────────────────────────────────────────────
# Łukasiewicz: syllogisms are propositions (implications).
# Corcoran:    syllogisms are natural-deduction inference rules.
# The paper notes both are equivalent modulo the duality: a true implication
# α → β corresponds to a sound rule α / β, and vice versa (§3.2).
# Logic-programming gloss: Horn clauses under declarative vs. procedural reading.

def proposition_to_rule(implication: str) -> tuple[list[str], str]:
    """
    Convert an implication "A ∧ B → C" to a rule representation (premises, conclusion).
    Illustrates Corcoran's natural-deduction reading of the same syllogism (§3.2).
    """
    antecedent, consequent = implication.split("→")
    premises = [p.strip() for p in antecedent.split("∧")]
    return premises, consequent.strip()


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_atoms() -> None:
    # Illustrate the four categorical sentence forms and their string representations.
    barbara_major = Atom.a("M", "P")
    barbara_minor = Atom.a("S", "M")
    barbara_concl = Atom.a("S", "P")
    assert str(barbara_major) == "MaP"
    assert str(barbara_minor) == "SaM"
    assert str(barbara_concl) == "SaP"
    darii_existential = Atom.i("M", "S")
    assert str(darii_existential) == "MiS"


def test_example_chain_detection() -> None:
    # A chain SaM ∧ MaP makes α → SaP a theorem; no chain → rejected.
    chain = [Atom.a("S", "M"), Atom.a("M", "P")]
    assert has_chain(chain, "S", "P") is True
    no_chain = [Atom.a("P", "M"), Atom.a("S", "M")]   # undistributed middle
    assert has_chain(no_chain, "S", "P") is False


def test_example_neg_conversion_proof() -> None:
    # Check that the sample proof has 8 steps and ends on the accepted side.
    assert len(PROOF_NEG_CONVERSION) == 8
    assert PROOF_NEG_CONVERSION[-1].accepted is True
    assert PROOF_NEG_CONVERSION[-1].formula == "SeP → PeS"


def test_example_refutation_proof() -> None:
    # The refutation proof ends with a rejected formula on the rejection side.
    assert len(REFUTATION_POS_CONVERSION) == 12
    last = REFUTATION_POS_CONVERSION[-1]
    assert last.accepted is False
    assert last.formula == "SaP → PaS"


def test_example_substitution() -> None:
    # Substitution M/P on axiom (1) "MaM" yields "PaP" (step 5 in proof above).
    result = apply_substitution("MaM", {"M": "P"})
    assert result == "PaP"


def test_example_comp_inverse() -> None:
    # Comp⁻¹: from ⊣ α → β₁ and ⊣ α → β₂ conclude ⊣ α → β₁ ∨ β₂.
    rejected_implications = ["α → β₁", "α → β₂"]
    combined = apply_comp_inverse(rejected_implications)
    assert "β₁ ∨ β₂" in combined


def test_example_adequacy() -> None:
    # All three systems are adequate according to the paper's results.
    for result in SYSTEM_RESULTS:
        assert result.is_adequate, f"{result.system} should be adequate"


def test_example_proposition_rule_duality() -> None:
    # Łukasiewicz axiom (3) as a proposition → Corcoran-style rule.
    premises, conclusion = proposition_to_rule("MaP ∧ SaM → SaP")
    assert "MaP" in premises
    assert "SaM" in premises
    assert conclusion == "SaP"


def test_example_name_kinds() -> None:
    # Confirm the semiotic taxonomy enumerates all five kinds.
    kinds = list(NameKind)
    assert len(kinds) == 5
    assert NameKind.COMMON_EMPTY in kinds    # "unicorn" — the running example in §5.4


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal proof of Łukasiewicz refutational completeness — the paper
#            cites [47,48] without reproducing it; the chain criterion summary
#            is modelled via has_chain() instead
# uncovered: Shepherdson 6×6 matrix semantics (§5.3 eqs. 13/15) — pure
#            truth-table verification; no algorithmic insight beyond exhaustive check
# uncovered: compactness discussion (§2, Lear vs. Scanlan) — philosophical
#            debate; code would not add insight beyond what prose already conveys
# uncovered: Łukasiewicz vs. Corcoran debate depth (§3.2) — methodological;
#            the proposition_to_rule function captures the core duality
# uncovered: medieval systematisation and Leibniz/Euler/Venn diagrammatics (§1)
#            — historical survey material not formalised in the paper itself
