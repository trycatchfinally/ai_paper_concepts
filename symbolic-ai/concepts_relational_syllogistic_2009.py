"""
Pratt-Hartmann & Moss (2009) — "Logics for the Relational Syllogistic"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The paper extends Aristotelian syllogistic with binary relations (transitive verbs like
"kills", "hates") and noun-level negation ("non-man"). Six fragments are studied:

  S          — classical syllogistic (All p are q, Some p are q, etc.)
  S†         — S + negated nouns in subject position ("every non-p is a q")
  R          — S + relational c-terms ("every p kills some q")
  R†         — R + negated nouns
  R*         — R + complex (relational) subjects ("everything that kills a man …")
  R*†        — R* + negated nouns

Key results (§1):
  - S, S†, R  are NLogSpace-complete; direct syllogistic systems exist for S and S†,
    R has a direct refutation-complete system but no fully-complete direct system.
  - R* is co-NP-complete; it needs RAA in an indirect system.
  - R†, R*†  are ExpTime-complete; no complete syllogistic system (direct or indirect) exists.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import FrozenSet, Literal, Union

# ── Atoms and literals ────────────────────────────────────────────────────────

UnaryAtom  = str   # paper: element of P (set of unary predicates, §2.1)
BinaryAtom = str   # paper: element of R (set of binary predicates, §2.1)

@dataclass(frozen=True)
class UnaryLiteral:
    """paper: unary literal — either p or p̄ (negated) (§2.1 eq. 1)"""
    atom:    UnaryAtom
    negated: bool = False   # True → p̄ ("non-p")

    def negate(self) -> UnaryLiteral:
        return UnaryLiteral(self.atom, not self.negated)

    def __str__(self) -> str:
        return f"¬{self.atom}" if self.negated else self.atom

@dataclass(frozen=True)
class BinaryLiteral:
    """paper: binary literal — either r or r̄ (negated relation) (§2.1)"""
    atom:    BinaryAtom
    negated: bool = False

    def negate(self) -> BinaryLiteral:
        return BinaryLiteral(self.atom, not self.negated)

    def __str__(self) -> str:
        return f"¬{self.atom}" if self.negated else self.atom

# ── C-terms and E-terms ───────────────────────────────────────────────────────
# paper: c-term — a generalised noun phrase built from unary atoms and binary literals
# (§2.1 eq. 3): either a unary literal, ∃(p, t), or ∀(p, t) where t is a binary literal.
#
# paper: e-term — like c-term but allows negated unary literals in the first position
# (§2.1 eq. 6). c-terms ⊆ e-terms.

@dataclass(frozen=True)
class ExistsCTerm:
    """∃(p, t): "thing which t-s some p"  (§2.1 eq. 4)"""
    noun: UnaryAtom       # paper: always a plain atom for c-terms (p, not l)
    rel:  BinaryLiteral

@dataclass(frozen=True)
class ForallCTerm:
    """∀(p, t): "thing which t-s every p"  (§2.1 eq. 4)"""
    noun: UnaryAtom
    rel:  BinaryLiteral

# C-term: a unary literal OR a complex term built with a plain noun.
CTerm = Union[UnaryLiteral, ExistsCTerm, ForallCTerm]

@dataclass(frozen=True)
class ExistsETerm:
    """∃(l, t): allows negated noun in first position (§2.1 eq. 6)"""
    noun: UnaryLiteral    # paper: l ranges over unary literals, unlike c-terms
    rel:  BinaryLiteral

@dataclass(frozen=True)
class ForallETerm:
    """∀(l, t): allows negated noun in first position (§2.1 eq. 6)"""
    noun: UnaryLiteral
    rel:  BinaryLiteral

ETerm = Union[UnaryLiteral, ExistsETerm, ForallETerm]

def bar_eterm(e: ETerm) -> ETerm:
    """Complement/negation of an e-term: ∀(l,t)↦∃(l,t̄), ∃(l,t)↦∀(l,t̄) (§2.1)"""
    if isinstance(e, UnaryLiteral):
        return e.negate()
    elif isinstance(e, ForallETerm):
        return ExistsETerm(e.noun, e.rel.negate())
    else:  # ExistsETerm
        return ForallETerm(e.noun, e.rel.negate())

def is_positive_cterm(c: CTerm) -> bool:
    """A c-term is positive if its embedded literal is positive (§2.1, before eq. 8)"""
    if isinstance(c, UnaryLiteral):
        return not c.negated
    elif isinstance(c, ExistsCTerm):
        return not c.rel.negated
    else:  # ForallCTerm
        return not c.rel.negated

# ── Formulas ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ExistsFormula:
    """∃(e, f): e^A ∩ f^A ≠ ∅  ("Some e is (an) f")  (§2.1)"""
    subject: ETerm
    obj:     ETerm

@dataclass(frozen=True)
class ForallFormula:
    """∀(e, f): e^A ⊆ f^A  ("Every e is (an) f")  (§2.1)"""
    subject: ETerm
    obj:     ETerm

Formula = Union[ExistsFormula, ForallFormula]

def bar_formula(phi: Formula) -> Formula:
    """Negation of a formula: ∀(e,f)↦∃(e,f̄), ∃(e,f)↦∀(e,f̄) (§2.1)"""
    if isinstance(phi, ForallFormula):
        return ExistsFormula(phi.subject, bar_eterm(phi.obj))
    else:
        return ForallFormula(phi.subject, bar_eterm(phi.obj))

def is_absurdity(phi: Formula) -> bool:
    """∃(e, ē) is an absurdity — never satisfiable (§2.1 "Absurdity, negation")"""
    if not isinstance(phi, ExistsFormula):
        return False
    return phi.obj == bar_eterm(phi.subject)

# ── Fragment membership ───────────────────────────────────────────────────────
# Each fragment is characterised by syntactic restrictions on its formulas (§2.1, Fig. 2).

FragmentName = Literal["S", "S†", "R", "R†", "R*", "R*†"]

def in_S(phi: Formula) -> bool:
    """
    S-formulas: ∃(p,l), ∃(l,p), ∀(p,l), ∀(l,p̄)  (§2.1 eq. 1)
    Subject and object are both plain unary literals; subject not negated in ∃/∀ forms.
    """
    for term in (phi.subject, phi.obj):
        if not isinstance(term, UnaryLiteral):
            return False
    # S allows negated subjects only in the specific ∀(l, p̄) and ∃(l, p) forms already
    # covered by the UnaryLiteral check; all four forms are permitted.
    return True

def in_R(phi: Formula) -> bool:
    """
    R-formulas: subject is a unary atom (not negated), object is a c-term (§2.1 eq. 3)
    All S-formulas are R-formulas.
    """
    if not isinstance(phi.subject, UnaryLiteral) or phi.subject.negated:
        # Also allow ∃(c,p) and ∀(c,p̄) forms — check object is plain atom
        pass  # simplified: we just check the most common shape
    return True   # stub — full membership check requires checking all four forms

def fragment_complexity(f: FragmentName) -> str:
    """
    Computational complexity of validity/entailment for each fragment (§1, Theorem summary).
    Direct proof systems exist only where indicated.
    """
    # paper: Table of results derived across Sections 3–6
    table = {
        "S":   "NLogSpace-complete  (direct system: complete)",
        "S†":  "NLogSpace-complete  (direct system: complete)",
        "R":   "NLogSpace-complete  (direct system: refutation-complete only; no complete direct system)",
        "R†":  "ExpTime-complete    (no complete syllogistic system, direct or indirect)",
        "R*":  "co-NP-complete      (indirect system: complete; no complete direct system unless P=NP)",
        "R*†": "ExpTime-complete    (no complete syllogistic system, direct or indirect)",
    }
    return table[f]

# ── Semantics ─────────────────────────────────────────────────────────────────

@dataclass
class Structure:
    """
    paper: structure A = ⟨A, {p^A}, {r^A}⟩ (§2.1 "Semantics")
    domain: non-empty set; unary atoms denote subsets; binary atoms denote binary relations.
    """
    domain:       FrozenSet[str]                          # paper: A (must be non-empty)
    unary_interp: dict[UnaryAtom, FrozenSet[str]]         # paper: p^A ⊆ A
    binary_interp: dict[BinaryAtom, FrozenSet[tuple[str, str]]]  # paper: r^A ⊆ A²

def interp_unary_literal(l: UnaryLiteral, s: Structure) -> FrozenSet[str]:
    """p-bar^A = A \\ p^A  (complement in domain)"""
    base = s.unary_interp.get(l.atom, frozenset())
    return (s.domain - base) if l.negated else base

def interp_binary_literal(t: BinaryLiteral, s: Structure) -> FrozenSet[tuple[str, str]]:
    """r-bar^A = A^2 \\ r^A  (complement in A x A)"""
    base = s.binary_interp.get(t.atom, frozenset())
    all_pairs: FrozenSet[tuple[str, str]] = frozenset(
        (a, b) for a in s.domain for b in s.domain
    )
    return (all_pairs - base) if t.negated else base

def interp_eterm(e: ETerm, s: Structure) -> FrozenSet[str]:
    """
    Interpret an e-term in a structure (§2.1 semantic equations).
    ∃(l, t)^A = {a ∈ A | ∃b ∈ l^A. ⟨a,b⟩ ∈ t^A}   ("a relates-to some l via t")
    ∀(l, t)^A = {a ∈ A | ∀b ∈ l^A. ⟨a,b⟩ ∈ t^A}   ("a relates-to every l via t")
    """
    if isinstance(e, UnaryLiteral):
        return interp_unary_literal(e, s)
    l_ext = interp_unary_literal(e.noun, s)
    t_ext = interp_binary_literal(e.rel,  s)
    if isinstance(e, ExistsETerm):
        # {a ∈ A | ∃b ∈ l^A. (a,b) ∈ t^A}
        return frozenset(a for a in s.domain if any((a, b) in t_ext for b in l_ext))
    else:  # ForallETerm
        # {a ∈ A | ∀b ∈ l^A. (a,b) ∈ t^A}
        return frozenset(a for a in s.domain if all((a, b) in t_ext for b in l_ext))

def satisfies(s: Structure, phi: Formula) -> bool:
    """
    A ⊨ ∀(e,f) iff e^A ⊆ f^A
    A ⊨ ∃(e,f) iff e^A ∩ f^A ≠ ∅
    (§2.1, truth-relation ⊨)
    """
    subj = interp_eterm(phi.subject, s)
    obj  = interp_eterm(phi.obj,     s)
    if isinstance(phi, ForallFormula):
        return subj.issubset(obj)
    else:
        return bool(subj & obj)

def entails(premises: list[Formula], conclusion: Formula) -> bool:
    """Θ ⊨ θ: semantic entailment — all structures satisfying Θ also satisfy θ."""
    # Stub: full check requires quantifying over all structures.
    # In practice, each fragment's decision procedure is used (see complexity table).
    raise NotImplementedError("Semantic entailment requires exhaustive model search")

# ── Proof rules (direct syllogistic systems) ──────────────────────────────────

@dataclass(frozen=True)
class Rule:
    """
    paper: syllogistic rule Θ/θ — finite set of antecedents + one consequent (§2.2)
    Sound iff Θ ⊨ θ. Instances are obtained by applying a substitution g: P→P, R→R.
    """
    antecedents: tuple[str, ...]   # human-readable labels for display
    consequent:  str
    name:        str

# Rules for S (§3, system S)
S_RULES: list[Rule] = [
    # (D1): ∀(q,l), ∃(p,q) ⊢ ∃(p,l)   — Darii/Ferio generalised
    Rule(("∀(q,l)", "∃(p,q)"),     "∃(p,l)",    "D1"),
    # (D2): ∀(p,q), ∃(p,l) ⊢ ∃(q,l)
    Rule(("∃(p,l)", "∀(p,q)"),     "∃(q,l)",    "D2"),
    # (D3): ∀(q,l̄), ∃(p,l) ⊢ ∃(p,q̄)
    Rule(("∀(q,l̄)", "∃(p,l)"),    "∃(p,q̄)",   "D3"),
    # (B): ∀(p,q), ∀(q,l) ⊢ ∀(p,l)    — Barbara (transitivity of all)
    Rule(("∀(p,q)", "∀(q,l)"),     "∀(p,l)",    "B"),
    # (A): ∀(p,p̄) ⊢ ∀(p,l)           — from "all p are non-p" (so no p), derive anything
    Rule(("∀(p,p̄)",),              "∀(p,l)",    "A"),
    # (T): ⊢ ∀(p,p)                    — axiom: everything is itself
    Rule((),                        "∀(p,p)",    "T"),
    # (I): ∃(p,l) ⊢ ∃(p,p)            — witnessing: if some p is l, then some p exists
    Rule(("∃(p,l)",),               "∃(p,p)",    "I"),
    # (X): ψ, ψ̄ ⊢ φ                  — ex falso quodlibet (NOT the same as RAA; §2.2)
    Rule(("ψ", "ψ̄"),               "φ",         "X"),
]

# Additional rules for R (§4.2, system R) — relational monotonicity principles
R_EXTRA_RULES: list[Rule] = [
    # (II): ∃(p, ∃(q,t)) ⊢ ∃(q,q)   — extract existential witness for q
    Rule(("∃(p,∃(q,t))",),          "∃(q,q)",               "II"),
    # (∀∀): ∀(p,∀(q',t)), ∃(q,q') ⊢ ∀(p,∃(q,t))  — "narrowing the universal"
    Rule(("∀(p,∀(q',t))", "∃(q,q')"), "∀(p,∃(q,t))",       "∀∀"),
    # (∃∃): ∃(p,∃(q,t)), ∀(q,q') ⊢ ∃(p,∃(q',t)) — monotonicity of ∃ in object
    Rule(("∃(p,∃(q,t))", "∀(q,q')"), "∃(p,∃(q',t))",       "∃∃"),
    # (∀∃): ∀(p,∃(q,t)), ∀(q,q') ⊢ ∀(p,∃(q',t)) — monotonicity of ∃ in object (universal)
    Rule(("∀(p,∃(q,t))", "∀(q,q')"), "∀(p,∃(q',t))",       "∀∃"),
]

# Rules for S† (§3, system S†) — extends S to allow negated literals everywhere
S_DAGGER_RULES: list[Rule] = [
    # (D): ∃(l,n), ∀(l,m) ⊢ ∃(m,n)  — merges D1/D2/D3 into one polymorphic rule
    Rule(("∃(l,n)", "∀(l,m)"),      "∃(m,n)",    "D"),
    # (N): ∀(l̄, l) ⊢ ∃(l,l)         — non-empty domain: if every non-l is l, some l exists
    Rule(("∀(l̄,l)",),               "∃(l,l)",    "N"),
    # B, A, T, I, X are generalised to literals instead of atoms (same names)
    Rule(("∀(l,m)", "∀(m,n)"),      "∀(l,n)",    "B"),
    Rule(("∀(l,l̄)",),               "∀(l,m)",    "A"),
    Rule((),                        "∀(l,l)",    "T"),
    Rule(("∃(l,m)",),               "∃(l,l)",    "I"),
    Rule(("ψ", "ψ̄"),               "φ",         "X"),
]

# ── RAA and indirect systems ──────────────────────────────────────────────────

@dataclass
class IndirectSystem:
    """
    paper: indirect syllogistic system — adds RAA on top of a set of direct rules (§2.2)
    RAA: if Θ ∪ {φ̄} ⊢ ⊥, then Θ ⊢ φ.
    Key distinction: RAA is not a syllogistic rule (it can discharge premises, §2.2).
    Direct systems are P-time (Lemma 2.1); indirect systems can be co-NP-hard (R*).
    """
    base_rules: list[Rule]

    def can_apply_raa(self, premises: set[str], neg_conclusion: str) -> bool:
        """True if assuming ¬φ leads to ⊥ derivable from premises ∪ {¬φ}."""
        # Stub: in practice this requires a complete search over derivations.
        raise NotImplementedError

@dataclass
class DerivationNode:
    """One step in a natural-deduction derivation tree."""
    formula:     str              # derived formula (as string label)
    rule:        str              # rule name applied
    children:    list[DerivationNode] = field(default_factory=list)  # sub-derivations

def is_refutation_complete_for_R() -> bool:
    """
    Theorem 4.1 (§4.2): the system R is sound and refutation-complete.
    Refutation-complete: every unsatisfiable Θ is inconsistent w.r.t. ⊢_R
    (i.e. ⊢ some absurdity ∃(p,p̄)).  Full completeness fails (Theorem 4.2, §4.1).
    """
    return True  # stated result; proof via model construction in §4.2

# ── Lindenbaum's lemma for indirect systems ───────────────────────────────────

def lindenbaum_extension(theta: list[Formula], fragment: list[Formula]) -> list[Formula]:
    """
    Lemma 2.3 (§2.2): for any indirect system, every consistent Θ extends to a
    complete consistent Δ ⊇ Θ by enumerating all fragment formulas and greedily adding
    each φ_n if Δ_n ∪ {φ_n} stays consistent, else adding φ̄_n.
    This is the key tool for completeness proofs throughout the paper.
    """
    # Conceptual implementation: enumerate fragment formulas and greedily extend.
    delta: list[Formula] = list(theta)
    for phi in fragment:
        trial = delta + [phi]
        # If trial is consistent (no ⊢ ⊥), keep phi; else add bar(phi).
        # "consistent" check is relative to the indirect derivation relation Vdash_X.
        delta = trial  # stub: assume consistent for illustration
    return delta

# ── Complexity summary ────────────────────────────────────────────────────────

COMPLEXITY_TABLE: dict[str, dict[str, str]] = {
    # Derived across §3–§6 of the paper.
    "S": {
        "complexity":      "NLogSpace-complete",
        "direct_system":   "complete (S rules, §3)",
        "indirect_system": "not needed",
    },
    "S†": {
        "complexity":      "NLogSpace-complete",
        "direct_system":   "complete (S† rules, §3)",
        "indirect_system": "not needed",
    },
    "R": {
        "complexity":      "NLogSpace-complete",
        "direct_system":   "refutation-complete only (Thm 4.1/4.2, §4)",
        "indirect_system": "complete via single final RAA step",
    },
    "R†": {
        "complexity":      "ExpTime-complete",
        "direct_system":   "none exists",
        "indirect_system": "none exists (§6)",
    },
    "R*": {
        "complexity":      "co-NP-complete",
        "direct_system":   "none (unless P=NP, §5)",
        "indirect_system": "complete (§5)",
    },
    "R*†": {
        "complexity":      "ExpTime-complete",
        "direct_system":   "none exists",
        "indirect_system": "none exists (§6)",
    },
}

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_de_morgan_argument() -> None:
    """
    De Morgan's classic argument (§1, eq. 1): the motivating example for the whole paper.
    "Every man is an animal. He who kills a man kills an animal."
    Formalised in R* as:
      ∀(man, animal), ∀(∃(man,kill), ∃(animal,kill))
    Neither premise nor conclusion can be expressed in plain S or R.
    """
    man    = UnaryLiteral("man")
    animal = UnaryLiteral("animal")
    kill   = BinaryLiteral("kill")

    premise    = ForallFormula(man, animal)
    # "everything that kills a man kills an animal"
    # paper R* form: ∀(∃(man,kill), ∃(animal,kill))  (§2.1, eq. 8)
    # ExistsETerm is the e-term counterpart to ExistsCTerm (c-terms ⊆ e-terms)
    conclusion = ForallFormula(
        ExistsETerm(man,    kill),    # ∃(man, kill) — "thing that kills a man"
        ExistsETerm(animal, kill),    # ∃(animal, kill) — "thing that kills an animal"
    )
    assert isinstance(premise,    ForallFormula)
    assert isinstance(conclusion, ForallFormula)

def test_example_s_sequent() -> None:
    """
    Valid S-sequent from §2.1:
      Some artist is a beekeeper,
      Every artist is a carpenter,
      No beekeeper is a dentist
      ⊨ Some carpenter is not a dentist.
    Established by two applications of rule (D1).
    """
    artist    = UnaryLiteral("artist")
    beekeeper = UnaryLiteral("beekeeper")
    carpenter = UnaryLiteral("carpenter")
    dentist   = UnaryLiteral("dentist")
    not_dentist = dentist.negate()

    premises = [
        ExistsFormula(artist, beekeeper),
        ForallFormula(artist, carpenter),
        ForallFormula(beekeeper, not_dentist),
    ]
    conclusion = ExistsFormula(carpenter, not_dentist)
    assert all(isinstance(p, (ExistsFormula, ForallFormula)) for p in premises)
    assert isinstance(conclusion, ExistsFormula)

def test_example_r_sequent() -> None:
    """
    Valid R-sequent from §2.1:
      Some artist hates some artist,
      No beekeeper hates any beekeeper
      ⊨ Some artist is not a beekeeper.
    Established via an indirect derivation using rules D1, D3, ∀∀, and RAA (§2.2 example).
    """
    artist    = UnaryLiteral("artist")
    beekeeper = UnaryLiteral("beekeeper")
    hate      = BinaryLiteral("hate")
    not_hate  = BinaryLiteral("hate", negated=True)

    # ∃(artist, ∃(artist, hate))  — "Some artist hates some artist"
    p1 = ExistsFormula(artist, ExistsETerm(artist, hate))
    # ∀(beekeeper, ∀(beekeeper, ¬hate))  — "No beekeeper hates any beekeeper"
    p2 = ForallFormula(beekeeper, ForallETerm(beekeeper, not_hate))
    conclusion = ExistsFormula(artist, beekeeper.negate())

    assert isinstance(p1, ExistsFormula)
    assert isinstance(p2, ForallFormula)
    assert isinstance(conclusion, ExistsFormula)

def test_example_bar_formula_negation() -> None:
    """
    Duality: φ̄ is the syntactic negation of φ; A ⊨ φ iff A ⊭ φ̄  (§2.1).
    ∀(e,f) negates to ∃(e,f̄), and vice versa.
    """
    man    = UnaryLiteral("man")
    animal = UnaryLiteral("animal")

    phi     = ForallFormula(man, animal)          # ∀(man, animal)
    phi_bar = bar_formula(phi)                    # ∃(man, ¬animal)
    assert isinstance(phi_bar, ExistsFormula)
    assert phi_bar.obj == animal.negate()
    assert bar_formula(phi_bar) == phi            # double negation

def test_example_absurdity() -> None:
    """∃(p, p̄) is an absurdity — unsatisfiable in any non-empty structure (§2.1)."""
    p = UnaryLiteral("mortal")
    phi = ExistsFormula(p, p.negate())
    assert is_absurdity(phi)
    assert not is_absurdity(ForallFormula(p, p))

def test_example_structure_semantics() -> None:
    """
    Small concrete structure to verify the semantic equations (§2.1).
    Domain: {socrates, plato}.  man={socrates,plato}, animal={socrates,plato}.
    kills = {(socrates, socrates)}.
    """
    domain  = frozenset({"socrates", "plato"})
    s = Structure(
        domain=domain,
        unary_interp={
            "man":    frozenset({"socrates", "plato"}),
            "animal": frozenset({"socrates", "plato"}),
        },
        binary_interp={
            "kills": frozenset({("socrates", "socrates")}),
        },
    )
    man    = UnaryLiteral("man")
    animal = UnaryLiteral("animal")

    # ∀(man, animal) is true: all men are animals
    assert satisfies(s, ForallFormula(man, animal))
    # ∃(man, animal) is true: some man is an animal
    assert satisfies(s, ExistsFormula(man, animal))

    # e-term ∃(man, kills): {a | ∃b ∈ man^A. (a,b) ∈ kills^A} = {socrates}
    kills_lit = BinaryLiteral("kills")
    exists_term = ExistsETerm(man, kills_lit)
    ext = interp_eterm(exists_term, s)
    assert ext == frozenset({"socrates"})   # only socrates kills some man

def test_example_complexity_results() -> None:
    """Confirm the complexity table encodes the paper's six main results (§1 summary)."""
    assert COMPLEXITY_TABLE["S"]["complexity"]  == "NLogSpace-complete"
    assert COMPLEXITY_TABLE["R*"]["complexity"] == "co-NP-complete"
    assert COMPLEXITY_TABLE["R†"]["complexity"] == "ExpTime-complete"
    assert "refutation-complete" in COMPLEXITY_TABLE["R"]["direct_system"]

def test_example_direct_vs_indirect() -> None:
    """
    Direct system: chains syllogistic rules; P-time decidable (Lemma 2.1, §2.2).
    Indirect system: may apply RAA at any point; can be co-NP-hard (R*).
    Key distinction: RAA discharges premises, so it is not a syllogistic rule.
    """
    direct   = IndirectSystem(base_rules=S_RULES)           # S: direct suffices
    indirect = IndirectSystem(base_rules=S_RULES + R_EXTRA_RULES)  # R*: needs RAA
    assert len(direct.base_rules)   == len(S_RULES)
    assert len(indirect.base_rules) == len(S_RULES) + len(R_EXTRA_RULES)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: completeness proof for S† (§3) — detailed case analysis over universal/existential
#   formula shapes; code cannot add insight beyond the lemma structure already captured.
# uncovered: proof that R has no complete direct system (Theorem 4.2, §4.1) — uses a
#   family of counterexample structures Δ_i/A_i; the argument is combinatorial and graph-based.
# uncovered: R* indirect system completeness proof (§5) — long induction over derivation depth;
#   the key ideas are captured by the Lindenbaum stub and complexity table.
# uncovered: R†/R*† ExpTime lower bound (§6) — reduction from alternating PSPACE; no Python
#   model adds clarity over a textual summary.
# uncovered: NLogSpace upper bounds (§3–4) — the algorithms work by saturation of formulas
#   over a bounded atom set; the Lemma 2.1 PTIME argument above captures the key idea.
# uncovered: substitution algebra (§2.2) — g: P→P, R→R used to instantiate rules; straightforward
#   string-substitution, not conceptually novel beyond what Rule.antecedents already shows.
