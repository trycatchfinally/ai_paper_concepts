"""
Bobzien & Shogry (2020) — "Stoic Logic and Multiple Generality"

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

# ── Core Stoic ontological level distinction ───────────────────────────────────
# §1: The Stoics sharply distinguish language (logos) from what it signifies.
# "Sayables" (lekta) are incorporeal items signified by speech; they are the
# level at which Stoic logic operates, not the level of words.

class Level(Enum):
    SPEECH   = auto()   # paper: logos / linguistic items
    CONTENT  = auto()   # paper: lekton / sayable — the logic level


# ── Proposition types (simple affirmative) ────────────────────────────────────
# §3: Three kinds of simple affirmative proposition, distinguished by what fills
#     the argument place of the predicate (katêgorêma).

class PropKind(Enum):
    DEFINITE    = auto()   # paper: hôrismenon — demonstrative case-content ("this one walks")
    MIDDLE      = auto()   # paper: meson       — proper name or noun ("Dio walks")
    INDEFINITE  = auto()   # paper: aoriston    — indefinite part ("someone walks")


@dataclass
class CaseContent:
    """A nominative-case content.  paper: orthê ptôsis (upright case-content). §2"""
    name: str                            # e.g. "Dio", "this one"
    kind: PropKind                       # which kind of subject this is


@dataclass
class IndefPart:
    """Non-referring indefinite particle.  paper: aoriston morion. §5
    'someone' (tis) for existential; 'someone—that one' pair for universal."""
    symbol: str          # "τ" for tis; "ε" for ekeinos (anaphoric second half)
    anaphoric: bool      # True when this is the anaphoric second half (ekeinos)
    index: int           # subscript for tracking which pair this belongs to


# ── Predicate hierarchy ────────────────────────────────────────────────────────
# §2–4: The paper's central claim is that the Stoics had a layered predicate
# system anticipating variable-free quantification.

@dataclass
class Predicate:
    """Incomplete content.  paper: lekton ellipes.  §3
    Analogous to a Fregean function that returns a truth-evaluable complete
    content when its argument place is filled."""
    expression:        str  # e.g. "…is walking", "…loves---"
    arity:             int  # 1 = katêgorêma; 2 = less-than-katêgorêma; n → (less-than)^(n-1)
    active_or_passive: str = "active"   # paper: orthos (active) / huptios (passive) §8


@dataclass
class Katêgorêma(Predicate):
    """Monadic (one-place) predicate.  paper: katêgorêma. §2
    Completed by a single upright (nominative) case-content to yield a
    proposition.  Definition (A): DL 7.64."""


@dataclass
class LessThanKatêgorêma(Predicate):
    """Dyadic (two-place) predicate.  paper: elatton ê katêgorêma. §4
    Requires both an upright and at least one oblique (non-nominative)
    case-content to yield a complete content.  Definition (H): Ammon. Int. 44.32."""
    # Standard Stoic form: upright-slot (…) + oblique-slot (/---) + verb
    # e.g. "…likes---", "…cares-for---"
    pass


# Recursive generalisation hinted at in §4.3:
# A (less-than)^n-katêgorêma is an (n+1)-place predicate.
# "less-than-less-than-katêgorêma" would be triadic, etc.

def predicate_arity_label(arity: int) -> str:
    """Return the Stoic name for a predicate of given arity. §4.3"""
    if arity == 1:
        return "katêgorêma"
    prefix = "less-than-" * (arity - 1)
    return f"{prefix}katêgorêma"


# ── Uncompounded vs. compound monadic predicates ──────────────────────────────
# §3: Chrysippus' Logical Investigations (PHerc 307) shows that a monadic
#     predicate need not be a simple verb.  A katêgorêma can contain connectives,
#     multiple sub-predicates, and even whole propositions.

UNCOMPOUNDED = "asuntheton katêgorêma"   # paper term; corresponds to a bare verb: "…walks"
COMPOUND     = "suntheton katêgorêma"    # paper term; e.g. "…walks, but if not, sits"

# Contemporary analogues for compound monadic predicates attested in Log. Inv.:
#   (4)  Fx ∧ (¬Fx → Gx)     "to walk, but if not, to sit"     Col. XIII lines 19–22
#   (5)  p ∧ (p → Fx)         "to walk, since it is day"        Col. XI lines 24–25


# ── Variable-free quantification: existential ─────────────────────────────────
# §5: The Stoics have no individual variables; quantification is achieved by
#     positioning indefinite particles relative to the predicate (Scope Principle).

@dataclass
class ExistentialIndefinite:
    """Monadic existential proposition.  Stoic form: τF.  §5
    Contemporary analogue: ∃x Fx.
    Truth-condition: true iff the corresponding definite proposition is true.
    paper: aoriston axiôma (indefinite assertible)."""
    predicate: Katêgorêma
    indef_part: IndefPart   # the non-referring 'tis / ti' particle


# ── Variable-free quantification: universal ───────────────────────────────────
# §5: Universal propositions are parsed as *indefinite conditionals* — simple
#     propositions, not non-simple (not ordinary conditionals).
# Form: τiF → εiG   where τ is 'someone' and ε is anaphoric 'that one' (ekeinos).
# Contemporary analogue: ∀x (Fx → Gx).

@dataclass
class UniversalIndefinite:
    """Monadic restricted universal proposition.  Stoic form: τiF→εiG.  §5
    Truth-condition: no subordinate conditional instance can be false.
    paper: katholikon axiôma (universal assertible) / indefinite conditional."""
    antecedent_pred: Katêgorêma   # the F in 'if someone F'
    consequent_pred: Katêgorêma   # the G in 'that one G'
    tis_index: int                # shared subscript i linking τi to εi
    modal_strength: str = "chrysippean"  # "chrysippean" = genuine conditional;
                                         # "philonian"   = material conditional


# Stoic truth-conditions differ from Fregean:
#   Chrysippean conditional: antecedent and ¬consequent are *incompatible* (modal)
#   Philonian conditional:   mere material implication ¬(antecedent ∧ ¬consequent)

def chrysippean_universal_true(instances: list[tuple[bool, bool]]) -> bool:
    """True if no subordinate definite conditional is (possibly) false. §5
    instances: list of (antecedent_true, consequent_true) for every case."""
    return all(not ant or cons for ant, cons in instances)


# ── Scope Principle ────────────────────────────────────────────────────────────
# §1: The Scope Principle — the expression signifying the operator with the
#     largest scope appears first in the regimented sentence (or as close to
#     first as Greek grammar allows).  This does the work that variable-binding
#     does in Frege: position encodes scope.

def widest_scope_expression(sentence_tokens: list[str]) -> str:
    """Return the first token, which the Scope Principle says has widest scope. §1"""
    return sentence_tokens[0]


# ── Polyadic propositions (§6) ─────────────────────────────────────────────────
# §6: Four combinations for two quantifying expressions over a dyadic predicate.
#     The donkey-sentence (I) from DL 7.75 is the key example:
#     «If someone gave birth to something, then she is its mother.» (∀∀ form)

class QuantifierKind(Enum):
    EXISTENTIAL = auto()   # paper: tis / ti — τ
    UNIVERSAL   = auto()   # paper: tis-ekeinos pair — τ…ε


@dataclass
class DyadicIndefProp:
    """Doubly-quantified proposition with a dyadic predicate. §6
    Covers all four combinations: ∃∃, ∀∀, ∀∃, ∃∀."""
    predicate: LessThanKatêgorêma
    q1: QuantifierKind     # quantifier governing the upright (subject) argument
    q2: QuantifierKind     # quantifier governing the oblique (object) argument
    q1_index: int          # subscript for anaphoric tracking
    q2_index: int


# Paper's canonical examples (§6):
#   ∃∃:  «Someone gave birth to something.»                τ1 /τ2 F
#   ∀∀:  «If someone gave birth to something, she is its mother.»  τ1/τ2 F → ε1/ε2 G
#   ∀∃:  «If someone is a man, he likes something.»        τi F → εi /τk G
#   ∃∀:  «Something exists that every man likes.»          esti τ2 ∧ (τ1 F → ε1 /ε2 G)


# ── Scope disambiguation: the Scope Principle in practice ─────────────────────
# §7: Mixed quantification (∀∃ vs ∃∀) is disambiguated by sentence position,
#     not by variable binding.
#   ∀∃  «If someone is a man, he likes something.»  — universal FIRST (widest)
#   ∃∀  expressed via «There exists something that every man likes» (existential FIRST)
#        or parsed as a conjunction: «something exists AND if someone is a man he likes it»

@dataclass
class ExWideScope:
    """∃∀ form — existential has wide scope.  §7
    Parsed as conjunction with an existential first conjunct and a universal
    second conjunct (indefinite conditional)."""
    existential_conjunct: ExistentialIndefinite
    universal_conjunct: UniversalIndefinite


# ── Anaphoric ambiguity resolution ────────────────────────────────────────────
# §8: With two pairs of quantifying expressions, anaphoric pronouns are
#     potentially ambiguous (which 'that one' refers to which 'someone').
#     The Stoics resolve this using four content-level devices:
#       1. Position (Scope Principle + Anaphoric Congruence)
#       2. Declension (nominative vs oblique case-contents)
#       3. Gender (masculine / feminine / neuter at content level)
#       4. Active-to-passive conversion on predicates

class AnaphoricDevice(Enum):
    POSITION    = auto()   # ordering per Scope Principle + Anaphoric Congruence
    DECLENSION  = auto()   # nominative vs oblique case distinctions
    GENDER      = auto()   # grammatical gender carried at content level (§8)
    VOICE       = auto()   # active/passive predicate transformation (text (P), DL 7.64)


@dataclass
class ActiveToPassive:
    """Active-to-passive predicate conversion.  paper: orthos → huptios. §8
    Reverses the order of argument expressions in the regimented sentence,
    allowing disambiguation of anaphoric reference when gender and case fail."""
    active_pred: Predicate
    passive_pred: Predicate   # result of applying the passive particle (huptios morion)


# Principle of Anaphoric Congruence (paper's reconstruction, §8):
#   The first anaphoric expression (ekeinos) refers to the first indefinite
#   particle (tis); the second to the second.  Order of occurrence is the key.

def anaphoric_congruence(
    indef_parts: list[IndefPart],
    anaphoric_parts: list[IndefPart],
) -> dict[int, int]:
    """Map each anaphoric index to the indefinite-part index it refers to. §8
    Congruence rule: pair them in order of occurrence."""
    return {a.index: i.index for a, i in zip(anaphoric_parts, indef_parts)}


# ── Inference with universal indefinite propositions ──────────────────────────
# §9: The Stoics accepted inference forms (argument schemata) using indefinite
#     universals as first premise and a definite instantiation as second premise.
#     Example (62): «If someone is walking, he is moving; this man is walking;
#                    therefore this man is moving.»
# This is NOT a first indemonstrable (modus ponens on non-simple propositions),
# since the indefinite conditional is a simple proposition (§5).

@dataclass
class IndefInstantiationArgument:
    """Argument schema with universal indefinite first premise. §9
    'If someone F, that one G; this one F; therefore this one G.'
    Contemporary analogue: ∀x(Fx→Gx), Fa ⊢ Ga."""
    major: UniversalIndefinite                 # the indefinite conditional premise
    minor_case_content: CaseContent            # the definite/middle instantiation
    conclusion_case_content: CaseContent       # same case-content in conclusion


def argument_valid(arg: IndefInstantiationArgument) -> bool:
    """Check structural validity: minor and conclusion share the same subject. §9"""
    return (
        arg.minor_case_content.name == arg.conclusion_case_content.name
        and arg.minor_case_content.kind == arg.conclusion_case_content.kind
    )


# The Nobody Paradox (outis) invoked 8 Chrysippean books (DL 7.198).
# Its significance: 'someone' is non-referring, so reasoning that treats it as
# a name ("someone is here, therefore not: nobody is here") leads to paradox.
# The Stoics held that you *cannot cut* indefinite conditionals — you cannot
# detach the consequent using only the indefinite conditional and 'someone F'.

def can_cut_indefinite(major: UniversalIndefinite) -> bool:
    """False: the Stoics held one must not cut indefinite conditionals. §9
    Chrysippus wrote books titled 'Proofs that one must not cut the indefinites'."""
    return False   # always: indefinite conditionals are not cuttable (detachable)


# ── Proposition-level structure of simple vs non-simple ───────────────────────
# §1: Simple propositions include atomic, negative, and indefinite (existential
#     and universal).  Non-simple are built from two or more propositions with
#     a connective (conjunction, conditional, disjunction).

class PropositionStructure(Enum):
    SIMPLE      = auto()   # paper: haploun — includes indefinite conditionals!
    NON_SIMPLE  = auto()   # paper: ou haploun — requires ≥2 component propositions


# Key result of §5: indefinite conditionals are SIMPLE propositions, not
# non-simple conditionals.  Evidence: (i) a Stoic universal (20) and the
# corresponding 'every' sentence (21) say the same proposition; a proposition
# cannot be both simple and non-simple; (ii) indefinite conditionals resist
# anaphora removal, which proper conditionals require.

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_predicate_as_function() -> None:
    # §3: Katêgorêma is an incomplete content completed by a case-content to
    # yield a truth-evaluable proposition.  Illustrates the Fregean function analogy.
    walks: Katêgorêma = Katêgorêma(expression="…is walking", arity=1)
    assert walks.arity == 1
    subject = CaseContent(name="Dio", kind=PropKind.MIDDLE)
    # combining subject + predicate yields a proposition (not modeled further here)
    _ = (subject, walks)   # «Dio is walking»


def test_example_compound_monadic_predicate() -> None:
    # §3: Chrysippus (Log. Inv. Col. XIII) — a monadic predicate can contain
    # connectives and whole propositions, not just a bare verb.
    # (4): «to walk, but if not, to sit»  ≈  Fx ∧ (¬Fx → Gx)
    compound = Katêgorêma(expression="…walks, but if not, sits", arity=1)
    assert predicate_arity_label(1) == "katêgorêma"
    assert "if not" in compound.expression


def test_example_less_than_kateborema() -> None:
    # §4: «Plato likes» is incomplete — it needs a second argument (Dio).
    # «…likes---» is a dyadic predicate (less-than-katêgorêma).
    likes: LessThanKatêgorêma = LessThanKatêgorêma(expression="…likes---", arity=2)
    assert likes.arity == 2
    assert predicate_arity_label(2) == "less-than-katêgorêma"
    assert predicate_arity_label(3) == "less-than-less-than-katêgorêma"


def test_example_monadic_existential() -> None:
    # §5: «Someone is sitting» — τF, analogue to ∃x Fx.
    # Truth: true iff the corresponding definite «this one is sitting» is true.
    sits: Katêgorêma = Katêgorêma(expression="…is sitting", arity=1)
    tis = IndefPart(symbol="τ", anaphoric=False, index=1)
    prop = ExistentialIndefinite(predicate=sits, indef_part=tis)
    assert not prop.indef_part.anaphoric   # tis is non-referring, not anaphoric


def test_example_monadic_universal() -> None:
    # §5: «If someone is walking, he is moving» — τiF→εiG, analogue to ∀x(Fx→Gx).
    # Simple proposition (not a Stoic conditional = non-simple proposition).
    walks: Katêgorêma = Katêgorêma(expression="…is walking", arity=1)
    moves: Katêgorêma = Katêgorêma(expression="…is moving",  arity=1)
    univ = UniversalIndefinite(
        antecedent_pred=walks,
        consequent_pred=moves,
        tis_index=1,
        modal_strength="chrysippean",
    )
    # No false subordinate instances ↔ universal is true (§5)
    assert chrysippean_universal_true([(True, True), (False, True)])
    assert not chrysippean_universal_true([(True, False)])
    # The indefinite conditional is simple, not non-simple (§5 result)
    _ = PropositionStructure.SIMPLE   # its structure


def test_example_dyadic_double_existential() -> None:
    # §6: «Someone gave birth to something.» — τ1 /τ2 F, analogue to ∃x∃y Fxy.
    gives_birth: LessThanKatêgorêma = LessThanKatêgorêma(
        expression="…gave-birth-to---", arity=2,
    )
    prop = DyadicIndefProp(
        predicate=gives_birth,
        q1=QuantifierKind.EXISTENTIAL,
        q2=QuantifierKind.EXISTENTIAL,
        q1_index=1,
        q2_index=2,
    )
    assert prop.q1 == QuantifierKind.EXISTENTIAL
    assert prop.q2 == QuantifierKind.EXISTENTIAL


def test_example_dyadic_double_universal_donkey() -> None:
    # §6: «If someone gave birth to something, she is its mother.»
    # DL 7.75 — the canonical if-clause donkey sentence (∀∀ form).
    # τi/τk F → εi/εk G
    gives_birth: LessThanKatêgorêma = LessThanKatêgorêma(
        expression="…gave-birth-to---", arity=2,
    )
    prop = DyadicIndefProp(
        predicate=gives_birth,
        q1=QuantifierKind.UNIVERSAL,
        q2=QuantifierKind.UNIVERSAL,
        q1_index=1,
        q2_index=2,
    )
    # Falsified by (O): hen is not the mother of an egg — the counterexample
    # is a subordinated definite conditional that is false.
    assert prop.q1 == QuantifierKind.UNIVERSAL


def test_example_mixed_scope_disambiguation() -> None:
    # §7: «Every man likes someone» (∀∃) vs «Someone is liked by every man» (∃∀).
    # Scope Principle: first expression = widest scope.
    universal_first = ["if-someone-is-a-man", "he-likes-something"]   # ∀∃
    existential_first = ["there-exists-something", "every-man-likes-it"]  # ∃∀
    assert widest_scope_expression(universal_first) == "if-someone-is-a-man"
    assert widest_scope_expression(existential_first) == "there-exists-something"


def test_example_anaphoric_congruence() -> None:
    # §8: Principle of Anaphoric Congruence — first ekeinos refers to first tis.
    tis1  = IndefPart(symbol="τ", anaphoric=False, index=1)
    tis2  = IndefPart(symbol="τ", anaphoric=False, index=2)
    eke1  = IndefPart(symbol="ε", anaphoric=True,  index=1)
    eke2  = IndefPart(symbol="ε", anaphoric=True,  index=2)
    mapping = anaphoric_congruence([tis1, tis2], [eke1, eke2])
    assert mapping == {1: 1, 2: 2}   # ε1↔τ1, ε2↔τ2


def test_example_inference_with_indefinite_universal() -> None:
    # §9: «If someone is walking, he is moving; this man is walking;
    #       therefore this man is moving.» (Aug. Dial. 3.84–86)
    walks: Katêgorêma = Katêgorêma(expression="…is walking", arity=1)
    moves: Katêgorêma = Katêgorêma(expression="…is moving",  arity=1)
    major = UniversalIndefinite(antecedent_pred=walks, consequent_pred=moves,
                                tis_index=1, modal_strength="chrysippean")
    minor = CaseContent(name="this man", kind=PropKind.DEFINITE)
    concl = CaseContent(name="this man", kind=PropKind.DEFINITE)
    arg = IndefInstantiationArgument(
        major=major, minor_case_content=minor, conclusion_case_content=concl,
    )
    assert argument_valid(arg)
    assert not can_cut_indefinite(major)   # cannot detach from universal alone


def test_example_active_passive_disambiguation() -> None:
    # §8: «If someoneMF1 to someoneMF2 gives birth, that oneF1 to that oneF2 is mother»
    # vs the ambiguous reading resolved by active→passive voice conversion.
    active_pred  = LessThanKatêgorêma(expression="…gives-birth-to---",    arity=2,
                                       active_or_passive="active")
    passive_pred = LessThanKatêgorêma(expression="---is-born-of…",         arity=2,
                                       active_or_passive="passive")
    conversion = ActiveToPassive(active_pred=active_pred, passive_pred=passive_pred)
    # conversion reverses position of argument expressions → new anaphoric ordering
    assert conversion.active_pred.active_or_passive == "active"
    assert conversion.passive_pred.active_or_passive == "passive"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Stoic propositional logic (sunêmmena, sunêmmenon, etc.) — not the paper's focus; treated as background
# uncovered: Chrysippean conditional truth-conditions (modal incompatibility) — philosophical; code adds no insight over the prose
# uncovered: Nobody Paradox formal analysis — highly fragmentary evidence; reconstruction speculative
# uncovered: Philonian (material) universal vs Chrysippean modal universal — distinction noted inline; formal proof system not modeled
# uncovered: Scope Principle in Greek grammar detail — linguistic facts about word order; no code benefit
# uncovered: Stoic propositional connectives (conjunction, disjunction) — background; paper's contribution is predicate logic layer
# uncovered: Medieval suppositio comparison (§10 fn. 132) — brief aside; not a paper contribution
# uncovered: three-or-more-place predicates — §4.3 explicitly notes no surviving evidence; reconstruction only speculative
