"""
Russell (1908) — "Mathematical Logic as Based on the Theory of Types"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The paper has two main ambitions:
  1. Diagnose a family of logical paradoxes (Epimenides, Russell's class paradox,
     Berry's paradox, Burali-Forti, Richard, …) as sharing a single root cause:
     self-reference / vicious circularity.
  2. Cure them by stratifying all logical objects into a hierarchy of types and
     imposing the Axiom of Reducibility so that mathematics still works.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Generic, TypeVar

# ── §I: The Contradictions and the Vicious-Circle Principle ───────────────────

class ParadoxKind(Enum):
    """Seven contradictions catalogued in §I, all sharing self-reference."""
    EPIMENIDES      = auto()   # "I am lying" — liar paradox
    RUSSELL_CLASS   = auto()   # class w of all classes not members of themselves
    RELATION_ANALOG = auto()   # relational analogue of Russell's class paradox
    BERRY           = auto()   # "least integer not nameable in < 19 syllables"
    LEAST_INDEF_ORD = auto()   # least indefinable ordinal
    RICHARD         = auto()   # Richard's paradox about definable decimals
    BURALI_FORTI    = auto()   # greatest ordinal — ordinal of all ordinals


# Vicious-circle principle (§I, p. 226):
#   "Whatever involves all of a collection must not be one of the collection."
# Equivalently: if a totality T would have members definable only by reference
# to T, then T has no legitimate total — "all T" is a meaningless phrase.
VICIOUS_CIRCLE_PRINCIPLE = (
    "No totality can contain members defined in terms of itself."
)


# ── §II: All and Any — Real vs. Apparent Variables ───────────────────────────

@dataclass
class PropositionalFunction:
    """
    A function φ(x) that, for each argument x in its range of significance,
    yields a proposition (true or false) — and is *meaningless* (not false)
    outside that range.

    paper: "propositional function" (§II)
    """
    name:    str
    # range_of_significance: the set of x for which φ(x) is meaningful (§III)
    # We represent significance as a callable predicate for illustration.
    significant: Callable[[object], bool] = field(
        default_factory=lambda: (lambda _: True)
    )


# Real variable vs. apparent variable (§II, p. 228):
#
#   real variable   — the free x in "φx"; asserting φx means asserting *any*
#                     (i.e. some unspecified) value; deduction operates on
#                     real variables.
#   apparent variable — x in "(x).φx" ("for all x, φx"); a bound quantifier.
#                     The distinction traces to Peano; Russell credits Frege
#                     for emphasising its logical importance.

class VariableKind(Enum):
    REAL     = auto()   # paper: "real variable" — free, used in deductions
    APPARENT = auto()   # paper: "apparent variable" — bound by (x) or (∃x)


@dataclass
class Assertion:
    """
    Asserting φx (real variable) vs. asserting (x).φx (apparent variable).

    Key insight: deduction requires real variables; definitions require
    apparent variables.  Both are needed; neither alone suffices.  (§II)
    """
    function:   PropositionalFunction
    variable:   VariableKind
    # universal: True  → "(x).φx" — paper's notation for "φx is always true"
    # universal: False → "φx"     — asserting any value (real variable form)
    universal:  bool = False


# ── §III: Generalized Propositions and Range of Significance ──────────────────

@dataclass
class RangeOfSignificance:
    """
    The range of significance of φ is the collection of arguments for which
    φ(x) has a value (true *or* false).  Outside this range φ(x) is nonsense,
    not false.  (§III, pp. 234–235)

    This is the key structural fact that lets type restrictions arise
    *naturally* from the logic rather than being imposed from outside.
    """
    function: PropositionalFunction
    # includes both arguments for which φ is true AND those for which it is false
    # paper: "range of significance of a function consists of all the arguments
    #         for which the function is true, together with all for which it is false"


# Logical homogeneity (§III, p. 807):
# A collection is logically homogeneous when all its members lie within the
# range of significance of a *single* propositional function.
# "All men are mortal" is legitimate; "all propositions are true or false" is not,
# because 'p is true' is not one function but many with different ranges.

def is_logically_homogeneous(collection: list[object],
                              phi: PropositionalFunction) -> bool:
    """True when every member of collection is within φ's range of significance."""
    return all(phi.significant(x) for x in collection)


# ── §IV: The Hierarchy of Types ───────────────────────────────────────────────

class TypeLevel(Enum):
    """
    The infinite hierarchy of logical types.  (§IV, pp. 237–240)

    Type is defined as the range of significance of a propositional function.
    An expression of type n cannot meaningfully be an argument to a function
    of type n — it must be of lower type.
    """
    INDIVIDUAL          = 0   # paper: "individuals" — the first/lowest type;
                              #         atomic objects, "destitute of complexity"
    ELEMENTARY_PROP     = 1   # paper: "elementary propositions" — no apparent
                              #         variables; terms + concepts
    FIRST_ORDER_PROP    = 2   # paper: "first-order propositions" — apparent
                              #         variables range over individuals only
    SECOND_ORDER_PROP   = 3   # paper: "second-order propositions" — apparent
                              #         variables range over first-order props
    # … and so on: n-th order propositions form the (n+1)-th logical type


@dataclass
class TypedObject:
    """Any logical object tagged with its level in the type hierarchy."""
    level: TypeLevel
    label: str   # e.g. "Socrates", "φ!x", "f!(φ!x)"


# ── Functions in the type hierarchy ───────────────────────────────────────────

@dataclass
class TypedFunction:
    """
    A propositional function together with its order and argument type.

    paper: "first-order function" — argument is individual, value is
           first-order proposition.
           "second-order function" — involves first-order function or
           proposition as apparent variable.  (§IV, p. 929)
    """
    order:       int          # 1 = first-order, 2 = second-order, …
    arg_type:    TypeLevel    # type of the argument x in φ(x)
    is_predicative: bool      # see below

    # Predicative function (§IV, p. 931):
    # A function of one variable is predicative when its order is *exactly*
    # one above its argument's type.  Written φ!x to distinguish from general φx.
    # Predicative functions can be turned into apparent variables; general
    # functions cannot — their type is indeterminate.


# Matrix notation (§IV, pp. 898–906):
# As an alternative to functions-as-primitives, Russell introduces matrices:
#   p/a;x  means: take proposition p, substitute x everywhere a appears.
# p/a is the "matrix"; its value for argument x is p/a;x.
# Matrices ground the function hierarchy in propositions — the "prototype".

@dataclass
class Matrix:
    """
    p/a — a proposition p with a constituent a marked for substitution.
    The value for argument x is p with x substituted for a.  (§IV)

    paper: "prototype" = the base proposition p
           "order of a matrix" = order of the prototype proposition
    """
    prototype:       str   # description of proposition p
    substitution_site: str  # description of constituent a
    # type is NOT determined by order alone: also depends on arity and
    # whether arguments are individuals or higher-order propositions


# ── §V: The Axiom of Reducibility ─────────────────────────────────────────────

# Problem motivating the axiom (§V, p. 1040):
# Mathematical induction needs "all properties of n", but the type hierarchy
# makes "all properties" meaningless.  Without some bridge, induction fails
# for second-order and higher properties, blocking basic arithmetic.

@dataclass
class AxiomOfReducibility:
    """
    For every propositional function φx of any order, there exists a
    predicative function f!x such that f!x ≡ φx for all x.

    paper: "axiom of classes" / "axiom of reducibility"  (§V, §VI axiom 13)
    Formal: ⊢:.(∃f):.(x): φx .≡. f!x

    Consequence: statements about "all predicative functions of x" serve as
    proxies for "all functions of x" whenever only truth-values matter (which
    is always the case in mathematics).  Paradoxes survive because they depend
    on more than truth-values (e.g. "Epimenides asserts φx" ≢ "Epimenides
    asserts f!x" even when φx ≡ f!x).
    """
    # single-variable form (axiom 13)
    statement_one_var:  str = "∃f: ∀x. φx ≡ f!x"
    # double-variable form (axiom 14)
    statement_two_var:  str = "∃f: ∀x,y. φ(x,y) ≡ f!(x,y)"


# ── §VI: Primitive Ideas and Propositions ─────────────────────────────────────

class PrimitiveIdea(Enum):
    """
    Seven primitive (undefined) notions of Russell's symbolic logic.  (§VI)
    These replace the informal set-theoretic primitives of Cantor/Frege.
    """
    PROPOSITIONAL_FUNCTION = auto()   # (1) φx or φ(x,y,z,…)
    NEGATION               = auto()   # (2) ~p
    DISJUNCTION            = auto()   # (3) p ∨ q   (chosen over implication)
    ANY_VALUE_TRUE         = auto()   # (4) φx, where x is a real variable
    ALL_VALUES_TRUE        = auto()   # (5) (x).φx  — apparent variable / universal
    PREDICATIVE_FUNCTION   = auto()   # (6) φ!x     — one type above argument
    ASSERTION              = auto()   # (7) ⊢p      — actually asserting, not just mentioning


# Defined connectives (§VI, pp. 1174–1204):
#   p ⊃ q  ≝  ~p ∨ q               (material implication)
#   p ∧ q  ≝  ~(~p ∨ ~q)           (conjunction / logical product)
#   p ≡ q  ≝  (p ⊃ q) ∧ (q ⊃ p)   (equivalence)
#   (∃x).φx ≝ ~(x).~φx             (existential — negation of universal negation)
#   x = y  ≝  (φ): φ!x ⊃ φ!y      (identity via all predicative functions)


@dataclass
class LogicDefinitions:
    """Named connectives derived from the seven primitives."""
    implication:   str = "p ⊃ q  ≝  ~p ∨ q"
    conjunction:   str = "p ∧ q  ≝  ~(~p ∨ ~q)"
    equivalence:   str = "p ≡ q  ≝  (p ⊃ q) ∧ (q ⊃ p)"
    existential:   str = "(∃x).φx  ≝  ~(x).~φx"
    # Identity via Leibniz's law restricted to predicative functions:
    identity:      str = "x = y  ≝  (φ): φ!x ⊃ φ!y"
    # Note: reducibility axiom ensures this captures full indiscernibility


# Ten primitive propositions (§VI, pp. 1261–1387):
# Selected highlights — full list is propositions 1–14 including axioms.
PRIMITIVE_PROPOSITIONS: dict[int, str] = {
    1:  "Modus ponens: true premise + implication → true conclusion",
    2:  "⊢: p ∨ p ⊃ p                  (tautology / idempotence of ∨)",
    3:  "⊢: q ⊃ p ∨ q                   (addition)",
    4:  "⊢: p ∨ q ⊃ q ∨ p              (commutativity of ∨)",
    5:  "⊢: p ∨ (q ∨ r) ⊃ q ∨ (p ∨ r) (associativity-like permutation)",
    6:  "⊢: q ⊃ r ⊃ p ∨ q ⊃ p ∨ r     (∨-monotonicity)",
    7:  "⊢: (x).φx ⊃ φy                (universal instantiation; y of right type)",
    8:  "(meta) if φy for any y, then (x).φx  (universal generalisation)",
    9:  "⊢: (x).φx ⊃ φa  for constant a (application to specific individual)",
   10:  "⊢: (x).(p ∨ φx) ⊃ p ∨ (x).φx  (∀ distributes over ∨ with free p)",
   11:  "Axiom of identification: if f(φx) and F(φy) both always true, "
        "and x,y are same type (shown by both being args to φ), "
        "then f(φx).F(φx) is always true",
   12:  "Axiom of range: if φx.(φx⊃ψx) is true for any x, then ψx is true "
        "for any x — ensures ψ's range of significance = φ's",
   13:  "⊢:.(∃f):.(x): φx ≡ f!x        (Axiom of Reducibility, one variable)",
   14:  "⊢:.(∃f):.(x,y): φ(x,y) ≡ f!(x,y)  (Axiom of Reducibility, two variables)",
}


# ── §VII: Classes and Extensionality ──────────────────────────────────────────

class FunctionKind(Enum):
    """
    Extensional vs. intensional functions of functions.  (§VII)

    paper: "extensional" — truth-value depends only on which arguments satisfy
           the function (its extension), not which function it is.
           "intensional" — depends on the specific function, not just extension.

    Mathematics uses extensional functions exclusively.
    """
    EXTENSIONAL  = auto()   # e.g. "all men are mortal" — same truth for any
                            #      coextensive predicate "featherless bipeds"
    INTENSIONAL  = auto()   # e.g. "I believe all men are mortal" — depends on
                            #      which concept, not just which objects it picks out


@dataclass
class VirtualClass:
    """
    Russell does not admit classes as real objects (to avoid membership paradoxes).
    Instead, "the class defined by φ" is a *logical fiction* — a convenient
    notation for the associated extensional function.

    paper: "z^(φz)" — the class defined by φ, written as a virtual object (§VII)

    The key theorem (extensionality):
        ⊢: z^(φz) = z^(ψz) ≡ (x). φx ≡ ψx
    i.e. two class-notations denote the "same" (virtual) class iff their
    defining functions are coextensive.

    Membership:
        x ∈ φ!z  ≝  φ!x
        x ∈ z^(φz)  ≡  φx   (via reducibility axiom)
    """
    defining_function: str      # description of φ in z^(φz)
    # Not a genuine set — just shorthand for extensional reasoning about φ


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_liar_paradox_resolved() -> None:
    """Illustrate how type theory dissolves the Liar (§I, §IV, §V)."""
    # "I am lying" must now mean:
    #   "There is a proposition of order n which I affirm and which is false."
    # This statement is itself of order n+1; hence it does not fall within the
    # scope of the order-n propositions it describes.  No contradiction arises.
    statement_order = 1
    meta_statement_order = statement_order + 1
    assert meta_statement_order > statement_order   # type levels never collapse


def test_example_real_vs_apparent_variable() -> None:
    """Illustrate the all/any distinction from §II with a simple inference."""
    # "φx" with real variable x — asserting *any* value (Euclid's particular enunciation)
    # "(x).φx"                  — asserting *all* values (Euclid's general enunciation)
    #
    # Deduction from (x).φx and (x).(φx ⊃ ψx) to (x).ψx requires:
    #   1. Pass from (x).φx  to φy  (real variable y) — Prim. Prop. 7
    #   2. Pass from (x).(φx⊃ψx) to φy⊃ψy             — Prim. Prop. 7
    #   3. Infer ψy by modus ponens                     — Prim. Prop. 1
    #   4. Generalise back to (x).ψx                    — Prim. Prop. 8
    # Step 1+2 requires x to be a *real* variable during the intermediate step.
    steps = ["apparent→real (PP7)", "modus ponens (PP1)", "real→apparent (PP8)"]
    assert len(steps) == 3   # three logical moves


def test_example_type_hierarchy_levels() -> None:
    """Show that each type level is strictly above the preceding one."""
    levels = list(TypeLevel)
    for i in range(len(levels) - 1):
        assert levels[i].value < levels[i + 1].value


def test_example_russell_class_paradox_blocked() -> None:
    """Show why 'the class of all classes not members of themselves' is meaningless."""
    # If classes are identified with (predicative) functions, then
    # "x ∈ x" is always meaningless: members of a class are arguments to it,
    # and arguments must be of *strictly lower* type than the function.
    # Hence "w = {x : x ∉ x}" cannot be formed — the attempted membership
    # test crosses type levels.
    class_type   = TypeLevel.FIRST_ORDER_PROP   # φ!x is a function
    member_type  = TypeLevel.INDIVIDUAL          # x is an individual
    assert member_type.value < class_type.value  # membership is always cross-level


def test_example_axiom_of_reducibility_bridges_orders() -> None:
    """Illustrate how reducibility lets mathematical induction work."""
    # Without reducibility, induction stated for first-order properties cannot
    # be applied to second-order properties (e.g. "m+n is finite").
    # With reducibility: any second-order property φ has a coextensive
    # predicative (first-order) property f!  — so induction over f! covers φ.
    axiom = AxiomOfReducibility()
    assert "f!x" in axiom.statement_one_var   # f! is predicative


def test_example_virtual_class_extensionality() -> None:
    """Show the defining property of virtual classes (§VII)."""
    # Two class-notations z^(φz) and z^(ψz) are identified when φ and ψ
    # are coextensive: ∀x. φx ≡ ψx.
    # This mirrors extensionality in modern set theory but is derived here
    # from the reducibility axiom + the definition of class-notation.
    men       = VirtualClass("x is a man")
    feathered = VirtualClass("x is a featherless biped")
    # In a world where the two predicates pick out the same objects, these
    # virtual classes are equal — but "I believe all men are mortal" is NOT
    # equivalent to "I believe all featherless bipeds are mortal" (intensional).
    _ = (men, feathered)   # both defined; equality is extensional, not intensional


def test_example_predicative_function_notation() -> None:
    """Illustrate the φ!x / f!(φ!x) notational layers of the hierarchy."""
    # φ!x  — first-order predicative function of an individual x
    #          (values are first-order propositions)
    # f!(φ!x) — second-order predicative function of a first-order function φ
    #          (values are second-order propositions)
    # Only predicative functions can become apparent variables; general φx cannot,
    # because its type is indeterminate.
    first_order  = TypedFunction(order=1, arg_type=TypeLevel.INDIVIDUAL,   is_predicative=True)
    second_order = TypedFunction(order=2, arg_type=TypeLevel.ELEMENTARY_PROP, is_predicative=True)
    assert second_order.order == first_order.order + 1
    assert second_order.is_predicative


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full derivation of Barbara syllogism from primitive propositions — mechanical
#            symbolic proof; no additional conceptual insight beyond PP1/7/8 already shown
# uncovered: Burali-Forti paradox resolution in detail — requires ordinal arithmetic
#            machinery not developed in this paper; code would not add insight
# uncovered: Richard's paradox (definable decimals / diagonal argument) — the resolution
#            is conceptual (definability is not itself definable within the same name-class);
#            purely a prose argument with no natural code representation
# uncovered: matrix substitution algebra (p/a;x forms) — technically equivalent to the
#            function hierarchy but mechanically tedious; the TypedFunction dataclass captures
#            the essential idea
# uncovered: primitive propositions 11–12 (identification of variables, range axiom) in
#            full proof context — the logical proof requires the full symbolic calculus;
#            prose notes inline are sufficient
# uncovered: double-relation notation φ!(x,y) argument-ordering convention — alphabetic
#            substitution rule is a notational detail, not a conceptual contribution
