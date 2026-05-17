"""
Bellomarini, Gottlob, Pieris (2018) — "The Vadalog System: Datalog-based Reasoning for Knowledge Graphs"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── Motivation: Datalog + Existential Quantification ─────────────────────────
# §1 Introduction: Standard Datalog cannot express ontological reasoning because
# rule heads have no existential quantification — all variables in the head must
# appear in the body. Knowledge graph (KG) reasoning often requires inventing new
# entities: "every company has some key person."
#
# Adding ∃ to rule heads makes Datalog more expressive but raises undecidability.
# Datalog± (the "±" family) studies syntactic restrictions that restore decidability
# while retaining useful expressiveness. The Vadalog language uses Warded Datalog±
# as its core — the only known fragment satisfying all three requirements:
#   (1) Full recursion (subsumes Datalog)
#   (2) Ontological reasoning (subsumes OWL 2 QL)
#   (3) PTIME data complexity (tractable)

class DatalogPlusMinus(str, Enum):
    LINEAR             = "Linear Datalog±"              # body = single atom; underpowered
    GUARDED            = "Guarded Datalog±"             # all ∀-vars in one body atom; EXPTIME
    STICKY             = "Sticky Datalog±"              # marking-based; NL/PTIME
    WEAKLY_STICKY      = "Weakly Sticky Datalog±"       # looser marking; NL/PTIME
    WEAKLY_FG          = "Weakly Frontier Guarded Datalog±"   # EXPTIME
    WARDED             = "Warded Datalog±"              # Vadalog core; PTIME; meets all 3 goals


# ── Three requirements for KG reasoning (§1) ─────────────────────────────────

@dataclass(frozen=True)
class KGRequirement:
    """
    §1: One of the three criteria that characterize a good KG reasoning language.
    satisfied_by_warded: True if Warded Datalog± meets this requirement.
    """
    name:                 str
    description:          str
    satisfied_by_warded:  bool


KG_REQUIREMENTS: list[KGRequirement] = [
    KGRequirement(
        name="Recursion over KGs",
        description="Express full recursion and joins; navigate graph structures",
        satisfied_by_warded=True,
    ),
    KGRequirement(
        name="Ontological Reasoning",
        description="Express SPARQL under OWL 2 QL entailment; support existential quantification",
        satisfied_by_warded=True,
    ),
    KGRequirement(
        name="Low Complexity",
        description="PTIME data complexity; tractable on large databases",
        satisfied_by_warded=True,
    ),
]


# ── Existential rules (tuple-generating dependencies) ────────────────────────
# §2.1 Core Language: An existential rule (or TGD) has the form:
#   ∀x̄∀ȳ ( φ(x̄, ȳ) → ∃z̄ ψ(x̄, z̄) )
# Written concisely as: φ(x̄, ȳ) → ∃z̄ ψ(x̄, z̄)
# where φ (body) and ψ (head) are conjunctions of atoms.
# ȳ = frontier variables (appear in both body and head).
# z̄ = existentially quantified variables (appear only in head).

@dataclass
class ExistentialRule:
    """
    §2.1: A Datalog± existential rule.
    body_atoms: φ(x̄, ȳ) — conjunction; may reference EDB and IDB predicates.
    head_atoms: ψ(x̄, z̄) — conjunction; may introduce fresh nulls for z̄.
    frontier_vars: x̄ — shared between body and head; ground in chase.
    existential_vars: z̄ — appear only in head; satisfied by labelled nulls.
    """
    body_atoms:       list[str]   # textual representation of body atoms
    head_atoms:       list[str]   # textual representation of head atoms; ∃ vars shown with hat
    frontier_vars:    list[str]   # universally quantified, passed from body to head
    existential_vars: list[str]   # existentially quantified in head; introduced as nulls

    @property
    def is_linear(self) -> bool:
        """A linear rule has exactly one body atom."""
        return len(self.body_atoms) == 1


# ── Labelled nulls and the chase ─────────────────────────────────────────────
# §2.1: The *chase procedure* applies rules to a database D, adding new facts.
# When an existential variable must be satisfied, a fresh *labelled null* (ν₁, ν₂, ...)
# is introduced — a placeholder representing an unknown but existing constant.
# The chase continues until all rules are satisfied (chase result = Σ(D)).
# In general, Σ(D) may be infinite; correctness requires finding a universal solution.

@dataclass(frozen=True)
class LabelledNull:
    """
    §2.1: A null introduced by the chase to satisfy an existential variable.
    Represents an anonymous individual whose identity is unknown but is assumed to exist.
    Hats (^) in the paper denote positions that may bind to labelled nulls.
    """
    name: str   # e.g., "ν1", "ν2" — unique per chase step


@dataclass
class ChaseFact:
    """
    §2.1: A fact added to the database during the chase.
    terms may be ground constants (from EDB) or labelled nulls (from existential rules).
    """
    predicate: str
    terms:     list[str]   # constants or null names (e.g. "ν1")

    @property
    def contains_null(self) -> bool:
        """True if any term is a labelled null (assumed convention: starts with 'ν')."""
        return any(t.startswith("ν") for t in self.terms)


# ── Affected and non-affected positions ──────────────────────────────────────
# §2.1 Wardedness: A position p[i] is *affected* if it can bind to a labelled null
# during the chase. Affected positions are the source of undecidability risk.
#
# Inductive definition:
#   Base: a position is affected if it holds an existentially quantified variable in some rule.
#   Step: a position π is affected if some rule has a body variable v that appears only
#         in affected positions in the body, and v appears in position π in the head.
#
# Non-affected positions: bound only to ground constants throughout the chase.
# The hat symbol (^) in rule notation marks affected positions.

@dataclass(frozen=True)
class PositionClassification:
    """
    §2.1: Classification of a predicate position relative to null propagation.
    """
    predicate:   str
    position:    int   # 1-indexed
    is_affected: bool  # can bind to labelled nulls; marked with ^ in the paper

    @property
    def is_nonaffected(self) -> bool:
        return not self.is_affected


# ── Variable classification in a rule ────────────────────────────────────────
# §2.1: For a given rule ρ, body variables are classified as:
#   harmless: at least one body occurrence is in a non-affected position
#   harmful:  all body occurrences are in affected positions
#   dangerous: harmful AND appears in the head (propagates nulls to new facts)

class VariableRole(str, Enum):
    HARMLESS   = "harmless"    # ≥1 body occurrence in non-affected position
    HARMFUL    = "harmful"     # all body occurrences in affected positions
    DANGEROUS  = "dangerous"   # harmful + appears in rule head (propagates nulls)


# ── The ward concept ──────────────────────────────────────────────────────────
# §2.1 Wardedness: A *ward* is a single body atom that:
#   1. Contains ALL dangerous variables of the rule.
#   2. Shares with other body atoms ONLY harmless variables.
# Condition (2) ensures the dangerous variables do not "leak" into harmful joins.
#
# Warded Datalog± requires every rule to either have no dangerous variables
# OR have a ward satisfying (1) and (2).

@dataclass
class Ward:
    """
    §2.1: The ward of a rule — a distinguished body atom that "contains" the danger.
    All dangerous variables appear here; other atoms share only harmless variables with it.
    The ward is denoted by overlining in the paper's notation.
    """
    atom:              str         # textual representation of the ward atom
    dangerous_vars:    list[str]   # dangerous variables within this atom
    harmless_shared:   list[str]   # variables shared with other body atoms; all harmless


@dataclass
class WardednessCheck:
    """
    §2.1: Records whether a set of rules is warded.
    """
    rules_checked:  int
    all_warded:     bool    # True if every rule is warded (or has no dangerous vars)
    violation_rule: Optional[str] = None   # first rule that fails wardedness, if any


# ── Warded forest ─────────────────────────────────────────────────────────────
# §3 Termination and Recursion Control: The chase graph of a warded program
# forms a *warded forest* — a forest of trees where:
#   - solid edges = linear rule applications (one body fact → one head fact)
#   - dash-dotted edges = non-linear warded rule applications (join, one fact is ward)
#   - gray rectangles = subtrees generated by non-linear rules where no ward binding occurs
#
# Key theorem: In the warded forest, if two facts a and b are isomorphic (same
# predicate, same constants in same positions, bijection on nulls), then subtree(a)
# is isomorphic to subtree(b). This periodicity allows termination detection.

@dataclass
class WardedForestNode:
    """
    §3: One node in the warded forest (chase graph).
    Each node is a derived fact; edges encode the rule application that produced it.
    """
    fact:       ChaseFact
    parent:     Optional["WardedForestNode"] = None
    rule_used:  Optional[str] = None   # which rule fired to produce this fact
    edge_type:  str = "linear"         # "linear" or "warded_nonlinear"

    def is_isomorphic_to(self, other: "WardedForestNode") -> bool:
        """
        §3 Theorem 1: Two facts are isomorphic if they have the same predicate,
        same constants in corresponding positions, and a bijection on labelled nulls.
        """
        if self.fact.predicate != other.fact.predicate:
            return False
        if len(self.fact.terms) != len(other.fact.terms):
            return False
        null_map: dict[str, str] = {}
        for t1, t2 in zip(self.fact.terms, other.fact.terms):
            is_null1 = t1.startswith("ν")
            is_null2 = t2.startswith("ν")
            if is_null1 != is_null2:
                return False   # one is null, other is ground → not isomorphic
            if is_null1:
                if t1 in null_map:
                    if null_map[t1] != t2:
                        return False
                else:
                    null_map[t1] = t2
            else:
                if t1 != t2:
                    return False   # ground constants must match exactly
        return True


# ── Guide structures for termination ─────────────────────────────────────────
# §3: Three guide structures control termination in the Vadalog implementation.
# They exploit the periodic structure of the warded forest.

class GuideStructure(str, Enum):
    LINEAR_FOREST        = "linear_forest"        # captures periodicity of linear rules
    WARDED_FOREST        = "warded_forest"         # full structure; termination core
    LIFTED_LINEAR_FOREST = "lifted_linear_forest"  # abstraction for compact representation


# ── Modeling features: negation, egds, aggregation ────────────────────────────
# §2.1 Modeling Features: Vadalog extends Warded Datalog± with practical additions.
#
# Negative constraints: ∀x̄(φ(x̄) → ⊥)
#   Fired when φ holds; represents disjointness or non-membership.
#   Example: Own(x̂, x, ŵ) → ⊥  (no self-ownership)
#
# Equality-generating dependencies (egds): ∀x̄(φ(x̄) → x_i = x_j)
#   Forces two variables to unify; used for uniqueness constraints.
#   Combined with Dom(*) to avoid checking against null values.
#
# Monotonic aggregation (msum): aggregate sum usable in rule bodies.
#   Example: msum(w, 〈y〉) = sum of all w where Control(x,y) holds.
#   Must be monotonic (result grows as more facts are added) to preserve chase semantics.

@dataclass(frozen=True)
class ModelingFeature:
    """
    §2.1: An extension to the Warded Datalog± core that preserves tractability.
    """
    name:             str
    syntax_sketch:    str   # paper notation
    purpose:          str


NEGATIVE_CONSTRAINT = ModelingFeature(
    name="Negative constraint",
    syntax_sketch="φ(x̄) → ⊥",
    purpose="disjointness or non-membership; fires exception when body holds",
)

EGD_CONSTRAINT = ModelingFeature(
    name="Equality-generating dependency (egd)",
    syntax_sketch="φ(x̄) → x_i = x_j",
    purpose="uniqueness or functional dependency; unifies two terms",
)

MSUM_AGGREGATION = ModelingFeature(
    name="Monotonic sum aggregation",
    syntax_sketch="msum(w, 〈y〉)",
    purpose="sum over a group while new facts accumulate; preserves chase monotonicity",
)


# ── Active constant domain (ACDom) ────────────────────────────────────────────
# §2.1: ACDom(c) holds for every constant c appearing in any EDB fact.
# Dom(*) = cross-product of ACDom over all body variables.
# Restricts body bindings to ground EDB constants → prevents egds from unifying
# null values (which could cause unsoundness). Preserves decidability.

@dataclass(frozen=True)
class ACDomRestriction:
    """
    §2.1: The active constant domain mechanism for egd safety.
    Ensures egd constraints are only checked against ground (EDB) values.
    """
    definition: str = "ACDom(c) holds iff c appears in some EDB fact R(x̄) with R ≠ ACDom"
    dom_star:   str = "Dom(*) = ∀-product of ACDom over each body variable"
    purpose:    str = "restrict egd application to ground values; avoid null unification"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_three_requirements_all_met() -> None:
    # §1: Warded Datalog± is the only Datalog± language meeting all three KG requirements.
    assert all(req.satisfied_by_warded for req in KG_REQUIREMENTS)
    assert len(KG_REQUIREMENTS) == 3


def test_example_labelled_null_detection() -> None:
    # §2.1: ChaseFact with a null is detected; ground fact is not null.
    ground_fact = ChaseFact(predicate="Company", terms=["HSBC"])
    null_fact   = ChaseFact(predicate="KeyPerson", terms=["ν1", "HSBC"])
    assert not ground_fact.contains_null
    assert null_fact.contains_null


def test_example_linear_rule_detection() -> None:
    # §2.1: A linear rule has exactly one body atom.
    linear = ExistentialRule(
        body_atoms=["P(x)"],
        head_atoms=["∃z Q(ẑ, x)"],
        frontier_vars=["x"],
        existential_vars=["z"],
    )
    nonlinear = ExistentialRule(
        body_atoms=["Q(x̂, y)", "P(y)"],
        head_atoms=["T(x̂)"],
        frontier_vars=["x", "y"],
        existential_vars=[],
    )
    assert linear.is_linear
    assert not nonlinear.is_linear


def test_example_isomorphic_chase_facts() -> None:
    # §3 Theorem 1: Two facts are isomorphic if constants match and nulls biject.
    f1 = WardedForestNode(ChaseFact("PSC", ["HSBC", "ν1"]))
    f2 = WardedForestNode(ChaseFact("PSC", ["HSBC", "ν2"]))
    f3 = WardedForestNode(ChaseFact("PSC", ["HSB",  "ν1"]))
    assert f1.is_isomorphic_to(f2)    # same structure; nulls biject
    assert not f1.is_isomorphic_to(f3)   # different ground constant


def test_example_warded_forest_guide_structures() -> None:
    # §3: Three guide structures are defined; warded_forest is the core.
    structures = list(GuideStructure)
    assert GuideStructure.WARDED_FOREST in structures
    assert GuideStructure.LINEAR_FOREST in structures
    assert GuideStructure.LIFTED_LINEAR_FOREST in structures


def test_example_msum_is_monotonic_feature() -> None:
    # §2.1: msum is a monotonic aggregate — result only grows as facts accumulate.
    assert "monoton" in MSUM_AGGREGATION.purpose.lower()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: alternating Turing machine proof for Warded Datalog± PTIME — the
#            original decidability proof (Gottlob et al.); impractical to implement
#            directly; the Vadalog contribution is a practical algorithm replacing this
# uncovered: §4 system architecture — relational pipeline, slot-machine joins, in-memory
#            index construction; engineering details beyond the logical core
# uncovered: §5 full Vadalog language extensions beyond the paper's Section 2 sketch —
#            TriQ-Lite, grounded negation, SPARQL compatibility layer
# uncovered: §6 experimental evaluation — benchmark results on synthetic and real-world
#            scenarios (financial, healthcare); performance numbers not reproduced
# uncovered: harmful join (§2.1 Example 5, rule 4) — joining on harmful variables
#            without a ward is allowed in Warded Datalog± under specific conditions;
#            the formal condition is subtle and omitted here
# uncovered: Datalog± family landscape beyond §2.1 sketch — Linear, Guarded, Sticky,
#            Weakly Sticky, Weakly Frontier Guarded; each has its own decidability proof
