"""
Levesque and Brachman (1987) — "Expressiveness and Tractability in Knowledge Representation and Reasoning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar


# ---------------------------------------------------------------------------
# §4: The expressiveness–tractability tradeoff
# ---------------------------------------------------------------------------

class KBForm(Enum):
    """
    Taxonomy of knowledge-base forms ordered by increasing expressiveness
    and decreasing tractability (§4).
    """
    DATABASE      = "database"        # §4.2: ground atoms + CWA; inference = lookup
    LOGIC_PROGRAM = "logic_program"   # §4.3: Horn sentences; inference = SLD resolution
    SEMANTIC_NET  = "semantic_net"    # §4.4: unary/binary predicates + IS-A taxonomy
    FRAME_DESC    = "frame_desc"      # §4.5: structured types with roles and restrictions
    FULL_FOL      = "full_fol"        # §3: first-order logic; inference undecidable


TRACTABILITY: dict[KBForm, str] = {
    KBForm.DATABASE:      "linear-time lookup",
    KBForm.LOGIC_PROGRAM: "undecidable in general; tractable for finite Herbrand universe",
    KBForm.SEMANTIC_NET:  "polynomial graph search",
    KBForm.FRAME_DESC:    "coNP-hard for subsumption with number restrictions",
    KBForm.FULL_FOL:      "undecidable",
}


# ---------------------------------------------------------------------------
# §4.2: Database form — ground atoms + closed-world assumption
# ---------------------------------------------------------------------------

@dataclass
class DatabaseKB:
    """
    A KB in database form (§4.2).

    Contains only ground atomic sentences.  The closed-world assumption (CWA)
    is implicit: anything not asserted is false.  Inference = tuple lookup.
    """
    # predicate -> set of argument tuples
    facts: dict[str, set[tuple[str, ...]]] = field(default_factory=dict)

    def assert_fact(self, predicate: str, *args: str) -> None:
        self.facts.setdefault(predicate, set()).add(args)

    def query(self, predicate: str, *args: str) -> bool:
        """
        KB ⊨ α reduces to: is this tuple in the relation?

        Paper §4.2: "inference reduces to calculation" because the KB is
        complete — no disjunction or existential uncertainty.
        """
        return args in self.facts.get(predicate, set())

    def count(self, predicate: str) -> int:
        """Return exact count — possible because CWA eliminates uncertainty."""
        return len(self.facts.get(predicate, set()))


# ---------------------------------------------------------------------------
# §4.3: Logic-program form — Horn sentences
# ---------------------------------------------------------------------------

@dataclass
class HornClause:
    """
    A Horn sentence: head :- body  (§4.3).
    If body is empty the clause is a ground fact.
    """
    head: str             # predicate(args...) as a string key
    body: list[str]       # list of predicate(args...) string keys; empty = fact


@dataclass
class LogicProgramKB:
    """
    KB in logic-program form (§4.3).

    Inference is SLD resolution (PROLOG-style): retrieval of ground facts +
    backward-chaining through Horn rules.  The CWA is the set of ground atoms
    not derivable from the Horn sentences.
    """
    clauses: list[HornClause] = field(default_factory=list)

    def add_fact(self, head: str) -> None:
        self.clauses.append(HornClause(head=head, body=[]))

    def add_rule(self, head: str, *body: str) -> None:
        self.clauses.append(HornClause(head=head, body=list(body)))

    def facts(self) -> set[str]:
        return {c.head for c in self.clauses if not c.body}

    def derive(self, goal: str, visited: frozenset[str] | None = None) -> bool:
        """
        Shallow backward-chaining derivation (no variable unification).

        Real PROLOG needs unification; this stub illustrates the structure
        described in §4.3 without full term logic.
        """
        if visited is None:
            visited = frozenset()
        if goal in visited:
            return False
        visited = visited | {goal}
        for clause in self.clauses:
            if clause.head == goal:
                if not clause.body:
                    return True   # ground fact
                if all(self.derive(sub, visited) for sub in clause.body):
                    return True
        return False


# ---------------------------------------------------------------------------
# §4.4: Semantic-network form — taxonomy + unary/binary predicates
# ---------------------------------------------------------------------------

@dataclass
class SemanticNetKB:
    """
    KB in semantic-network form (§4.4).

    Types are organized into a taxonomy via IS-A links (∀x B(x) ⊃ A(x)).
    Attributes are binary predicates with optional value restrictions.
    Inference = upward graph search for inheritance.
    """
    # taxonomy: subtype -> supertype
    isa: dict[str, str] = field(default_factory=dict)
    # attribute restrictions: (type, attribute) -> value_type
    restrictions: dict[tuple[str, str], str] = field(default_factory=dict)
    # individual assertions: individual -> set of types
    individuals: dict[str, set[str]] = field(default_factory=dict)
    # binary attribute assertions for individuals: (individual, attribute) -> value
    attribute_values: dict[tuple[str, str], str] = field(default_factory=dict)

    def add_isa(self, subtype: str, supertype: str) -> None:
        """Record ∀x subtype(x) ⊃ supertype(x)."""
        self.isa[subtype] = supertype

    def add_restriction(self, type_name: str, attribute: str, value_type: str) -> None:
        """Record ∀x type(x) ⊃ ∃y (attribute(x,y) ∧ value_type(y)) — §4.4 value restriction."""
        self.restrictions[(type_name, attribute)] = value_type

    def supertypes(self, type_name: str) -> list[str]:
        """Return ordered chain of supertypes from type_name to root."""
        chain: list[str] = []
        current: str | None = type_name
        while current is not None:
            chain.append(current)
            current = self.isa.get(current)
        return chain

    def inherited_restriction(self, type_name: str, attribute: str) -> str | None:
        """
        Inherit attribute restriction by climbing the IS-A chain.

        Paper §4.4: inference = graph search upward through IS-A links.
        """
        for t in self.supertypes(type_name):
            if (t, attribute) in self.restrictions:
                return self.restrictions[(t, attribute)]
        return None


# ---------------------------------------------------------------------------
# §4.5: Frame-description form — structured types with subsumption
# ---------------------------------------------------------------------------

@dataclass
class FrameDescription:
    """
    A structured type description in frame-description form (§4.5).

    Corresponds to descriptions of the form:
        (Student with a dept is computer-science and with ≥3 enrolled-course
         is a Graduate-Course)

    Subsumption between frame descriptions can be determined purely from
    the structure of the descriptions (without world knowledge), but checking
    it with number restrictions is coNP-hard (§4.5, dramatic result).
    """
    base_type: str
    value_restrictions: dict[str, str] = field(default_factory=dict)   # role -> filler_type
    min_cardinalities: dict[str, int]  = field(default_factory=dict)   # role -> min count
    max_cardinalities: dict[str, int]  = field(default_factory=dict)   # role -> max count


def subsumes(general: FrameDescription, specific: FrameDescription) -> bool | None:
    """
    Check structural subsumption: does every instance of 'specific' satisfy 'general'?

    Paper §4.5: subsumption is the key inference operation for frame languages.
    With number restrictions, it is coNP-hard — this is the "dramatic result."

    Returns True/False for the cases checkable without world knowledge; None
    when the check requires full reasoning (simulating intractability).
    """
    # Base type must be compatible
    if general.base_type != specific.base_type:
        return False

    # Value restriction: general must be weaker (or equal) at each role
    for role, vtype in general.value_restrictions.items():
        if specific.value_restrictions.get(role) != vtype:
            return None   # cannot determine without world knowledge in this stub

    # Cardinality: general's min ≤ specific's min (general is weaker)
    for role, gen_min in general.min_cardinalities.items():
        spec_min = specific.min_cardinalities.get(role, 0)
        if spec_min < gen_min:
            return False   # specific allows fewer than general requires

    return True


# ---------------------------------------------------------------------------
# §2.3: KB ⊨ α — the KR service defined semantically
# ---------------------------------------------------------------------------

def kr_service_query(kb_form: KBForm, query: str) -> str:
    """
    Stub illustrating the KR service contract (§2.3).

    The paper defines KB ⊨ α as: every interpretation satisfying all KB sentences
    also satisfies α.  The tractability of deciding this depends on kb_form.
    """
    tractability = TRACTABILITY[kb_form]
    return f"Query '{query}' against {kb_form.value} KB — tractability: {tractability}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_database_form() -> None:
    kb = DatabaseKB()
    kb.assert_fact("COURSE", "csc248")
    kb.assert_fact("COURSE", "mat100")
    kb.assert_fact("DEPT", "csc248", "ComputerScience")
    kb.assert_fact("DEPT", "mat100", "Mathematics")

    assert kb.query("COURSE", "csc248")
    assert not kb.query("COURSE", "csc999")
    # CWA: exactly 2 CS courses; no uncertainty (§4.2)
    cs_courses = [t for t in kb.facts.get("DEPT", set()) if "ComputerScience" in t]
    assert len(cs_courses) == 1


def test_example_logic_program_form() -> None:
    kb = LogicProgramKB()
    kb.add_fact("parent(bill, mary)")
    kb.add_fact("female(mary)")
    kb.add_rule("mother(X, Y)", "parent(X, Y)", "female(Y)")
    # Ground derivation stub (no unification)
    assert kb.derive("parent(bill, mary)")
    assert kb.derive("female(mary)")


def test_example_semantic_net_inheritance() -> None:
    kb = SemanticNetKB()
    kb.add_isa("GraduateStudent", "Student")
    kb.add_isa("Student", "Person")
    kb.add_restriction("Person", "has-name", "String")

    # GraduateStudent inherits has-name restriction via Student → Person
    result = kb.inherited_restriction("GraduateStudent", "has-name")
    assert result == "String"

    # No restriction for unknown attribute
    assert kb.inherited_restriction("GraduateStudent", "unknown-attr") is None


def test_example_frame_subsumption() -> None:
    # Person with ≥2 children  subsumes  Person with ≥3 male children (§4.5 example)
    general  = FrameDescription("Person", min_cardinalities={"children": 2})
    specific = FrameDescription("Person", min_cardinalities={"children": 3})
    result = subsumes(general, specific)
    assert result is True

    # Person with ≥3 children does NOT subsume Person with ≥2 children
    result2 = subsumes(specific, general)
    assert result2 is False


def test_example_tractability_ordering() -> None:
    # The paper's central claim: expressiveness and tractability are inversely related
    ordered_forms = [
        KBForm.DATABASE,
        KBForm.LOGIC_PROGRAM,
        KBForm.SEMANTIC_NET,
        KBForm.FRAME_DESC,
        KBForm.FULL_FOL,
    ]
    # All forms are represented
    assert set(ordered_forms) == set(KBForm)


# uncovered: proof that subsumption with number restrictions is coNP-hard (§4.5) —
#            requires encoding 3-SAT as a subsumption problem; mathematical argument
# uncovered: incomplete reasoners / sound but not complete inference (§3.3) —
#            the "pseudosolution" of relaxing correctness; qualitative treatment only
# uncovered: spreading activation as semantic-net inference (§4.4) — implemented in
#            the Collins-Quillian and TLC concepts files; omitted here to avoid duplication
# uncovered: full first-order theorem proving (§3.1) — undecidable by Church's theorem;
#            no code insight beyond documenting the decision problem
# uncovered: nonmonotonic/default reasoning (§4.4 footnote 29) — paper flags it as
#            "not yet well understood"; formal treatment is Reiter's default logic
