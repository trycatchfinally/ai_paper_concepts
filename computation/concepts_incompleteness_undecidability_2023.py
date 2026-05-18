"""
(2023) — "Gödel's Incompleteness Theorems and their Implications for Computing"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Gödel numbering — encoding formal statements as integers
# ---------------------------------------------------------------------------

# In Gödel's proof, every symbol, formula, and proof sequence is assigned a
# unique natural number. Here we use a simplified integer tag to represent
# a statement inside a formal system.

@dataclass
class Statement:
    godel_number: int          # unique encoding of the statement
    text: str                  # human-readable form
    is_axiom: bool = False


@dataclass
class FormalSystem:
    name: str
    axioms: list[Statement] = field(default_factory=list)
    theorems: list[Statement] = field(default_factory=list)

    def can_prove(self, s: Statement) -> bool:
        """Stub: returns True only for axioms and already-derived theorems.

        In a real system, provability requires chaining inference rules.
        Here we model only the structural point: provability is decidable
        *within* the system for the theorems it already holds, but the
        Gödel sentence lies outside that set.
        """
        return s in self.axioms or s in self.theorems

    def godel_sentence(self) -> Statement:
        """Construct a statement G_F that asserts its own unprovability in F.

        First incompleteness theorem: G_F is true (in the meta-theory) but
        cannot be proven in F, assuming F is consistent.
        """
        # The Gödel number of G_F is derived from the system's name to make
        # it system-specific — every system has its own Gödel sentence.
        g_number = hash(self.name) & 0xFFFFFFFF
        return Statement(
            godel_number=g_number,
            text=f"G_{self.name}: 'This statement is not provable in {self.name}'",
            is_axiom=False,
        )

    def extend(self, extra_axiom: Statement) -> "FormalSystem":
        """Build a strictly stronger system F' by adding G_F as a new axiom.

        The first incompleteness theorem still applies to F': F' is also
        incomplete; it merely has a *different* Gödel sentence G_F'.
        """
        new_axioms = self.axioms + [extra_axiom]
        return FormalSystem(name=f"{self.name}'", axioms=new_axioms)


# ---------------------------------------------------------------------------
# First incompleteness theorem — illustrated structurally
# ---------------------------------------------------------------------------

def test_example_first_incompleteness() -> None:
    peano = FormalSystem(
        name="PeanoArithmetic",
        axioms=[
            Statement(1, "0 is a natural number", is_axiom=True),
            Statement(2, "successor(n) is a natural number", is_axiom=True),
        ],
    )

    G = peano.godel_sentence()

    # G is not provable in peano (consistent system cannot prove G)
    assert not peano.can_prove(G)

    # We can extend peano by adding G as a new axiom ...
    peano_prime = peano.extend(G)
    # ... but peano_prime has its own Gödel sentence, so it is still incomplete
    G_prime = peano_prime.godel_sentence()
    assert not peano_prime.can_prove(G_prime)


# ---------------------------------------------------------------------------
# Second incompleteness theorem — a system cannot prove its own consistency
# ---------------------------------------------------------------------------

@dataclass
class ConsistencyProof:
    """A purported proof that a system is consistent, written inside that system."""
    system: FormalSystem
    proof_found: bool

    def is_valid(self) -> bool:
        """Second theorem: if this returns True, the system must be inconsistent."""
        # A consistent formal system cannot produce a valid internal consistency proof.
        # If proof_found is True in a consistent system, we have a contradiction.
        return self.proof_found and not self._system_is_consistent()

    def _system_is_consistent(self) -> bool:
        # Placeholder — actual consistency is a meta-level property.
        return True  # assume the system we are studying is consistent


def test_example_second_incompleteness() -> None:
    peano = FormalSystem("PeanoArithmetic")
    # Peano arithmetic cannot prove "Peano arithmetic is consistent"
    internal_proof = ConsistencyProof(system=peano, proof_found=False)
    # A consistent system will always set proof_found=False here
    assert not internal_proof.is_valid()


# ---------------------------------------------------------------------------
# Halting problem — undecidability in computing (application of the theorems)
# ---------------------------------------------------------------------------

# The halting problem is undecidable: no algorithm can decide for all
# (program, input) pairs whether the program terminates.  The argument
# uses a diagonalization identical in spirit to Gödel's proof.

def halts(program: str, input_data: str) -> bool:
    """Hypothetical oracle that decides the halting problem.

    Such an oracle cannot exist — this stub represents the impossible object
    whose existence leads to contradiction via diagonalization.
    """
    raise NotImplementedError("Halting oracle does not exist")


def _diagonalize(program: str) -> None:
    """Expose the contradiction: feed a program to itself.

    If halts(program, program) is True  → loop forever (contradict oracle).
    If halts(program, program) is False → terminate    (contradict oracle).
    Either way the oracle gives the wrong answer, so it cannot exist.
    """
    try:
        result = halts(program, program)
    except NotImplementedError:
        return  # expected in our stub — the oracle is impossible
    if result:
        while True:      # loop forever if oracle says "halts"
            pass
    # else: return immediately (terminate if oracle says "loops")


# ---------------------------------------------------------------------------
# Lucas argument vs. Norvig-Russell counter-argument
# ---------------------------------------------------------------------------

# Lucas (1961): humans can know G_F is true but a machine running system F cannot.
# Norvig-Russell: a machine can switch to a stronger system F' and prove G_F there.
# This models the dialectic at the level of system-switching.

def lucas_argument(system: FormalSystem) -> Optional[Statement]:
    """Return the Gödel sentence the machine cannot prove but a human 'can see' is true."""
    return system.godel_sentence()


def norvig_russell_response(
    system: FormalSystem,
    human_insight: Statement,
) -> FormalSystem:
    """Machine escapes by extending F with human_insight as a new axiom."""
    return system.extend(human_insight)


def test_example_lucas_dialectic() -> None:
    F = FormalSystem("F", axioms=[Statement(1, "basic arithmetic", is_axiom=True)])
    G_F = lucas_argument(F)
    assert G_F is not None
    assert not F.can_prove(G_F)

    # Machine switches to F' where G_F is an axiom
    F_prime = norvig_russell_response(F, G_F)
    assert F_prime.can_prove(G_F)
    # But F' has its own Gödel sentence the machine still cannot prove
    G_F_prime = lucas_argument(F_prime)
    assert G_F_prime is not None
    assert not F_prime.can_prove(G_F_prime)


# uncovered: cryptographic undecidability — the paper mentions encryption hardness
#            but provides no formal argument; a concepts model would add no insight
# uncovered: proof theory / computational complexity theory — named as downstream
#            fields but not elaborated; outside paper's scope
# uncovered: full Gödel numbering arithmetic — the paper describes the idea but
#            encoding all syntactic objects requires substantial machinery not central here
