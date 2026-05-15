"""
McCarthy (1980) — "Circumscription—A Form of Nonmonotonic Reasoning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, FrozenSet, Set

# ── Core Motivation ────────────────────────────────────────────────────────────
# The "qualification problem": representing conditions for successful action
# requires listing an unbounded set of qualifications. (§1)
# Circumscription conjectures that the only things satisfying a predicate P
# are those whose doing so follows from the axiom set A.

# ── Monotonicity of Classical Logic ───────────────────────────────────────────
# If A ⊢ q and A ⊆ B, then B ⊢ q.  (§2)
# This is why circumscription *cannot* be captured by adding sentences to A.

def is_monotonic_inference(
    axioms_a: FrozenSet[str],
    axioms_b: FrozenSet[str],
    theorem: str,
    entails: Callable[[FrozenSet[str], str], bool],
) -> bool:
    # Returns True if the inference system satisfies monotonicity.
    # paper: "if A ⊢ q and A ⊆ B then B ⊢ q"  (§2)
    if axioms_a <= axioms_b and entails(axioms_a, theorem):
        return entails(axioms_b, theorem)
    return True  # vacuously true when precondition fails

# ── Predicate Circumscription ─────────────────────────────────────────────────
# Given A(P), the circumscription of P in A is the second-order schema:
#   A(Φ) ∧ ∀x̄.(Φ(x̄) ⊃ P(x̄)) ⊃ ∀x̄.(P(x̄) ⊃ Φ(x̄))           (Definition, §4)
# Read: if Φ is a subset of P that still satisfies A, then P ⊆ Φ, i.e. P = Φ.
# Substituting a concrete predicate expression for Φ yields a usable sentence.

Predicate = Callable[[str], bool]   # paper: predicate symbol P(x̄)

def circumscription_schema_satisfied(
    a: Callable[[Predicate], bool],  # paper: sentence A — parameterised by P
    p: Predicate,                    # paper: predicate P being circumscribed
    phi: Predicate,                  # paper: predicate parameter Φ (substituted)
    domain: list[str],
) -> bool:
    # Checks whether a substitution Φ witnesses that P is minimal.
    # Left side: A(Φ) ∧ ∀x.(Φ(x) ⊃ P(x))
    # Conclusion: ∀x.(P(x) ⊃ Φ(x))
    phi_subset_of_p = all(p(x) for x in domain if phi(x))   # ∀x. Φ(x) ⊃ P(x)
    left_holds = a(phi) and phi_subset_of_p
    if not left_holds:
        return True   # implication vacuously satisfied
    p_subset_of_phi = all(phi(x) for x in domain if p(x))   # ∀x. P(x) ⊃ Φ(x)
    return p_subset_of_phi

# ── Blocks World Example ───────────────────────────────────────────────────────
# A = isblock(A) ∧ isblock(B) ∧ isblock(C)
# Circumscribing isblock yields: ∀x. isblock(x) ⊃ (x=A ∨ x=B ∨ x=C)  (§4, ex.1)
# This is the "closed world" inference for the blocks domain.

@dataclass
class BlocksWorld:
    known_blocks: Set[str] = field(default_factory=set)   # paper: isblock axioms

    def isblock(self, x: str) -> bool:
        return x in self.known_blocks

    def circumscribed_isblock(self, x: str) -> bool:
        # After circumscribing isblock: only the *known* blocks are blocks.
        # Adding isblock(D) to known_blocks would invalidate this — nonmonotonic.
        return x in self.known_blocks

# ── Nonmonotonic Character ────────────────────────────────────────────────────
# Adding isblock(D) to A prevents deriving that D is not a block.    (§4, ex.1)
# Circumscriptive inference A ⊢_P q is nonmonotonic.                  (§4)

def circumscriptive_inference_is_nonmonotonic() -> bool:
    world = BlocksWorld({"A", "B", "C"})
    only_abc_before = not world.circumscribed_isblock("D")  # True

    world.known_blocks.add("D")   # extend the axiom set
    only_abc_after = not world.circumscribed_isblock("D")   # False

    # A superset of axioms no longer entails "D is not a block"
    return only_abc_before and not only_abc_after           # demonstrates nonmonotonicity

# ── Domain Circumscription vs Predicate Circumscription ───────────────────────
# Domain circumscription (formerly "minimal inference"): conjectures that the
# *domain* contains only the objects whose existence follows from A.   (§2)
# The paper shows domain circumscription is subsumed by predicate circumscription.

def domain_circumscription(known_objects: Set[str], candidate: str) -> bool:
    # Conjectures candidate ∉ domain unless existence follows from A.
    # paper: "domain circumscription… can be subsumed under predicate circumscription"
    return candidate in known_objects

# ── Missionaries and Cannibals — Circumscription in Puzzles ───────────────────
# State: (missionaries, cannibals, boats) on starting bank.           (§3)
# Circumscription licenses the conjecture that no bridges, helicopters,
# or sea monsters exist beyond those the problem statement implies.

@dataclass
class RiverState:
    missionaries: int    # paper: triple (m, c, b)
    cannibals: int
    boats: int

    def is_safe(self) -> bool:
        # Cannibals must not outnumber missionaries on either bank.
        other_m = 3 - self.missionaries
        other_c = 3 - self.cannibals
        if self.missionaries > 0 and self.cannibals > self.missionaries:
            return False
        if other_m > 0 and other_c > other_m:
            return False
        return True

    def is_goal(self) -> bool:
        return self.missionaries == 0 and self.cannibals == 0 and self.boats == 0

# ── Joint Circumscription ─────────────────────────────────────────────────────
# Simultaneously circumscribing P and Q in A(P, Q):
#   A(Φ,Ψ) ∧ ∀x̄.(Φ⊃P) ∧ ∀ȳ.(Ψ⊃Q) ⊃ ∀x̄.(P⊃Φ) ∧ ∀ȳ.(Q⊃Ψ)        (§4)

def joint_circumscription_schema(
    a: Callable[[Predicate, Predicate], bool],
    p: Predicate,
    q: Predicate,
    phi: Predicate,
    psi: Predicate,
    domain_p: list[str],
    domain_q: list[str],
) -> bool:
    # Checks that (Φ,Ψ) witnesses simultaneous minimality of (P,Q).
    phi_subset_p = all(p(x) for x in domain_p if phi(x))
    psi_subset_q = all(q(y) for y in domain_q if psi(y))
    left = a(phi, psi) and phi_subset_p and psi_subset_q
    if not left:
        return True
    p_subset_phi = all(phi(x) for x in domain_p if p(x))
    q_subset_psi = all(psi(y) for y in domain_q if q(y))
    return p_subset_phi and q_subset_psi

# ── Circumscription vs Probabilistic Approaches ───────────────────────────────
# The paper argues that probabilities don't replace circumscription:
# we form the "normal interpretation" before assigning probabilities
# to exotic alternatives.  (§3)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_blocks_world_circumscription() -> None:
    # Illustrates §4 Example 1: isblock closed after circumscription.
    world = BlocksWorld({"A", "B", "C"})
    assert world.circumscribed_isblock("A")
    assert not world.circumscribed_isblock("D")

def test_example_nonmonotonic_extension() -> None:
    # Illustrates §4: adding isblock(D) invalidates the prior circumscription.
    assert circumscriptive_inference_is_nonmonotonic()

def test_example_missionaries_safe_state() -> None:
    # Illustrates §3: Amarel's state representation used to reason about the puzzle.
    s = RiverState(missionaries=3, cannibals=3, boats=1)
    assert s.is_safe()
    unsafe = RiverState(missionaries=1, cannibals=2, boats=0)
    assert not unsafe.is_safe()

def test_example_circumscription_schema() -> None:
    # Illustrates the formal schema from §4 Definition with a trivial substitution.
    known: Set[str] = {"A", "B", "C"}
    p: Predicate = lambda x: x in known
    phi: Predicate = lambda x: x in {"A", "B", "C"}   # Φ = exactly the known blocks
    a: Callable[[Predicate], bool] = lambda pred: pred("A") and pred("B") and pred("C")
    domain = ["A", "B", "C", "D"]
    assert circumscription_schema_satisfied(a, p, phi, domain)

def test_example_monotonicity_check() -> None:
    # Illustrates §2: classical inference is monotonic.
    theorems: dict[FrozenSet[str], set[str]] = {
        frozenset(["p"]): {"p", "p∨q"},
        frozenset(["p", "q"]): {"p", "q", "p∧q", "p∨q"},
    }
    def entails(axioms: FrozenSet[str], thm: str) -> bool:
        return thm in theorems.get(axioms, set())

    a = frozenset(["p"])
    b = frozenset(["p", "q"])
    assert a <= b
    assert is_monotonic_inference(a, b, "p", entails)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: second-order quantification over Φ — requires second-order logic; Python has no native representation
# uncovered: circumscriptive inference relation A ⊢_P q — full proof-theory machinery; not modelled
# uncovered: Example 2 (disjunction circumscription) — same schema as Example 1; adding it would be redundant
# uncovered: connection to THNOT / PLANNER — historical context, not a data structure or algorithm
# uncovered: fuzzy logic comparison — philosophical argument, not a computation
