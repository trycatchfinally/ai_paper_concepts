"""
Manfred Kerber, Christoph Lange, Colin Rowat (2016) — "An Introduction to Mechanized Reasoning"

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


# ── Logic Taxonomy ────────────────────────────────────────────────────────────

class LogicType(Enum):
    """
    Hierarchy of classical logics used in mechanized reasoning (§2, Table 1).
    Ordered by expressiveness; decidability decreases as expressiveness increases.
    """
    PROPOSITIONAL = auto()   # Boolean logic; sound, complete, decidable
    FIRST_ORDER   = auto()   # FOL; sound, complete (Gödel), semi-decidable calculi
    HIGHER_ORDER  = auto()   # HOL; expressive; incomplete (Gödel incompleteness), undecidable


class Decidability(Enum):
    DECIDABLE     = auto()   # procedure always terminates with yes/no
    SEMI_DECIDABLE = auto()  # terminates when formula follows; may not terminate otherwise
    UNDECIDABLE   = auto()   # no general procedure exists


@dataclass
class Logic:
    """
    A logic is a syntax + semantics + calculus triple (§2.1, deductive reasoning subsection).
    paper: 'A logic comprises a syntax defining well-formed formulae, a semantics
    assigning meaning to formulae, and a calculus for deriving theorems from premises.'
    """
    logic_type:   LogicType
    decidability: Decidability
    sound:        bool = True    # paper: calculus is sound if Γ⊢φ ⇒ Γ⊨φ
    complete:     bool = True    # paper: calculus is complete if Γ⊨φ ⇒ Γ⊢φ


# ── Calculus Properties ───────────────────────────────────────────────────────

@dataclass
class Calculus:
    """
    A set of inference rules defining what can be derived from premises (§2.1).
    paper: soundness = only true things derivable; completeness = all true things derivable.
    """
    name:         str
    sound:        bool
    complete:     bool
    decidable:    bool

    def can_verify_proof(self) -> bool:
        """Any sound calculus can mechanically check a given proof."""
        return self.sound

    def can_find_proof(self) -> bool:
        """
        Completeness + decidability ⇒ proof search terminates.
        Semi-decidability suffices for finding proofs when they exist.
        """
        return self.complete   # may not terminate for non-theorems if only semi-decidable


PROPOSITIONAL_CALCULUS = Calculus("propositional", sound=True, complete=True, decidable=True)
FOL_CALCULUS           = Calculus("first-order",   sound=True, complete=True, decidable=False)
HOL_CALCULUS           = Calculus("higher-order",  sound=True, complete=False, decidable=False)


# ── Reasoner Types ────────────────────────────────────────────────────────────

class ReasonerType(Enum):
    """
    Mechanized reasoners classified by autonomy (§2.1, ITP/ATP paragraph).
    paper: 'the distinction between ITP and ATP has decreased'.
    """
    ITP = auto()   # Interactive Theorem Prover — human steers proof search
    ATP = auto()   # Automated Theorem Prover — discovers proofs with minimal guidance
    SAT = auto()   # SAT solver — decides propositional satisfiability
    CSP = auto()   # Constraint Satisfaction Problem solver


@dataclass
class MechanizedReasoner:
    """
    A mechanized reasoner implements a logic and calculus (§2, overview).
    paper: 'mechanized reasoning operates as chess computers do' — search + heuristics.
    """
    name:          str
    reasoner_type: ReasonerType
    logic:         Logic
    uses_heuristics: bool = True   # paper: heuristics avoid unprofitable proof paths

    def can_push_button(self) -> bool:
        """
        'Push-button technology' (§2.1, propositional logic paragraph):
        decidable logic ⇒ solver works without specialist knowledge.
        """
        return self.logic.decidability == Decidability.DECIDABLE


# ── Proof Concepts ────────────────────────────────────────────────────────────

@dataclass
class Formula:
    """A well-formed formula in some logic (§2.1)."""
    text: str
    logic: LogicType

@dataclass
class FormalProof:
    """
    A sequence of formulae where each step follows from premises by calculus rules (§2.1).
    paper: 'A proof that applies such rules, without appeals to intuition ... is called
    a formal proof.'
    """
    premises:   list[Formula]
    steps:      list[Formula]   # each step is an axiom, premise, or follows by modus ponens etc.
    conclusion: Formula

    def is_valid_step(self, step: Formula, prior: list[Formula]) -> bool:
        """Check that a step follows from prior formulae by some calculus rule."""
        ...   # pseudocode: apply modus ponens, universal instantiation, etc.
        return True   # stub


# ── Semantic / Syntactic Consequence ─────────────────────────────────────────

@dataclass
class ConsequenceRelation:
    """
    Two distinct relations between a premise set Γ and formula φ (§2.1).
    paper: '⊨ is semantic consequence (follows from); ⊢ is syntactic derivability (can be derived).'
    """
    premises:   list[Formula]
    formula:    Formula

    def semantic_consequence(self) -> bool:
        """
        Γ ⊨ φ: true in every model that satisfies Γ.
        Checking semantic consequence for FOL/HOL is undecidable; propositional is PSPACE.
        """
        ...   # pseudocode: model-theoretic evaluation
        return False   # stub

    def syntactic_derivable(self) -> bool:
        """Γ ⊢ φ: derivable by finite application of calculus rules."""
        ...   # pseudocode: proof search
        return False   # stub


# ── SAT and CSP ──────────────────────────────────────────────────────────────

@dataclass
class SATInstance:
    """
    Boolean satisfiability problem (§2.1, decidable logic paragraph).
    paper: 'clauses of Boolean variables typically expressed in conjunctive normal form'.
    NP-hard in general; modern solvers handle typical instances very quickly.
    """
    variables: list[str]
    clauses:   list[list[int]]   # CNF: list of disjunctions; literal i = var[i], -i = neg(var[i])

    def num_variables(self) -> int:
        return len(self.variables)

    def satisfying_assignment(self) -> Optional[dict[str, bool]]:
        """Full DPLL/CDCL not implemented. Returns None (stub)."""
        ...
        return None


@dataclass
class CSPInstance:
    """
    Constraint Satisfaction Problem (§2.1, CSP paragraph).
    paper: 'CSPs are triples ⟨V, D, C⟩ — variables, domain, constraint set'.
    """
    variables:   list[str]
    domain:      dict[str, list[object]]   # variable → allowed values
    constraints: list[str]                 # human-readable constraint descriptions


# ── Model Checking ────────────────────────────────────────────────────────────

@dataclass
class FiniteAutomaton:
    """
    Finite automaton used in model checking (§2.1, model checking paragraph).
    paper: 'models are typically expressed as finite automata'; state space must be finite.
    """
    states:       set[str]
    initial:      str
    transitions:  dict[tuple[str, str], str]   # (state, action) → next_state
    accepting:    set[str]

    def reachable_states(self) -> set[str]:
        """BFS over transitions; used to check reachability properties."""
        visited: set[str] = set()
        queue   = [self.initial]
        while queue:
            s = queue.pop()
            if s not in visited:
                visited.add(s)
                for (src, _), dst in self.transitions.items():
                    if src == s and dst not in visited:
                        queue.append(dst)
        return visited


# ── Vickrey's Theorem Example ─────────────────────────────────────────────────

@dataclass
class Bidder:
    """A bidder in a second-price auction (§3, Vickrey theorem example)."""
    name:      str
    valuation: float   # private value for the good

@dataclass
class SecondPriceAuction:
    """
    Vickrey's theorem setting (§3): bidder with highest bid wins; pays second-highest bid.
    paper: mechanized proof in Isabelle/HOL presented as the worked example.
    """
    bidders: list[Bidder]
    bids:    dict[str, float]   # bidder name → submitted bid

    def winner(self) -> Optional[str]:
        if not self.bids:
            return None
        return max(self.bids, key=lambda b: self.bids[b])

    def payment(self) -> float:
        """Winner pays second-highest bid (Vickrey rule)."""
        if len(self.bids) < 2:
            return 0.0
        sorted_bids = sorted(self.bids.values(), reverse=True)
        return sorted_bids[1]

    def is_weakly_dominant_strategy_to_bid_truthfully(self) -> bool:
        """
        Vickrey's theorem: truthful bidding (bid = valuation) weakly dominates
        all other strategies for every bidder.
        Full formal proof in §3; here we assert the theorem.
        """
        return True   # paper proves this in HOL; code assertion captures the claim


# ── Inductive vs. Deductive Reasoning ────────────────────────────────────────

class ReasoningMode(Enum):
    """
    Polya's distinction quoted in §2.2: 'demonstrative' vs. 'plausible' reasoning.
    paper: deductive is sound; inductive generalizes but is not sound.
    """
    DEDUCTIVE  = auto()   # demonstrative — reliable inference; sound
    INDUCTIVE  = auto()   # plausible — conjectures from cases; not sound


@dataclass
class InductiveReasoner:
    """
    Inductive reasoning systems learn patterns from examples (§2.2).
    paper: ILP and machine learning are the main examples.
    Conjectures must be subsequently tested (unsound but generative).
    """
    training_examples: list[tuple[object, bool]]   # (input, label)
    conjectures:       list[str] = field(default_factory=list)

    def conjecture_from_cases(self) -> str:
        """Generate a conjecture from training examples; may be wrong."""
        ...
        return "hypothesized universal rule"   # stub


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_logic_hierarchy() -> None:
    # Propositional logic is decidable; FOL is semi-decidable; HOL is undecidable.
    prop = Logic(LogicType.PROPOSITIONAL, Decidability.DECIDABLE)
    fol  = Logic(LogicType.FIRST_ORDER,  Decidability.SEMI_DECIDABLE)
    hol  = Logic(LogicType.HIGHER_ORDER, Decidability.UNDECIDABLE, complete=False)
    assert prop.decidability == Decidability.DECIDABLE
    assert not hol.complete

def test_example_push_button_technology() -> None:
    # SAT solver uses decidable propositional logic → push-button.
    sat_logic = Logic(LogicType.PROPOSITIONAL, Decidability.DECIDABLE)
    sat = MechanizedReasoner("minisat", ReasonerType.SAT, sat_logic)
    assert sat.can_push_button()
    # ITP with HOL is not push-button.
    hol_logic = Logic(LogicType.HIGHER_ORDER, Decidability.UNDECIDABLE, complete=False)
    itp = MechanizedReasoner("Isabelle/HOL", ReasonerType.ITP, hol_logic)
    assert not itp.can_push_button()

def test_example_vickrey_theorem() -> None:
    # Second-price auction: highest bidder wins, pays second price.
    bidders = [Bidder("alice", 10.0), Bidder("bob", 7.0), Bidder("carol", 5.0)]
    auction = SecondPriceAuction(
        bidders=bidders,
        bids={"alice": 10.0, "bob": 7.0, "carol": 5.0},
    )
    assert auction.winner() == "alice"
    assert auction.payment() == 7.0
    assert auction.is_weakly_dominant_strategy_to_bid_truthfully()

def test_example_finite_automaton_reachability() -> None:
    # Simple two-state automaton; both states reachable.
    fa = FiniteAutomaton(
        states={"s0", "s1"},
        initial="s0",
        transitions={("s0", "a"): "s1", ("s1", "b"): "s0"},
        accepting={"s1"},
    )
    reachable = fa.reachable_states()
    assert "s0" in reachable and "s1" in reachable

def test_example_sat_instance_structure() -> None:
    # (¬p ∨ q) ∧ (p ∨ ¬q) — logically equivalent to p ≡ q (§2.1, eq. log-equiv).
    sat = SATInstance(
        variables=["p", "q"],
        clauses=[[-1, 2], [1, -2]],   # using 1-indexed; negative = negated
    )
    assert sat.num_variables() == 2

def test_example_reasoning_modes() -> None:
    # Deductive and inductive are distinct reasoning modes.
    modes = list(ReasoningMode)
    assert len(modes) == 2


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Arrow's impossibility theorem — social choice example mentioned; separate proof
# uncovered: Description logics and semantic web — OWL/ontologies; specialized subfield
# uncovered: Full Isabelle/HOL proof of Vickrey (§3) — requires Isabelle syntax/tactics
# uncovered: Program verification (CompCert, financial transactions) — domain-specific examples
# uncovered: Linear temporal logic (LTL) / situation calculus — modal logic extensions; brief mention only
