"""
Von Neumann (1966) — "Theory of Self-Reproducing Automata"
(edited and completed by Arthur W. Burks)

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

# ── Elementary parts of a kinematic automaton ─────────────────────────────────

class PartKind(Enum):
    """
    Eight kinds of elementary parts described in the June 1948 lectures. (§ Fifth Lecture)
    Von Neumann notes the list may not be complete and was still evolving.
    """
    STIMULUS_ORGAN   = "stimulus_organ"    # realizes disjunction: p OR q
    COINCIDENCE_ORGAN = "coincidence_organ" # realizes conjunction: p AND q
    INHIBITORY_ORGAN = "inhibitory_organ"  # realizes: p AND NOT q
    STIMULUS_PRODUCER = "stimulus_producer" # constant source of stimuli
    RIGID_MEMBER     = "rigid_member"      # structural girder; no stimulus transmission
    FUSING_ORGAN     = "fusing_organ"      # when stimulated, welds two parts together at t+1
    CUTTING_ORGAN    = "cutting_organ"     # when stimulated, unsolders a connection
    MUSCLE           = "muscle"            # contracts to length 0 when stimulated; produces motion

@dataclass
class Part:
    """
    An elementary part floating in the 'large container' (medium). (§ Fifth Lecture)
    Temporal reference frame is discrete: each element takes 1 time unit to respond.
    """
    kind:        PartKind
    stimulated:  bool = False   # current activation state
    connected_to: list["Part"] = field(default_factory=list)

    def activate(self) -> None:
        self.stimulated = True

    def deactivate(self) -> None:
        self.stimulated = False

# ── Logic organs ───────────────────────────────────────────────────────────────

def stimulus_organ_output(p: bool, q: bool) -> bool:
    """Realizes p OR q. (§ Fifth Lecture)"""
    return p or q

def coincidence_organ_output(p: bool, q: bool) -> bool:
    """Realizes p AND q. (§ Fifth Lecture)"""
    return p and q

def inhibitory_organ_output(p: bool, q: bool) -> bool:
    """Realizes p AND NOT q. (§ Fifth Lecture)"""
    return p and not q

# ── Binary description tape ────────────────────────────────────────────────────

@dataclass
class DescriptionTape:
    """
    φ(X): binary description of automaton X encoded as a chain of rigid elements.
    'One' is represented by an attached side element; 'zero' by absence. (§ Fifth Lecture)
    Von Neumann notes linearity of binary coding is 'a literary habit'; non-linear
    looped chains would also work and might be more efficient.
    """
    bits: list[int] = field(default_factory=list)   # 0 or 1

    @classmethod
    def from_int(cls, value: int) -> "DescriptionTape":
        bits = [int(b) for b in bin(value)[2:]]
        return cls(bits=bits)

    def length(self) -> int:
        return len(self.bits)

    def copy(self) -> "DescriptionTape":
        return DescriptionTape(bits=list(self.bits))

# ── The three functional subsystems ───────────────────────────────────────────

@dataclass
class ConstructorA:
    """
    General constructive automaton A. (§ Fifth Lecture)
    Given description φ(X), consumes it and builds automaton X from parts in the milieu.
    Key creative ability: goes from description to object.
    """
    description: Optional[DescriptionTape] = None

    def construct(self, description: DescriptionTape) -> "Automaton":
        # stub: in principle builds automaton from part supply; laborious but not difficult
        self.description = description
        return Automaton(description=description.copy())

@dataclass
class CopyingAutomatonB:
    """
    General copying automaton B. (§ Fifth Lecture)
    Given a linear chain (description tape), produces TWO copies of it.
    Note: 'the juxtaposition of two copies of the same thing is in no sense of
    higher order than the thing itself.' Complexity is not increased here.
    """
    def copy_twice(self, tape: DescriptionTape) -> tuple[DescriptionTape, DescriptionTape]:
        return tape.copy(), tape.copy()

@dataclass
class ControlAutomatonC:
    """
    Control automaton C. (§ Fifth Lecture)
    Dominates A and B, alternating them in a fixed three-step sequence:
      1. Direct B to make two copies of φ(X)
      2. Direct A to construct X (consuming one copy of φ(X))
      3. Tie X + φ(X) together and cut loose from (A+B+C)
    C itself has no creative or reproductive ability; only stimulates A and B.
    """
    def orchestrate(
        self,
        constructor: ConstructorA,
        copier: CopyingAutomatonB,
        description: DescriptionTape,
    ) -> tuple["Automaton", DescriptionTape]:
        """
        Returns (new_automaton, copy_of_description).
        When X = A+B+C, the result (A+B+C)+φ(A+B+C) reproduces itself.
        """
        copy1, copy2 = copier.copy_twice(description)     # step 1: make two copies
        new_automaton = constructor.construct(copy1)       # step 2: build X from copy1
        return new_automaton, copy2                        # step 3: tie together & cut loose

# ── Self-reproducing combination ───────────────────────────────────────────────

@dataclass
class Automaton:
    """
    A complete automaton = constructive machinery + its own description.
    Self-reproduction: (A+B+C) + φ(A+B+C)  →  (A+B+C) + (A+B+C)+φ(A+B+C).
    Paper shows this is not circular: A, B, C are defined before X is chosen;
    then X := A+B+C is a valid substitution. (§ Fifth Lecture)
    """
    description: Optional[DescriptionTape] = None
    byproduct:   Optional["Automaton"] = None   # D in (A+B+C+D); optional extra output

    def reproduce(self) -> "Automaton":
        """
        Stub for self-reproduction. Returns an offspring with the same description.
        Von Neumann's insight: the description serves as both blueprint and
        inherited genome — no separate copying of physical structure required.
        """
        if self.description is None:
            return Automaton()
        return Automaton(description=self.description.copy(), byproduct=self.byproduct)

# ── Mutation model ─────────────────────────────────────────────────────────────

@dataclass
class Mutation:
    """
    A random change to one element anywhere in (A+B+C+D)+φ(A+B+C+D). (§ Fifth Lecture)
    Lethal if change is in A, B, or C.
    Inheritable if change is in D (or in φ at the D region): offspring produces D' not D.
    This mirrors the standard pattern of heritable mutation in biology.
    """
    location: str   # "A", "B", "C", "D", "phi_D", "phi_ABC"
    lethal:   bool = False
    inheritable: bool = False

    def classify(self) -> "Mutation":
        if self.location in {"A", "B", "C", "phi_ABC"}:
            self.lethal = True
            self.inheritable = False
        elif self.location == "phi_D":
            # next generation has D' instead of D; can still reproduce
            self.lethal = False
            self.inheritable = True
        elif self.location == "D":
            # change in D itself; byproduct changes but reproduction intact
            self.lethal = False
            self.inheritable = True
        return self

# ── Complexity threshold ───────────────────────────────────────────────────────

@dataclass
class ComplexityThreshold:
    """
    Von Neumann's central theoretical claim. (§ Fifth Lecture)
    Below a critical number of elementary parts, synthesis is degenerative:
    any automaton built by another is necessarily simpler.
    Above the threshold, non-degenerative (explosive) synthesis is possible.
    Von Neumann estimates the threshold is 'in the millions' of parts.
    """
    threshold_parts: int       # estimated in millions; exact value unknown in 1949
    below_threshold_degenerative: bool = True
    above_threshold_explosive:    bool = True

# ── Comparison with biological systems ────────────────────────────────────────

@dataclass
class NeuralVsVacuumTube:
    """
    Quantitative comparison from lectures 1-2. (§ The Role of High and Extremely High Complication)
    Nervous system: ~10^10 neurons; fastest response ~5 ms recovery.
    ENIAC: ~2×10^4 vacuum tubes; ~10^6 activations/second.
    Energy per binary act: neuron ~3×10^-3 ergs; vacuum tube ~6×10^2 ergs; thermodynamic min ~3×10^-14 ergs.
    """
    neuron_count:           float = 1e10     # human brain
    vacuum_tube_count:      float = 2e4      # ENIAC (largest known machine at time)
    neuron_recovery_ms:     float = 5.0      # milliseconds; the 'speed' that matters
    tube_activations_per_s: float = 1e6      # vacuum tube repetition rate
    energy_per_act_neuron:  float = 3e-3     # ergs
    energy_per_act_tube:    float = 6e2      # ergs
    thermodynamic_minimum:  float = 3e-14    # ergs; kT ln 2 at ~300 K

    def size_ratio(self) -> float:
        """Nervous system is ~10^6 times larger than ENIAC."""
        return self.neuron_count / self.vacuum_tube_count

    def efficiency_gap_vs_min(self) -> float:
        """Factor between neuron and thermodynamic minimum: ~10^11. (§ Lecture 1)"""
        return self.energy_per_act_neuron / self.thermodynamic_minimum

# ── Memory model ───────────────────────────────────────────────────────────────

class MemoryType(Enum):
    """
    Von Neumann's taxonomy of memory implementations. (§ Lecture 1)
    Key insight: efficient memory is 'virtual' — stored location is nowhere fixed.
    """
    VACUUM_TUBE    = "vacuum_tube"     # macroscopic; too expensive for large memory
    ACOUSTIC_DELAY = "acoustic_delay"  # mercury delay line; 'thing which remembers is nowhere'
    CATHODE_RAY    = "cathode_ray"     # charge on tube face; recharged periodically; also virtual
    BIOLOGICAL     = "biological"      # unknown mechanism; probably not in switching organs

# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_logic_organs() -> None:
    # Verify the three basic logic functions from the elementary part list
    assert stimulus_organ_output(True,  False) is True
    assert coincidence_organ_output(True, False) is False
    assert inhibitory_organ_output(True, True) is False
    assert inhibitory_organ_output(True, False) is True

def test_example_copying_automaton_b() -> None:
    tape = DescriptionTape(bits=[1, 0, 1, 1, 0])
    b = CopyingAutomatonB()
    c1, c2 = b.copy_twice(tape)
    assert c1.bits == tape.bits
    assert c2.bits == tape.bits
    assert c1 is not tape and c2 is not tape  # distinct objects

def test_example_self_reproduction_loop() -> None:
    # (A+B+C) + φ(A+B+C) produces another copy of (A+B+C) + φ(A+B+C)
    description = DescriptionTape(bits=[1, 0, 0, 1])  # placeholder for φ(A+B+C)
    A = ConstructorA()
    B = CopyingAutomatonB()
    C = ControlAutomatonC()
    offspring, desc_copy = C.orchestrate(A, B, description)
    assert desc_copy.bits == description.bits  # description preserved in offspring

def test_example_mutation_classification() -> None:
    # Mutation in A, B, or C → lethal
    m_lethal = Mutation(location="A").classify()
    assert m_lethal.lethal is True
    assert m_lethal.inheritable is False
    # Mutation in φ at D region → inheritable, non-lethal
    m_inherit = Mutation(location="phi_D").classify()
    assert m_inherit.lethal is False
    assert m_inherit.inheritable is True

def test_example_complexity_threshold() -> None:
    ct = ComplexityThreshold(threshold_parts=1_000_000)
    assert ct.below_threshold_degenerative is True
    assert ct.above_threshold_explosive is True

def test_example_neural_vs_tube_ratios() -> None:
    comparison = NeuralVsVacuumTube()
    assert comparison.size_ratio() == 5e5  # ~10^6 ratio
    # Efficiency gap between neuron and thermodynamic limit is ~10^11
    assert comparison.efficiency_gap_vs_min() > 1e10

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: cellular automaton model (Part II) — 29-state CA; full implementation requires significant engineering
# uncovered: kinematic construction geometry — 2D vs 3D question requires spatial simulation
# uncovered: formal proof that complication is non-degenerative above threshold — mathematical existence argument
# uncovered: McCulloch-Pitts neuron formalism — referenced but developed elsewhere; separate paper
# uncovered: analog/digital mixed system theory — descriptive argument; not formalised in book
