"""
Langton (1986) — "Studying Artificial Life with Cellular Automata"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

# ── Cellular Automaton Substrate (§4) ─────────────────────────────────────────

# paper: "A potentially infinite two-dimensional euclidean space is divided up into
# an array of unit squares each of which is called a cell." (§4)

Cell = tuple[int, int]   # (row, col) grid coordinate

class Neighborhood(Enum):
    """Two standard neighborhoods described in §4."""
    VON_NEUMANN = "von_neumann"   # 5-cell: center + N/E/W/S
    MOORE       = "moore"         # 9-cell: von Neumann + NE/NW/SE/SW


@dataclass
class CellularAutomaton:
    """
    Generic 2D cellular automaton.
    paper: "each cell contains an identical copy of the same finite automaton,
    which can be in any one of k discrete states" (§4)
    """
    k: int                         # number of distinct cell states
    neighborhood: Neighborhood     # determines which cells count as neighbors
    transition: Callable[..., int] # paper: Ω — the transition function (§4)
    quiescent: int = 0             # paper: "quiescent state"; all-quiescent nbhd → quiescent

    @property
    def neighborhood_size(self) -> int:
        """paper: n = number of cells in neighborhood including center (§4)"""
        return 5 if self.neighborhood == Neighborhood.VON_NEUMANN else 9

    @property
    def num_possible_transitions(self) -> int:
        """
        paper: "there are k^(k^n) different possible Ω mappings" (§4)
        For k=8, n=5: 8^(8^5) = 8^32768 — an exceedingly large number.
        """
        return int(self.k ** (self.k ** self.neighborhood_size))


# ── Molecular Logic of Life (§2–§3) ───────────────────────────────────────────

class BiomolecularRole(Enum):
    """
    Functional roles of biomolecules that Langton proposes to implement artificially.
    paper §2: "four major classes of biomolecules: proteins, nucleic acids,
    polysaccharides, and lipids"; roles below cover proteins and nucleic acids.
    """
    CATALYSIS   = "catalysis"   # enzymes: speed reactions by factor 10^8+
    TRANSPORT   = "transport"   # carrier proteins: bind/release substrate
    STRUCTURE   = "structure"   # alpha-helix, beta-sheet structural proteins
    REGULATION  = "regulation"  # repressors, hormones, messengers
    DEFENSE     = "defense"     # immunoglobulins, antibodies
    INFORMATION = "information" # DNA/RNA: storage, transcription, translation


@dataclass
class VirtualAutomaton:
    """
    paper: "artificial molecules … modeled as virtual automata, which are free to roam
    around in an abstract computer space and interact with one another" (§1)
    A virtual automaton fills one or more BiomolecularRoles.
    """
    state: int                          # current finite-automaton state
    roles: list[BiomolecularRole]       # which molecular roles it can play
    position: Cell                      # location in the CA grid
    turing_complete: bool = True        # paper: "virtual automata equivalent to Turing machines" (§1)


# ── Operators as Operands (§3) ────────────────────────────────────────────────

@dataclass
class MolecularLogic:
    """
    The distinctive property of life: operators can operate on each other.
    paper §3: "a fundamental property of this logic is that its operators can
    operate on each other"

    Contrast with static formal logic (passive) vs. dynamic molecular logic (active).
    Analogous to: von Neumann stored-program computer where program is also data.
    Gödel's incompleteness proof depends on the same self-referential capacity.
    """
    operators: list[VirtualAutomaton]   # active agents (enzymes, polymerases)
    operands:  list[VirtualAutomaton]   # substrates being transformed

    def is_operator_also_operand(self, va: VirtualAutomaton) -> bool:
        """
        paper: "operators and operands be implemented in the same language,
        i.e., out of the same 'building blocks'" (§3)
        When True, this virtual automaton can both act and be acted upon.
        """
        return va in self.operators and va in self.operands


# ── Architectural Requirements for Simulating Life (§4) ───────────────────────

@dataclass
class ArchitecturalRequirement:
    """
    Three requirements Langton derives from molecular logic for any suitable substrate.
    paper §4 — each requirement maps to a CA property:
    """
    massive_parallelism: bool    # "the computer structures must support massive parallelism" (§4)
    local_connectivity: bool     # "the many computing elements need only be locally connected" (§4)
    mobile_operators: bool       # "the computer must support the motion of operators through the field" (§4)

    def is_ca_suitable(self) -> bool:
        """
        Cellular automata satisfy all three requirements;
        proposed by von Neumann (Ulam suggestion) specifically to model self-reproduction. (§4)
        """
        return self.massive_parallelism and self.local_connectivity and self.mobile_operators


# ── Self-Reproduction (§5) ────────────────────────────────────────────────────

@dataclass
class SelfReproducingStructure:
    """
    Von Neumann's self-reproducing CA — the original motivation for CAs.
    paper §4: "von Neumann … was attempting to model the process of natural
    self-reproduction when he suggested it [the CA architecture]"

    Langton simplified the construction to show that self-reproduction does not
    require full universal computation; loop structures can self-reproduce.
    paper §5 describes Langton's loop: a simpler self-reproducing CA structure.
    """
    description_stored: bool   # "genotype" — program that builds the structure
    constructor_active: bool   # "phenotype" — the executing builder
    offspring_count: int = 0   # incremented each time the loop replicates

    @property
    def stores_own_description(self) -> bool:
        """
        paper: the stored-program principle applied to self-reproduction:
        the description is both program (operator) and data (operand).
        """
        return self.description_stored and self.constructor_active


# ── Emergent Behaviour Framework (§6) ─────────────────────────────────────────

@dataclass
class EmergentBehaviourSystem:
    """
    paper §6: "systems of virtual automata that support other 'life-like' behaviors:
    a simulated insect colony and a self-reproducing structure"

    The key principle: complex global behaviour arising from simple local rules —
    "artificial life is a distinct possibility within these highly parallel computer
    structures" (abstract).
    """
    local_rule_complexity: int    # number of bits needed to specify the local rule
    observed_global_complexity: int  # qualitative measure of global pattern richness
    num_virtual_automata: int

    @property
    def exhibits_emergence(self) -> bool:
        """
        Heuristic: emergence when global complexity greatly exceeds local rule complexity.
        paper: the 'molecular logic of life' is more than the sum of its parts.
        """
        return self.observed_global_complexity > self.local_rule_complexity * 10


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_neighborhood_size() -> None:
    # von Neumann neighborhood has 5 cells; Moore has 9
    ca_vn = CellularAutomaton(k=2, neighborhood=Neighborhood.VON_NEUMANN,
                               transition=lambda *args: 0)
    ca_m  = CellularAutomaton(k=2, neighborhood=Neighborhood.MOORE,
                               transition=lambda *args: 0)
    assert ca_vn.neighborhood_size == 5
    assert ca_m.neighborhood_size  == 9

def test_example_transition_count() -> None:
    # paper: for k=8, n=5 there are 8^32768 possible Ω mappings
    ca = CellularAutomaton(k=8, neighborhood=Neighborhood.VON_NEUMANN,
                            transition=lambda *args: 0)
    assert ca.neighborhood_size == 5
    # actual exponent: 8^5 = 32768 (verify only the exponent, not the huge number)
    assert ca.k ** ca.neighborhood_size == 32768

def test_example_operator_as_operand() -> None:
    # a virtual automaton can be both operator and operand — the key property of life
    va = VirtualAutomaton(state=1, roles=[BiomolecularRole.CATALYSIS], position=(0, 0))
    logic = MolecularLogic(operators=[va], operands=[va])
    assert logic.is_operator_also_operand(va) is True

def test_example_ca_architecture_suitable() -> None:
    # CA satisfies all three architectural requirements for simulating life
    req = ArchitecturalRequirement(
        massive_parallelism=True,
        local_connectivity=True,
        mobile_operators=True
    )
    assert req.is_ca_suitable() is True

def test_example_self_reproducing_structure() -> None:
    # a self-reproducing structure must store and execute its own description
    loop = SelfReproducingStructure(description_stored=True, constructor_active=True)
    assert loop.stores_own_description is True

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Langton's loop concrete grid — the 8-state 5-neighbor 29-cell loop; encoding is implementation detail
# uncovered: simulated insect colony dynamics — behavioral simulation; paper describes qualitatively
# uncovered: artificial biochemistry examples — specific rule tables for 'artificial molecules'; encoding detail
# uncovered: Turing-machine embedding in CA proof — mathematical construction; code adds no insight beyond the architecture model above
