"""
Gershenson, Trianni, Werfel & Sayama (2019) — "Self-Organization and Artificial Life"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

# ── Core taxonomy: ALife domains (§3) ─────────────────────────────────────────

class ALifeDomain(Enum):
    SOFT = auto()   # mathematical/computational modeling (CAs, agent sims, ANNs)
    HARD = auto()   # physical robots; stigmergy and collective robotics
    WET  = auto()   # chemical/biological systems; protocells, active droplets

# ── Core taxonomy: interaction types (§4, Table 1) ────────────────────────────

class InteractionType(Enum):
    DIRECT    = auto()  # synchronized, explicit communication between agents
    INDIRECT  = auto()  # stigmergic: coordination via traces left in environment

class OrganizationLevel(Enum):
    INTERNAL = auto()  # within a single agent (pattern formation, neural plasticity)
    EXTERNAL = auto()  # among agents (collective behavior, social coordination)

@dataclass
class SOClassification:
    """Four-way classification for a self-organizing ALife system (§4, Table 1)."""
    domain:     ALifeDomain      # soft / hard / wet
    level:      OrganizationLevel
    interaction: InteractionType
    example:    str              # canonical system from the paper

# Table 1 — representative classified examples
_CLASSIFIED_EXAMPLES: list[SOClassification] = [
    SOClassification(ALifeDomain.SOFT, OrganizationLevel.INTERNAL, InteractionType.DIRECT,
                     "pattern formation (Turing CA/PDE)"),
    SOClassification(ALifeDomain.SOFT, OrganizationLevel.EXTERNAL, InteractionType.DIRECT,
                     "boids (Reynolds 1987)"),
    SOClassification(ALifeDomain.SOFT, OrganizationLevel.EXTERNAL, InteractionType.INDIRECT,
                     "ant colony optimization"),
    SOClassification(ALifeDomain.HARD, OrganizationLevel.INTERNAL, InteractionType.DIRECT,
                     "self-modeling robot (Bongard 2006)"),
    SOClassification(ALifeDomain.HARD, OrganizationLevel.EXTERNAL, InteractionType.INDIRECT,
                     "TERMES construction robots"),
    SOClassification(ALifeDomain.WET,  OrganizationLevel.INTERNAL, InteractionType.DIRECT,
                     "protocells (Rasmussen et al. 2003)"),
    SOClassification(ALifeDomain.WET,  OrganizationLevel.EXTERNAL, InteractionType.INDIRECT,
                     "slime mold machines"),
]

# ── Pragmatic definition of self-organization (§1–2) ──────────────────────────

@dataclass
class SOSystem:
    """
    A system is usefully described as self-organizing when:
    - pattern emerges at a higher scale from lower-scale component interactions
    - no external agent imposes the pattern (Ashby 1947 coinage)
    - entropy / information content decreases via internal dynamics
    """
    name:         str
    components:   int              # number of interacting elements
    has_central_controller: bool   # False for genuine SO
    entropy_decreases: bool        # thermodynamic perspective (Haken, Prigogine)
    domain:       ALifeDomain

    @property
    def is_self_organizing(self) -> bool:
        # paper pragmatic criterion: useful to describe as SO when observer
        # sees higher-scale pattern arising without central authority (§1)
        return not self.has_central_controller and self.entropy_decreases

# ── Soft ALife: cellular automaton model (§3.1) ────────────────────────────────

@dataclass
class CellularAutomaton:
    """Discrete model; cells update state from neighbor states — no central control."""
    grid_size:   int
    num_states:  int           # cardinality of per-cell state space
    neighborhood_radius: int   # Moore neighborhood radius
    synchronous_update: bool   # True → all cells update simultaneously

    def step(self, grid: list[list[int]]) -> list[list[int]]:
        # Each cell determines next state from its current state + neighbors;
        # global patterns (Turing stripes, gliders) emerge without a planner.
        ...
        return grid

# ── Soft ALife: boids / self-propelled agents (§3.1) ─────────────────────────

@dataclass
class BoidAgent:
    """
    Reynolds (1987) self-propelled agent; three kinetic rules produce flocking.
    The same rule structure recurs in swarm chemistry (Sayama 2008).
    """
    position:  tuple[float, float]
    velocity:  tuple[float, float]

    # paper: cohesion, alignment, separation — the three behavioral primitives
    cohesion_weight:    float = 1.0
    alignment_weight:   float = 1.0
    separation_weight:  float = 1.0

class FlockingRule(Enum):
    COHESION   = auto()   # maintain positional proximity
    ALIGNMENT  = auto()   # maintain directional similarity
    SEPARATION = auto()   # avoid overcrowding and collision

# ── Hard ALife: stigmergy (§2, §3.2) ─────────────────────────────────────────

@dataclass
class StigmergicTrace:
    """
    Indirect interaction medium: agent deposits trace, other agents sense it.
    Theraulaz & Bonabeau (1999) generalized pheromone → any environmental record.
    """
    location:   tuple[int, int]
    intensity:  float
    decay_rate: float   # pheromone evaporation / environmental trace persistence

    def step(self) -> None:
        self.intensity = max(0.0, self.intensity - self.decay_rate)

# ── Wet ALife: autopoiesis and protocells (§3.3, §5) ─────────────────────────

class AutopoiesisStatus(Enum):
    SELF_PRODUCING    = auto()  # system reproduces its own boundary components
    BOUNDARY_INTACT   = auto()
    BOUNDARY_RUPTURED = auto()  # system ceases to exist as a unity

@dataclass
class Protocell:
    """
    Maturana & Varela (1980): living system = autopoietic unity whose boundary
    is produced and renewed by the system's own internal processes (§5).
    """
    boundary_intact:   bool
    internal_chemistry: list[str]   # simplified list of molecule types present
    status: AutopoiesisStatus = AutopoiesisStatus.SELF_PRODUCING

    @property
    def is_autopoietic(self) -> bool:
        return self.boundary_intact and self.status == AutopoiesisStatus.SELF_PRODUCING

# ── Guided self-organization (§2) ─────────────────────────────────────────────

@dataclass
class GuidedSOTarget:
    """
    Prokopenko et al. (2009): design dynamics so a system has particular attractors.
    Contrasts with spontaneous SO — designer steers the attractor landscape.
    """
    desired_attractor: str      # qualitative description of the target state
    fitness_signal:    str      # what signal guides the dynamics toward attractor
    information_theoretic: bool # True → guided via mutual information / channel capacity

# ── Measures of self-organization (§2) ────────────────────────────────────────

class SOMeasure(Enum):
    ENTROPY_REDUCTION = auto()  # thermodynamic: organization = decrease in entropy
    STAT_COMPLEXITY   = auto()  # Shalizi (2001): increase in causal state complexity
    MEAN_VALUE        = auto()  # Holzer (2011): mean of random variables

@dataclass
class SOMetric:
    measure: SOMeasure
    value:   float
    note:    str    # context note for interpretation

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_classification_table() -> None:
    # verify the 4-way classification can instantiate all Table 1 examples
    assert len(_CLASSIFIED_EXAMPLES) == 7
    soft_external = [e for e in _CLASSIFIED_EXAMPLES
                     if e.domain == ALifeDomain.SOFT
                     and e.level == OrganizationLevel.EXTERNAL]
    assert len(soft_external) == 2   # boids (direct) + ACO (indirect)

def test_example_so_criterion() -> None:
    # a CA with no central controller should be self-organizing
    ca_world = SOSystem(
        name="Conway Game of Life",
        components=65536,
        has_central_controller=False,
        entropy_decreases=True,
        domain=ALifeDomain.SOFT,
    )
    assert ca_world.is_self_organizing

    # a deterministic controller-driven robot arm is not
    arm = SOSystem(
        name="programmed_robot_arm",
        components=6,
        has_central_controller=True,
        entropy_decreases=False,
        domain=ALifeDomain.HARD,
    )
    assert not arm.is_self_organizing

def test_example_boid_rules() -> None:
    agent = BoidAgent(position=(0.0, 0.0), velocity=(1.0, 0.0))
    rules = list(FlockingRule)
    assert len(rules) == 3   # cohesion, alignment, separation

def test_example_stigmergy_decay() -> None:
    trace = StigmergicTrace(location=(5, 5), intensity=1.0, decay_rate=0.1)
    trace.step()
    assert trace.intensity < 1.0

def test_example_autopoiesis() -> None:
    cell = Protocell(
        boundary_intact=True,
        internal_chemistry=["lipid", "RNA", "catalyst"],
    )
    assert cell.is_autopoietic

    broken_cell = Protocell(
        boundary_intact=False,
        internal_chemistry=[],
        status=AutopoiesisStatus.BOUNDARY_RUPTURED,
    )
    assert not broken_cell.is_autopoietic

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Turing reaction-diffusion PDE — continuous spatial math; code adds no insight
# uncovered: open questions list (§6) — enumerations, not data structures
# uncovered: artificial chemistry / swarm chemistry model details — stub is sufficient
# uncovered: collective behavior phase transitions (Vicsek model) — requires simulation
# uncovered: artificial society / Schelling segregation — agent-based simulation internals
