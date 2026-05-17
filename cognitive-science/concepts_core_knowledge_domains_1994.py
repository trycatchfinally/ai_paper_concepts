"""
Spelke (1994) — "Initial knowledge: six suggestions"
Cognition, 50, 431-445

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

import numpy as np

# ── Domain taxonomy (§3) ──────────────────────────────────────────────────────

class Domain(Enum):
    PHYSICS    = auto()   # inanimate material objects
    PSYCHOLOGY = auto()   # intentional agents / persons
    NUMBER     = auto()   # sets and numerical quantity
    GEOMETRY   = auto()   # spatial layout and navigation


# ── Physical object principles (§3, Fig. 2) ───────────────────────────────────
# Paper: "three principles: cohesion, continuity, and contact"

@dataclass(frozen=True)
class ObjectPath:
    """One-dimensional position over time — used to check continuity (§3, Fig. 2B)."""
    positions: tuple[float, ...]   # spatial positions at successive time steps

    def is_continuous(self) -> bool:
        """Continuity principle: object traces exactly one connected path (§3)."""
        diffs = np.diff(np.array(self.positions))
        return bool(np.all(np.isfinite(diffs)))  # no teleportation (NaN / inf gap)


@dataclass(frozen=True)
class BoundedObject:
    """Cohesion principle: object moves as a connected, bounded unit (§3, Fig. 2A)."""
    object_id: int
    x: float
    y: float
    width: float
    height: float

    def contains(self, ox: float, oy: float) -> bool:
        """A single object occupies one contiguous region — no split bodies."""
        return (
            self.x <= ox <= self.x + self.width
            and self.y <= oy <= self.y + self.height
        )


def objects_in_contact(a: BoundedObject, b: BoundedObject) -> bool:
    """
    Contact principle: objects affect one another's motion if and only if they touch (§3).
    Returns True when bounding boxes overlap or share an edge.
    """
    return not (
        a.x + a.width  < b.x or
        b.x + b.width  < a.x or
        a.y + a.height < b.y or
        b.y + b.height < a.y
    )


# ── Domain-specificity: principles do NOT cross domain boundaries (§3) ────────
# Paper: "cohesion principle does not guide early reasoning about number"
# Paper: "contact principle does not guide early reasoning about persons"

@dataclass(frozen=True)
class DomainPrinciple:
    """A constraint operative within exactly one domain."""
    name:   str
    domain: Domain

COHESION    = DomainPrinciple("cohesion",    Domain.PHYSICS)
CONTINUITY  = DomainPrinciple("continuity",  Domain.PHYSICS)
CONTACT     = DomainPrinciple("contact",     Domain.PHYSICS)
INTENTIONAL = DomainPrinciple("intentional", Domain.PSYCHOLOGY)
SUCCESSION  = DomainPrinciple("succession",  Domain.NUMBER)
EUCLIDEAN   = DomainPrinciple("euclidean",   Domain.GEOMETRY)

CORE_PRINCIPLES: list[DomainPrinciple] = [
    COHESION, CONTINUITY, CONTACT,
    INTENTIONAL, SUCCESSION, EUCLIDEAN,  # §3: four domains, six principles
]

def applies_to_domain(principle: DomainPrinciple, domain: Domain) -> bool:
    """
    Domain-specificity test (§3): a principle applies only in its own domain.
    E.g., CONTACT does not constrain reasoning about persons at a distance.
    """
    return principle.domain == domain


# ── Reliability ordering (§4) ────────────────────────────────────────────────
# Paper: "initial knowledge encompasses the most reliable constraints"
# Continuity > Inertia / Gravity because no material object violates continuity
# while gravity/inertia can be locally violated.

class Reliability(Enum):
    ABSOLUTE    = 3   # no perceptible counterexample (e.g., continuity)
    HIGH        = 2   # violated only in edge cases (e.g., gravity with support)
    PERCEPTIBLE = 1   # obvious but unreliable (e.g., color of a landmark)

@dataclass(frozen=True)
class Constraint:
    """A constraint on entity behavior, annotated with its empirical reliability."""
    name:        str
    domain:      Domain
    reliability: Reliability
    innate:      bool    # True → present at earliest testable age (§5)

COHESION_CONSTRAINT = Constraint(
    "cohesion", Domain.PHYSICS, Reliability.ABSOLUTE, innate=True
)
CONTINUITY_CONSTRAINT = Constraint(
    "continuity", Domain.PHYSICS, Reliability.ABSOLUTE, innate=True
)
INERTIA_CONSTRAINT = Constraint(
    "inertia", Domain.PHYSICS, Reliability.HIGH, innate=False
)
GRAVITY_CONSTRAINT = Constraint(
    "gravity", Domain.PHYSICS, Reliability.HIGH, innate=False
)
SURFACE_COLOR_CONSTRAINT = Constraint(
    "surface_color", Domain.GEOMETRY, Reliability.PERCEPTIBLE, innate=False
)
GEOMETRY_SHAPE_CONSTRAINT = Constraint(
    "room_geometry", Domain.GEOMETRY, Reliability.ABSOLUTE, innate=True
)

def is_initial_knowledge(c: Constraint) -> bool:
    """
    Prediction (§4): initial knowledge = innate AND high-to-absolute reliability.
    Paper: 'initial knowledge encompasses fundamental constraints' not obvious ones.
    """
    return c.innate and c.reliability.value >= Reliability.HIGH.value


# ── Habituation paradigm (§2) ─────────────────────────────────────────────────
# Ball (1973) / Van de Walle et al. (1993): infants look longer at novel events
# that violate inferred hidden-object motion.

@dataclass
class HabituationTrial:
    """
    Experimental paradigm: familiarise on a partly-hidden event, then measure
    looking time to two test events (§2, Fig. 1).
    """
    habituation_looking_time: float   # seconds until interest declines
    contact_test_looking:     float   # test: objects make contact
    no_contact_test_looking:  float   # test: objects stop short

    def infant_inferred_contact(self) -> bool:
        """
        Inference: if infant inferred contact during occlusion, the no-contact
        outcome is more novel → longer looking (§2).
        """
        return self.no_contact_test_looking > self.contact_test_looking


# ── Core knowledge persistence (§6) ──────────────────────────────────────────
# Paper: "intuitive knowledge grows by enrichment around a constant core"

@dataclass
class KnowledgeSystem:
    """
    A domain-specific system that persists from infancy into adulthood (§6).
    core_principles: the innate, reliable constraints (remain constant).
    enrichments:     later-acquired, less reliable notions layered on top.
    """
    domain:           Domain
    core_principles:  list[Constraint]
    enrichments:      list[Constraint] = field(default_factory=list)

    def add_enrichment(self, c: Constraint) -> None:
        """
        Enrichment (§6): new knowledge is added around the constant core.
        Core principles are never displaced — Kellman's reason (§6).
        """
        assert not c.innate, "innate constraint belongs in core, not enrichments"
        self.enrichments.append(c)


# ── Task-specificity: action vs. observation (§7) ─────────────────────────────
# Paper: "separate systems of knowledge appear to guide infants' reasoning"
# Hofsten et al. (1993, 1994): predictive reaching follows inertia;
# hidden-object inference follows continuity.

class ReasoningContext(Enum):
    OBSERVATION = auto()   # watching events unfold (no action)
    ACTION      = auto()   # reaching, catching (motor involvement)

@dataclass(frozen=True)
class TaskSpecificSystem:
    """
    Different constraints govern inference in OBSERVATION vs. ACTION contexts (§7).
    Paper: 'discrepancy between constraints guiding inferences when infants
    observe … and when they attempt to catch [the object].'
    """
    context:             ReasoningContext
    operative_principle: Constraint

OBSERVATION_SYSTEM = TaskSpecificSystem(
    ReasoningContext.OBSERVATION, CONTINUITY_CONSTRAINT
)
ACTION_SYSTEM = TaskSpecificSystem(
    ReasoningContext.ACTION, INERTIA_CONSTRAINT
)


# ── Geometric reorientation module (§4, §7) ───────────────────────────────────
# Hermer (1993) / Cheng (1986): disoriented children use room shape, not color.

@dataclass
class RectangularRoom:
    """
    Rectangular arena used in reorientation studies (§4, Fig. 4).
    long_wall: length of the longer dimension (m).
    short_wall: length of the shorter dimension (m).
    """
    long_wall:  float
    short_wall: float
    blue_wall:  str = "north"   # perceptually salient non-geometric cue

    def geometric_corners(self) -> list[str]:
        """
        Returns the two geometrically equivalent corners: longer wall on left
        vs. right. Paper: children treat these as equally likely hiding spots (§4).
        """
        return ["long_left", "long_right"]

    def non_geometric_cues(self) -> list[str]:
        """
        Color and landmark features — used by adults but NOT by young children
        when reorienting (§4). Gallistel (1990): these are less reliable than shape.
        """
        return [f"blue_wall_{self.blue_wall}", "moveable_landmark"]


# ── Inter-domain integration (§7) ─────────────────────────────────────────────
# Paper: "knowledge systems become increasingly interactive as children grow"

@dataclass
class DomainLink:
    """
    A cross-domain linkage that emerges later in development (§7).
    E.g., geometry supports number (Gelman 1990); psychology supports physics
    (Boyer 1994).
    """
    source: Domain
    target: Domain
    description: str

KNOWN_LINKS: list[DomainLink] = [
    DomainLink(Domain.GEOMETRY,   Domain.NUMBER,    "number line; geometric representation of quantity"),
    DomainLink(Domain.PSYCHOLOGY, Domain.PHYSICS,   "animacy inference extends causal reasoning"),
    DomainLink(Domain.NUMBER,     Domain.PHYSICS,   "numerical concepts underlie density / weight"),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_continuity_vs_inertia() -> None:
    # Continuity is reliable → innate; inertia is not reliable → learned later (§4)
    assert is_initial_knowledge(CONTINUITY_CONSTRAINT)
    assert not is_initial_knowledge(INERTIA_CONSTRAINT)
    assert not is_initial_knowledge(GRAVITY_CONSTRAINT)

def test_example_domain_specificity() -> None:
    # Cohesion applies in physics; does NOT apply to number or persons (§3)
    assert applies_to_domain(COHESION,    Domain.PHYSICS)
    assert not applies_to_domain(COHESION, Domain.NUMBER)
    assert not applies_to_domain(CONTACT,  Domain.PSYCHOLOGY)

def test_example_habituation_inference() -> None:
    # Infant looks longer at no-contact outcome → inferred contact during occlusion (§2)
    trial = HabituationTrial(
        habituation_looking_time=12.0,
        contact_test_looking=3.5,
        no_contact_test_looking=6.2,
    )
    assert trial.infant_inferred_contact()

def test_example_contact_principle() -> None:
    # Two adjacent objects are in contact; separated objects are not (§3)
    a = BoundedObject(1, 0.0, 0.0, 1.0, 1.0)
    b = BoundedObject(2, 1.0, 0.0, 1.0, 1.0)   # touching right edge of a
    c = BoundedObject(3, 2.5, 0.0, 1.0, 1.0)   # gap between a and c
    assert objects_in_contact(a, b)
    assert not objects_in_contact(a, c)

def test_example_core_knowledge_enrichment() -> None:
    # Core principles are stable; later knowledge is layered as enrichments (§6)
    physics_system = KnowledgeSystem(
        domain=Domain.PHYSICS,
        core_principles=[CONTINUITY_CONSTRAINT, COHESION_CONSTRAINT],
    )
    physics_system.add_enrichment(GRAVITY_CONSTRAINT)
    assert len(physics_system.core_principles) == 2
    assert len(physics_system.enrichments) == 1

def test_example_task_specificity() -> None:
    # Observation context → continuity operative; action context → inertia (§7)
    assert OBSERVATION_SYSTEM.operative_principle == CONTINUITY_CONSTRAINT
    assert ACTION_SYSTEM.operative_principle      == INERTIA_CONSTRAINT
    assert OBSERVATION_SYSTEM.context             != ACTION_SYSTEM.context

def test_example_geometric_reorientation() -> None:
    # Young children use room shape only; adults also use color (§4)
    room = RectangularRoom(long_wall=4.0, short_wall=2.5)
    geo  = room.geometric_corners()
    cues = room.non_geometric_cues()
    assert len(geo)  == 2           # two geometrically equivalent corners
    assert len(cues) >= 1           # at least one non-geometric cue available

def test_example_object_path_continuity() -> None:
    # Continuous path (no gaps) passes the continuity principle check (§3)
    continuous   = ObjectPath((0.0, 0.5, 1.0, 1.5))
    discontinuous = ObjectPath((0.0, float("nan"), 2.0))
    assert continuous.is_continuous()
    assert not discontinuous.is_continuous()

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: looking-time quantitative model — paper describes paradigm qualitatively; no formula to encode
# uncovered: Piaget object-permanence contrast (§2) — historical foil, not a new model in this paper
# uncovered: anatomical cortical synchrony argument (§2, Rakic) — neuroscience citation, no computable structure
# uncovered: Kuhn/Kohler/Kellman stability arguments (§6) — philosophical reasoning, code adds no insight
# uncovered: Wynn (1992) number addition experiments — cross-referenced paper; not modeled here to avoid scope creep
# uncovered: Rozin (1976) / Karmiloff-Smith (1992) encapsulation-to-integration arc — qualitative developmental trend
