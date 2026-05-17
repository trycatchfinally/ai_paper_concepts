"""
Spelke & Kinzler (2007) — "Core Knowledge"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple, Sequence
import numpy as np

# ── Core system taxonomy ───────────────────────────────────────────────────────

class Domain(Enum):
    """The four (plus one candidate) core knowledge domains."""
    OBJECTS  = auto()   # inanimate objects and mechanical interactions
    AGENTS   = auto()   # agents and goal-directed actions
    NUMBER   = auto()   # sets and numerical relationships
    GEOMETRY = auto()   # places in the spatial layout and geometric relations
    SOCIAL   = auto()   # (candidate fifth system) social partners and group membership


@dataclass(frozen=True)
class SignatureLimit:
    """
    A signature limit is a reliable constraint on a core system that lets
    investigators identify the *same* system across tasks, ages, species,
    and cultures. (Introduction, §3)
    """
    domain:      Domain
    description: str
    example:     str


# Representative signature limits for each domain
OBJECT_SET_SIZE_LIMIT: SignatureLimit = SignatureLimit(
    domain=Domain.OBJECTS,
    description="Can track at most ~3-4 objects simultaneously",
    example="Infants fail to represent more than ~3 objects; monkeys cap at 4",
)

NUMBER_RATIO_LIMIT: SignatureLimit = SignatureLimit(
    domain=Domain.NUMBER,
    description="Discriminability drops with ratio; precision ~ Weber fraction",
    example="6-month infants reliably distinguish 8 vs 16 (2:1) but not 8 vs 10",
)

GEOMETRY_SURFACE_ONLY: SignatureLimit = SignatureLimit(
    domain=Domain.GEOMETRY,
    description="Reorientation uses extended surface geometry, not object arrays or color",
    example="Disoriented children search by room shape even when a colored wall is present",
)

AGENT_SPATIOTEMPORAL_EXEMPTION: SignatureLimit = SignatureLimit(
    domain=Domain.AGENTS,
    description="Agents need not be cohesive, continuous, or act by contact",
    example="Infants treat a blob that moves discontinuously as an agent if it acts contingently",
)


# ── Object system ──────────────────────────────────────────────────────────────

class SpatiotemporalPrinciple(Enum):
    """Governing principles of the object-representation system. (§Objects)"""
    COHESION    = auto()   # objects move as connected, bounded wholes
    CONTINUITY  = auto()   # objects move on connected, unobstructed paths
    CONTACT     = auto()   # objects interact only on contact, not at a distance


@dataclass
class ObjectRepresentation:
    """
    A slot in the infant object-file system.  Each slot tracks one
    individuated object; the system holds at most ~3 slots.
    (Feigenson & Carey, 2003; Scholl & Pylyshyn, 1999)
    """
    object_id:  int                              # file index; paper: "object file"
    principles: frozenset[SpatiotemporalPrinciple] = field(
        default_factory=lambda: frozenset(SpatiotemporalPrinciple)
    )

MAX_TRACKED_OBJECTS: int = 3                     # ~3 for infants; ~4 for rhesus monkeys


def object_violations(
    principles_obeyed: frozenset[SpatiotemporalPrinciple],
) -> frozenset[SpatiotemporalPrinciple]:
    """Return the spatiotemporal principles violated by a given trajectory."""
    all_principles = frozenset(SpatiotemporalPrinciple)
    return all_principles - principles_obeyed


# ── Agent system ───────────────────────────────────────────────────────────────

class AgentProperty(Enum):
    """Signatures that mark an entity as an agent, not an inanimate object. (§Agents)"""
    GOAL_DIRECTED   = auto()   # actions are directed toward goals (Woodward, 1999)
    EFFICIENT       = auto()   # goals achieved through efficient means (Gergely & Csibra, 2003)
    CONTINGENT      = auto()   # responds contingently to other agents (Watson, 1972)
    RECIPROCAL      = auto()   # mirrors actions reciprocally (Meltzoff & Moore, 1977)
    GAZE_SENSITIVE  = auto()   # direction of gaze interpreted as social/referential signal


@dataclass
class AgentRepresentation:
    """
    Infant representation of an entity as a goal-directed agent.
    Crucially, the entity need *not* have a perceptible face.
    """
    entity_id:  int
    properties: frozenset[AgentProperty]
    has_face:   bool = True     # face is sufficient but not necessary for agency


def is_agent(properties: frozenset[AgentProperty]) -> bool:
    """
    An entity is treated as an agent when it shows goal-directedness
    and at least one additional property. (Introduction + §Agents)
    """
    return (
        AgentProperty.GOAL_DIRECTED in properties
        and len(properties) >= 2
    )


# ── Number system ──────────────────────────────────────────────────────────────

class NumberRepresentation(NamedTuple):
    """
    Approximate numerical representation with scalar variability.
    Three agreed-upon properties: imprecise, abstract, and combinable. (§Number)
    """
    value:        float   # approximate cardinal value; paper: "numerosity"
    uncertainty:  float   # standard deviation scales linearly with value (scalar variability)
    modality:     str     # "visual", "auditory", "action" — representation is cross-modal


def scalar_variability(
    value: float,
    weber_fraction: float = 0.25,   # ~0.25 for 6-month infants; ~0.1 for adults
) -> float:
    """
    Uncertainty (SD) grows linearly with the value being represented.
    This scalar variability produces the ratio limit on discriminability.
    (Izard, 2006; van Oeffelen & Vos, 1982)
    """
    return value * weber_fraction


def discriminable(
    n1: float,
    n2: float,
    weber_fraction: float = 0.25,
) -> bool:
    """
    Two numerosities are discriminable when |n1 - n2| > ~weber_fraction * max(n1, n2).
    The *ratio*, not the difference, determines difficulty — hence 'ratio limit'.
    """
    threshold = weber_fraction * max(n1, n2)
    return abs(n1 - n2) > threshold


def approximate_add(a: NumberRepresentation, b: NumberRepresentation) -> NumberRepresentation:
    """
    Infants and adults can add approximate numerosities across modalities.
    The combined uncertainty grows as the root-sum-square of parts.
    (McCrink & Wynn, 2004; Barth et al., 2006)
    """
    combined_value = a.value + b.value
    combined_uncertainty = float(np.sqrt(a.uncertainty**2 + b.uncertainty**2))
    return NumberRepresentation(
        value=combined_value,
        uncertainty=combined_uncertainty,
        modality="cross-modal",
    )


# ── Geometry system ────────────────────────────────────────────────────────────

@dataclass
class SurfaceLayout:
    """
    The geometry system encodes distance, angle, and sense relations
    among extended surfaces.  It ignores non-geometric properties
    (color, odor) and fails to encode geometry of movable object arrays.
    (§Geometry; Hermer & Spelke, 1996)
    """
    length:   float   # distance along surface
    angle:    float   # angle between surfaces (radians)
    sense:    int     # +1 or -1 for left/right chirality; paper: "sense"


def reorient(
    layout: SurfaceLayout,
    landmark_color: str | None = None,   # color landmarks fail in isolation for young children
) -> tuple[float, float]:
    """
    Return the two geometrically equivalent search locations in a rectangular room.
    Children and disoriented adults rely on geometry alone; landmark use is secondary
    and can fail under verbal/spatial interference. (Hermer-Vazquez et al., 1999)

    Returns (primary_angle, mirror_angle) in degrees.
    """
    # geometry alone leaves a left-right ambiguity (the two diagonal corners)
    primary = layout.angle
    mirror  = -layout.angle     # sense-reversed equivalent; paper calls this the "rotational equivalent"
    return (primary, mirror)


# ── Social partner system (candidate fifth system) ─────────────────────────────

class SocialCue(Enum):
    """
    Candidate cues infants use to identify in-group social partners. (§Social)
    Language accent is argued to be the most evolutionarily reliable cue.
    """
    NATIVE_LANGUAGE_ACCENT = auto()   # most reliable; correlated with group membership (Kinzler & Spelke, 2005)
    OWN_RACE_FACE          = auto()   # modulated by exposure; present by 3 months (Kelly et al., 2005)
    OWN_GENDER_FACE        = auto()   # preference linked to primary caregiver's gender (Quinn et al., 2002)


@dataclass
class SocialGroupPreference:
    """
    Infant preferential looking and social-learning behavior toward
    members of the perceived in-group. (§Social)
    """
    infant_age_months: int
    cue:               SocialCue
    in_group_looking:  float          # proportion of looking time toward in-group member [0, 1]
    generalizes_to_food_choice: bool  # 12-month infants follow language-matched speaker's food choice


# ── Core knowledge architecture ────────────────────────────────────────────────

@dataclass
class CoreKnowledgeSystem:
    """
    One of the small number of core systems the paper proposes.
    Each system has:
      - phylogenetic depth (shared with non-human animals)
      - ontogenetic priority (present in infants, sometimes newborns)
      - signature limits (allow cross-task / cross-species identification)
      - cultural universality (consistent across remote populations)
    """
    domain:          Domain
    signature_limits: list[SignatureLimit]
    cross_species:   bool     # present in non-human primates or other animals
    universal:       bool     # documented in remote cultures without formal education


CORE_SYSTEMS: list[CoreKnowledgeSystem] = [
    CoreKnowledgeSystem(
        domain=Domain.OBJECTS,
        signature_limits=[OBJECT_SET_SIZE_LIMIT],
        cross_species=True,   # rhesus macaques show same cohesion/continuity constraints
        universal=True,       # Piraha (no number words) track objects with same set-size limit
    ),
    CoreKnowledgeSystem(
        domain=Domain.AGENTS,
        signature_limits=[AGENT_SPATIOTEMPORAL_EXEMPTION],
        cross_species=True,   # chicks, rhesus, chimpanzees sensitive to what others can see
        universal=True,       # assumed universal; cross-cultural studies cited
    ),
    CoreKnowledgeSystem(
        domain=Domain.NUMBER,
        signature_limits=[NUMBER_RATIO_LIMIT],
        cross_species=True,   # cotton-top tamarins, rhesus monkeys discriminate numerosities
        universal=True,       # Munduruku (no counting words) show same ratio limit as French adults
    ),
    CoreKnowledgeSystem(
        domain=Domain.GEOMETRY,
        signature_limits=[GEOMETRY_SURFACE_ONLY],
        cross_species=True,   # rats reorient by room geometry (Cheng, 1986)
        universal=True,       # Munduruku extract geometric info from pictures (Dehaene et al., 2006)
    ),
]

CANDIDATE_FIFTH_SYSTEM: CoreKnowledgeSystem = CoreKnowledgeSystem(
    domain=Domain.SOCIAL,
    signature_limits=[],      # signature limits not yet established at publication
    cross_species=False,      # evidence limited to humans at time of writing
    universal=False,          # cross-cultural universality not yet demonstrated
)


# ── Core knowledge as foundation and constraint ────────────────────────────────

class CognitiveBuildingBlock(Enum):
    """
    Higher cognitive achievements the paper argues are scaffolded on core systems.
    Core representations are starting points, not endpoints. (§Conclusion)
    """
    LANGUAGE_ACQUISITION    = auto()   # word learning depends on pre-existing core concepts
    SYMBOLIC_ARITHMETIC     = auto()   # counting and exact arithmetic builds on core number
    MAP_READING             = auto()   # geometric representations guide map use (Dehaene et al., 2006)
    CULTURAL_LEARNING       = auto()   # social partner system guides skill acquisition from in-group


@dataclass
class CoreKnowledgeError:
    """
    Core systems can systematically mislead when the world violates their assumptions.
    The paper argues this is the flip side of adaptiveness. (§Conclusion)
    """
    domain:      Domain
    failure_mode: str
    example:     str


CORE_KNOWLEDGE_ERRORS: list[CoreKnowledgeError] = [
    CoreKnowledgeError(
        domain=Domain.OBJECTS,
        failure_mode="Cohesion and continuity fail at quantum / cosmological scales",
        example="Particles tunnel; space-time is non-Euclidean",
    ),
    CoreKnowledgeError(
        domain=Domain.AGENTS,
        failure_mode="Goal-inference can be fooled by deceptive or accidental actions",
        example="Adults and children over-attribute intentionality; intuitive moral reasoning misfires (Cushman et al.)",
    ),
    CoreKnowledgeError(
        domain=Domain.NUMBER,
        failure_mode="Core number does not reach transfinite cardinals or real analysis",
        example="Cantor's diagonalization requires concepts beyond approximate magnitude",
    ),
    CoreKnowledgeError(
        domain=Domain.GEOMETRY,
        failure_mode="Core geometry is Euclidean; higher-dimensional geometry is counter-intuitive",
        example="Adults initially resist non-Euclidean geometry (McCloskey, 1983)",
    ),
    CoreKnowledgeError(
        domain=Domain.SOCIAL,
        failure_mode="In-group / out-group bias produces intergroup conflict",
        example="Linguistic difference has repeatedly driven historical violence (Shell, 2001)",
    ),
]


# ── Theoretical position ───────────────────────────────────────────────────────

class HumanNatureView(Enum):
    """The two dominant positions the paper argues against. (Introduction)"""
    BLANK_SLATE       = auto()   # single general-purpose learning system (Locke, Rumelhart & McClelland)
    MASSIVELY_MODULAR = auto()   # hundreds of special-purpose modules (Fodor, Cosmides & Tooby)
    CORE_KNOWLEDGE    = auto()   # small number of separable core systems (Spelke & Kinzler's position)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_signature_limits() -> None:
    """Illustrates how signature limits identify the same system across contexts."""
    # infants and adult monkeys both cap at a small set size — same system
    infant_limit  = OBJECT_SET_SIZE_LIMIT
    assert infant_limit.domain == Domain.OBJECTS
    # objects violating continuity are not properly tracked
    ok = frozenset({SpatiotemporalPrinciple.COHESION, SpatiotemporalPrinciple.CONTINUITY})
    violations = object_violations(ok)
    assert SpatiotemporalPrinciple.CONTACT in violations


def test_example_ratio_limit_number() -> None:
    """Illustrates that numerosity discrimination follows a ratio, not an absolute difference."""
    wf = 0.25   # 6-month infant Weber fraction (approximate)
    assert discriminable(8.0, 16.0, wf)    # ratio 2:1 — well above threshold
    assert not discriminable(8.0, 10.0, wf)  # ratio 1.25:1 — below threshold for young infant
    # precision improves with development; adult Weber fraction ~ 0.1
    assert discriminable(8.0, 10.0, weber_fraction=0.1)


def test_example_approximate_addition() -> None:
    """Infants and Munduruku adults add approximate numerosities cross-modally."""
    a = NumberRepresentation(value=20.0, uncertainty=scalar_variability(20.0), modality="visual")
    b = NumberRepresentation(value=10.0, uncertainty=scalar_variability(10.0), modality="auditory")
    result = approximate_add(a, b)
    assert abs(result.value - 30.0) < 1e-9
    assert result.modality == "cross-modal"
    assert result.uncertainty > max(a.uncertainty, b.uncertainty)


def test_example_geometry_reorientation() -> None:
    """Reorientation uses surface geometry; the system leaves a left-right ambiguity."""
    layout = SurfaceLayout(length=3.0, angle=0.5, sense=1)
    primary, mirror = reorient(layout)
    assert primary == 0.5
    assert mirror  == -0.5    # the geometrically equivalent opposite corner


def test_example_agent_detection() -> None:
    """An entity with goal-directedness + efficiency is treated as an agent."""
    agent_props = frozenset({AgentProperty.GOAL_DIRECTED, AgentProperty.EFFICIENT})
    assert is_agent(agent_props)
    # goal-directedness alone is not enough in the model
    solo = frozenset({AgentProperty.GOAL_DIRECTED})
    assert not is_agent(solo)


def test_example_social_partner_cues() -> None:
    """Language accent is argued to be the evolutionarily most reliable social cue."""
    pref = SocialGroupPreference(
        infant_age_months=12,
        cue=SocialCue.NATIVE_LANGUAGE_ACCENT,
        in_group_looking=0.65,
        generalizes_to_food_choice=True,   # McKee 2006: 12-month infants prefer native-speaker's food
    )
    assert pref.cue == SocialCue.NATIVE_LANGUAGE_ACCENT
    assert pref.generalizes_to_food_choice


def test_example_core_vs_higher_cognition() -> None:
    """Core systems are foundations, not ceilings — higher skills build on them."""
    # All four confirmed systems are phylogenetically ancient
    for system in CORE_SYSTEMS:
        assert system.cross_species
        assert system.universal
    # The fifth candidate system has neither property confirmed yet
    assert not CANDIDATE_FIFTH_SYSTEM.cross_species
    assert not CANDIDATE_FIFTH_SYSTEM.universal


def test_example_theoretical_position() -> None:
    """The paper's position is neither blank-slate nor massively modular."""
    position = HumanNatureView.CORE_KNOWLEDGE
    assert position != HumanNatureView.BLANK_SLATE
    assert position != HumanNatureView.MASSIVELY_MODULAR
    assert len(CORE_SYSTEMS) == 4   # small number — not hundreds of modules


def test_example_core_knowledge_errors() -> None:
    """Every domain has systematic failure modes when world violates core assumptions."""
    domains_with_errors = {e.domain for e in CORE_KNOWLEDGE_ERRORS}
    # all four confirmed domains have documented failure modes
    for system in CORE_SYSTEMS:
        assert system.domain in domains_with_errors


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific infant looking-time paradigm details — behavioral methodology; code adds no insight over text description
# uncovered: violation-of-expectation vs. preferential-looking distinction — experimental design nuance; not a data structure
# uncovered: Piraha and Munduruku cross-cultural case studies — empirical argument; better conveyed in prose than code
# uncovered: mirror neuron physiology (Rizzolatti et al., 2002) — neuroscience substrate; not computational
# uncovered: conceptual change in children (Carey 1985, 2001) — developmental trajectory; covered qualitatively via CognitiveBuildingBlock
# uncovered: inter-group contact moderation of bias (Pettigrew & Tropp, 2006) — social intervention; not a cognitive architecture point
