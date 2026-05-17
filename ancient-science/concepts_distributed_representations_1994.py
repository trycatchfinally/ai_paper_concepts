"""
Zhang & Norman (1994) — "Representations in Distributed Cognitive Tasks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import FrozenSet, NamedTuple, Optional


# ── Core taxonomy: where information lives ────────────────────────────────────

class RepresentationLocus(Enum):
    """Paper §"Distributed Representations": every piece of task information
    resides in one of two spaces — internal (mind) or external (world)."""
    INTERNAL = auto()   # propositions, schemas, mental images, connectionist nets
    EXTERNAL = auto()   # physical symbols, embedded constraints, spatial layouts


class PropertyScale(Enum):
    """Paper §"Dimensional Representations": whether a physical property carries
    ordinal or only nominal information — determines if a dimension can be external."""
    ORDINAL  = auto()   # size, ordered location: ordinal relation perceptually available
    NOMINAL  = auto()   # color (arbitrary), unordered label: order must be memorized


class PropertyModality(Enum):
    """Paper §"Dimensional Representations" / Experiment 3: visual vs. spatial
    properties differ anatomically (ventral vs. dorsal pathway) and cognitively."""
    VISUAL   = auto()   # size, color, texture, shape — processed in temporal cortex
    SPATIAL  = auto()   # location — processed in parietal cortex; supports conjunction


# ── Representation effect ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class AbstractTaskStructure:
    """The referent shared by all isomorphic representations of a task.
    Paper §"Representational Effect": isomorphic representations of the same
    abstract structure can cause dramatically different cognitive behaviors."""
    description: str   # e.g., "Tower of Hanoi problem space"


@dataclass(frozen=True)
class Representation:
    """Paper §"Distributed Representations": a representing world (internal
    or external) that maps onto an abstract task structure."""
    locus:            RepresentationLocus
    medium:           str                  # e.g., "disk sizes", "written rule", "physical constraint"
    referent:         AbstractTaskStructure


@dataclass
class DistributedRepresentationalSpace:
    """Paper Fig. 1 / §"Distributed Representations": the full representational
    system of a distributed cognitive task.  The conjunction of internal and
    external representational spaces constitutes the abstract task space."""
    internal_reps: list[Representation] = field(default_factory=list)  # reside in person's mind
    external_reps: list[Representation] = field(default_factory=list)  # reside in the world

    def abstract_task_space(self) -> FrozenSet[AbstractTaskStructure]:
        """Conjunction of internal and external spaces (paper Fig. 5)."""
        all_referents = {r.referent for r in self.internal_reps + self.external_reps}
        return frozenset(all_referents)


# ── Rules: internal vs. external ─────────────────────────────────────────────

@dataclass(frozen=True)
class Rule:
    """Paper §"Rule Representations": a constraint on legal moves.
    Internal rules are memorized; external rules are embedded in physical
    configurations and can be perceived/followed without explicit formulation."""
    label:       str                   # e.g., "Rule 1", "Rule 2"
    description: str
    locus:       RepresentationLocus   # internal = stated/memorized; external = physically embedded

    @property
    def is_external(self) -> bool:
        return self.locus == RepresentationLocus.EXTERNAL


# Standard Tower of Hanoi rules (paper §"Rule Representations")
RULE_1 = Rule("R1", "Only one disk can be transferred at a time.",                    RepresentationLocus.INTERNAL)
RULE_2 = Rule("R2", "A disk can only be transferred to a pole where it will be largest.", RepresentationLocus.INTERNAL)
RULE_3 = Rule("R3", "Only the largest disk on a pole can be transferred.",             RepresentationLocus.INTERNAL)
RULE_4 = Rule("R4", "Smallest and largest cannot share a pole unless medium is also there.", RepresentationLocus.INTERNAL)


def make_external(rule: Rule) -> Rule:
    """Shift a rule from internal to external by embedding it in physical
    constraints — paper §"Rule Representations" and Experiment 2."""
    return Rule(rule.label, rule.description, RepresentationLocus.EXTERNAL)


# ── Problem space constructed by rules ────────────────────────────────────────

@dataclass(frozen=True)
class ProblemSpace:
    """Paper §"Problem Space Structures" / Fig. 4: the set of states and legal
    transitions determined by a particular rule set.  The same abstract goal
    can be served by different problem spaces (different rule sets).

    Internal rules → internal problem space (processed in working memory).
    External rules → external problem space (constrained by physics).
    Both           → distributed problem space (paper Fig. 5)."""
    rules:          FrozenSet[Rule]
    internal_space: bool   # True if any rules are internal
    external_space: bool   # True if any rules are external

    @classmethod
    def from_rules(cls, rules: list[Rule]) -> "ProblemSpace":
        rule_set = frozenset(rules)
        return cls(
            rules          = rule_set,
            internal_space = any(not r.is_external for r in rule_set),
            external_space = any(r.is_external for r in rule_set),
        )

    @property
    def is_distributed(self) -> bool:
        """Paper Fig. 5: distributed when both internal and external components present."""
        return self.internal_space and self.external_space

    @property
    def n_internal_rules(self) -> int:
        return sum(1 for r in self.rules if not r.is_external)


# ── Hierarchical representation of a task ─────────────────────────────────────

class HierarchyLevel(Enum):
    """Paper Fig. 8 / §"Hierarchical Representation of the TOH": four nested
    levels of representation for the Tower of Hanoi.  Each level has its own
    abstract structure that can be implemented by different isomorphic reps."""
    PROBLEM_SPACE  = 4   # highest: which rules are in play, how constrained is the space?
    RULE           = 3   # given a rule set, how are rules distributed (internal vs. external)?
    DIMENSIONAL    = 2   # which physical properties encode ordinal/nominal dimensions?
    OBJECT         = 1   # lowest: which specific objects instantiate the dimensions?


@dataclass(frozen=True)
class IsomorphicRepresentation:
    """Paper §"Representational Analysis": two reps are isomorphic at a given
    level if they share the same abstract structure at that level, regardless of
    how they differ at lower levels.  Different isomorphs can cause dramatically
    different cognitive behaviors — the representational effect."""
    level:       HierarchyLevel
    description: str


# ── Dimensional representations: ordinal and nominal ─────────────────────────

@dataclass(frozen=True)
class Dimension:
    """Paper §"Dimensional Representations": the TOH has exactly two dimensions.
    Ordinal: encodes ordering constraints (which object is 'largest').
    Nominal: encodes categorical placement (which location/position).

    The scale and modality of the physical property used to represent each
    dimension determines whether it is internal or external (§Dimensional Reps)."""
    name:     str             # "ordinal" or "nominal"
    prop:     str             # physical property used: e.g., "size", "location", "color"
    scale:    PropertyScale   # ORDINAL → can be external; NOMINAL → must be internal for ordinal info
    modality: PropertyModality

    @property
    def locus(self) -> RepresentationLocus:
        """Paper §"Dimensional Representations": ordinal information can only be
        represented externally when the physical property itself carries ordinal
        structure (sizes, ordered locations).  Colors have arbitrary order → internal."""
        if self.scale == PropertyScale.ORDINAL:
            return RepresentationLocus.EXTERNAL
        return RepresentationLocus.INTERNAL   # nominal scale → order must be memorized


# The nine isomorphs in Experiment 3 (paper Fig. 14) arise from crossing
# three property choices for each of the two dimensions:
#   ordinal × nominal ∈ {size, location, color}²  →  9 combinations

class PropertyType(Enum):
    SIZE     = "size"
    LOCATION = "location"
    COLOR    = "color"

def make_ordinal_dimension(prop: PropertyType) -> Dimension:
    """Paper §"Dimensional Representations": sizes and (ordered) locations
    represent ordinal info externally; colors represent it internally."""
    scale    = PropertyScale.ORDINAL   if prop in (PropertyType.SIZE, PropertyType.LOCATION) else PropertyScale.NOMINAL
    modality = PropertyModality.SPATIAL if prop == PropertyType.LOCATION else PropertyModality.VISUAL
    return Dimension(name="ordinal", prop=prop.value, scale=scale, modality=modality)

def make_nominal_dimension(prop: PropertyType) -> Dimension:
    """Paper §"Dimensional Representations": nominal dimension can always be
    represented externally because ordinal scale ⊇ nominal scale."""
    modality = PropertyModality.SPATIAL if prop == PropertyType.LOCATION else PropertyModality.VISUAL
    return Dimension(name="nominal", prop=prop.value, scale=PropertyScale.NOMINAL, modality=modality)


# ── Experiment results (summary) ──────────────────────────────────────────────

class DifficultyOrder(NamedTuple):
    """Encodes the key empirical finding from each experiment as a ranked list
    of condition labels (easiest first)."""
    experiment: str
    conditions_easiest_first: list[str]
    note: str


# Experiment 1A — internal rules only; non-monotonic difficulty (paper §Exp 1A)
EXP_1A = DifficultyOrder(
    experiment              = "1A: Problem Space Structures (internal rules)",
    conditions_easiest_first= ["II", "II3", "II234", "II23"],
    note                    = "Hardest is intermediate II23, not most constrained — "
                              "working memory load for rules competes with planning.",
)

# Experiment 1B — external rules; monotonically increasing difficulty (paper §Exp 1B)
EXP_1B = DifficultyOrder(
    experiment              = "1B: Problem Space Structures (external rules)",
    conditions_easiest_first= ["II", "II-E3", "II-E23", "II-E234"],
    note                    = "More external rules → more constrained space → harder for planning; "
                              "no working-memory load from external rules.",
)

# Experiment 2 — distributed rule representation; more external = easier (paper §Exp 2)
EXP_2 = DifficultyOrder(
    experiment              = "2: Distributed Rule Representations",
    conditions_easiest_first= ["II-E23", "II2-E3", "II23"],
    note                    = "External rules are error-proof (perceptually available); "
                              "externalizing Rule 2 supports recursive strategy discovery.",
)

# Experiment 3 — dimensional representations; spatial > visual (paper §Exp 3)
EXP_3 = DifficultyOrder(
    experiment              = "3: Dimensional Representations (ordinal)",
    conditions_easiest_first= ["O(location)", "O(size)", "O(color)"],
    note                    = "Spatial dimension (location) best for both ordinal and nominal; "
                              "avoids extra cross-referencing step between separate visual maps.",
)


# ── Properties of external representations (paper §General Discussion) ───────

EXTERNAL_REP_PROPERTIES: list[tuple[int, str]] = [
    # (property_number, description)  — paper §"Nature of External Representations"
    (1, "Memory aids: goal states need not be memorized when placed in the environment."),
    (2, "Directly perceivable information: rules embedded in physics can be followed "
        "without being explicitly formulated (affordances, Gibson 1979)."),
    (3, "Anchor and structure cognitive behavior: physical constraints prohibit illegal "
        "actions, constructing an external problem space."),
    (4, "Change the nature of the task: same abstract structure, different cognitive "
        "processes.  System view vs. person view (Norman 1991)."),
    (5, "Indispensable part of the representational system of any distributed cognitive task."),
]


# ── Representational analysis methodology ────────────────────────────────────

def representational_analysis(
    task_name: str,
    rule_sets: list[list[Rule]],
) -> dict[HierarchyLevel, list[str]]:
    """Paper §"Representational Analysis": decompose a task's representation
    into hierarchical levels so that isomorphic variants at each level can be
    compared independently.

    Strategy: identify the abstract structure at each level, then enumerate
    the isomorphic realizations at that level while holding lower levels fixed.
    Returns a dict mapping each level to a list of candidate variants."""
    variants: dict[HierarchyLevel, list[str]] = {lvl: [] for lvl in HierarchyLevel}
    for rules in rule_sets:
        space = ProblemSpace.from_rules(rules)
        label = f"{task_name}[{','.join(r.label for r in rules)}]"
        if space.is_distributed:
            variants[HierarchyLevel.RULE].append(label + " (distributed)")
        else:
            variants[HierarchyLevel.RULE].append(label + " (pure internal)" if space.internal_space else label + " (pure external)")
        variants[HierarchyLevel.PROBLEM_SPACE].append(label + f" ({space.n_internal_rules} internal rules)")
    return variants


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_representation_locus() -> None:
    # External rules need not be stated; they are embedded in physical structure.
    r2 = RULE_2
    r2_ext = make_external(r2)
    assert r2.locus == RepresentationLocus.INTERNAL
    assert r2_ext.is_external
    assert r2_ext.label == "R2"


def test_example_distributed_representational_space() -> None:
    # The standard TOH has two internal rules (1, 2) and one external rule (3).
    abstract = AbstractTaskStructure("Tower of Hanoi")
    int_rep = Representation(RepresentationLocus.INTERNAL, "memorized rules 1 & 2", abstract)
    ext_rep = Representation(RepresentationLocus.EXTERNAL, "physical disk-stacking constraint (rule 3)", abstract)
    space = DistributedRepresentationalSpace(
        internal_reps=[int_rep],
        external_reps=[ext_rep],
    )
    assert abstract in space.abstract_task_space()


def test_example_problem_space_is_distributed() -> None:
    # II2-E3 condition: Rules 1 & 2 internal, Rule 3 external → distributed problem space.
    r3_ext = make_external(RULE_3)
    ps = ProblemSpace.from_rules([RULE_1, RULE_2, r3_ext])
    assert ps.is_distributed
    assert ps.n_internal_rules == 2


def test_example_dimension_locus() -> None:
    # Sizes carry ordinal info perceptually → external ordinal dimension.
    # Colors require memorized order → internal ordinal dimension.
    ord_size  = make_ordinal_dimension(PropertyType.SIZE)
    ord_color = make_ordinal_dimension(PropertyType.COLOR)
    assert ord_size.locus  == RepresentationLocus.EXTERNAL
    assert ord_color.locus == RepresentationLocus.INTERNAL


def test_example_spatial_advantage() -> None:
    # Experiment 3: location (spatial) outperforms size and color for both
    # ordinal and nominal dimensions.  Spatial properties avoid cross-referencing
    # between separate feature maps (paper §"Why were locations so special?").
    ord_loc   = make_ordinal_dimension(PropertyType.LOCATION)
    ord_size  = make_ordinal_dimension(PropertyType.SIZE)
    ord_color = make_ordinal_dimension(PropertyType.COLOR)
    assert ord_loc.modality   == PropertyModality.SPATIAL
    assert ord_size.modality  == PropertyModality.VISUAL
    assert ord_color.modality == PropertyModality.VISUAL


def test_example_difficulty_order_experiment_2() -> None:
    # More external rules → easier problem (paper §Exp 2 results).
    assert EXP_2.conditions_easiest_first[0] == "II-E23"   # most external rules
    assert EXP_2.conditions_easiest_first[-1] == "II23"    # all internal rules


def test_example_representational_analysis() -> None:
    # Decompose TOH at the rule-representation level.
    r3_ext = make_external(RULE_3)
    variants = representational_analysis(
        "TOH",
        [[RULE_1, RULE_2, RULE_3], [RULE_1, RULE_2, r3_ext]],
    )
    assert len(variants[HierarchyLevel.RULE]) == 2


def test_example_external_rep_properties() -> None:
    # Paper enumerates exactly five properties of external representations.
    assert len(EXTERNAL_REP_PROPERTIES) == 5
    numbers = [p[0] for p in EXTERNAL_REP_PROPERTIES]
    assert numbers == [1, 2, 3, 4, 5]


def test_example_nine_isomorphs() -> None:
    # Experiment 3 crosses three property types × two dimensions → 9 conditions.
    props = list(PropertyType)
    isomorphs: list[tuple[Dimension, Dimension]] = [
        (make_ordinal_dimension(o), make_nominal_dimension(n))
        for o in props
        for n in props
    ]
    assert len(isomorphs) == 9


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal abstract structure of TOH (Fig. 7 algebra) — mathematical notation
#   (OBJi = (Oi, Nj), OP, Rule predicates) adds little insight beyond the dataclass model above
# uncovered: Experiment 4 (object representations level) — paper notes effects here are
#   smaller than at higher levels; not described in detail in the extract
# uncovered: sociohistorical approach (Vygotsky, Leontiev, Luria) comparison — §Related Approaches;
#   contextual framing, not a modeled contribution
# uncovered: situated cognition and diagrammatic reasoning comparisons — background literature survey
# uncovered: working-memory load model for Experiment 1A non-monotonicity — proposed as
#   interpretation, not formalized; would require a separate cognitive architecture to model
# uncovered: recursive strategy (move smallest first) discovery rates by condition — quantitative
#   result (16/18 for II-E23 vs 11/18 for II23), not a structure to model in code
