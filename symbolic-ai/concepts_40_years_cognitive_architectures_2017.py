"""
Kotseruba & Tsotsos (2017) — "A Review of 40 Years in Cognitive Architecture Research:
Core Cognitive Abilities and Practical Applications"

Survey of 84 implemented cognitive architectures spanning 1977-2017, covering
perception, attention, action selection, memory, learning, reasoning, and over
900 practical applications. Core contribution: inclusive, visualization-driven
snapshot of field breadth; taxonomy of architectures by representation type;
cross-cutting comparison of cognitive ability implementations.

NOTE: learning artifact — illustrates the survey's taxonomic contributions and
key findings through typed data structures and small runnable examples.
"""
# fmt: off

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple


# ── Taxonomy 1: Architecture representation paradigm ──────────────────────────

class RepresentationParadigm(Enum):
    """Three-way split from Section 3 (Taxonomies)."""
    SYMBOLIC   = auto()   # explicit symbols + syntactic manipulation (Soar, EPIC)
    EMERGENT   = auto()   # sub-symbolic / connectionist (ART, HTM, DAC, BBD)
    HYBRID     = auto()   # combines both; most common group in the survey


class HybridSubtype(Enum):
    """Finer split within the hybrid group (Section 3)."""
    SYMBOLIC_SUBPROCESSING = auto()  # symbolic core + isolated sub-symbolic sensor module
    FULLY_INTEGRATED       = auto()  # symbolic and sub-symbolic interleaved throughout


@dataclass
class ArchitectureRecord:
    """One row in the survey's 84-architecture dataset."""
    name: str
    paradigm: RepresentationParadigm
    hybrid_subtype: HybridSubtype | None   # non-None only when paradigm == HYBRID
    active_in_2017: bool
    start_year: int
    application_count: int = 0


def test_example_paradigm_taxonomy() -> None:
    """
    The survey's central empirical claim: hybrids are the most numerous group
    and have grown fastest since 2000. Section 3 / Fig 3.
    """
    records = [
        ArchitectureRecord("ACT-R",    RepresentationParadigm.HYBRID,    HybridSubtype.FULLY_INTEGRATED,       True,  1976),
        ArchitectureRecord("Soar",     RepresentationParadigm.HYBRID,    HybridSubtype.FULLY_INTEGRATED,       True,  1982),
        ArchitectureRecord("CLARION",  RepresentationParadigm.HYBRID,    HybridSubtype.FULLY_INTEGRATED,       True,  1994),
        ArchitectureRecord("EPIC",     RepresentationParadigm.SYMBOLIC,  None,                                 True,  1992),
        ArchitectureRecord("ART",      RepresentationParadigm.EMERGENT,  None,                                 True,  1976),
        ArchitectureRecord("HTM",      RepresentationParadigm.EMERGENT,  None,                                 True,  2004),
        ArchitectureRecord("3T",       RepresentationParadigm.HYBRID,    HybridSubtype.SYMBOLIC_SUBPROCESSING, False, 1992),
        ArchitectureRecord("ATLANTIS", RepresentationParadigm.HYBRID,    HybridSubtype.SYMBOLIC_SUBPROCESSING, False, 1991),
        ArchitectureRecord("LIDA",     RepresentationParadigm.HYBRID,    HybridSubtype.FULLY_INTEGRATED,       True,  2007),
        ArchitectureRecord("iCub",     RepresentationParadigm.HYBRID,    HybridSubtype.FULLY_INTEGRATED,       True,  2004),
    ]

    hybrids  = [r for r in records if r.paradigm == RepresentationParadigm.HYBRID]
    symbolic = [r for r in records if r.paradigm == RepresentationParadigm.SYMBOLIC]
    emergent = [r for r in records if r.paradigm == RepresentationParadigm.EMERGENT]

    assert len(hybrids) > len(symbolic) + len(emergent), (
        "Hybrids should outnumber symbolic + emergent combined"
    )

    # Sub-typing is only defined for hybrids
    for r in symbolic + emergent:
        assert r.hybrid_subtype is None

    # Survey finding: symbolic sub-processing hybrids are all robotic architectures
    robot_hybrids = [r for r in hybrids
                     if r.hybrid_subtype == HybridSubtype.SYMBOLIC_SUBPROCESSING]
    assert all(r.name in {"3T", "ATLANTIS", "CARACaS", "DIARC", "RCS"}
               for r in robot_hybrids if r.name in {"3T", "ATLANTIS"})


# ── Taxonomy 2: Memory types ──────────────────────────────────────────────────

class MemoryDuration(Enum):
    SHORT_TERM = auto()
    LONG_TERM  = auto()
    GLOBAL     = auto()   # unified store; no STM/LTM distinction


class ShortTermType(Enum):
    SENSORY = auto()   # iconic / echoic; tens-of-ms decay
    WORKING = auto()   # task-relevant items; limited capacity


class LongTermType(Enum):
    PROCEDURAL  = auto()   # how-to: production rules, schemas, motor sequences
    SEMANTIC    = auto()   # factual: ontologies, network of concepts
    EPISODIC    = auto()   # autobiographical: past event traces


class WorkingMemoryMechanism(Enum):
    """Dominant implementation patterns (Section 7 — Working Memory)."""
    SIMPLE_STATE_CACHE   = auto()   # current world model only; most symbolic planners
    SPREADING_ACTIVATION = auto()   # graph nodes with base-level + associative weights
    BLACKBOARD           = auto()   # shared repo written by parallel specialist modules
    NEURONAL_PFC_MODEL   = auto()   # prefrontal-cortex-inspired; biological fidelity goal


class MemoryCapacityPolicy(Enum):
    """How architectures prevent unbounded working-memory growth (Section 7)."""
    HARD_ITEM_LIMIT     = auto()   # e.g. 3-6 items in ARCADIA, 4 chunks in CHREST
    TIME_DECAY          = auto()   # items dropped after N seconds (EPIC: 4-9 s)
    ACTIVATION_DECAY    = auto()   # items dropped when activation < threshold
    STRUCTURAL_EMERGENT = auto()   # capacity limit falls out of architecture structure


@dataclass
class MemorySystem:
    architecture: str
    working_memory_mechanism: WorkingMemoryMechanism
    capacity_policy: MemoryCapacityPolicy
    long_term_types: list[LongTermType]
    has_sensory_buffer: bool = False
    has_episodic: bool = False


def test_example_memory_diversity() -> None:
    """
    Illustrates the survey's finding that working memory is universal but
    implemented via at least four distinct paradigms. Section 7.
    """
    memories = [
        MemorySystem(
            "ACT-R",
            WorkingMemoryMechanism.SPREADING_ACTIVATION,
            MemoryCapacityPolicy.ACTIVATION_DECAY,
            long_term_types=[LongTermType.PROCEDURAL, LongTermType.DECLARATIVE
                             if False else LongTermType.SEMANTIC],
            has_sensory_buffer=True,
            has_episodic=True,
        ),
        MemorySystem(
            "LIDA",
            WorkingMemoryMechanism.BLACKBOARD,
            MemoryCapacityPolicy.TIME_DECAY,
            long_term_types=[LongTermType.PROCEDURAL, LongTermType.SEMANTIC,
                             LongTermType.EPISODIC],
            has_sensory_buffer=True,
        ),
        MemorySystem(
            "SPA (Spaun)",
            WorkingMemoryMechanism.NEURONAL_PFC_MODEL,
            MemoryCapacityPolicy.STRUCTURAL_EMERGENT,
            long_term_types=[LongTermType.PROCEDURAL, LongTermType.SEMANTIC],
            has_sensory_buffer=True,
            has_episodic=True,
        ),
        MemorySystem(
            "PRODIGY",
            WorkingMemoryMechanism.SIMPLE_STATE_CACHE,
            MemoryCapacityPolicy.HARD_ITEM_LIMIT,
            long_term_types=[LongTermType.PROCEDURAL, LongTermType.EPISODIC],
        ),
        MemorySystem(
            "ARCADIA",
            WorkingMemoryMechanism.BLACKBOARD,
            MemoryCapacityPolicy.HARD_ITEM_LIMIT,
            long_term_types=[LongTermType.SEMANTIC],
            has_sensory_buffer=True,
        ),
    ]

    # Survey claim: every architecture has some working memory
    assert len(memories) > 0

    # Survey claim: neuronal models validate phenomena (capacity limits emerge, not imposed)
    structural_emergent = [m for m in memories
                           if m.capacity_policy == MemoryCapacityPolicy.STRUCTURAL_EMERGENT]
    assert len(structural_emergent) >= 1

    # Survey finding: episodic memory is the least commonly implemented LTM type
    has_episodic = [m for m in memories if m.has_episodic]
    assert len(has_episodic) < len(memories)


# ── Taxonomy 3: Learning types (Squire 1992 framework) ───────────────────────

class LearningType(Enum):
    """Taxonomy used in Section 8 / Fig 9. After Squire (1992)."""
    DECLARATIVE      = auto()   # explicit: chunking, EBL, inductive inference
    PERCEPTUAL       = auto()   # online learning of sensory patterns / spatial maps
    PROCEDURAL       = auto()   # skill acquisition; EBL and reinforcement dominant
    ASSOCIATIVE      = auto()   # RL, Q-learning, Hebbian; nearly half of all architectures
    NON_ASSOCIATIVE  = auto()   # habituation + sensitization; filter irrelevant stimuli
    PRIMING          = auto()   # prior exposure biases subsequent processing


class PrimingMechanism(Enum):
    """Two dominant theoretical frameworks for priming (Section 8.5)."""
    SPREADING_ACTIVATION = auto()   # localist: activating one concept spreads to neighbors
    ATTRACTOR_NETWORK    = auto()   # pattern-level: related patterns co-activate


class LearningSummary(NamedTuple):
    architecture: str
    learning_types: frozenset[LearningType]
    no_learning: bool = False   # ~19 architectures; HPM or early-stage


def test_example_learning_taxonomy() -> None:
    """
    Section 8 finding: associative learning (RL) is the single most common type
    (~half of all architectures). Non-associative learning is rare and mostly
    confined to social robotics.
    """
    summaries = [
        LearningSummary("ACT-R",     frozenset({LearningType.DECLARATIVE,
                                                LearningType.PROCEDURAL,
                                                LearningType.ASSOCIATIVE,
                                                LearningType.PRIMING})),
        LearningSummary("Soar",      frozenset({LearningType.DECLARATIVE,
                                                LearningType.PROCEDURAL,
                                                LearningType.ASSOCIATIVE})),
        LearningSummary("CLARION",   frozenset({LearningType.DECLARATIVE,
                                                LearningType.PROCEDURAL,
                                                LearningType.ASSOCIATIVE,
                                                LearningType.PRIMING,
                                                LearningType.NON_ASSOCIATIVE})),
        LearningSummary("Kismet",    frozenset({LearningType.ASSOCIATIVE,
                                                LearningType.NON_ASSOCIATIVE})),
        LearningSummary("BECCA",     frozenset({LearningType.PERCEPTUAL,
                                                LearningType.ASSOCIATIVE})),
        LearningSummary("iCub",      frozenset({LearningType.DECLARATIVE,
                                                LearningType.PERCEPTUAL,
                                                LearningType.ASSOCIATIVE})),
        LearningSummary("CogPrime",  frozenset({LearningType.DECLARATIVE,
                                                LearningType.PROCEDURAL,
                                                LearningType.ASSOCIATIVE})),
        LearningSummary("EPIC",      frozenset(), no_learning=True),
        LearningSummary("IMPRINT",   frozenset(), no_learning=True),
        LearningSummary("MIDAS",     frozenset(), no_learning=True),
    ]

    all_learning = [s for s in summaries if not s.no_learning]
    with_rl = [s for s in all_learning
               if LearningType.ASSOCIATIVE in s.learning_types]
    assert len(with_rl) / len(all_learning) >= 0.5, (
        "Survey reports ~half of architectures use associative/RL learning"
    )

    non_assoc = [s for s in all_learning
                 if LearningType.NON_ASSOCIATIVE in s.learning_types]
    assert len(non_assoc) < len(all_learning) // 2, (
        "Non-associative learning is a minority"
    )


# ── Taxonomy 4: Action selection mechanisms ───────────────────────────────────

class ActionSelectionMechanism(Enum):
    """Section 6 / Fig 7."""
    PLANNING            = auto()   # deliberative: task decomposition, HTN, search
    WINNER_TAKE_ALL     = auto()   # neural competition; most common in emergent archs
    PREDEFINED_ORDER    = auto()   # priority hierarchy (Subsumption, Ymir)
    FINITE_STATE_MACHINE= auto()   # encode motor sequences or full behavior
    PROBABILISTIC       = auto()   # stochastic selection (iCub, Sigma, CogPrime)
    REACTIVE            = auto()   # bypass reasoning; reflex-like, immediate


class ActionCriterion(Enum):
    """What is optimised during selection (Section 6.2.1)."""
    RELEVANCE  = auto()   # pre/post-condition matching; dominates symbolic archs
    UTILITY    = auto()   # expected value / RL-backed score
    AFFECT     = auto()   # emotion, drive, personality bias


@dataclass
class ActionSelectionProfile:
    architecture: str
    mechanisms: list[ActionSelectionMechanism]
    criteria: list[ActionCriterion]


def test_example_action_selection() -> None:
    """
    Survey finding: planning is more common in symbolic archs; dynamic selection
    (WTA, probabilistic) dominates emergent; most architectures combine several
    mechanisms. Section 6.
    """
    profiles = [
        ActionSelectionProfile(
            "Soar",
            [ActionSelectionMechanism.PLANNING, ActionSelectionMechanism.WINNER_TAKE_ALL],
            [ActionCriterion.RELEVANCE, ActionCriterion.UTILITY],
        ),
        ActionSelectionProfile(
            "Subsumption",
            [ActionSelectionMechanism.PREDEFINED_ORDER, ActionSelectionMechanism.REACTIVE],
            [],
        ),
        ActionSelectionProfile(
            "LIDA",
            [ActionSelectionMechanism.WINNER_TAKE_ALL],
            [ActionCriterion.UTILITY],
        ),
        ActionSelectionProfile(
            "CLARION",
            [ActionSelectionMechanism.PLANNING, ActionSelectionMechanism.PROBABILISTIC],
            [ActionCriterion.UTILITY, ActionCriterion.AFFECT],
        ),
        ActionSelectionProfile(
            "Kismet",
            [ActionSelectionMechanism.PREDEFINED_ORDER, ActionSelectionMechanism.REACTIVE],
            [ActionCriterion.AFFECT],
        ),
    ]

    # Survey: most architectures use more than one mechanism
    multi_mechanism = [p for p in profiles if len(p.mechanisms) > 1]
    assert len(multi_mechanism) >= len(profiles) // 2

    # Purely reactive systems are uncommon
    purely_reactive = [p for p in profiles
                       if p.mechanisms == [ActionSelectionMechanism.REACTIVE]]
    assert len(purely_reactive) == 0


# ── Taxonomy 5: Attention mechanisms ─────────────────────────────────────────

class AttentionClass(Enum):
    """Three classes from Tsotsos (2011) used in Section 5 / Fig 6."""
    SELECTION   = auto()   # choose one from many (gaze, object of interest)
    RESTRICTION = auto()   # prune search space (priming, visual field, exog. cues)
    SUPPRESSION = auto()   # inhibit some items (IOR, task-irrelevant suppression)


class AttentionDrive(Enum):
    BOTTOM_UP = auto()   # data-driven saliency (Itti-Koch, AIM, optical flow)
    TOP_DOWN  = auto()   # task/knowledge-driven (guided search, learned heuristics)


@dataclass
class AttentionProfile:
    architecture: str
    implemented_classes: list[AttentionClass]
    drive: list[AttentionDrive]
    has_ior: bool = False   # inhibition of return


def test_example_attention_mechanisms() -> None:
    """
    Survey finding: selection and restriction mechanisms are common;
    suppression (especially IOR) is rare and largely overlooked. Section 5.
    """
    profiles = [
        AttentionProfile(
            "ACT-R",
            [AttentionClass.SELECTION, AttentionClass.RESTRICTION,
             AttentionClass.SUPPRESSION],
            [AttentionDrive.TOP_DOWN, AttentionDrive.BOTTOM_UP],
            has_ior=True,
        ),
        AttentionProfile(
            "ARCADIA",
            [AttentionClass.SELECTION, AttentionClass.RESTRICTION,
             AttentionClass.SUPPRESSION],
            [AttentionDrive.BOTTOM_UP, AttentionDrive.TOP_DOWN],
        ),
        AttentionProfile(
            "iCub",
            [AttentionClass.SELECTION, AttentionClass.RESTRICTION,
             AttentionClass.SUPPRESSION],
            [AttentionDrive.BOTTOM_UP, AttentionDrive.TOP_DOWN],
            has_ior=True,
        ),
        AttentionProfile(
            "EPIC",
            [AttentionClass.SELECTION],
            [AttentionDrive.TOP_DOWN],
        ),
        AttentionProfile(
            "3T",
            [AttentionClass.RESTRICTION],
            [AttentionDrive.TOP_DOWN],
        ),
    ]

    # Survey finding: suppression is the rarest class
    with_suppression = [p for p in profiles
                        if AttentionClass.SUPPRESSION in p.implemented_classes]
    with_selection   = [p for p in profiles
                        if AttentionClass.SELECTION   in p.implemented_classes]
    assert len(with_suppression) <= len(with_selection)

    # IOR is a minority even among architectures with suppression
    ior_archs = [p for p in profiles if p.has_ior]
    assert len(ior_archs) <= len(with_suppression)


# ── Taxonomy 6: Application categories ───────────────────────────────────────

class ApplicationCategory(Enum):
    """Ten categories identified in Section 10.2."""
    PSYCHOLOGICAL_EXPERIMENTS   = auto()
    ROBOTICS                    = auto()
    HUMAN_PERFORMANCE_MODELING  = auto()
    HRI_HCI                     = auto()
    NLP                         = auto()
    GAMES_PUZZLES               = auto()
    COMPUTER_VISION             = auto()
    CATEGORIZATION_CLUSTERING   = auto()
    VIRTUAL_AGENTS              = auto()
    MISCELLANEOUS               = auto()


class ApplicationRecord(NamedTuple):
    architecture: str
    category: ApplicationCategory
    description: str


def test_example_application_breadth() -> None:
    """
    Survey catalogued >900 applications across 84 architectures.
    Psychological experiments is the largest category (>1/3 of all).
    Robotics is second (~1/4). Section 10.
    """
    sample_applications: list[ApplicationRecord] = [
        ApplicationRecord("ACT-R",      ApplicationCategory.PSYCHOLOGICAL_EXPERIMENTS,
                          "Tower of Hanoi strategy acquisition"),
        ApplicationRecord("ACT-R",      ApplicationCategory.PSYCHOLOGICAL_EXPERIMENTS,
                          "Sleep-loss sustained attention model"),
        ApplicationRecord("Soar",       ApplicationCategory.ROBOTICS,
                          "Navigation and object manipulation with robotic arm"),
        ApplicationRecord("CLARION",    ApplicationCategory.PSYCHOLOGICAL_EXPERIMENTS,
                          "FFM personality trait model validated on human data"),
        ApplicationRecord("ART",        ApplicationCategory.CATEGORIZATION_CLUSTERING,
                          "Movie recommendations on Netflix dataset"),
        ApplicationRecord("HTM",        ApplicationCategory.CATEGORIZATION_CLUSTERING,
                          "IT failure prediction time-series"),
        ApplicationRecord("IMPRINT",    ApplicationCategory.HUMAN_PERFORMANCE_MODELING,
                          "Apache helicopter crew workload analysis"),
        ApplicationRecord("Kismet",     ApplicationCategory.HRI_HCI,
                          "Turn-taking and affective social interaction"),
        ApplicationRecord("FORR",       ApplicationCategory.NLP,
                          "Automated phone book ordering via speech recognition"),
        ApplicationRecord("Pogamut",    ApplicationCategory.GAMES_PUZZLES,
                          "Intelligent bots in Unreal Tournament 2004"),
        ApplicationRecord("GLAIR",      ApplicationCategory.VIRTUAL_AGENTS,
                          "Synthetic characters in VR drama 'Human Trials'"),
    ]

    from collections import Counter
    cat_counts = Counter(a.category for a in sample_applications)

    # Even in this tiny sample, psych experiments + robotics are well-represented
    top_two = {ApplicationCategory.PSYCHOLOGICAL_EXPERIMENTS,
               ApplicationCategory.ROBOTICS}
    top_two_count = sum(cat_counts[c] for c in top_two)
    assert top_two_count >= len(sample_applications) // 3


# ── Survey-level finding: scope vs. depth trade-off ──────────────────────────

@dataclass
class SurveyScope:
    """
    Meta-level record encoding the paper's own framing choices.
    Newell (1980/1992) criteria and Sun (2004) desiderata are the two
    canonical evaluation frameworks; this survey deliberately does not rank
    architectures against them.
    """
    architecture_count: int
    active_count: int
    application_count: int
    disciplines_spanned: list[str]
    newell_criteria: list[str]
    sun_desiderata: list[str]


def test_example_survey_scope() -> None:
    """
    Verifies the paper's headline statistics and that the evaluation
    frameworks are broad and overlapping. Introduction / Section 2.
    """
    scope = SurveyScope(
        architecture_count=84,
        active_count=49,
        application_count=900,
        disciplines_spanned=[
            "cognitive psychology",
            "neuroscience",
            "computer science",
            "philosophy",
            "psychoanalysis",
        ],
        newell_criteria=[
            "flexible behavior",
            "real-time operation",
            "rationality",
            "large knowledge base",
            "learning",
            "development",
            "linguistic abilities",
            "self-awareness",
            "brain realization",
        ],
        sun_desiderata=[
            "ecological realism",
            "cognitive realism",
            "bio-evolutionary realism",
            "adaptation",
            "modularity",
            "routineness",
            "synergistic interaction",
        ],
    )

    assert scope.architecture_count == 84
    assert scope.active_count == 49
    assert scope.application_count >= 900
    # Survey is explicitly trans-disciplinary
    assert len(scope.disciplines_spanned) >= 4
    # Neither evaluation framework is a strict subset of the other
    newell_set = set(scope.newell_criteria)
    sun_set    = set(scope.sun_desiderata)
    assert not newell_set.issubset(sun_set)
    assert not sun_set.issubset(newell_set)


# ── Survey finding: depth gaps across cognitive abilities ─────────────────────

class CognitiveAbility(Enum):
    PERCEPTION          = auto()
    ATTENTION           = auto()
    ACTION_SELECTION    = auto()
    MEMORY              = auto()
    LEARNING            = auto()
    REASONING           = auto()
    METACOGNITION       = auto()
    CREATIVITY          = auto()
    SOCIAL_INTERACTION  = auto()
    NLP                 = auto()
    MOTOR_CONTROL       = auto()


class CoverageLevel(Enum):
    HIGH    = auto()   # well-studied across many architectures
    MEDIUM  = auto()   # meaningful subset; active area
    LOW     = auto()   # sparse; identified as gap by survey


class AbilityCoverage(NamedTuple):
    ability: CognitiveAbility
    coverage: CoverageLevel
    note: str


def test_example_coverage_gaps() -> None:
    """
    Discussion section finding: high-level abilities (memory, reasoning,
    action selection) are well-covered; creative problem solving, cross-modal
    attention, and motor control remain sparse.
    """
    coverage_map: list[AbilityCoverage] = [
        AbilityCoverage(CognitiveAbility.MEMORY,           CoverageLevel.HIGH,
                        "Every architecture implements some form; 4+ paradigms"),
        AbilityCoverage(CognitiveAbility.LEARNING,         CoverageLevel.HIGH,
                        "RL alone used by ~half; 19 architectures have no learning"),
        AbilityCoverage(CognitiveAbility.ACTION_SELECTION, CoverageLevel.HIGH,
                        "Multiple mechanisms per architecture is the norm"),
        AbilityCoverage(CognitiveAbility.PERCEPTION,       CoverageLevel.MEDIUM,
                        "Vision dominant; smell in 3 architectures only"),
        AbilityCoverage(CognitiveAbility.ATTENTION,        CoverageLevel.MEDIUM,
                        "Selection/restriction common; suppression largely absent"),
        AbilityCoverage(CognitiveAbility.REASONING,        CoverageLevel.MEDIUM,
                        "Logical inference well-studied; analogical more limited"),
        AbilityCoverage(CognitiveAbility.METACOGNITION,    CoverageLevel.LOW,
                        "~1/3 of architectures; mostly symbolic/hybrid"),
        AbilityCoverage(CognitiveAbility.CREATIVITY,       CoverageLevel.LOW,
                        "Only 7/84 architectures; Copycat, CLARION, DN notable"),
        AbilityCoverage(CognitiveAbility.SOCIAL_INTERACTION, CoverageLevel.LOW,
                        "Social robotics niche; Theory of Mind in 3 architectures"),
        AbilityCoverage(CognitiveAbility.MOTOR_CONTROL,    CoverageLevel.LOW,
                        "Grasping remains hard even in controlled environments"),
    ]

    high   = [c for c in coverage_map if c.coverage == CoverageLevel.HIGH]
    low    = [c for c in coverage_map if c.coverage == CoverageLevel.LOW]

    # Survey's thesis: core capabilities are well-covered; creative/social are gaps
    assert len(low) >= len(high)
    high_abilities = {c.ability for c in high}
    assert CognitiveAbility.MEMORY          in high_abilities
    assert CognitiveAbility.LEARNING        in high_abilities
    assert CognitiveAbility.CREATIVITY not  in high_abilities


# ── Uncovered ──────────────────────────────────────────────────────────────────
# Visual attention Tsotsos taxonomy in full: branch-and-bound mechanisms omitted.
# Per-architecture application counts and full 84-architecture dataset not modelled.
# Cross-modal sensory integration challenges and BBD Darwin XI detail elided.
# Detailed NL-Soar / CAPS reading models not illustrated.
# Biological plausibility scores and Samsonovich (2010) comparison table omitted.
# Interactive D3.js diagram structure (used for all major figures) not reproduced.
# Theory of Mind mechanisms (Sigma, PolyScheme, ACT-R false-belief tasks) summarised only.
# CLARION's tri-component emotion model (reactive affect / deliberative / coping) elided.
# Large-scale memory scaling experiments (PostgreSQL + WordNet in Soar/ACT-R) omitted.
