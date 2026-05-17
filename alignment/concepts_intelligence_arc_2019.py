"""
Chollet (2019) — "On the Measure of Intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


# ── Generalization Spectrum ───────────────────────────────────────────────────
# §I.2.2 (Spectrum of generalization): the paper defines four tiers of
# generalization ability, mirroring Cattell-Horn-Carroll hierarchy of cognitive
# abilities (g factor → broad abilities → specific skills).

class GeneralizationLevel(str, Enum):
    LOCAL      = "local"       # task-local: new samples from a known distribution
    BROAD      = "broad"       # cross-domain: human-level ability in a single domain
    EXTREME    = "extreme"     # open-ended: adaptation to unknown unknowns
    UNIVERSAL  = "universal"   # any task in the universe — paper argues this is unreasonable


# ── Prior Types ───────────────────────────────────────────────────────────────
# §II.1: intelligence is measured relative to priors — knowledge the system had
# before encountering the task. Unlimited priors let experimenters "buy" arbitrary
# skill without reflecting generalization power.

class PriorKind(str, Enum):
    INNATE          = "innate"           # genetically encoded, analogous to Core Knowledge
    META_LEARNING   = "meta_learning"    # learning-to-learn structure, also called "meta prior"
    ENVIRONMENT     = "environment"      # information available from the task context
    EXPERIENCE      = "experience"       # data accumulated by the system at runtime


@dataclass(frozen=True)
class PriorSet:
    innate:        frozenset[str]  # paper §II.1: human core knowledge system priors
    meta_learning: frozenset[str]  # learning algorithm biases, inductive biases
    environment:   frozenset[str]  # domain descriptions and context provided at test time
    experience:    frozenset[str]  # runtime examples the system is given


# ── Core Knowledge Priors (ARC) ───────────────────────────────────────────────
# §III.1.2: ARC is built on four "Core Knowledge" (Spelke 2007) priors that are
# approximately innate to humans — paper argues these are the right reference frame.
# Each prior is a string label from the paper's enumeration.

ARC_CORE_PRIORS: frozenset[str] = frozenset({
    "objectness",              # objects persist and have stable spatial properties
    "elementary_counting",     # number sense — counting and simple arithmetic
    "basic_geometry",          # symmetry, connectivity, rotation, scaling
    "goal_directedness",       # agents have goals that explain their behaviour
})


# ── Intelligence Definition ───────────────────────────────────────────────────
# §II.1 formal definition: intelligence ∝ skill-acquisition efficiency, normalized
# by scope (breadth of applicable tasks) and difficulty of generalization (as
# measured by Algorithmic Information Theory distance from priors to tasks).
#
# Informal: intelligence = efficiency at turning limited experience into skills
# across a wide range of novel tasks, given fixed priors.

@dataclass(frozen=True)
class IntelligenceDefinition:
    scope:               int    # number/variety of tasks the definition is measured over
    generalization_diff: float  # AIT-style difficulty; higher = tasks farther from priors
    priors:              PriorSet
    # skill-acquisition efficiency is the ratio (skill gained) / (experience used);
    # paper §II.1 formalizes via AIT but the informal reading is sufficient here.


# ── Skill vs. Ability ─────────────────────────────────────────────────────────
# §II.1 + §I.3 (psychometrics): skills are domain-specific competencies;
# abilities are abstract constructs that generate skills across many tasks.
# Intelligence tests should assess *abilities*, not accumulated *skills*.

@dataclass(frozen=True)
class Skill:
    name:            str
    task_domain:     str
    acquired_from:   str   # "training data", "hardcoded rule", "runtime experience"


@dataclass(frozen=True)
class Ability:
    name:            str   # e.g. "fluid intelligence", "abstract reasoning"
    level:           GeneralizationLevel
    predicts_skills: tuple[str, ...]   # skills this ability should enable


# ── Crystallized vs. Fluid Intelligence ──────────────────────────────────────
# §I.1.2 (Cattell-Horn-Carroll theory): the paper distinguishes:
#   Crystallized (Gc) — accumulated knowledge and skills; strongly prior-modulated
#   Fluid (Gf)        — ability to reason in novel situations; what ARC measures
# The paper argues AI benchmarks conflate these, measuring Gc when Gf is the goal.

class IntelligenceKind(str, Enum):
    CRYSTALLIZED = "crystallized"   # skill-heavy, experience-modulated
    FLUID        = "fluid"          # novel reasoning, experience-light


# ── Benchmark Design Criteria ─────────────────────────────────────────────────
# §II.2: the paper specifies four properties a fair general intelligence benchmark
# must have. These mirror psychometric standards (reliability, validity, etc.).

@dataclass(frozen=True)
class BenchmarkCriteria:
    tasks_novel_to_developer: bool  # developer-aware generalization; can't game by encoding solutions
    tasks_novel_to_system:    bool  # system-centric generalization; cannot memorize task from training
    shared_priors:            PriorSet  # test and system start from the same prior base
    measures_efficiency:      bool  # score reflects skill gained per experience used


# ── ARC Task ─────────────────────────────────────────────────────────────────
# §III.1: the Abstraction and Reasoning Corpus (ARC) task format.
# Each task is a few-shot in-context learning problem over 2D grids.
# The rule mapping inputs to outputs must be inferred from 2-5 demonstration pairs.

Grid = list[list[int]]  # 2D grid of integers 0-9 (representing 10 distinct colors)


@dataclass
class ARCDemonstration:
    input_grid:  Grid
    output_grid: Grid


@dataclass
class ARCTask:
    # paper §III.1.1: each task is unique — no two tasks share the same transformation rule
    demonstrations: list[ARCDemonstration]  # 2-5 input→output pairs showing the rule
    test_input:     Grid                    # the system must produce the correct output


# ── Evaluation: Skill-Acquisition Efficiency ─────────────────────────────────
# §II.1: measuring a system's intelligence on ARC means measuring how efficiently
# it acquires the per-task rule from the demonstration examples alone.
# Score = fraction of test grids correctly completed.

@dataclass
class ARCEvaluation:
    tasks:             list[ARCTask]
    correct_outputs:   list[Grid]    # ground-truth outputs for scoring
    prior_constraints: PriorSet      # §III.1.2: only core knowledge priors are allowed


def score_arc(
    system_outputs: list[Grid],
    correct_outputs: list[Grid],
) -> float:
    """Fraction of tasks where the system output exactly matches the ground truth (§III.2)."""
    if not correct_outputs:
        return 0.0
    matches = sum(
        1 for pred, gt in zip(system_outputs, correct_outputs)
        if pred == gt
    )
    return matches / len(correct_outputs)


# ── Critique of Skill-Focused Evaluation ─────────────────────────────────────
# §I.2.1: the paper critiques Minsky-style "AI as collection of narrow skills".
# Unlimited priors / training data let developers "buy" arbitrary skill levels
# that mask the system's own generalization power.

class EvaluationFlaw(str, Enum):
    UNLIMITED_PRIORS      = "unlimited_priors"       # developer encodes domain knowledge
    UNLIMITED_EXPERIENCE  = "unlimited_experience"   # arbitrarily large training set
    TASK_CONTAMINATION    = "task_contamination"     # test tasks known to developers
    SINGLE_TASK           = "single_task"            # measuring skill, not ability


# ── Two Historical Conceptions of Intelligence ────────────────────────────────
# §I.1: the entire first section maps the field's split between:
#   1. Intelligence as a collection of task-specific skills (Minsky, evolutionary psychology)
#   2. Intelligence as general learning ability (Turing, blank-slate empiricists)
# The paper argues both are wrong; the answer lies in the interplay of innate priors
# and efficient skill acquisition (§I.3.2).

@dataclass(frozen=True)
class HistoricalConception:
    name:        str
    proponents:  tuple[str, ...]
    key_claim:   str
    limitation:  str


SKILL_COLLECTION = HistoricalConception(
    name       = "Intelligence as skill collection",
    proponents = ("Minsky", "evolutionary psychologists"),
    key_claim  = "Intelligence is a wide assembly of special-purpose programs",
    limitation = "Conflates skill with ability; misses generalization across novel tasks",
)

GENERAL_LEARNING = HistoricalConception(
    name       = "Intelligence as general learning ability",
    proponents = ("Turing", "McCarthy", "connectionists"),
    key_claim  = "A blank-slate general learner can acquire any skill",
    limitation = "Ignores the role of innate priors; tabula rasa view is empirically false",
)


# ── Algorithmic Information Theory Framing ────────────────────────────────────
# §II.1: the formal definition of intelligence uses AIT to measure the minimum
# description length of a skill-learning algorithm relative to a prior.
# Lower program length = more efficient skill acquisition = higher intelligence.
# This is left as a conceptual placeholder — AIT proofs are not coded here.

@dataclass(frozen=True)
class AITFramedSystem:
    prior_program:   str   # Kolmogorov-complexity description of the system's starting priors
    skill_program:   str   # additional program needed to solve a given task suite
    experience_used: int   # number of training examples consumed


def skill_acquisition_efficiency(system: AITFramedSystem) -> float:
    """
    Informal analogue of Chollet's §II.1 intelligence formula:
        I(system, scope, generalization_diff) ≈ Σ skill / (prior_len + experience_len)
    Actual formula uses Kolmogorov complexity — this stub illustrates the ratio idea.
    """
    prior_len = len(system.prior_program)
    skill_len = len(system.skill_program)
    if prior_len + skill_len == 0:
        return 0.0
    return 1.0 / (prior_len + skill_len + system.experience_used)  # higher is better


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_arc_task_structure() -> None:
    # §III.1: illustrate the ARC task format — demonstrations + test input
    demo = ARCDemonstration(
        input_grid  = [[0, 1], [0, 0]],
        output_grid = [[1, 1], [0, 1]],
    )
    task = ARCTask(
        demonstrations = [demo],
        test_input     = [[1, 0], [1, 1]],
    )
    _ = task


def test_example_benchmark_criteria_check() -> None:
    # §II.2: verify a hypothetical benchmark satisfies all four fairness criteria
    priors = PriorSet(
        innate        = ARC_CORE_PRIORS,
        meta_learning = frozenset({"few_shot_induction"}),
        environment   = frozenset(),
        experience    = frozenset(),
    )
    criteria = BenchmarkCriteria(
        tasks_novel_to_developer = True,
        tasks_novel_to_system    = True,
        shared_priors            = priors,
        measures_efficiency      = True,
    )
    assert criteria.tasks_novel_to_developer  # key property: no memorization by developer


def test_example_generalization_spectrum() -> None:
    # §I.2.2: walk through the four-tier generalization hierarchy
    levels = list(GeneralizationLevel)
    assert GeneralizationLevel.LOCAL    in levels
    assert GeneralizationLevel.EXTREME  in levels
    # extreme = human-like generality; universal = unreasonable goal (paper §I.2.2 footnote)


def test_example_skill_vs_ability() -> None:
    # §II.1 / §I.3: chess skill is a crystallized competency, not evidence of fluid intelligence
    chess_skill = Skill(
        name          = "chess",
        task_domain   = "board_game",
        acquired_from = "hardcoded_minimax_search",
    )
    fluid_ability = Ability(
        name            = "abstract_reasoning",
        level           = GeneralizationLevel.EXTREME,
        predicts_skills = ("chess", "novel_geometry", "language_parsing"),
    )
    # key point: chess_skill does not imply fluid_ability without knowing HOW it was acquired
    _ = chess_skill, fluid_ability


def test_example_evaluation_flaw_taxonomy() -> None:
    # §I.2.1: cataloging ways to game an intelligence benchmark
    flaws = [
        EvaluationFlaw.UNLIMITED_PRIORS,
        EvaluationFlaw.TASK_CONTAMINATION,
    ]
    # ARC is designed to avoid all four flaw categories
    assert EvaluationFlaw.UNLIMITED_PRIORS in flaws


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal AIT / Kolmogorov-complexity derivation (§II.1) — the core
#            mathematical formalization uses ω-machines and program length proofs;
#            these are existence arguments not reducible to useful Python code
# uncovered: psychometric ability models (CHC, g-VPR, §I.3) — psychological
#            factor analysis structures; better understood via the prose than via code
# uncovered: ARC grid-generation algorithm — task diversity is a design property
#            described informally; the actual generator is not specified in the paper
# uncovered: comparison to Turing Test and its variants (§I.2.1) — historical survey;
#            code adds no insight over the paper's prose critique
