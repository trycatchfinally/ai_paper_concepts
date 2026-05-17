"""
Chollet et al. (2025) — "ARC-AGI-2: A Harder Generalization Challenge for Frontier AI Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum


# ── ARC Task Format ───────────────────────────────────────────────────────────
# §1.1: ARC-AGI tasks are presented as pairs of 2D grids (up to 30×30 cells).
# Each cell holds an integer 0-9 representing one of 10 colors.
# A task = 2-5 demonstration pairs + 1-4 test pairs. Rule must be inferred from demos.

Grid = list[list[int]]   # 2D array; values in 0..9 representing colors

MAX_GRID_DIM:   int = 30     # §1.1: grid sizes capped at 30×30
N_COLORS:       int = 10     # §1.1: 10 distinct color values (0–9)
MAX_DEMO_PAIRS: int = 5      # §1.1: typically 2-5 demonstration pairs
MAX_TEST_PAIRS: int = 4      # §4.3 (ARC-2): most tasks have 1 test pair (68%), some 2-4


@dataclass
class ARCPair:
    input_grid:  Grid
    output_grid: Grid


@dataclass
class ARCTask:
    task_id:          str                   # §4.3: hex-encoded UUID string (e.g. "e3721c99")
    demonstrations:   list[ARCPair]         # 2-5 pairs; show the transformation rule
    test_pairs:       list[ARCPair]         # the test grids; output must be predicted
    n_correct_required: int = 1             # all test pairs in a task must be correct for credit


# ── Core Knowledge Priors ─────────────────────────────────────────────────────
# §1.1 / §3.1: ARC-AGI-2 only requires Core Knowledge priors (Spelke 2007).
# Tasks should not require specialized world knowledge, language, or cultural context.

CORE_KNOWLEDGE_PRIORS: frozenset[str] = frozenset({
    "object_persistence",        # objects maintain identity across transformations
    "elementary_number_sense",   # counting and basic quantity comparison
    "basic_geometry_topology",   # symmetry, connectivity, rotation, scaling
    "goal_directedness",         # agent-like entities have goals
})


# ── ARC-AGI-1 Limitations ─────────────────────────────────────────────────────
# §2: five key limitations of ARC-AGI-1 that motivated ARC-AGI-2.

class ARC1Limitation(str, Enum):
    BRUTE_FORCIBLE       = "brute_forcible"         # ~49% of private eval solvable by exhaustive program search
    NO_FIRST_PARTY_HUMAN = "no_first_party_human"   # no official human baseline from controlled study
    SATURATION_BELOW_GF  = "saturation_below_gf"    # humans solved >97%, benchmark saturated too early
    INCONSISTENT_DIFF    = "inconsistent_difficulty" # public eval easier than private eval
    INFO_LEAKAGE         = "info_leakage"            # same 100 tasks used across 4+ competitions


# ── ARC-AGI-2 Design Goals ────────────────────────────────────────────────────
# §3: six goals for ARC-AGI-2 addressing each ARC-AGI-1 limitation.

@dataclass(frozen=True)
class BenchmarkDesignGoal:
    name:         str
    addresses:    ARC1Limitation | None
    description:  str


ARC2_GOALS: list[BenchmarkDesignGoal] = [
    BenchmarkDesignGoal(
        "same_fundamental_principles", None,
        "Retain: unique tasks, core knowledge only, easy-for-humans / hard-for-AI"
    ),
    BenchmarkDesignGoal(
        "same_format", None,
        "Input-output grid pairs, 10 colors, 1×1 to 30×30 — ensures research continuity"
    ),
    BenchmarkDesignGoal(
        "less_brute_forcible", ARC1Limitation.BRUTE_FORCIBLE,
        "Tasks designed to minimize susceptibility to exhaustive program search"
    ),
    BenchmarkDesignGoal(
        "extensive_human_testing", ARC1Limitation.NO_FIRST_PARTY_HUMAN,
        "Large-scale controlled human study; diverse participants; $115-150 + $5 per task"
    ),
    BenchmarkDesignGoal(
        "wider_signal_bandwidth", ARC1Limitation.SATURATION_BELOW_GF,
        "Wider difficulty range, deeper reasoning required; humans still solve all"
    ),
    BenchmarkDesignGoal(
        "calibrated_subsets", ARC1Limitation.INCONSISTENT_DIFF,
        "Public/Private/Semi-Private drawn from same difficulty distribution"
    ),
]


# ── Human Testing Protocol ────────────────────────────────────────────────────
# §4.1: controlled human calibration study — 407 participants, 515 sessions.
# Participants received $115-150 base + $5 per correct task. Max 34 at one time.
# Total: 13,405 test pair attempts; 8,277 (62%) successfully solved.

@dataclass
class HumanTestingSession:
    n_participants:      int   # participants per session (max 34 simultaneously)
    n_unique_tasks:      int   # number of unique task test pairs attempted
    success_rate:        float # fraction of test pair attempts solved
    median_time_min:     float # median time per attempt in minutes


# §4 human study aggregate results
HUMAN_STUDY_ARC2 = HumanTestingSession(
    n_participants  = 407,    # unique across all 3 sessions (Nov 2024–May 2025)
    n_unique_tasks  = 1848,   # unique task test pairs; many not in final ARC-AGI-2 set
    success_rate    = 0.62,   # 8277/13405 attempts succeeded
    median_time_min = 2.3,    # median time on attempted tasks
)


# ── Difficulty Distribution ───────────────────────────────────────────────────
# §4.3: most tasks in ARC-AGI-2 have 1 test pair (68%), some have 2+ (harder cases).
# All tasks must be solvable by humans (100% human solvability is a design constraint).

@dataclass
class DifficultyBucket:
    n_test_pairs:  int     # number of test pairs per task
    fraction:      float   # fraction of ARC-AGI-2 tasks in this bucket


ARC2_DIFFICULTY_DIST: list[DifficultyBucket] = [
    DifficultyBucket(1, 0.68),   # §4.3: single test pair — majority of tasks
    DifficultyBucket(2, 0.29),   # §4.3: two test pairs
    DifficultyBucket(3, 0.03),   # §4.3: three test pairs
    DifficultyBucket(4, 0.00),   # §4.3: <1% four test pairs
]


# ── Test-Time Adaptation (TTA) Background ────────────────────────────────────
# §1.2: the ARC Prize 2024 results showed that Test-Time Adaptation approaches
# were key for high performance on ARC-AGI-1. TTA = adapting at inference time
# via chain-of-thought synthesis, symbolic program synthesis, or test-time gradient descent.
# The winning entry (ARChitects, 53.5%) and o3's 88% high-compute both relied on TTA.

class TTAMethod(str, Enum):
    CHAIN_OF_THOUGHT_SYNTHESIS = "cot_synthesis"       # reasoning traces at test time
    PROGRAM_SYNTHESIS          = "program_synthesis"   # symbolic code generation
    TEST_TIME_GRADIENT_DESCENT = "ttgd"                # fine-tuning on test examples


# ── Scoring ────────────────────────────────────────────────────────────────────
# §1.1: a task is scored as fully correct only if all test pairs are solved.
# Partial credit (at least one test pair correct) is tracked separately.

def score_arc2(
    system_outputs: list[list[Grid]],   # one list of grids per task
    ground_truths:  list[list[Grid]],   # one list of expected grids per task
) -> tuple[float, float]:
    """
    Return (full_accuracy, partial_accuracy).
    full_accuracy: fraction of tasks where ALL test pairs are correct.
    partial_accuracy: fraction of tasks where AT LEAST ONE test pair is correct.
    """
    n = len(ground_truths)
    if n == 0:
        return 0.0, 0.0
    full_correct = 0
    partial_correct = 0
    for preds, gts in zip(system_outputs, ground_truths):
        pair_correct = [p == g for p, g in zip(preds, gts)]
        if all(pair_correct):
            full_correct += 1
        if any(pair_correct):
            partial_correct += 1
    return full_correct / n, partial_correct / n


# ── Key Empirical Result ──────────────────────────────────────────────────────
# §1.2 history: o3 high-compute achieved 88% on ARC-AGI-1 Semi-Private eval,
# but this required significant compute (~$20,000 per task at high-compute setting).
# ARC-AGI-2 was designed after this to remain challenging for frontier models.

ARC1_O3_HIGH_COMPUTE_SCORE = 0.88   # preview o3 on ARC-AGI-1 Semi-Private; $20K/task
ARC1_O3_LOW_COMPUTE_SCORE  = 0.76   # preview o3 on ARC-AGI-1 Semi-Private; $200/task
ARC1_HUMAN_BASELINE        = 0.97   # typical human score (two individual testers); §1.2


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_task_structure() -> None:
    # §1.1: illustrate the ARC-AGI-2 task format with a minimal example
    demo = ARCPair(
        input_grid  = [[1, 0], [0, 1]],
        output_grid = [[0, 1], [1, 0]],   # invert the pattern
    )
    task = ARCTask(
        task_id        = "e3721c99",       # §1.1 Figure 1 example
        demonstrations = [demo],
        test_pairs     = [ARCPair([[1, 1], [0, 0]], [[0, 0], [1, 1]])],
    )
    assert len(task.demonstrations) >= 1
    assert all(len(row) <= MAX_GRID_DIM for row in task.test_pairs[0].input_grid)


def test_example_scoring() -> None:
    # §1.1: full credit only when all test pairs correct
    preds  = [[[0, 1], [1, 0]], [[1, 0], [0, 1]]]  # two test grids
    truths = [[[0, 1], [1, 0]], [[0, 1], [1, 0]]]  # second is wrong
    full, partial = score_arc2([preds], [truths])
    assert full    == 0.0   # not all correct
    assert partial == 1.0   # at least one correct


def test_example_limitation_taxonomy() -> None:
    # §2: enumerate the five ARC-AGI-1 limitations
    limitations = list(ARC1Limitation)
    assert len(limitations) == 5
    assert ARC1Limitation.BRUTE_FORCIBLE in limitations


def test_example_difficulty_distribution() -> None:
    # §4.3: most tasks have a single test pair (68%)
    single_test_pair = [b for b in ARC2_DIFFICULTY_DIST if b.n_test_pairs == 1]
    assert single_test_pair[0].fraction == 0.68


def test_example_human_vs_ai_gap() -> None:
    # Key finding: ARC-AGI-2 designed when o3 reached 88% on ARC-AGI-1 — needed a harder benchmark
    assert ARC1_O3_HIGH_COMPUTE_SCORE < ARC1_HUMAN_BASELINE
    # ARC-AGI-2 should widen the gap again (frontier models score well below humans on ARC-AGI-2)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: task generation methodology — how tasks were designed to be
#            "less brute-forcible"; described qualitatively in §3, not as an algorithm
# uncovered: full human demographic breakdown (§4.2) — survey data; not computational
# uncovered: per-task human solvability scores — appendix data tables; not concepts
# uncovered: comparison of ARC-AGI-2 to other benchmarks (MMLU, BIG-Bench etc.) —
#            the paper focuses on motivation and design; direct comparison is left to future work
