"""
ARC Prize Foundation / Chollet (2026) — "ARC-AGI-3: A New Challenge for Frontier Agentic Intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── ARC-AGI-3 vs Predecessors ─────────────────────────────────────────────────
# §1.1: ARC-AGI-1 = static grid tasks (infer rule from input-output pairs).
# ARC-AGI-2 = same format, deeper multi-step reasoning, ~10× harder per §1.1.
# ARC-AGI-3 = interactive, turn-based environments; agentic paradigm.

class ARCGeneration(str, Enum):
    ARC1 = "ARC-AGI-1"   # 2019; static grid tasks; ~30 sec/task for humans
    ARC2 = "ARC-AGI-2"   # 2025; same format, deeper reasoning; ~300 sec/task for humans
    ARC3 = "ARC-AGI-3"   # 2026; interactive, turn-based; humans: 100%; AI: <1% as of Mar 2026


# ── Four Pillars of Agentic Intelligence ─────────────────────────────────────
# §2.1: ARC-AGI-3 evaluates four core functional components of agentic intelligence.
# These are the cognitive demands the benchmark is designed to test.

class AgenticPillar(str, Enum):
    EXPLORATION = "exploration"    # actively obtain information by interacting with environment
    MODELING    = "modeling"       # turn observations into a world model for predicting future states
    GOAL_SETTING = "goal_setting"  # identify desirable states without explicit instructions
    PLANNING    = "planning"       # map action sequence from current to goal state; course-correct


# ── Observation Space ─────────────────────────────────────────────────────────
# §2.3.1: environments are presented as 64×64 grids, each cell with one of 16 colors.
# A "frame" = one grid state. A "frame sequence" = animation between turns.

GRID_DIM:   int = 64   # §2.3.1: 64×64 grid (larger than ARC-AGI-1/2's 30×30 max)
N_COLORS:   int = 16   # §2.3.1: 16 possible colors (vs 10 in ARC-AGI-1/2)

Frame = list[list[int]]   # 64×64 grid; values 0–15


@dataclass
class Observation:
    frames: list[Frame]   # one frame for static state; >1 for transition animation


# ── Action Space ──────────────────────────────────────────────────────────────
# §2.3.2: action space per environment is a subset of five key actions + Undo + cell select.
# Crucially: internal reasoning steps, tool calls, and retries are NOT counted as actions.

class ActionKind(str, Enum):
    KEY_UP    = "key_up"
    KEY_DOWN  = "key_down"
    KEY_LEFT  = "key_left"
    KEY_RIGHT = "key_right"
    KEY_5     = "key_5"       # fifth generic key action; semantics depend on environment
    UNDO      = "undo"        # revert to previous state; §2.3.2
    SELECT    = "select"      # click a cell at specified coordinates; §2.3.2


@dataclass(frozen=True)
class Action:
    kind:       ActionKind
    cell_x:     int | None = None   # used only for SELECT
    cell_y:     int | None = None   # used only for SELECT


# ── Environment Structure ──────────────────────────────────────────────────────
# §2.3 + §3.4: each environment contains ≥6 levels. Level 1 = tutorial (easy).
# Later levels require accumulated knowledge ("difficulty through composition", §3.4).
# Agent must discover mechanics, win conditions, and goals without instructions.

@dataclass
class Level:
    level_id:         int
    is_tutorial:      bool   # §3.4: level 1 is intentionally easy; orients the player
    win_condition:    str    # hidden from agent; must be inferred by interaction


@dataclass
class Environment:
    env_id:           str          # §3.4: 4-character unique ID (e.g. "ls20"); name not shared
    levels:           list[Level]  # ≥6 levels per environment (§3.4)
    n_mechanics:      int          # §3.4: must have multiple mechanics; single-mechanic is anti-pattern
    uses_core_priors_only: bool    # §2.1 / §3.4: no language, no cultural symbols


# ── Action Efficiency: The Intelligence Metric ────────────────────────────────
# §2.2: ARC-AGI-3 defines intelligence as *efficiency* across the four pillars.
# The primary metric is **action efficiency** = number of actions to solve the environment
# on first contact. Fewer actions = higher intelligence.
# Internal operations (reasoning, retries) are NOT counted (§2.3.2).

@dataclass
class AgentRun:
    env_id:          str
    actions_taken:   list[Action]   # only environment-affecting actions
    solved:          bool
    human_baseline:  int            # human median action count on the same environment


def action_efficiency_score(run: AgentRun) -> float:
    """
    Efficiency score relative to human baseline (§2.2).
    Score = 1.0 means the agent is exactly as efficient as the human baseline.
    Score > 1.0 means more efficient than humans (better); <1.0 means worse.
    Returns 0.0 if the environment was not solved.
    """
    if not run.solved:
        return 0.0
    if run.human_baseline == 0:
        return 0.0
    return run.human_baseline / len(run.actions_taken)


# ── Scoring Methodology ───────────────────────────────────────────────────────
# §2.2: beating ARC-AGI-3 = matching or exceeding human-level action efficiency
# averaged across all private environments.

def arc3_score(runs: list[AgentRun]) -> float:
    """Average action efficiency score across environments (§2.2)."""
    if not runs:
        return 0.0
    return sum(action_efficiency_score(r) for r in runs) / len(runs)


HUMAN_SCORE:  float = 1.0   # humans set the baseline; their efficiency = 1.0 by definition
AI_SCORE_MAR2026: float = 0.01  # §Abstract: frontier AI scores <1% as of March 2026


# ── Core Knowledge Priors (extended for ARC-AGI-3) ───────────────────────────
# §3.4: ARC-AGI-3 uses the same Core Knowledge priors as ARC-AGI-1/2 but adds
# "basic physics" as a named prior (gravity, momentum, bouncing), reflecting the
# interactive, dynamic nature of the environments.

ARC3_CORE_PRIORS: frozenset[str] = frozenset({
    "objectness",               # persistent entities; from ARC-1/2
    "basic_geometry_topology",  # symmetry, connectivity, inside/outside; from ARC-1/2
    "goal_directedness",        # agent-like intent; from ARC-1/2
    "basic_physics",            # gravity, momentum, bouncing; NEW in ARC-3 (§3.4)
})


# ── Why LRMs Fail on ARC-AGI-3 ───────────────────────────────────────────────
# §1.3.2: Large Reasoning Models (LRMs; e.g. o3) excel at domains where:
# 1. Base model has sufficient domain knowledge coverage.
# 2. Domain provides exact correctness feedback (verifiable domains).
# ARC-AGI-3 violates (1): no task-specific domain knowledge helps.
# ARC-AGI-3 also violates (2): success requires efficient exploration, not verified lookup.

@dataclass(frozen=True)
class LRMLimitation:
    requires_domain_knowledge: bool   # True = LRM paradigm works; False = bottlenecked
    verifiable_domain:         bool   # True = LRM paradigm works; False = bottlenecked
    can_use_lrm_paradigm:      bool


def lrm_can_solve(requires_domain: bool, is_verifiable: bool) -> bool:
    """
    §1.3.2: current LRM paradigm (pretraining + RLVR) works well only when
    both domain knowledge is available AND the domain is verifiable.
    """
    return requires_domain and is_verifiable


# ── Memorization Shortcut Risk (ARC-AGI-3 mitigation) ────────────────────────
# §1.3.3: ARC-AGI-1/2 may have been compromised via high-coverage synthetic task
# generation (train on generated task→solution pairs, eliminating need for TTA).
# ARC-AGI-3 mitigates this by using private environments that are:
# - Novel with respect to public data
# - Dissimilar to each other (§3.4 novelty constraint: program-overlap test)

def environments_are_sufficiently_distinct(
    prog_a:      str,   # solution program for environment A
    prog_b:      str,   # solution program for environment B
    joint_prog:  str,   # program that solves both A and B
) -> bool:
    """
    §3.4 novelty criterion: two environments are distinct if no single program solves
    both while being < 50% shorter than concatenating the two individual programs.
    """
    concat_len  = len(prog_a) + len(prog_b)
    return len(joint_prog) >= 0.9 * concat_len


# ── Production Pipeline ────────────────────────────────────────────────────────
# §3.2: four-stage pipeline used by the in-house game studio.

class ProductionStage(str, Enum):
    SPECIFICATION = "specification"   # concept description reviewed by team before implementation
    INTERNAL      = "internal"        # prototype built and tested with team members
    EXTERNAL      = "external"        # external human testing to verify human-performance criteria
    DONE          = "done"            # ready for sorting into public/private/semi-private sets


@dataclass
class EnvironmentInProduction:
    env_id:    str
    stage:     ProductionStage
    pass_rate: float | None   # None until external testing; required ~100% human solvability


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_action_efficiency() -> None:
    # §2.2: agent solves environment in 50 actions; human baseline is 30 actions
    run = AgentRun(
        env_id         = "ls20",
        actions_taken  = [Action(ActionKind.KEY_RIGHT)] * 50,
        solved         = True,
        human_baseline = 30,
    )
    score = action_efficiency_score(run)
    assert score == 30 / 50    # 0.6; less efficient than humans
    assert score < HUMAN_SCORE


def test_example_arc3_aggregate_score() -> None:
    # §2.2: frontier AI scores below 1% as of March 2026
    perfect_run = AgentRun("e1", [Action(ActionKind.KEY_UP)] * 10, True, 10)
    failed_run  = AgentRun("e2", [Action(ActionKind.KEY_DOWN)] * 100, False, 15)
    score = arc3_score([perfect_run, failed_run])
    assert score == 0.5   # one solved perfectly, one failed


def test_example_novelty_constraint() -> None:
    # §3.4: environments must be sufficiently distinct from each other
    prog_a = "move_left_to_goal"          # 18 chars
    prog_b = "push_block_onto_button"     # 21 chars
    joint  = "move_left_to_goal_and_push_block"  # 32 chars — much shorter than concat(39)
    assert not environments_are_sufficiently_distinct(prog_a, prog_b, joint)   # too similar


def test_example_lrm_limitation() -> None:
    # §1.3.2: ARC-AGI-3 is not a verifiable domain with domain-specific knowledge
    assert not lrm_can_solve(requires_domain=False, is_verifiable=False)
    # contrast: code generation (verifiable + well-trained) is LRM-solvable
    assert     lrm_can_solve(requires_domain=True,  is_verifiable=True)


def test_example_pillar_coverage() -> None:
    # §2.1: four pillars map to the key cognitive demands of the benchmark
    pillars = list(AgenticPillar)
    assert AgenticPillar.EXPLORATION  in pillars
    assert AgenticPillar.GOAL_SETTING in pillars  # agent must infer goals without instructions


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: custom Python environment engine (§3.3) — a performance implementation
#            detail; the engine produces observations and accepts actions; not novel concept
# uncovered: exact scoring formula aggregated across levels within one environment —
#            §2.2 mentions per-level aggregation but details are in supplementary material
# uncovered: evidence for ARC-1/2 memorization (§1.3.3 Gemini 3 case study) —
#            an anecdotal observation motivating the benchmark redesign; not a formal result
# uncovered: full list of ARC-AGI-3 environments — private benchmark; IDs not released
