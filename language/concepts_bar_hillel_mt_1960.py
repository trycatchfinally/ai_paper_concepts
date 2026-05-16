"""
Bar-Hillel (1960) — "The Present Status of Automatic Translation of Languages"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Sequence

# ── FAHQT vs. Practical MT ────────────────────────────────────────────────
# §1.2: Bar-Hillel's central distinction.
# FAHQT = Fully Automatic High Quality Translation — his primary target for
# critique. He argues it is unattainable, not merely distant.

class MTAmbition(Enum):
    FAHQT         = auto()   # paper: "Fully Automatic High Quality Translation"
    PARTIALLY_AUTO = auto()  # paper: machine + post-editor partnership
    MACHINE_AIDS  = auto()   # paper: machine output always requires human post-editing


@dataclass
class MTResearchGroup:
    """Used to model the survey data in §2."""
    name:         str
    location:     str
    claimed_aim:  MTAmbition
    headcount:    int          # paper: full-time equivalent workers (Appendix I)
    annual_budget_usd: float


# ── Man-Machine Partnership Continuum ────────────────────────────────────
# §1.2–1.3: the "continuum" of possible divisions of labour between machine
# and human post-editor. The optimal point moves as hardware and linguistics improve.

@dataclass
class LaborDivision:
    """
    paper: "region of optimality in the continuum of possible divisions of labor"
    Machine does more as memory costs fall; human post-editor covers the rest.
    """
    machine_fraction:    float  # 0.0 = purely human, 1.0 = FAHQT
    pre_editing_allowed: bool   # §1.3: limited pre-editing by keypunch operator
    post_editing_required: bool


def optimal_division(
    linguistic_analysis_quality: float,
    machine_memory_cost: float,
) -> LaborDivision:
    """
    Stub: locate the optimal man-machine split given current technology.
    paper: "exact position of this region will be a function of, among other things,
    the state of linguistic analysis" (§1.3).
    """
    # As memory_cost → 0 and analysis_quality → 1, machine_fraction rises,
    # but Bar-Hillel argues it never reaches 1.0 (FAHQT is unattainable).
    machine_fraction = min(0.9, linguistic_analysis_quality / (1.0 + machine_memory_cost))
    return LaborDivision(
        machine_fraction=machine_fraction,
        pre_editing_allowed=True,
        post_editing_required=machine_fraction < 1.0,
    )


# ── "Compromising in the Wrong Direction" ────────────────────────────────
# §1.4: Bar-Hillel distinguishes two ways to relax FAHQT:
#   Wrong direction: keep output smooth/unique but allow ~5% errors (dangerous).
#   Right direction: allow non-unique / non-smooth output but ensure fail-safe
#     correctness whenever the machine does commit to a reading.

class CompromiseStrategy(Enum):
    WRONG_DIRECTION = auto()   # paper: smooth output, silent ~5% mistranslations
    RIGHT_DIRECTION = auto()   # paper: "fail-safe" — present multiple renderings when uncertain


@dataclass
class MachineOutput:
    """A single machine-produced translation unit."""
    source_segment:  str
    renderings:      list[str]   # multiple options if uncertain
    is_unique:       bool        # paper: "unique" = single unambiguous rendering
    is_smooth:       bool        # paper: grammatically polished surface form
    is_failsafe:     bool        # paper: Harvard group's goal — correct whenever committed


def evaluate_output(output: MachineOutput) -> CompromiseStrategy:
    """Classify the output strategy being employed."""
    if output.is_unique and output.is_smooth and not output.is_failsafe:
        return CompromiseStrategy.WRONG_DIRECTION
    return CompromiseStrategy.RIGHT_DIRECTION


# ── Dictionary Representation ─────────────────────────────────────────────
# §1.3: the question of canonical forms vs. inflected forms vs. canonical stems
# as dictionary entries. Affects lookup speed and memory requirements.

class DictionaryEntryType(Enum):
    INFLECTED_FORM  = auto()   # paper: "all letter sequences between spaces"
    CANONICAL_FORM  = auto()   # paper: lemma / citation form
    CANONICAL_STEM  = auto()   # paper: something in between


@dataclass
class MTDictionary:
    entry_type:  DictionaryEntryType
    entries:     dict[str, list[str]] = field(default_factory=dict)
    # value: list of target-language candidates ordered by frequency


# ── Statistical Overestimation Critique ──────────────────────────────────
# §1.5: Bar-Hillel warns against treating every linguistic statistic as
# relevant to MT. The "empirical approach" equates data collection with
# progress, which he rejects.

@dataclass
class StatisticalClaim:
    """
    paper: "it is not true that every statistic on linguistic matter is
    automatically of importance for MT" (§1.5).
    """
    statistic_name:  str
    relevance_to_mt: bool   # Bar-Hillel's judgment: often False
    cost_to_collect: float  # person-hours


# ── Infrastructure Prerequisites for Commercial MT ────────────────────────
# §1.3 enumerates four concrete prerequisites before commercial MT is viable:
# 1. Mechanical print reader
# 2. Large-scale dictionary preparation
# 3. Empirical study of optimal human-machine division point
# 4. Decision on dictionary entry format

@dataclass
class MTInfrastructure:
    print_reader_available:       bool  # §1.3 prerequisite 1
    dictionary_prepared:          bool  # §1.3 prerequisite 2
    division_of_labor_studied:    bool  # §1.3 prerequisite 3
    entry_format_decided:         bool  # §1.3 prerequisite 4

    def commercially_viable(self) -> bool:
        return all([
            self.print_reader_available,
            self.dictionary_prepared,
            self.division_of_labor_studied,
            self.entry_format_decided,
        ])


# ── Examples ──────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number
# of illustrated examples per paper can be counted and audited.

def test_example_fahqt_vs_partial() -> None:
    # the two ambitions are distinct enum values (3 total)
    assert len(MTAmbition) == 3


def test_example_compromise_evaluation() -> None:
    # fail-safe unique output counts as right direction
    out = MachineOutput(
        source_segment="Katze",
        renderings=["cat"],
        is_unique=True,
        is_smooth=True,
        is_failsafe=True,
    )
    assert evaluate_output(out) == CompromiseStrategy.RIGHT_DIRECTION


def test_example_infrastructure_viability() -> None:
    partial = MTInfrastructure(
        print_reader_available=True,
        dictionary_prepared=False,
        division_of_labor_studied=True,
        entry_format_decided=True,
    )
    assert not partial.commercially_viable()
    complete = MTInfrastructure(True, True, True, True)
    assert complete.commercially_viable()


def test_example_optimal_division() -> None:
    # better linguistics + cheaper memory → higher machine fraction
    div = optimal_division(linguistic_analysis_quality=0.8, machine_memory_cost=0.1)
    assert 0.0 < div.machine_fraction < 1.0
    assert div.post_editing_required


# ── Uncovered ─────────────────────────────────────────────────────────────
# uncovered: Appendix III formal demonstration of FAHQT unattainability —
#   a semantic argument (the "pen in a box" example); no algorithm; proof by
#   counter-example construction, not amenable to useful code illustration
# uncovered: survey data for individual MT groups (§2.1–2.4) —
#   historical factual inventory, not a conceptual contribution
# uncovered: USSR group details (§2.3) — historical survey narrative only
# uncovered: keypunch-rate economics (§1.3) — empirical cost figures, not a model
