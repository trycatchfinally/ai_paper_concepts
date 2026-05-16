"""
Licklider (1960) — "Man-Computer Symbiosis"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable


# ── Role taxonomy ─────────────────────────────────────────────────────────────

class SystemType(Enum):
    MECHANICALLY_EXTENDED_MAN = auto()  # paper: "mechanically extended man" (North) — human sets goals, machine extends arm/eye
    HUMANLY_EXTENDED_MACHINE  = auto()  # paper: "humanly extended machine" — started automatic, fell short; humans fill gaps
    SEMI_AUTOMATIC            = auto()  # paper: "semi-automatic" — synonym for humanly extended machine (§I.A)
    SYMBIOTIC                 = auto()  # paper: target class — "dissimilar organisms living together" (§I.A)


# ── Time-and-motion analysis of thinking ──────────────────────────────────────

@dataclass
class ThinkingTimeBreakdown:
    """
    Licklider's informal 1957 self-study of how a technical worker
    actually spends 'thinking time' (§III.A).
    """
    clerical_fraction: float   # ≈ 0.85 — searching, plotting, transforming, calculating
    insight_fraction:  float   # ≈ 0.15 — actual decision-making and insight
    # Finding: 85 % of alleged thinking time is "operations that can be
    # performed more effectively by machines than by men"


# ── Comparative capabilities ───────────────────────────────────────────────────

@dataclass
class CapabilityProfile:
    """
    Qualitative comparison of human vs. computer strengths (§III.B).
    Used to characterise why symbiosis adds value.
    """
    noisy_narrow_band:       bool  # humans: noisy, narrow-band devices
    many_parallel_channels:  bool  # humans: nervous system has many simultaneous active channels
    very_fast_accurate:      bool  # computers: fast and accurate
    single_minded:           bool  # computers: "constrained to perform only one or a few elementary operations at a time"
    flexible_reprogrammable: bool  # humans: can reprogram themselves on basis of new information
    natural_redundant_language: bool  # humans: speak redundant natural language around unitary objects


HUMAN_PROFILE    = CapabilityProfile(noisy_narrow_band=True,  many_parallel_channels=True,
                                     very_fast_accurate=False, single_minded=False,
                                     flexible_reprogrammable=True, natural_redundant_language=True)
COMPUTER_PROFILE = CapabilityProfile(noisy_narrow_band=False, many_parallel_channels=False,
                                     very_fast_accurate=True,  single_minded=True,
                                     flexible_reprogrammable=False, natural_redundant_language=False)


# ── Preformulation bottleneck ──────────────────────────────────────────────────

@dataclass
class ProblemClass:
    """
    Paper distinguishes three problem classes by how much thinking
    can be done in advance (§II, §III).
    """
    preformulable:    bool   # can be fully thought through before computation
    real_time:        bool   # must be solved faster than human-batch-computer loop allows
    unformulable_alone: bool  # "What is the question?" (Poincaré) — cannot be formulated without machine aid


# ── Prerequisites for symbiosis ────────────────────────────────────────────────

class Prerequisite(Enum):
    TIME_SHARING         = auto()  # §IV.A — share computer across many users concurrently
    MEMORY_COMPONENTS    = auto()  # §IV.B — large, fast random-access memory (paper estimates ~10^9 bits)
    MEMORY_ORGANIZATION  = auto()  # §IV.B — associative, content-addressed retrieval, not just sequential
    PROGRAMMING_LANGUAGE = auto()  # §IV.C — language that supports tightly coupled human-machine dialogue
    INPUT_OUTPUT         = auto()  # §IV.D — displays, light pens, voice I/O for tight coupling


# ── Symbiotic partnership model ────────────────────────────────────────────────

@dataclass
class SymbioticPartnership:
    """
    Division of labour in the anticipated human-computer partnership (§I, §II).
    """
    human_responsibilities:    list[str] = field(default_factory=lambda: [
        "set goals",
        "formulate hypotheses",
        "determine criteria",
        "perform evaluations",    # paper: men handle the parts requiring creativity and judgment
    ])
    computer_responsibilities: list[str] = field(default_factory=lambda: [
        "routinizable clerical work",
        "searching and retrieving",
        "plotting and transforming data",
        "determining logical/dynamic consequences",  # §II — "prepare the way for insights and decisions"
    ])


# ── Tight-coupling requirement ─────────────────────────────────────────────────

@dataclass
class CouplingRequirement:
    """
    The paper argues that existing batch-processing turnaround
    (days of scheduling + seconds of compute) prevents symbiosis.
    Tight coupling is the key enabler.
    """
    batch_turnaround_days: float       # current (1960) typical cycle: 1-2 days
    symbiotic_latency_ms:  float       # target: interactive, "think with a computer as with a colleague"
    requires_time_sharing: bool = True  # §IV.A — prerequisite #1


# ── Memory organisation ────────────────────────────────────────────────────────

class MemoryAccessMode(Enum):
    SEQUENTIAL   = auto()  # file/drum access — inadequate for symbiosis
    ASSOCIATIVE  = auto()  # paper: content-addressed, "thinking in the future … retrievable by any of its parts"


@dataclass
class MemoryRequirement:
    capacity_bits:  int              # paper estimates 10^9 bits for an intellectual domain
    access_mode:    MemoryAccessMode
    speed_ns:       float            # paper demands speed comparable to human thought


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_clerical_fraction() -> None:
    # Licklider's finding that 85% of "thinking" time is clerical
    breakdown = ThinkingTimeBreakdown(clerical_fraction=0.85, insight_fraction=0.15)
    assert abs(breakdown.clerical_fraction + breakdown.insight_fraction - 1.0) < 1e-9


def test_example_capability_complementarity() -> None:
    # Humans and computers are complementary: each is strong where the other is weak
    assert HUMAN_PROFILE.flexible_reprogrammable and not COMPUTER_PROFILE.flexible_reprogrammable
    assert COMPUTER_PROFILE.very_fast_accurate   and not HUMAN_PROFILE.very_fast_accurate


def test_example_symbiosis_not_extension() -> None:
    # Symbiosis is a specific subclass of man-machine systems
    symbiotic   = SystemType.SYMBIOTIC
    extended    = SystemType.MECHANICALLY_EXTENDED_MAN
    semi_auto   = SystemType.HUMANLY_EXTENDED_MACHINE
    assert symbiotic is not extended
    assert semi_auto is not symbiotic


def test_example_partnership_division() -> None:
    # Men set goals; machines do the routinisable work
    p = SymbioticPartnership()
    assert "set goals" in p.human_responsibilities
    assert any("routinizable" in r for r in p.computer_responsibilities)


def test_example_prerequisites_count() -> None:
    # Paper lists five prerequisite development areas (§IV)
    prereqs = list(Prerequisite)
    assert len(prereqs) == 5


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: speech recognition requirements — paper discusses voice I/O briefly but without formal model
# uncovered: specific memory-capacity estimates (10^9 bits) — numeric constants, not a data structure
# uncovered: 1980 AI forecast — speculative timeline comment, not a modelable concept
# uncovered: fig-tree symbiosis metaphor — rhetorical/literary framing, not code-worthy
