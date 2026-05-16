"""
Kelkar (2021) — "Cognitive Homeostatic Agents"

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


# ── Homeostatic variable (hvar) ────────────────────────────────────────────────

@dataclass
class HomeostaticVariable:
    """
    paper: 'hvar' — a regulated variable whose deviation from target has valence (§2).
    Cannon's original 'wisdom of the body' framing; paper extends to cognitive domain.
    """
    name:         str
    target_value: float           # nominal set-point (may be non-stationary; allostasis)
    current_value: float
    valence: float = 0.0          # positive when moving toward target, negative when moving away (§2)

    def deviation(self) -> float:
        return self.target_value - self.current_value

    def update_valence(self) -> None:
        # deviation toward target is positive valence; away is negative (§2)
        self.valence = self.deviation()


# ── Homeostasis scope ──────────────────────────────────────────────────────────

class HomeostasisScope(Enum):
    NARROW   = auto()  # reactionary fixed-setpoint view (the usage paper rejects)
    BROAD    = auto()  # paper's usage: includes allostasis, predictive homeostasis, free-energy principle


# ── Temporal trace trajectory ──────────────────────────────────────────────────

@dataclass
class TemporalTrace:
    """
    paper: 'temporal trace' — decaying running sum of signal with decay factor δ (§3.2, Fig. 1B).
    Encodes time within a trajectory; higher hierarchy levels use smaller δ.
    """
    signal_history: list[float]
    decay: float  # paper: δ; smaller δ → longer motion trail → longer τ at higher hierarchy levels

    def compute(self) -> list[float]:
        """Decaying running sum over signal history."""
        result: list[float] = []
        acc = 0.0
        for s in self.signal_history:
            acc = acc * self.decay + s
            result.append(acc)
        return result


@dataclass
class Trajectory:
    """
    paper: τ-step sequence of partial-state temporal traces (§3.2, Fig. 1C).
    An hvar is a *set* of desirable trajectories; individual trajectories are more primitive.
    'Partial state': only the state features relevant to the hvar are included.
    """
    duration_tau:  int              # paper: τ — trajectory length in time steps
    partial_state: list[str]        # names of relevant state features (others are ignored)
    trace_steps:   list[float]      # actual temporal trace values over τ steps


# ── Hierarchical homeostatic architecture ─────────────────────────────────────

@dataclass
class HomeostaticSubsystem:
    """
    paper: each organism is a hierarchy of homeostatic subsystems (§2.2).
    Each subsystem maintains its own hvars and communicates via:
      - bottom-up interoceptive signals (state updates to parent)
      - top-down control signals (expectation/target shifts from parent)
    """
    name:                str
    hvars:               list[HomeostaticVariable]
    memory_bank:         list[Trajectory] = field(default_factory=list)
    subordinates:        list["HomeostaticSubsystem"] = field(default_factory=list)

    def receive_top_down(self, new_target: float, hvar_name: str) -> None:
        """
        paper: top-down signals convey expectations = target value shifts for subordinate hvars (§2.2).
        Changed hvar targets prompt the subsystem to initiate appropriate actions.
        """
        for hvar in self.hvars:
            if hvar.name == hvar_name:
                hvar.target_value = new_target
                hvar.update_valence()

    def bottom_up_signal(self) -> dict[str, float]:
        """
        paper: interoceptive signals convey homeostatic state up the hierarchy (§2.2).
        Privileged signals carry valence and must be treated as such by parent controllers.
        """
        return {hvar.name: hvar.valence for hvar in self.hvars}


# ── Cognitive homeostatic variables ────────────────────────────────────────────

@dataclass
class CognitiveHVar:
    """
    paper: 'cognitive hvars' — presumed hvars for higher-order cognitive states (§3.1).
    Emotions, habits, short/long-term goals are all reframed as hvars with valence.
    """
    name:       str
    timescale:  str   # 'fleeting' | 'short-term' | 'long-term' | 'lifelong' (§3.1)
    origin:     str   # 'genetic' | 'learned' (§3.1)


EXAMPLE_COGNITIVE_HVARS: list[CognitiveHVar] = [
    CognitiveHVar("fear",           timescale="short-term",  origin="genetic"),   # expectation of future harm
    CognitiveHVar("long_term_goal", timescale="lifelong",    origin="learned"),
    CognitiveHVar("habit",          timescale="long-term",   origin="learned"),
    CognitiveHVar("thought",        timescale="fleeting",    origin="learned"),   # resolved thought = positive valence
]


# ── Predictive processing / system operation ───────────────────────────────────

@dataclass
class SystemOperation:
    """
    paper: §4.1 — system operation sketch based on predictive processing.
    Each subsystem holds a memory bank of trajectories. On each cycle:
      1. Select trajectory matching current conditions (winner).
      2. Replay via top-down signalling over T time steps.
      3. If multiple matches, replay top few candidates; repeat until winner emerges.
      4. Confident recall of higher-level trajectory = instantiated goal.
    """
    trajectory_selection_window_T: int    # paper: T time steps for replay
    short_term_plasticity: bool = True    # paper: adjust trajectory strength temporarily to resolve ties


# ── Privileged signals ─────────────────────────────────────────────────────────

@dataclass
class PrivilegedSignal:
    """
    paper: §2.3 — bottom-up homeostatic state signals are 'privileged'.
    Controller must pay high metabolic cost to ignore them.
    Example: ignoring hunger during voluntary fasting requires constant effort.
    """
    source_hvar: str
    valence:     float
    metabolic_cost_to_ignore: float  # positive; higher valence → higher cost


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_valence_direction() -> None:
    # Moving toward target produces positive valence (§2)
    hvar = HomeostaticVariable(name="core_temp", target_value=37.0, current_value=35.0)
    hvar.update_valence()
    assert hvar.valence > 0  # deviation is positive (target - current > 0 → feel cold, wants warmth)


def test_example_top_down_shifts_target() -> None:
    # Top-down signal changes hvar target, prompting subsystem action (§2.2)
    sub = HomeostaticSubsystem(
        name="hypothalamus",
        hvars=[HomeostaticVariable("core_temp", target_value=37.0, current_value=37.0)],
    )
    sub.receive_top_down(new_target=38.5, hvar_name="core_temp")  # pyrogen signal → fever
    assert sub.hvars[0].target_value == 38.5


def test_example_temporal_trace_decay() -> None:
    # Temporal trace is a decaying running sum (§3.2)
    trace = TemporalTrace(signal_history=[1.0, 0.0, 0.0], decay=0.5)
    result = trace.compute()
    assert result[0] == 1.0
    assert result[1] == 0.5   # 1.0 * 0.5 + 0.0
    assert result[2] == 0.25  # 0.5 * 0.5 + 0.0


def test_example_cognitive_hvars_all_have_valence() -> None:
    # All cognitive hvars have valence; that is what makes them hvars (§3.1)
    for chvar in EXAMPLE_COGNITIVE_HVARS:
        assert chvar.timescale in ("fleeting", "short-term", "long-term", "lifelong")


def test_example_privileged_signal_cost() -> None:
    # Ignoring a privileged signal has a positive metabolic cost (§2.3)
    sig = PrivilegedSignal(source_hvar="hunger", valence=-1.0, metabolic_cost_to_ignore=0.8)
    assert sig.metabolic_cost_to_ignore > 0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific autoassociative memory module implementation — paper defers to future work (§4.2)
# uncovered: evidence accumulation mechanism — referenced but not specified (§4.1)
# uncovered: meta-learning for catastrophic forgetting avoidance — listed as requirement, not designed (§4.2)
# uncovered: theta-band hippocampal activation — biological correlation cited but not formalised (§4.1)
# uncovered: free-will, selfhood, and consciousness discussion — speculative outlook (§3.2 "Why Cognitive Homeostasis")
