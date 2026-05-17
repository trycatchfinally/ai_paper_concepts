"""
Gallese, Fadiga, Fogassi & Rizzolatti (1996) — "Action Recognition in the Premotor Cortex"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np
import numpy.typing as npt


# ── Experimental context ───────────────────────────────────────────────────────
# Paper records single-unit activity in area F5 of macaque premotor cortex
# while the monkey: (a) executes goal-directed hand/mouth actions, and
# (b) observes an experimenter perform the same or different actions.
# 532 neurons sampled; 92 responded during both execution and observation
# — these are the "mirror neurons" (paper does not yet use that term explicitly;
#   they are called "visuomotor neurons" or "execution-and-observation neurons").

class Agent(str, Enum):
    MONKEY       = "monkey"       # performing agent is the recorded subject
    EXPERIMENTER = "experimenter" # performing agent is the human observer


class Effector(str, Enum):
    HAND  = "hand"
    MOUTH = "mouth"


class ActionType(str, Enum):
    GRASPING          = "grasping"          # most commonly effective
    PLACING           = "placing"
    MANIPULATING      = "manipulating"
    HOLDING           = "holding"
    TEARING           = "tearing"
    BREAKING          = "breaking"


# ── Neural recording unit ──────────────────────────────────────────────────────
# Each unit is a single F5 neuron identified by microelectrode recording.
# Discharge is measured as spikes/s (Hz) during a time window aligned to the
# moment of action; baseline is the spontaneous rate in the pre-trial rest period.

@dataclass
class NeuronRecord:
    neuron_id:     str
    area:          str = "F5"           # paper: area F5, caudal premotor cortex
    baseline_hz:   float = 0.0          # spontaneous discharge (pre-trial)
    exec_hz:       float = 0.0          # discharge during self-execution
    obs_hz:        float = 0.0          # discharge during observation of same action

    @property
    def is_motor_neuron(self) -> bool:
        """Fires significantly above baseline during execution (all F5 neurons tested)."""
        return self.exec_hz > self.baseline_hz

    @property
    def is_mirror_neuron(self) -> bool:
        """
        Paper criterion: responds both during active grasping/manipulation *and*
        during observation of the same action performed by the experimenter.
        Requires discharge substantially above baseline in both conditions.
        "Substantially" is operationalised as >2× baseline, consistent with the
        paper's statistical threshold for a significant observation response.
        """
        return self.exec_hz > self.baseline_hz * 2 and self.obs_hz > self.baseline_hz * 2


# ── Population summary ─────────────────────────────────────────────────────────
# Paper §Results: 532 neurons tested; 92 (~17%) met the mirror-neuron criterion.
# Of those 92, all responded during grasping/manipulation; a small subset also
# responded to mouth actions such as placing food in the mouth.

@dataclass
class F5Population:
    neurons:   list[NeuronRecord] = field(default_factory=list)

    @property
    def mirror_neurons(self) -> list[NeuronRecord]:
        return [n for n in self.neurons if n.is_mirror_neuron]

    @property
    def mirror_fraction(self) -> float:
        if not self.neurons:
            return 0.0
        return len(self.mirror_neurons) / len(self.neurons)  # paper: ~92/532 ≈ 0.17


# ── Action congruence classes ──────────────────────────────────────────────────
# Mirror neurons differ in how strictly they match executed vs. observed actions.
# Paper distinguishes two main classes:
#   "strictly congruent"  — effective observed action must match the effective
#                           executed action exactly (same grip type, same object)
#   "broadly congruent"   — effective observed action and executed action belong
#                           to the same broad category but need not be identical
#                           (e.g. neuron fires for grasping with the whole hand
#                            during execution but also during precision-grip observation)

class Congruence(str, Enum):
    STRICTLY_CONGRUENT = "strictly_congruent"  # strict match: ~30% of mirror neurons
    BROADLY_CONGRUENT  = "broadly_congruent"   # broad match: ~70% of mirror neurons


@dataclass(frozen=True)
class MirrorNeuronClass:
    congruence:       Congruence
    exec_action:      ActionType   # action that drives execution response
    obs_action:       ActionType   # action that drives observation response
    effector:         Effector     # hand or mouth


# ── Visual stimulus requirements ───────────────────────────────────────────────
# Paper tests what visual features are necessary to drive the observation response.
# Key finding: the action must be goal-directed and involve an object.
# Control conditions (§Results, object-related control):
#   (a) mimed action (no object) — most mirror neurons do NOT respond
#   (b) experimenter holds object without acting — does not drive response
#   (c) object alone visible — does not drive response
# Therefore the "meaningful" component is the action-object interaction, not
# movement or object presence in isolation.

class StimulusCondition(str, Enum):
    FULL_ACTION       = "full_action"        # experimenter grasps real object: drives response
    MIMED_ACTION      = "mimed_action"       # same motion, no object: usually silent
    OBJECT_ONLY       = "object_only"        # object present, no action: silent
    HOLD_ONLY         = "hold_only"          # experimenter holds but does not act: silent


@dataclass
class ResponseProfile:
    """
    Summarises a single neuron's observation-phase responses across stimulus conditions.
    Paper §Results 'Object-related neurons and mirror neurons': only full-action
    condition reliably drives the mirror response; mimed control usually fails.
    """
    neuron:            NeuronRecord
    responses:         dict[StimulusCondition, float]  # condition → mean discharge Hz

    def selective_for_goal_directed(self) -> bool:
        """
        True when full-action response exceeds mimed-action response substantially.
        This is the key dissociation the paper reports.
        """
        full   = self.responses.get(StimulusCondition.FULL_ACTION, 0.0)
        mimed  = self.responses.get(StimulusCondition.MIMED_ACTION, 0.0)
        return full > 2 * mimed  # rough criterion; paper uses statistical thresholds


# ── Peristimulus time histogram (PSTH) representation ────────────────────────
# Paper figures show time-aligned spike density for each trial.
# The PSTH is aligned to the moment of action onset (time 0 = grip aperture onset).

@dataclass
class PSTH:
    """
    Peri-stimulus time histogram: binned spike density aligned to an event.
    Paper aligns to grip-onset or experimenter-action-onset depending on condition.
    """
    bin_edges_ms:  npt.NDArray[np.float64]   # bin boundaries in milliseconds
    spike_density: npt.NDArray[np.float64]   # spikes/s per bin (mean across trials)
    condition:     StimulusCondition
    agent:         Agent

    @property
    def peak_hz(self) -> float:
        return float(np.max(self.spike_density))

    @property
    def mean_hz(self) -> float:
        return float(np.mean(self.spike_density))


def align_to_event(
    spike_times_ms: list[float],
    event_time_ms:  float,
    bin_width_ms:   float = 20.0,
    window_ms:      tuple[float, float] = (-200.0, 600.0),
    condition:      StimulusCondition = StimulusCondition.FULL_ACTION,
    agent:          Agent = Agent.MONKEY,
) -> PSTH:
    """
    Build a PSTH by counting spikes in bins relative to an event.
    Paper uses 20 ms bins; window spans pre-action baseline to well after action end.
    """
    t_start, t_end = window_ms
    n_bins = int((t_end - t_start) / bin_width_ms)
    bins   = np.linspace(t_start, t_end, n_bins + 1)
    counts, _ = np.histogram(
        [s - event_time_ms for s in spike_times_ms],
        bins=bins,
    )
    # convert counts to firing rate (spikes/s); assumes each bin is bin_width_ms long
    rate = counts / (bin_width_ms / 1000.0)
    return PSTH(
        bin_edges_ms  = bins,
        spike_density = rate.astype(np.float64),
        condition     = condition,
        agent         = agent,
    )


# ── Execution vs. observation comparison ──────────────────────────────────────
# Core result: for mirror neurons, execution and observation PSTHs have
# similar shape and magnitude. This is quantified by comparing mean discharge
# during the action epoch across conditions.

def execution_observation_ratio(neuron: NeuronRecord) -> Optional[float]:
    """
    Ratio of observation firing rate to execution firing rate.
    Paper does not report a single grand mean, but individual neuron plots
    show ratios typically in [0.3, 1.2] for the mirror-neuron population.
    Returns None if execution rate is zero (undefined).
    """
    if neuron.exec_hz == 0.0:
        return None
    return neuron.obs_hz / neuron.exec_hz


# ── Grip-type selectivity ──────────────────────────────────────────────────────
# Many F5 neurons are selective for a particular grip type.
# Paper §Discussion notes that F5 encodes "goal-directed actions" at the level
# of effector + object relationship, not raw movement parameters.

class GripType(str, Enum):
    WHOLE_HAND_PREHENSION = "whole_hand_prehension"   # power grip
    FINGER_PREHENSION     = "finger_prehension"       # precision grip (thumb + 1-2 fingers)
    FINGER_PREHENSION_SM  = "finger_prehension_sm"    # precision grip, index only
    WRIST_ROTATION        = "wrist_rotation"
    MOUTH_ACTION          = "mouth_action"             # e.g. placing food in mouth


@dataclass(frozen=True)
class GripSelectivity:
    """
    A neuron's response profile across grip types for self-execution.
    Paper identifies neurons as selective for a particular grip family;
    that selectivity typically carries over to the observation condition.
    """
    preferred_grip:   GripType
    response_hz:      dict[GripType, float]  # mean discharge per grip type

    def selectivity_index(self) -> float:
        """
        Ratio of preferred to non-preferred response.
        High index → narrow tuning; low index → broadly tuned.
        Paper does not define a formula; this captures the conceptual claim.
        """
        preferred  = self.response_hz.get(self.preferred_grip, 0.0)
        others     = [v for k, v in self.response_hz.items() if k != self.preferred_grip]
        if not others:
            return float("inf")
        mean_other = sum(others) / len(others)
        if mean_other == 0.0:
            return float("inf")
        return preferred / mean_other


# ── Proposed computational role ────────────────────────────────────────────────
# §Discussion: the authors propose that mirror neurons implement a
# "direct-matching hypothesis" — the observer understands an action by
# internally mapping it onto their own motor repertoire.
# This is a *recognition-by-simulation* mechanism:
#   observed_action → premotor activation → same representation as self-execution
# This prefigures the imitation-learning framing adopted by the AI community later.

@dataclass
class DirectMatchingHypothesis:
    """
    Conceptual model of the recognition-by-simulation claim (§Discussion).

    When an agent observes action A performed by another agent, F5 neurons
    that would fire during self-execution of A become active. The shared
    representation allows the observer to "understand" A without requiring
    explicit inference about the other agent's intentions.
    """
    motor_repertoire: set[ActionType]  # actions the observer can execute

    def can_recognize(self, observed_action: ActionType) -> bool:
        """
        Recognition is possible iff the action is in the observer's motor repertoire.
        Paper §Discussion: "We suggest that the recognition ... requires the activation
        of the motor system of the observer."
        Actions outside the observer's repertoire should not activate mirror neurons.
        """
        return observed_action in self.motor_repertoire

    def match(
        self,
        observed_action: ActionType,
        observed_agent:  Agent,
    ) -> Optional[ActionType]:
        """
        Returns the internally matched action if recognition succeeds, else None.
        The match is same-type (congruent) by hypothesis; broad congruence means
        the match may be at the category level rather than token level.
        """
        if observed_agent == Agent.MONKEY:
            return None  # self-observation is not the paper's condition
        if self.can_recognize(observed_action):
            return observed_action
        return None


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_mirror_neuron_criterion() -> None:
    # A neuron that fires during both execution and observation is classified as a mirror neuron.
    neuron = NeuronRecord(
        neuron_id  = "F5-047",
        baseline_hz = 2.1,
        exec_hz    = 38.4,   # strong execution response
        obs_hz     = 22.7,   # above-baseline observation response → mirror neuron
    )
    assert neuron.is_mirror_neuron

    non_mirror = NeuronRecord(
        neuron_id   = "F5-100",
        baseline_hz = 1.8,
        exec_hz     = 31.0,
        obs_hz      = 2.0,   # no observation response → canonical motor neuron only
    )
    assert not non_mirror.is_mirror_neuron


def test_example_population_fraction() -> None:
    # Paper: ~92 of 532 neurons were mirror neurons (~17%).
    pop = F5Population(neurons=[
        NeuronRecord(neuron_id=f"N{i}", baseline_hz=2.0, exec_hz=30.0, obs_hz=15.0)
        for i in range(92)
    ] + [
        NeuronRecord(neuron_id=f"M{i}", baseline_hz=2.0, exec_hz=30.0, obs_hz=1.0)
        for i in range(440)
    ])
    assert len(pop.mirror_neurons) == 92
    assert abs(pop.mirror_fraction - 92 / 532) < 0.01


def test_example_goal_directed_selectivity() -> None:
    # Key control: mirror neurons respond to full-action but not to mimed action.
    neuron = NeuronRecord(neuron_id="F5-012", baseline_hz=1.5, exec_hz=25.0, obs_hz=20.0)
    profile = ResponseProfile(
        neuron    = neuron,
        responses = {
            StimulusCondition.FULL_ACTION:  20.0,   # experimenter grasps real object
            StimulusCondition.MIMED_ACTION:  3.0,   # same motion, no object
            StimulusCondition.OBJECT_ONLY:   1.8,   # object visible but no action
        },
    )
    assert profile.selective_for_goal_directed()


def test_example_psth_alignment() -> None:
    # Align a sparse spike train to action onset; verify PSTH has correct bin count.
    spike_times = [50.0, 120.0, 135.0, 290.0, 310.0, 420.0]  # ms since trial start
    event_time  = 100.0  # ms — grip onset
    psth = align_to_event(spike_times, event_time, bin_width_ms=20.0,
                          window_ms=(-200.0, 600.0))
    expected_bins = int((600.0 - (-200.0)) / 20.0)
    assert len(psth.spike_density) == expected_bins


def test_example_grip_selectivity_index() -> None:
    # A neuron strongly selective for precision grip shows a high selectivity index.
    sel = GripSelectivity(
        preferred_grip = GripType.FINGER_PREHENSION,
        response_hz    = {
            GripType.FINGER_PREHENSION:    45.0,
            GripType.WHOLE_HAND_PREHENSION: 8.0,
            GripType.WRIST_ROTATION:        3.0,
        },
    )
    idx = sel.selectivity_index()
    assert idx > 1.0   # selective neurons have index > 1


def test_example_direct_matching_hypothesis() -> None:
    # An observer whose motor repertoire includes grasping can "recognise" observed grasping.
    observer = DirectMatchingHypothesis(
        motor_repertoire={ActionType.GRASPING, ActionType.PLACING, ActionType.HOLDING}
    )
    matched = observer.match(ActionType.GRASPING, Agent.EXPERIMENTER)
    assert matched == ActionType.GRASPING

    # Tearing is outside this observer's repertoire — no mirror activation expected.
    not_matched = observer.match(ActionType.TEARING, Agent.EXPERIMENTER)
    assert not_matched is None


def test_example_execution_observation_ratio() -> None:
    # For a typical mirror neuron, the observation rate is a substantial fraction
    # of the execution rate (not 1:1, but not negligible either).
    neuron = NeuronRecord(
        neuron_id   = "F5-081",
        baseline_hz  = 2.5,
        exec_hz     = 40.0,
        obs_hz      = 18.0,
    )
    ratio = execution_observation_ratio(neuron)
    assert ratio is not None
    assert 0.2 < ratio < 1.5   # paper neurons span roughly this range


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full statistical analysis (ANOVAs on firing rates per condition) —
#            the paper's primary evidence; Python arithmetic would replicate mechanics
#            but add no insight beyond what the response-profile dataclasses show
# uncovered: electrode placement and histology — needed to confirm area F5 vs. F4;
#            method detail, not a computational concept
# uncovered: monkey behavioral training protocol — trial structure, reward schedule,
#            object set; experimental logistics, not the conceptual contribution
# uncovered: comparison with area STS visual neurons — paper §Discussion contrasts
#            F5 mirror neurons with STS neurons that respond to biological motion
#            but have no motor component; the distinction motivates the "matching"
#            claim but is better read as prose than modeled in code
# uncovered: evolutionary and imitation-learning implications (§Discussion) —
#            the authors speculate that mirror neurons underlie imitation in primates;
#            this is a hypothesis, not a result, and is better captured in THINKING.md
