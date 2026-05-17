"""
Dehaene, Kerszberg & Changeux (1998) — "A neuronal model of a global workspace in effortful cognitive tasks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Two Computational Spaces ───────────────────────────────────────────────────
# §"Theoretical Premises": the brain contains two distinct computational spaces.
# 1. Processors: parallel, modular, specialized (sensory/motor/memory/evaluation/attention).
# 2. Global workspace: distributed neurons with LONG-RANGE axons interconnecting processors.

class ProcessorType(str, Enum):
    PERCEPTUAL   = "perceptual"    # object-oriented ventral/lateral temporal areas
    MOTOR        = "motor"         # premotor, SMA, basal ganglia, cerebellum
    MEMORY       = "memory"        # hippocampus, parahippocampal (long-term memory)
    EVALUATION   = "evaluation"    # orbitofrontal, AC, amygdala, reward signals
    ATTENTION    = "attention"     # parietal lobe visuo-spatial attention

@dataclass
class SpecializedProcessor:
    """
    A modular, informationally-encapsulated processing subsystem (§Theoretical Premises).
    Processors do not communicate directly with each other — they go through the workspace.
    Corresponds to distinct cortical domains with specific local/medium-range connections.
    """
    proc_type:   ProcessorType
    area_label:  str                # anatomical shorthand (e.g. "V4", "dlPFC")
    activation:  float = 0.0       # current activity level
    encapsulated: bool = True       # paper: "encapsulate information relevant to its function"

@dataclass
class GlobalWorkspace:
    """
    Distributed set of neurons with long-range excitatory axons (§Theoretical Premises).
    Key property: at any moment only ONE coherent pattern of workspace neurons is active —
    winner-take-all exclusion. This is the 'all-or-none invasive property' (§Theoretical Premises).
    Anatomically: mainly layers 2/3 pyramidal neurons of dlPFC and inferior parietal cortex.
    """
    active_content: str | None = None      # the current 'winning' representation
    activation:     float = 0.0            # amplitude of workspace activity
    vigilance:      float = 0.5            # global modulation signal (mesencephalic reticular)
    # Workspace neurons are heavily interconnected (long-range excitatory), enabling
    # self-sustained activity that outlasts the peripheral stimulus.


# ── Gating Mechanism: Ascending and Descending Connections ────────────────────
# §"Selective Gating of Workspace Inputs and Outputs":
# Descending projections from workspace to processors implement ATTENTIONAL GATING.
# F(Sdesc) modulates ascending input: amplification if Sdesc > 0, suppression if Sdesc < 0.

def gating_function(s_desc: float) -> float:
    """
    Monotonic modulating function F for descending gating (§Network Architecture).
    F(x→-∞) → 0, F(0) = 1 (normal unattended processing), F(x→+∞) → 2 (amplification).
    In the paper: sigmoid-based, squashing into [0, 2].
    """
    return 2.0 / (1.0 + math.exp(-s_desc))   # sigmoid mapping [−∞, ∞] → (0, 2)

def excitatory_unit_activation(
    s_asc:  float,   # ascending (sensory) input
    s_desc: float,   # descending (workspace) modulation
) -> float:
    """
    Excitatory unit update rule (§Network Architecture):
    SEXC = sigmoid(S_asc * F(S_desc))
    Separates ascending and descending contributions so that descending
    signals GATE (multiply) rather than ADD TO ascending input.
    """
    gated = s_asc * gating_function(s_desc)
    return 1.0 / (1.0 + math.exp(-gated))   # sigmoid squashing


# ── Assembly Architecture ──────────────────────────────────────────────────────
# §"Network Architecture and Dynamics": each 'assembly' consists of:
#   - one excitatory unit
#   - one gating inhibitory unit  (mediates attentional suppression, multiplicative)
#   - one processing inhibitory unit (additive, always active during processing)

@dataclass
class CorticalColumn:
    """
    Minimal unit of the simulation: excitatory + gating-inhibitory + processing-inhibitory
    (§Network Architecture). Represents ~100 real neurons.
    """
    excitatory:   float = 0.0   # SEXC — the signal carried forward
    gating_inh:   float = 0.0   # gating inhibitory unit — suppresses attentional intrusions
    process_inh:  float = 0.0   # processing inhibitory unit — lateral competition

    def update(self, s_asc: float, s_desc: float) -> None:
        """One discrete-time step for the column."""
        self.excitatory  = excitatory_unit_activation(s_asc, s_desc)
        # Gating inhibitory unit (sigmoid threshold):
        self.gating_inh  = 1.0 / (1.0 + math.exp(-(s_desc * 0.5)))
        self.process_inh = 1.0 / (1.0 + math.exp(-(s_asc  * 0.5)))


# ── Reward-Modulated Hebbian Learning ─────────────────────────────────────────
# §"Network Architecture and Dynamics": workspace weights are modified by
# Δw_post,pre = ε * R * Spre * (2 − Spost)
# where R = +1 (correct) or −1 (incorrect reward signal).
# This is a chemical Hebb rule (paper: allosteric receptor mechanism).

def reward_hebbian_update(
    w:      float,   # current synaptic weight
    r:      float,   # reward signal: +1 (correct) or −1 (incorrect)
    s_pre:  float,   # presynaptic activity
    s_post: float,   # postsynaptic activity
    eps:    float = 0.1,
) -> float:
    """
    Reward-modulated Hebbian weight update (§Network Architecture).
    Weights bounded in [0, w_max]; here w_max=7 per the paper's simulation.
    Incorrect reward DESTABILIZES self-sustaining excitatory connections in the workspace.
    """
    delta = eps * r * s_pre * (2.0 - s_post)
    return max(0.0, min(7.0, w + delta))


# ── Vigilance Signal Dynamics ─────────────────────────────────────────────────
# §Network Architecture: vigilance V is a global modulatory signal.
# V drops slowly during correct performance; spikes after errors.

def update_vigilance(v: float, reward: float) -> float:
    """
    Vigilance update rule (§Network Architecture).
    Correct trial (R>0): V decreases slowly (→ routine automatization).
    Error trial (R≤0):   V jumps toward 1 (→ workspace recruited urgently).
    """
    if reward > 0:
        return v - 0.1 * v          # slow decrease: routinization
    else:
        return v + 0.5 * (1.0 - v)  # sharp increase: error → workspace reactivation


# ── Stroop Task Simulation (Conceptual) ───────────────────────────────────────
# §"Implementation of the Stroop Tasks":
# Three tasks:
#   1. Routine color naming (easy) — direct processor pathway suffices
#   2. Routine word naming with color interference (easy) — strong word-to-name path
#   3. Effortful color naming with word interference — workspace required
# The model learns to selectively AMPLIFY the color pathway and SUPPRESS the word pathway.

class StroopTask(str, Enum):
    COLOR_NAMING      = "color-naming"        # routine; workspace NOT needed
    WORD_NAMING       = "word-naming"         # routine with interference; NOT needed
    EFFORTFUL_COLOR   = "effortful-color"     # workspace REQUIRED (§Simulation Results)

@dataclass
class StroopNetwork:
    """
    Minimal conceptual model of the Stroop network (§"Implementation of Stroop Tasks").
    Word path is stronger initially (higher connection weight) due to reading frequency.
    Workspace descending projections learn to amplify color and suppress word.
    """
    word_to_name_weight:  float = 2.0   # stronger (paper: "greater frequency of word naming")
    color_to_name_weight: float = 1.0   # weaker initially
    workspace_active:     bool = False
    desc_color_amp:       float = 0.0   # workspace descending amplification for color
    desc_word_supp:       float = 0.0   # workspace descending suppression for word

    def requires_workspace(self, task: StroopTask) -> bool:
        """
        Paper prediction: effortful tasks recruit workspace; routine tasks do not
        (§Simulation Results: eight properties of workspace activation).
        """
        return task == StroopTask.EFFORTFUL_COLOR


# ── Eight Predictions of Workspace Activation ─────────────────────────────────
# §"Simulation Results": the model predicts workspace is active:
# (i) absent during routine, (ii) sudden on novel task introduction,
# (iii) variable during search phase, (iv) stable during effortful execution,
# (v) decreases during routinization, (vi) resumes after error,
# (vii) present during delay period, (viii) transiently mobilizes processors.

class WorkspaceState(str, Enum):
    ABSENT        = "absent"         # routine task — processor-only
    SEARCHING     = "searching"      # novel task — random workspace patterns
    EFFORTFUL     = "effortful"      # stable workspace activation required
    ROUTINIZED    = "routinized"     # workspace withdrawn after learning
    ERROR_REBOUND = "error-rebound"  # workspace sharply reactivated after error
    DELAY_ACTIVE  = "delay-active"   # sustained during working-memory delay period


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_gating_function_values() -> None:
    # §Network Architecture: F(0)=1 (unattended), F(+large)→2 (amplification)
    assert abs(gating_function(0.0) - 1.0) < 0.01
    assert gating_function(10.0) > 1.9    # near 2 (amplification)
    assert gating_function(-10.0) < 0.1   # near 0 (suppression)


def test_example_reward_hebbian_stabilizes() -> None:
    # §Network Architecture: positive reward strengthens connection
    w_new = reward_hebbian_update(w=3.0, r=1.0, s_pre=0.8, s_post=0.5, eps=0.1)
    assert w_new > 3.0   # weight increased

def test_example_reward_hebbian_destabilizes() -> None:
    # §Network Architecture: negative reward weakens self-sustaining workspace weights
    w_new = reward_hebbian_update(w=3.0, r=-1.0, s_pre=0.8, s_post=0.5, eps=0.1)
    assert w_new < 3.0   # weight decreased


def test_example_vigilance_dynamics() -> None:
    # §Network Architecture: vigilance falls during correct runs, spikes on error
    v = 0.8
    v_after_correct = update_vigilance(v, reward=1.0)
    assert v_after_correct < v      # slow drop
    v_after_error = update_vigilance(0.2, reward=-1.0)
    assert v_after_error > 0.2      # sharp increase


def test_example_stroop_workspace_requirement() -> None:
    # §Simulation Results: only effortful task requires workspace
    net = StroopNetwork()
    assert not net.requires_workspace(StroopTask.COLOR_NAMING)
    assert not net.requires_workspace(StroopTask.WORD_NAMING)
    assert net.requires_workspace(StroopTask.EFFORTFUL_COLOR)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: short-term weight multiplier (w' for error-trial depression) —
#            molecular allosteric receptor mechanism; the biological detail is
#            in the paper but not structurally novel beyond reward_hebbian
# uncovered: Gaussian patchy connectivity scheme — the spatial statistics of
#            workspace-to-processor random connections; a parameter choice, not
#            a novel concept
# uncovered: delayed-response task simulation — the workspace sustains activity
#            across an inter-stimulus interval; illustrated conceptually by
#            WorkspaceState.DELAY_ACTIVE above
# uncovered: brain-imaging predictions (§Empirical Tests) — laminar fMRI,
#            coherence in MEG; these are empirical predictions, not code concepts
