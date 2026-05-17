"""
Gallese, Fadiga, Fogassi, Rizzolatti (1996) — "Action recognition in the premotor cortex"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import numpy as np

# ── Area F5 motor vocabulary ───────────────────────────────────────────────────
# F5 is the rostral inferior part of area 6 in macaque premotor cortex.
# Neurons here encode goal-directed hand and mouth movements, not raw kinematics.
# The paper recorded 532 F5 neurons; 92 were mirror neurons (§Results).

class GripType(Enum):
    PRECISION_GRIP     = auto()   # index + thumb; evoked by small objects
    FINGER_PREHENSION  = auto()   # thumb + other fingers; narrow containers
    WHOLE_HAND         = auto()   # all fingers around object; large objects
    UNSELECTIVE        = auto()   # fires for multiple grip types

class MotorAction(Enum):
    GRASPING           = auto()   # hand approaching and closing on object
    PLACING            = auto()   # moving stimulus toward a plane or support
    MANIPULATING       = auto()   # touching/moving object with fingers to take it
    HOLDING            = auto()   # keeping object in hand
    HANDS_INTERACTION  = auto()   # one hand moves toward other hand holding object
    TEARING            = auto()
    BRINGING_TO_MOUTH  = auto()

class Effector(Enum):
    HAND  = auto()
    MOUTH = auto()
    TOOL  = auto()   # pliers, forceps — typically ineffective for mirror neurons


# ── Neuron classification ──────────────────────────────────────────────────────

@dataclass
class F5Neuron:
    """Base class for premotor F5 neurons. All F5 neurons have motor properties."""
    neuron_id:     str
    motor_actions: list[MotorAction]     # actions that drive the motor response
    grip_type:     GripType = GripType.UNSELECTIVE  # grip selectivity (§Motor responses)

@dataclass
class MirrorNeuron(F5Neuron):
    """
    Mirror neuron (paper: 'mirror neuron') — fires both during:
      (a) monkey's own goal-directed movements, and
      (b) observation of the same class of actions made by the experimenter.
    n = 92 out of 532 recorded F5 neurons (§Results).

    Key constraint: visual trigger requires agent-object interaction.
    Agent alone or object alone is insufficient (§Visual properties).
    """
    visual_triggers:       list[MotorAction] = field(default_factory=list)
    preferred_effector:    Effector          = Effector.HAND  # hand >> tool (§Visual properties)
    hand_selective:        bool              = False          # 37.5% showed hand preference (§Hand preference)
    directionally_selective: bool            = False          # 30/47 showed direction pref (§Action direction)
    fires_in_darkness:     bool              = True           # confirmed in n=14; motor prop, not visual (§Action obs vs execution)

@dataclass
class MirrorLikeNeuron(F5Neuron):
    """
    Mirror-like neuron — has mirror neuron visual response properties but lacks
    the corresponding motor response. n = 25 (§Mirror-like neurons).
    Unlike true mirror neurons, these cannot close the observation-execution loop.
    """
    visual_triggers: list[MotorAction] = field(default_factory=list)


# ── Visuo-motor congruence taxonomy ───────────────────────────────────────────
# The relationship between what a mirror neuron responds to visually and what
# it codes motorically. Three classes (§Visuo-motor congruence):

class CongruenceClass(Enum):
    STRICTLY_CONGRUENT = auto()
    # n=29 (31.5%): observed and executed action match in *both* general action
    # (e.g. grasping) AND specific execution (e.g. precision grip).

    BROADLY_CONGRUENT  = auto()
    # n=56 (60.9%): a link exists but not identity. Three subtypes:
    #   (1) Motor-specific / visually-broad: fires for one grip motorically,
    #       responds to multiple grips visually (n=7).
    #   (2) Motor-narrow / visually-broad by action type: one motor action,
    #       two+ visual actions (n=46).
    #   (3) Goal-coding: fires for mouth or hand grasping visually,
    #       codes only hand grasping motorically — abstraction over effector (n=3).

    NON_CONGRUENT      = auto()
    # n=7 (7.6%): no clear relationship between visual trigger and motor code.


@dataclass
class CongruenceProfile:
    """Records the full visuo-motor profile for a single mirror neuron."""
    neuron:           MirrorNeuron
    congruence_class: CongruenceClass
    # subtype only meaningful for BROADLY_CONGRUENT
    broadly_congruent_subtype: Optional[int] = None   # 1, 2, or 3 per taxonomy above


# ── Observation/execution matching system ─────────────────────────────────────
# The mirror neuron system (MNS) is proposed as a mechanism that matches
# observed actions onto the observer's own motor vocabulary (§Possible functional role).
# This is the paper's central theoretical contribution.

@dataclass
class MotorVocabulary:
    """
    F5 'motor vocabulary' (paper term, §Discussion): the set of goal-directed
    actions encoded by F5 neurons. Each action is a motor program keyed by
    MotorAction + optional GripType, not by kinematics or effector trajectory.
    """
    entries: dict[tuple[MotorAction, GripType], list[F5Neuron]] = \
        field(default_factory=dict)

    def register(self, action: MotorAction, grip: GripType, neuron: F5Neuron) -> None:
        key = (action, grip)
        self.entries.setdefault(key, []).append(neuron)

    def mirror_neurons_for(self, action: MotorAction, grip: GripType) -> list[MirrorNeuron]:
        return [n for n in self.entries.get((action, grip), [])
                if isinstance(n, MirrorNeuron)]


def observation_execution_match(
    observed:  tuple[MotorAction, GripType],
    vocab:     MotorVocabulary,
) -> list[MirrorNeuron]:
    """
    Core mirror system operation: given an observed action, retrieve the
    mirror neurons whose visual trigger matches and that also have motor
    properties for that action category.

    This is the 'matching' the paper proposes (§Possible functional role):
    the observer's premotor system activates the same motor representation
    that *would* be used to execute the action, enabling action understanding
    without requiring explicit inference.
    """
    action, grip = observed
    return vocab.mirror_neurons_for(action, grip)


# ── Agent-object interaction requirement ──────────────────────────────────────
# Mirror neurons are NOT simple motion or object detectors. The visual trigger
# requires *interaction* between agent (hand/mouth) and target object.
# Table summarizing what triggers vs. what does not (§Visual properties):

@dataclass
class VisualStimulus:
    has_agent:          bool        # experimenter's hand or mouth present
    has_object:         bool        # 3D object or food present
    agent_contacts_obj: bool        # agent acts *on* the object
    effector:           Effector
    action_type:        MotorAction

def is_effective_visual_trigger(s: VisualStimulus) -> bool:
    """
    Approximate the selectivity rule for mirror neurons (§Visual properties,
    §Agent of action).

    Effective:     hand-grasps-raisin, experimenter-places-food-on-tray
    Ineffective:   hand alone (miming in air), object alone (3D solid shown),
                   tool-grasps-object (usually weak/absent),
                   emotional gestures, face movements.
    """
    if not (s.has_agent and s.has_object and s.agent_contacts_obj):
        return False
    if s.effector == Effector.TOOL:
        return False   # tools typically ineffective (§Grasping neurons, Fig. 1B)
    return True


# ── Strictly-congruent mirror neuron example ──────────────────────────────────
# The precision-grip neuron (Fig. 9): responds ONLY to precision-grip observation
# and fires ONLY during precision-grip execution. Does NOT fire for whole-hand
# grasping in either direction.

@dataclass
class PrecisionGripMirrorNeuron(MirrorNeuron):
    """
    Instantiation of a strictly congruent mirror neuron (Fig. 9, §Visuo-motor congruence).
    Both visual trigger and motor code are precision grip; any other grip is ineffective
    in both modalities.
    """
    def visually_responsive(self, stimulus: VisualStimulus, grip: GripType) -> bool:
        return (is_effective_visual_trigger(stimulus)
                and stimulus.action_type == MotorAction.GRASPING
                and grip == GripType.PRECISION_GRIP)

    def motorically_responsive(self, action: MotorAction, grip: GripType) -> bool:
        return action == MotorAction.GRASPING and grip == GripType.PRECISION_GRIP


# ── Broadly-congruent subtype 3: goal coding ──────────────────────────────────
# n=3 neurons responded visually to mouth OR hand grasping, but fired motorically
# only during hand grasping. The equivalence is over the *goal* (getting food),
# not effector identity. This is an early hint of goal-level abstraction.

@dataclass
class GoalLevelMirrorNeuron(MirrorNeuron):
    """
    Broadly congruent subtype 3 (§Visuo-motor congruence): visual response
    generalises across effectors sharing the same goal; motor response is
    effector-specific.
    """
    visual_effectors: list[Effector] = field(default_factory=lambda: [Effector.HAND, Effector.MOUTH])
    motor_effector:   Effector       = Effector.HAND

    def visually_responsive(self, stimulus: VisualStimulus) -> bool:
        return (is_effective_visual_trigger(stimulus)
                and stimulus.action_type == MotorAction.GRASPING
                and stimulus.effector in self.visual_effectors)

    def motorically_responsive(self, action: MotorAction, effector: Effector) -> bool:
        return action == MotorAction.GRASPING and effector == self.motor_effector


# ── Population statistics from the paper ──────────────────────────────────────

@dataclass
class F5PopulationStats:
    """
    Summary counts from the paper (§Results + Tables 1-3).
    Useful for checking any computational model against the reported data.
    """
    total_recorded:             int = 532
    mirror_neuron_count:        int = 92     # both visual and motor properties
    mirror_like_count:          int = 25     # visual only, no motor response

    # Mirror neuron motor class breakdown (Table 3)
    grasp_hand_and_mouth:       int = 11     # 11.9%
    grasp_hand_only:            int = 60     # 65.2% — largest class
    grasp_mouth_only:           int = 9      # 9.8%
    manipulation_motor:         int = 8      # 8.7%
    tearing:                    int = 2      # 2.2%
    bringing_to_mouth:          int = 2      # 2.2%

    # Visuo-motor congruence breakdown (§Visuo-motor congruence)
    strictly_congruent_count:   int = 29     # 31.5%
    broadly_congruent_count:    int = 56     # 60.9%
    non_congruent_count:        int = 7      # 7.6%

    # Selectivity (§Hand preference, §Action direction)
    hand_selective_tested:      int = 32
    hand_selective_count:       int = 12     # 37.5%
    directionally_tested:       int = 47
    directionally_selective:    int = 30     # 63.8%; 83.3% preferred ipsilateral direction

    def mirror_fraction(self) -> float:
        return self.mirror_neuron_count / self.total_recorded

    def congruence_fractions(self) -> dict[str, float]:
        n = self.mirror_neuron_count
        return {
            "strictly_congruent": self.strictly_congruent_count / n,
            "broadly_congruent":  self.broadly_congruent_count  / n,
            "non_congruent":      self.non_congruent_count       / n,
        }


# ── Firing-rate schematic ──────────────────────────────────────────────────────
# The paper reports histograms aligned to the moment the experimenter touches
# the object (§Physiological procedures). This models the temporal profile shape.

def schematic_mirror_firing(
    n_trials:    int = 10,
    bin_width_ms: int = 20,
) -> np.ndarray:
    """
    Synthetic spike-density array illustrating the mirror neuron's dual-mode firing.
    Real data in the paper: spikes/bin histograms summed over 8-10 trials, aligned
    to contact time (§Physiological procedures and data recording).

    Shape: (2, n_bins) — row 0 = observation epoch, row 1 = execution epoch.
    Values are arbitrary units; the qualitative pattern (dual peak, tool suppression)
    is what matters.
    """
    n_bins = 100
    rng = np.random.default_rng(42)
    baseline = rng.poisson(lam=1, size=(2, n_bins)).astype(float)

    # observation peak: bins 40-60 (experimenter grasps)
    baseline[0, 40:60] += rng.poisson(lam=8, size=20)
    # execution peak: bins 75-90 (monkey grasps)
    baseline[1, 75:90] += rng.poisson(lam=10, size=15)
    return baseline


def schematic_tool_suppression(base: np.ndarray) -> np.ndarray:
    """
    Model the observation that tool-mediated actions evoke 'only a very weak
    discharge' compared to hand-mediated actions (§Grasping neurons, Fig. 1B).
    Tool response is roughly 10-20% of the hand response.
    """
    tool_response = base.copy()
    tool_response[0] *= 0.15   # observation epoch strongly attenuated
    return tool_response


# ── Broca's area / F5 homology hypothesis ─────────────────────────────────────
# The paper's speculative extension to humans (§Mirror system in humans).
# Two strands of evidence: TMS motor-evoked potential increase during grasping
# observation (Fadiga et al., 1995), and PET activation of posterior inferior
# frontal gyrus (Broca's area / area 44-45) during grasping observation.

@dataclass
class CorticalHomologyHypothesis:
    """
    Paper's proposal (§Mirror system in humans): monkey F5 and human Broca's area
    (posterior inferior frontal gyrus) are homologous, and both contain
    observation-execution matching neurons.

    Implication: the mirror system may underlie action recognition *and*,
    given Broca's area's role in speech, phonetic gesture recognition —
    connecting to Liberman's motor theory of speech perception (§Mirror system in humans).
    """
    monkey_area:  str = "F5"                          # rostral inferior area 6
    human_area:   str = "posterior inferior frontal gyrus"  # Broca's area 44/45
    evidence_tms: str = "Fadiga et al. 1995 — increased MEP amplitude during grasping observation"
    evidence_pet: str = "Rizzolatti et al. 1996b — superior temporal sulcus + Broca's area activated"

    # Extension to language (speculative, paper's §Mirror system in humans)
    speech_perception_link: str = (
        "If phonetic-gesture mirror neurons exist in Broca's area, they would provide "
        "the neurophysiological substrate for Liberman's motor theory of speech perception "
        "(Liberman et al. 1967; Liberman & Mattingly 1985)."
    )


# ── Control experiments ────────────────────────────────────────────────────────
# Two controls rule out covert movement as the source of mirror neuron activity
# (§Control experiments):

@dataclass
class ControlResult:
    name:        str
    description: str
    finding:     str

EMG_CONTROL = ControlResult(
    name        = "EMG recording",
    description = "Surface EMG from opponens pollicis, flexor/extensor digitorum, "
                  "orbicularis oris during action observation",
    finding     = "No EMG activity during observation epochs; activity only during "
                  "monkey's own active grasping. Rules out covert muscle movement "
                  "as driver of mirror neuron discharge.",
)

F1_CONTROL = ControlResult(
    name        = "Primary motor cortex (F1 / area 4) recording",
    description = "Single-unit recording from hand field of Fl during action observation",
    finding     = "None of n=49 F1 neurons discharged during experimenter's actions. "
                  "Mirror firing is specific to F5; primary motor cortex is not activated "
                  "above threshold during observation alone.",
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_observation_execution_matching() -> None:
    # Illustrates the core mirror system operation: a precision-grip observation
    # activates mirror neurons whose motor code is also precision grip.
    vocab = MotorVocabulary()
    neuron = MirrorNeuron(
        neuron_id      = "M9205",
        motor_actions  = [MotorAction.GRASPING],
        grip_type      = GripType.PRECISION_GRIP,
        visual_triggers= [MotorAction.GRASPING],
    )
    vocab.register(MotorAction.GRASPING, GripType.PRECISION_GRIP, neuron)

    observed = (MotorAction.GRASPING, GripType.PRECISION_GRIP)
    matched = observation_execution_match(observed, vocab)
    assert len(matched) == 1
    assert matched[0].neuron_id == "M9205"

def test_example_tool_ineffectiveness() -> None:
    # Tools rarely activate mirror neurons even for identical action geometries.
    tool_stimulus = VisualStimulus(
        has_agent          = True,
        has_object         = True,
        agent_contacts_obj = True,
        effector           = Effector.TOOL,    # pliers
        action_type        = MotorAction.GRASPING,
    )
    hand_stimulus = VisualStimulus(
        has_agent          = True,
        has_object         = True,
        agent_contacts_obj = True,
        effector           = Effector.HAND,
        action_type        = MotorAction.GRASPING,
    )
    assert not is_effective_visual_trigger(tool_stimulus)
    assert     is_effective_visual_trigger(hand_stimulus)

def test_example_agent_object_interaction_required() -> None:
    # Sight of hand alone (miming in air) or object alone does not trigger mirror neurons.
    mimicking = VisualStimulus(
        has_agent          = True,
        has_object         = False,          # no object present
        agent_contacts_obj = False,
        effector           = Effector.HAND,
        action_type        = MotorAction.GRASPING,
    )
    object_only = VisualStimulus(
        has_agent          = False,          # no agent
        has_object         = True,
        agent_contacts_obj = False,
        effector           = Effector.HAND,
        action_type        = MotorAction.GRASPING,
    )
    assert not is_effective_visual_trigger(mimicking)
    assert not is_effective_visual_trigger(object_only)

def test_example_population_stats_sanity() -> None:
    # Check that reported congruence counts sum to total mirror neurons.
    stats = F5PopulationStats()
    congruence_total = (stats.strictly_congruent_count
                        + stats.broadly_congruent_count
                        + stats.non_congruent_count)
    assert congruence_total == stats.mirror_neuron_count

    motor_total = (stats.grasp_hand_and_mouth + stats.grasp_hand_only
                   + stats.grasp_mouth_only + stats.manipulation_motor
                   + stats.tearing + stats.bringing_to_mouth)
    assert motor_total == stats.mirror_neuron_count

def test_example_dual_mode_firing() -> None:
    # Mirror neuron fires both during observation and execution; schematic
    # shows two distinct peaks in the PSTH.
    psth = schematic_mirror_firing()
    assert psth.shape == (2, 100)
    obs_peak  = float(psth[0, 40:60].mean())
    exec_peak = float(psth[1, 75:90].mean())
    assert obs_peak  > float(psth[0, :30].mean())   # observation peak above baseline
    assert exec_peak > float(psth[1, :30].mean())   # execution peak above baseline

def test_example_tool_suppression() -> None:
    # Tool response is a fraction of the hand response.
    base = schematic_mirror_firing()
    tool = schematic_tool_suppression(base)
    assert float(tool[0].mean()) < float(base[0].mean())

def test_example_strictly_congruent_selectivity() -> None:
    # Strictly congruent neuron: precision-grip stimulus triggers it;
    # whole-hand stimulus does not (both visually and motorically).
    neuron = PrecisionGripMirrorNeuron(
        neuron_id       = "strictly_congruent_ex",
        motor_actions   = [MotorAction.GRASPING],
        grip_type       = GripType.PRECISION_GRIP,
        visual_triggers = [MotorAction.GRASPING],
    )
    good_stimulus = VisualStimulus(
        has_agent=True, has_object=True, agent_contacts_obj=True,
        effector=Effector.HAND, action_type=MotorAction.GRASPING,
    )
    assert     neuron.visually_responsive(good_stimulus, GripType.PRECISION_GRIP)
    assert not neuron.visually_responsive(good_stimulus, GripType.WHOLE_HAND)
    assert     neuron.motorically_responsive(MotorAction.GRASPING, GripType.PRECISION_GRIP)
    assert not neuron.motorically_responsive(MotorAction.GRASPING, GripType.WHOLE_HAND)

def test_example_goal_level_abstraction() -> None:
    # Goal-coding mirror neuron (broadly congruent subtype 3): responds visually
    # to both hand and mouth grasping, but fires motorically only for hand grasping.
    neuron = GoalLevelMirrorNeuron(
        neuron_id       = "goal_coder_ex",
        motor_actions   = [MotorAction.GRASPING],
        grip_type       = GripType.UNSELECTIVE,
        visual_triggers = [MotorAction.GRASPING],
        visual_effectors= [Effector.HAND, Effector.MOUTH],
        motor_effector  = Effector.HAND,
    )
    mouth_grasp = VisualStimulus(
        has_agent=True, has_object=True, agent_contacts_obj=True,
        effector=Effector.MOUTH, action_type=MotorAction.GRASPING,
    )
    assert     neuron.visually_responsive(mouth_grasp)           # mouth triggers visually
    assert     neuron.motorically_responsive(MotorAction.GRASPING, Effector.HAND)
    assert not neuron.motorically_responsive(MotorAction.GRASPING, Effector.MOUTH)

def test_example_congruence_fractions() -> None:
    stats = F5PopulationStats()
    fracs = stats.congruence_fractions()
    total = sum(fracs.values())
    assert abs(total - 1.0) < 1e-9

def test_example_broca_homology() -> None:
    # Structural check: the hypothesis object captures the two evidence types
    # and the speech-perception extension.
    h = CorticalHomologyHypothesis()
    assert "F5" in h.monkey_area
    assert "Broca" in h.human_area or "frontal" in h.human_area
    assert "Liberman" in h.speech_perception_link


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: surgical and electrode implant procedures — engineering detail, no conceptual model needed
# uncovered: histological reconstruction of penetration sites (Fig. 12) — spatial map, not a computation
# uncovered: intracortical microstimulation parameters — experimental method, not the paper's contribution
# uncovered: EMG band-pass filtering and A/D conversion — signal-processing detail, not conceptual
# uncovered: direction-of-action preference geometry (§Action direction) — continuous spatial tuning, better modeled as a vector field than discrete code; code would not add insight over the text description
# uncovered: statistical testing of hand/direction preference (no formal tests reported in paper; only counts given)
