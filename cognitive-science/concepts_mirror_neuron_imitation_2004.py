"""
Rizzolatti & Craighero (2004) — "The Mirror-Neuron System"
Annual Review of Neuroscience 27:169–192.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import FrozenSet, Optional, Sequence

import numpy as np

# ── Core taxonomy ──────────────────────────────────────────────────────────────

class NeuronClass(Enum):
    CANONICAL  = auto()   # F5 neurons: respond to object presentation alone (§Monkey MNS)
    MIRROR     = auto()   # F5 neurons: respond to *observed* goal-directed action (§F5 Basic)
    STS        = auto()   # superior temporal sulcus: visual-only, no motor discharge (§Circuit)
    PF         = auto()   # inferior parietal lobule area PF/7b: bimodal, part of circuit (§Circuit)

class Congruence(Enum):
    """Relation between a mirror neuron's visual trigger and its motor code (§F5 Basic)."""
    STRICTLY_CONGRUENT = auto()   # ~1/3 of F5 mirror neurons; observed == executed action + grip type
    BROADLY_CONGRUENT  = auto()   # ~2/3 of F5 mirror neurons; similar or functionally related action

class ModalityInput(Enum):
    """Inputs that can activate a mirror neuron, per §Action Understanding Evidence."""
    VISUAL    = auto()   # seeing the action performed
    AUDITORY  = auto()   # hearing the action's characteristic sound (audio-visual mirror neurons)
    INFERRED  = auto()   # mental representation when final phase is hidden (Umiltà et al. 2001)

class Effector(Enum):
    """Body parts whose actions form distinct somatotopic representations (§Brain Imaging)."""
    MOUTH = auto()   # pars opercularis IFG + lower precentral (mouth/hand)
    HAND  = auto()   # pars opercularis IFG + precentral (more dorsal than mouth)
    FOOT  = auto()   # dorsal precentral (Buccino et al. 2001 fMRI somatotopy)

# ── F5 mirror neuron model ─────────────────────────────────────────────────────

@dataclass
class Action:
    """A goal-directed motor act, the minimal unit mirror neurons encode."""
    goal:         str                # e.g. "grasp", "break", "suck" — object relation matters
    effector:     Effector
    is_transitive: bool = True       # False = intransitive (no object); activates frontal but not parietal in humans

@dataclass
class MirrorNeuron:
    """
    Single F5 neuron with both visual and motor properties (§F5 Basic Properties).
    Discovered in macaque premotor area F5 (Di Pellegrino et al. 1992).
    """
    preferred_motor_action: Action          # action the neuron codes when *monkey acts*
    effective_visual_actions: list[Action]  # actions that trigger discharge when *observed*
    congruence:              Congruence
    active_modalities:       FrozenSet[ModalityInput] = field(
        default_factory=lambda: frozenset({ModalityInput.VISUAL})
    )

    def is_audiovisual(self) -> bool:
        """~15% of sound-responsive mirror neurons; respond to action sound alone (Kohler et al. 2002)."""
        return ModalityInput.AUDITORY in self.active_modalities

    def responds_to_hidden_action(self) -> bool:
        """
        Umiltà et al. (2001): >50% of tested neurons fire when the final grasping phase
        is occluded but the monkey infers the action from context. Motor meaning, not
        retinal image, drives the discharge.
        """
        return ModalityInput.INFERRED in self.active_modalities

    def shows_generalization(self) -> bool:
        """
        Mirror neurons tolerate variation in agent species, distance, and hand size
        while preserving selectivity for the *type* of action (§F5 Basic).
        """
        return len(self.effective_visual_actions) > 1

# ── Mouth mirror neuron sub-types ──────────────────────────────────────────────

class MouthMirrorType(Enum):
    INGESTIVE      = auto()   # ~80%; respond to eating/sucking — visual ≈ motor (Ferrari et al. 2003)
    COMMUNICATIVE  = auto()   # ~20%; visual trigger = lip smacking; motor = ingestive action

@dataclass
class MouthMirrorNeuron(MirrorNeuron):
    """
    Lateral F5 neurons (Ferrari et al. 2003). ~25% of lateral-F5 neurons have mirror properties.
    Communicative sub-type: visual and motor fields dissociate, suggesting communicative
    gestures derived from ingestive actions in evolution (§F5 Mouth Mirror Neurons).
    """
    mouth_type: MouthMirrorType = MouthMirrorType.INGESTIVE

# ── Mirror-neuron circuit ──────────────────────────────────────────────────────

@dataclass
class CorticalNode:
    """One node in the fronto-parietal mirror-neuron circuit (§Circuit)."""
    name:         str
    area:         str
    has_motor:    bool   # True = also fires during action execution
    has_visual:   bool   # True = responds to observed actions

# Core circuit (§Circuit conclusion): STS feeds PF/PFG; PF/PFG feeds F5/PMv.
STS_NODE  = CorticalNode("STS",  "superior temporal sulcus",          has_motor=False, has_visual=True)
PF_NODE   = CorticalNode("PF",   "inferior parietal lobule area PF",  has_motor=True,  has_visual=True)
F5_NODE   = CorticalNode("F5",   "ventral premotor cortex / area 44", has_motor=True,  has_visual=True)

MIRROR_CIRCUIT: list[tuple[CorticalNode, CorticalNode]] = [
    (STS_NODE, PF_NODE),   # STS → PF: visual action representation
    (PF_NODE, F5_NODE),    # PF → F5/PMv: parieto-frontal mirror pathway
]

# STS excluded from core circuit: it lacks motor properties (§Circuit conclusion).
def is_core_mirror_node(node: CorticalNode) -> bool:
    return node.has_motor and node.has_visual

# ── Human mirror-neuron system ─────────────────────────────────────────────────

class HumanMNSMeasure(Enum):
    """Non-invasive proxies for human mirror-neuron system activity (§Human MNS)."""
    MU_SUPPRESSION  = auto()   # EEG mu-rhythm desynchronisation during action observation
    MEG_SUPPRESSION = auto()   # MEG analogue, penetrates to central sulcus (Hari et al. 1998)
    TMS_MEP         = auto()   # transcranial magnetic stimulation → motor-evoked potential (MEP) amplitude
    FMRI_BOLD       = auto()   # blood-oxygen-level-dependent signal in premotor / parietal areas

@dataclass
class TMSFinding:
    """
    TMS experimental result probing human motor resonance (Fadiga et al. 1995;
    Gangitano et al. 2001; Strafella & Paus 2000; §Neurophysiological Evidence).
    """
    study:          str
    observation:    str        # what participant watched
    mep_change:     str        # direction / muscle specificity of MEP modulation
    modality:       HumanMNSMeasure = HumanMNSMeasure.TMS_MEP

FADIGA_1995 = TMSFinding(
    study="Fadiga et al. 1995",
    observation="experimenter grasping objects OR meaningless arm gestures",
    mep_change="increase, selective to muscles used in observed movement",
)

GANGITANO_2001 = TMSFinding(
    study="Gangitano et al. 2001",
    observation="continuous grasping movement, sampled at multiple phases",
    mep_change="MEP amplitude tracks the time-course of the observed movement phase",
    # implies human MNS encodes movement kinematics, not just action goals (§Neurophysiological)
)

BALDISSERA_2001 = TMSFinding(
    study="Baldissera et al. 2001",
    observation="hand opening vs. hand closing",
    mep_change="spinal H-reflex OPPOSITE to cortical resonance — inhibitory gate prevents overt imitation",
)

# ── Human vs. monkey MNS differences ──────────────────────────────────────────

@dataclass
class SpeciesDifference:
    """Key expansions of the mirror-neuron system in humans (§Neurophysiological conclusion)."""
    property: str
    monkey:   bool
    human:    bool

SPECIES_DIFFERENCES: list[SpeciesDifference] = [
    SpeciesDifference(
        "intransitive (non-object-directed) actions trigger MNS",
        monkey=False, human=True,   # Fadiga et al. 1995; Maeda et al. 2002
    ),
    SpeciesDifference(
        "MNS encodes movement kinematics, not only action goal",
        monkey=False, human=True,   # Gangitano et al. 2001 time-course MEP
    ),
    SpeciesDifference(
        "imitation learning from novel model",
        monkey=False, human=True,   # evolutionary argument §Imitation
    ),
    SpeciesDifference(
        "MNS responds to pantomimes (mimed actions)",
        monkey=False, human=True,   # Buccino et al. 2001; Grézes et al. 2003
    ),
]

# ── Somatotopic organisation (fMRI, Buccino et al. 2001) ──────────────────────

@dataclass
class SomatotopicActivation:
    """fMRI activation cluster during observation of effector-specific actions (§Brain Imaging)."""
    effector:        Effector
    frontal_region:  str    # IFG pars opercularis and/or precentral gyrus sub-region
    parietal_region: Optional[str]  # present for transitive; absent/sub-threshold for intransitive

SOMATOTOPY: list[SomatotopicActivation] = [
    SomatotopicActivation(
        Effector.MOUTH,
        frontal_region="lower precentral + pars opercularis IFG (bilateral)",
        parietal_region="rostral inferior parietal lobule (transitive only)",
    ),
    SomatotopicActivation(
        Effector.HAND,
        frontal_region="pars opercularis IFG + precentral (more dorsal than mouth)",
        parietal_region="rostral inferior parietal lobule (transitive only)",
    ),
    SomatotopicActivation(
        Effector.FOOT,
        frontal_region="dorsal precentral gyrus",
        parietal_region="posterior parietal lobe (transitive only)",
    ),
]

# ── Cross-species action recognition ──────────────────────────────────────────

class RecognitionMechanism(Enum):
    """Two modes of action recognition found by Buccino et al. 2004 (§MNS Properties)."""
    MOTOR_RESONANCE  = auto()   # action in observer's repertoire → MNS activation + "personal knowledge"
    VISUAL_ONLY      = auto()   # action not in observer's repertoire → no frontal mirror activation

def classify_recognition(
    action_in_repertoire: bool,
    communicative: bool,
    agent_species: str,  # "human" | "monkey" | "dog"
) -> RecognitionMechanism:
    """
    Buccino et al. (2004): biting by any species → motor resonance (parietal + pars opercularis).
    Dog barking → no frontal activation; speech reading → left pars opercularis only.
    """
    if action_in_repertoire:
        return RecognitionMechanism.MOTOR_RESONANCE
    if communicative and agent_species == "dog":
        return RecognitionMechanism.VISUAL_ONLY
    return RecognitionMechanism.VISUAL_ONLY

# ── Imitation learning circuit ─────────────────────────────────────────────────

class ImitationPhase(Enum):
    """Event-related fMRI phases from guitar-chord imitation study (Buccino et al., §Imitation Learning)."""
    OBSERVATION      = auto()   # watch expert; activates PF + PMv + pars opercularis IFG
    PAUSE            = auto()   # new motor pattern formation; adds area 46 (DLPFC) + PMd orchestration
    EXECUTION        = auto()   # perform chord; mostly contralateral sensorimotor cortex
    REST             = auto()

@dataclass
class ImitationActivation:
    """Cortical signature for each imitation phase (§Imitation Learning)."""
    phase:              ImitationPhase
    core_mirror_active: bool       # PF + PMv + pars opercularis IFG
    superior_parietal:  bool       # kinesthetic copy of intended movement
    area_46_dlpfc:      bool       # prefrontal orchestration of motor sequence recombination
    primary_motor:      bool       # contralateral sensorimotor cortex

IMITATION_ACTIVATIONS: list[ImitationActivation] = [
    ImitationActivation(ImitationPhase.OBSERVATION, core_mirror_active=True,  superior_parietal=True,  area_46_dlpfc=False, primary_motor=False),
    ImitationActivation(ImitationPhase.PAUSE,       core_mirror_active=True,  superior_parietal=True,  area_46_dlpfc=True,  primary_motor=False),
    ImitationActivation(ImitationPhase.EXECUTION,   core_mirror_active=False, superior_parietal=False, area_46_dlpfc=False, primary_motor=True),
]

# ── Language evolution hypothesis ─────────────────────────────────────────────

class SemanticsRoot(Enum):
    """
    Two roots to word semantics proposed by Rizzolatti & Arbib (1998) (§Speech Evolution).
    """
    ANCIENT_MOTOR    = auto()   # action mirror-neuron system; gesture → meaning without mediation
    RECENT_ECHO      = auto()   # echo-neuron system; auditory → speech motor resonance

@dataclass
class EchoNeuron:
    """
    Hypothesised human neuron type (§Auditory Modality): fires both when producing a sound
    and when hearing that same sound. Evidence: TMS shows tongue/lip MEP increase during
    speech listening (Fadiga et al. 2002; Watkins et al. 2003).
    """
    preferred_phoneme_class: str   # e.g. "linguo-palatal /r/" vs. "labio-dental /f/"

    def resonates_to_speech(self) -> bool:
        """
        Fadiga et al. (2002): /r/ words increase tongue MEPs vs. /f/ words;
        effect larger for real words than pseudowords.
        """
        return True  # model assumption: all echo neurons show motor resonance

@dataclass
class ParityRequirement:
    """
    Core property of a communication system grounded in mirror neurons (§Gestural Communication).
    Sender and receiver share the same motor representation of the signal.
    This is the mechanism Rizzolatti & Arbib (1998) claim makes mirror-based communication
    non-arbitrary: semantics is inherent to the gesture, not conventionally assigned.
    """
    sender_fires_on_execution: bool = True
    receiver_fires_on_observation: bool = True

    def is_satisfied(self) -> bool:
        return self.sender_fires_on_execution and self.receiver_fires_on_observation

# ── Numpy: population congruence distribution ──────────────────────────────────

def f5_congruence_distribution(n_neurons: int = 300) -> dict[str, int]:
    """
    §F5 Basic Properties: strictly congruent ≈ 1/3; broadly congruent ≈ 2/3.
    Returns a synthetic population breakdown.
    """
    rng = np.random.default_rng(seed=42)
    labels = rng.choice(
        ["strictly_congruent", "broadly_congruent"],
        size=n_neurons,
        p=[1/3, 2/3],
    )
    unique, counts = np.unique(labels, return_counts=True)
    return dict(zip(unique.tolist(), counts.tolist()))

def mep_time_course(n_phases: int = 8) -> np.ndarray:
    """
    Synthetic MEP amplitude over grasping movement phases (Gangitano et al. 2001,
    §Neurophysiological Evidence). Human MNS tracks movement kinematics, not just goal.
    Values in arbitrary units; shape mirrors a bell curve peaking at grip closure.
    """
    t = np.linspace(0, np.pi, n_phases)
    return np.sin(t)  # peak ~midpoint of grasping, as cortical excitability is highest at max aperture

# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_strictly_vs_broadly_congruent() -> None:
    # strictly congruent: observed action matches executed action in goal AND means
    precision_grasp = Action(goal="grasp", effector=Effector.HAND, is_transitive=True)
    sn = MirrorNeuron(
        preferred_motor_action=precision_grasp,
        effective_visual_actions=[precision_grasp],
        congruence=Congruence.STRICTLY_CONGRUENT,
    )
    assert sn.congruence == Congruence.STRICTLY_CONGRUENT
    assert not sn.is_audiovisual()

    # broadly congruent: neuron codes precision grip but responds to whole-hand grasp too
    whole_grasp = Action(goal="grasp", effector=Effector.HAND, is_transitive=True)
    bn = MirrorNeuron(
        preferred_motor_action=precision_grasp,
        effective_visual_actions=[precision_grasp, whole_grasp],
        congruence=Congruence.BROADLY_CONGRUENT,
    )
    assert bn.shows_generalization()

def test_example_audiovisual_mirror_neuron() -> None:
    # Kohler et al. (2002): ~15% of sound-responsive mirror neurons fire to sound alone
    ripping = Action(goal="rip", effector=Effector.HAND, is_transitive=True)
    av_neuron = MirrorNeuron(
        preferred_motor_action=ripping,
        effective_visual_actions=[ripping],
        congruence=Congruence.BROADLY_CONGRUENT,
        active_modalities=frozenset({ModalityInput.VISUAL, ModalityInput.AUDITORY}),
    )
    assert av_neuron.is_audiovisual()

def test_example_hidden_condition() -> None:
    # Umiltà et al. (2001): mirror neurons fire when monkey infers hidden grasping
    grasp = Action(goal="grasp", effector=Effector.HAND)
    hidden_neuron = MirrorNeuron(
        preferred_motor_action=grasp,
        effective_visual_actions=[grasp],
        congruence=Congruence.STRICTLY_CONGRUENT,
        active_modalities=frozenset({ModalityInput.VISUAL, ModalityInput.INFERRED}),
    )
    assert hidden_neuron.responds_to_hidden_action()

def test_example_communicative_mouth_neuron() -> None:
    # Ferrari et al. (2003): communicative mirror neurons — visual trigger ≠ motor code
    lip_smacking = Action(goal="lip_smack", effector=Effector.MOUTH, is_transitive=False)
    ingestive    = Action(goal="bite",      effector=Effector.MOUTH, is_transitive=True)
    comm = MouthMirrorNeuron(
        preferred_motor_action=ingestive,
        effective_visual_actions=[lip_smacking],
        congruence=Congruence.BROADLY_CONGRUENT,
        mouth_type=MouthMirrorType.COMMUNICATIVE,
    )
    assert comm.mouth_type == MouthMirrorType.COMMUNICATIVE
    # visual trigger (communicative) ≠ motor action (ingestive) — evolutionary relic
    assert comm.effective_visual_actions[0].goal != comm.preferred_motor_action.goal

def test_example_mirror_circuit_nodes() -> None:
    # Core circuit excludes STS because STS lacks motor properties (§Circuit)
    assert is_core_mirror_node(PF_NODE)
    assert is_core_mirror_node(F5_NODE)
    assert not is_core_mirror_node(STS_NODE)

def test_example_species_differences() -> None:
    # humans but not monkeys show MNS activation for intransitive movements
    intransitive_diffs = [d for d in SPECIES_DIFFERENCES if "intransitive" in d.property]
    assert len(intransitive_diffs) == 1
    diff = intransitive_diffs[0]
    assert not diff.monkey and diff.human

def test_example_cross_species_recognition() -> None:
    # biting is in observer's repertoire → motor resonance regardless of agent species (Buccino et al. 2004)
    assert classify_recognition(action_in_repertoire=True, communicative=False, agent_species="dog") == RecognitionMechanism.MOTOR_RESONANCE
    # dog barking: not in human repertoire → visual only
    assert classify_recognition(action_in_repertoire=False, communicative=True, agent_species="dog") == RecognitionMechanism.VISUAL_ONLY

def test_example_imitation_learning_phases() -> None:
    # area 46 (DLPFC) is recruited specifically during the PAUSE phase for sequence recombination
    pause_acts = [a for a in IMITATION_ACTIVATIONS if a.phase == ImitationPhase.PAUSE]
    assert len(pause_acts) == 1
    assert pause_acts[0].area_46_dlpfc
    # execution phase: mirror areas go quiet, primary motor takes over
    exec_acts = [a for a in IMITATION_ACTIVATIONS if a.phase == ImitationPhase.EXECUTION]
    assert not exec_acts[0].core_mirror_active

def test_example_parity_requirement() -> None:
    # mirror-based communication satisfies parity: same representation in sender and receiver
    pr = ParityRequirement()
    assert pr.is_satisfied()

def test_example_congruence_distribution() -> None:
    dist = f5_congruence_distribution(n_neurons=3000)
    total = sum(dist.values())
    assert total == 3000
    # roughly 1/3 strictly congruent
    ratio = dist["strictly_congruent"] / total
    assert 0.28 < ratio < 0.38

def test_example_mep_time_course() -> None:
    mep = mep_time_course(n_phases=8)
    assert mep.shape == (8,)
    # MEP peaks in the middle of the movement, near zero at onset and completion
    assert float(mep[0]) < float(mep[3])
    assert float(mep[-1]) < float(mep[3])

def test_example_echo_neuron_speech_resonance() -> None:
    # Fadiga et al. (2002): tongue MEP rises for /r/ (linguo-palatal) > /f/ (labio-dental)
    r_neuron = EchoNeuron(preferred_phoneme_class="linguo-palatal /r/")
    f_neuron = EchoNeuron(preferred_phoneme_class="labio-dental /f/")
    # both resonate; differential MEP reflects tongue involvement in /r/ production
    assert r_neuron.resonates_to_speech()
    assert f_neuron.resonates_to_speech()

def test_example_somatotopy() -> None:
    # Buccino et al. (2001): parietal activation present for transitive, absent for intransitive
    mouth_entry = next(s for s in SOMATOTOPY if s.effector == Effector.MOUTH)
    assert "transitive only" in (mouth_entry.parietal_region or "")

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: lesion studies — authors note bilateral MNS lesions impractical; no monkey lesion data in paper
# uncovered: full fMRI statistical contrasts — numbers (Z-scores, cluster sizes) don't add conceptual value
# uncovered: MEG temporal sequence (Nishitani & Hari 2000, 2002) — ordering STS→PF→IFG→M1 during imitation; hard to model without raw timeseries
# uncovered: motor theory of speech perception (Liberman et al.) — reviewed briefly; no new data in this paper
# uncovered: pointing evolution (Vygotski grasping account) — short speculative paragraph; no empirical claim to model
# uncovered: area 46 / DLPFC anatomy — mentioned as orchestrator in imitation; architectonic detail outside paper's scope
