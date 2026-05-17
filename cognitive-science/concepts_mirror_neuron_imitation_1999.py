"""
Iacoboni et al. (1999) — "Cortical Mechanisms of Human Imitation"
Science 286:2526. DOI: 10.1126/science.286.5449.2526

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

import numpy as np
import numpy.typing as npt

# ── Core hypothesis ────────────────────────────────────────────────────────────

# paper: "direct matching hypothesis" — the observed action is matched directly
# onto an internal motor representation, with no symbolic translation step.
# Contrasted with instrumental-learning and associative-learning models (§1).

class ImitationMechanism(Enum):
    DIRECT_MATCHING   = auto()   # paper's primary claim: observation → motor repr
    ASSOCIATIVE       = auto()   # alternative: stimulus–response learned pairs
    INSTRUMENTAL      = auto()   # alternative: reward-shaped behavior copying
    COGNITIVE         = auto()   # alternative: complex internal simulation


# ── Stimulus types used in the fMRI paradigm ──────────────────────────────────

class StimulusType(Enum):
    """Three stimulus types crossed with two task modes give 6 conditions (§Fig.1)."""
    ANIMATED_HAND  = auto()   # video of a finger lifting — the imitation cue
    STATIC_HAND    = auto()   # photo with a cross on a finger — symbolic cue
    GEOMETRIC      = auto()   # gray rectangle with cross left/right — spatial cue


class TaskMode(Enum):
    OBSERVE_ONLY   = auto()   # observation condition; no movement required
    OBSERVE_EXECUTE = auto()  # observation-execution condition; movement required


@dataclass
class Trial:
    stimulus: StimulusType
    mode:     TaskMode
    finger:   str           # "index" | "middle"
    duration_s: float = 3.0 # paper: "each trial lasted 3 s" (§Methods)

    @property
    def is_imitation(self) -> bool:
        """True for the key imitative condition: animated hand + execute."""
        return self.stimulus is StimulusType.ANIMATED_HAND and \
               self.mode    is TaskMode.OBSERVE_EXECUTE

    @property
    def is_nonimitative_execution(self) -> bool:
        """Symbolic or spatial cue with movement — the two control execution tasks."""
        return self.mode is TaskMode.OBSERVE_EXECUTE and not self.is_imitation


# ── fMRI block design ─────────────────────────────────────────────────────────

@dataclass
class ScanBlock:
    """One task or rest period inside an fMRI run (§Methods note 10)."""
    label:       str
    duration_s:  float          # 24 s per task/rest, 36 s for final rest
    is_rest:     bool = False

    @property
    def n_trials(self) -> int:
        """Eight trials per task period; 0 for rest."""
        if self.is_rest:
            return 0
        return int(self.duration_s / 3.0)   # 24 s / 3 s = 8 trials


@dataclass
class FMRIRun:
    """One fMRI scan of 5 min 20 s (320 s) with 6 tasks interleaved with 7 rests."""
    blocks: list[ScanBlock] = field(default_factory=list)
    tr_ms:  int = 4000   # repetition time; paper: "TR = 4000 ms" (§10)
    te_ms:  int = 70     # echo time; paper: "TE = 70 ms" (§10)

    def task_blocks(self) -> list[ScanBlock]:
        return [b for b in self.blocks if not b.is_rest]

    def total_duration_s(self) -> float:
        return sum(b.duration_s for b in self.blocks)


# ── Brain regions identified ───────────────────────────────────────────────────

@dataclass
class TalairachCoord:
    """Stereotactic coordinate in Talairach space (§Fig.2)."""
    x: float
    y: float
    z: float


@dataclass
class ActivationCluster:
    """A significant fMRI cluster returned by the ANOVA contrast (§Results)."""
    region:       str
    hemisphere:   str            # "left" | "right"
    brodmann_area: str | None    # e.g. "BA44"
    peak:         TalairachCoord
    cluster_voxels: int
    peak_t:       float          # t-statistic at peak voxel
    active_during_observation:   bool   # also lit up in pure-observe trials?
    active_during_execution:     bool   # lit up during any execution?


# Empirically identified clusters (§Fig.2, §Results)
LEFT_FRONTAL_OPERCULUM = ActivationCluster(
    region         = "left frontal operculum",
    hemisphere     = "left",
    brodmann_area  = "BA44",        # paper: "Broca's area" (§Discussion)
    peak           = TalairachCoord(x=-50, y=12, z=12),
    cluster_voxels = 90,
    peak_t         = 5.86,
    active_during_observation = True,
    active_during_execution   = True,
)

RIGHT_ANTERIOR_PARIETAL = ActivationCluster(
    region         = "right anterior parietal",
    hemisphere     = "right",
    brodmann_area  = "PE/PC",       # paper: "postcentral sulcus / intraparietal sulcus"
    peak           = TalairachCoord(x=37, y=-40, z=57),
    cluster_voxels = 137,
    peak_t         = 5.89,
    active_during_observation = True,
    active_during_execution   = True,
)

RIGHT_PARIETAL_OPERCULUM = ActivationCluster(
    region         = "right parietal operculum",
    hemisphere     = "right",
    brodmann_area  = None,
    peak           = TalairachCoord(x=58, y=-24, z=32),
    cluster_voxels = 108,
    peak_t         = 7.32,
    active_during_observation = False,   # sensory reafference during action only
    active_during_execution   = True,
)


# ── Two-module direct matching architecture ───────────────────────────────────

# The paper proposes a two-area decomposition of imitation (§Discussion):
#   - Frontal module  (BA44 / Broca's): encodes motor GOAL ("lift the finger")
#   - Parietal module (PE/PC):          encodes kinesthetic DETAILS ("how much")

@dataclass
class MotorGoal:
    """Abstract motor command; coded by left inferior frontal cortex (§Discussion)."""
    effector:  str       # e.g. "right_index_finger"
    action:    str       # e.g. "lift"
    # Details intentionally absent — frontal module strips them (paper: F5 analogy §7)


@dataclass
class KinematicCopy:
    """
    Proprioceptive/kinesthetic specification of the movement; coded by right
    parietal cortex PE/PC (§Discussion). Called a 'kinesthetic copy' in the paper.
    """
    joint_angles:     npt.NDArray[np.float64]   # intermediate and final positions
    amplitude_norm:   float                      # 0–1, how much the finger lifts


@dataclass
class DirectMatchingResult:
    """Output of the direct matching mechanism for one trial."""
    goal:           MotorGoal
    kinematics:     KinematicCopy
    self_other_tag: str   # "self" | "other" — preserved by parietal operculum (§Discussion)


def direct_match(
    observed_action: str,
    observer_motor_repr: dict[str, MotorGoal],
) -> MotorGoal | None:
    """
    paper: direct matching hypothesis — look up the observed action in the
    observer's own motor repertoire. Returns None if the action is unknown
    (not in repertoire), which would prevent imitation.
    """
    return observer_motor_repr.get(observed_action)


# ── Mirror neuron resonance model (macaque analogy) ───────────────────────────

# paper: area F5 in macaque premotor cortex — neurons fire both when the monkey
# performs an action AND when it observes another performing that action (§ref 7,
# di Pellegrino et al. 1992; Gallese et al. 1996). BA44 is proposed as the human
# homolog of F5 (§Discussion).

@dataclass
class NeuronResponse:
    """Firing rate of a single neuron in two conditions."""
    neuron_id:         int
    rate_executing:    float   # spikes/s when monkey executes action
    rate_observing:    float   # spikes/s when monkey observes same action


def is_mirror_neuron(n: NeuronResponse, threshold: float = 0.5) -> bool:
    """
    A neuron qualifies as a 'mirror neuron' if its observation-driven firing
    rate is a substantial fraction of its execution-driven rate.
    paper: no precise threshold stated; modeled here as >= 50 % for illustration.
    """
    if n.rate_executing == 0:
        return False
    return (n.rate_observing / n.rate_executing) >= threshold


# ── Self/other distinction — parietal operculum ───────────────────────────────

# paper: "how does an individual preserve the sense of self during action
# observation, given the shared motor representation?" (§Discussion)
# Proposed answer: right parietal operculum generates reafferent signals
# during actual movement, tagging the action as self-generated.

@dataclass
class ReafferenceSignal:
    """
    Somatosensory feedback arising from actual limb movement (not observation).
    paper: parietal operculum activation during execution but NOT observation
    (§Fig.2 bottom) is interpreted as this reafference marker.
    """
    body_part:    str
    is_self_move: bool   # True → "my body is moving"; False → pure observation


def tag_self_action(
    executing: bool,
    parietal_operculum_active: bool,
) -> str:
    """
    Simplified self/other tagging rule derived from §Discussion.
    When executing, parietal operculum fires → 'self'.
    When merely observing, it stays quiet → ambiguous / 'other'.
    """
    if executing and parietal_operculum_active:
        return "self"
    return "other"


# ── ANOVA contrast logic ───────────────────────────────────────────────────────

# paper: key contrast = imitation > (symbolic + spatial) execution.
# Significance threshold: t-test, df=66, t=5.08, p<0.0125 corrected (§Results).

@dataclass
class ContrastResult:
    region:    str
    t_stat:    float
    df:        int
    p_corrected: float
    significant: bool


def imitation_vs_nonimitation_contrast(
    imitation_signal:      Sequence[float],
    symbolic_signal:       Sequence[float],
    spatial_signal:        Sequence[float],
    alpha:                 float = 0.0125,   # Bonferroni-corrected threshold (§Methods)
) -> float:
    """
    Returns the mean difference: imitation minus average of the two controls.
    A positive value means imitation elicits more activation — the paper's prediction.
    """
    imitation_mean  = float(np.mean(imitation_signal))
    control_mean    = float(np.mean([*symbolic_signal, *spatial_signal]))
    return imitation_mean - control_mean


# ── Language acquisition connection ───────────────────────────────────────────

# paper: Broca's area (BA44) is the motor speech area; the direct matching
# mechanism for manual imitation may generalize to speech imitation and thus
# language acquisition (§Discussion, citing Liberman & Mattingly 1985).
# Modeled as a shared matching interface across modalities.

class MatchingModality(Enum):
    MANUAL_GESTURE = auto()   # this paper's primary domain
    SPEECH         = auto()   # extension: motor theory of speech perception
    FACIAL_GESTURE = auto()   # neonatal imitation (Meltzoff & Moore 1977 §ref 5)


@dataclass
class DirectMatchingSystem:
    """
    Abstract interface for the direct matching hypothesis across modalities.
    paper: same BA44 region subserves imitation in manual and possibly
    vocal domains (§Discussion).
    """
    modalities:     list[MatchingModality]
    frontal_region: str    # "BA44" (left)
    parietal_region: str   # "PE/PC" (right)

    def supports(self, modality: MatchingModality) -> bool:
        return modality in self.modalities


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_direct_matching_succeeds() -> None:
    # known action in observer's repertoire → match succeeds
    repertoire: dict[str, MotorGoal] = {
        "lift_index": MotorGoal(effector="right_index_finger", action="lift"),
    }
    result = direct_match("lift_index", repertoire)
    assert result is not None
    assert result.action == "lift"


def test_example_direct_matching_fails_unknown_action() -> None:
    # action not in repertoire → no match; imitation impossible
    result = direct_match("unknown_gesture", {})
    assert result is None


def test_example_imitation_trial_detection() -> None:
    # animated hand + execute = imitation condition
    t = Trial(StimulusType.ANIMATED_HAND, TaskMode.OBSERVE_EXECUTE, "index")
    assert t.is_imitation
    assert not t.is_nonimitative_execution


def test_example_symbolic_trial_is_nonimitative() -> None:
    t = Trial(StimulusType.STATIC_HAND, TaskMode.OBSERVE_EXECUTE, "middle")
    assert not t.is_imitation
    assert t.is_nonimitative_execution


def test_example_observation_trial_not_execution() -> None:
    t = Trial(StimulusType.ANIMATED_HAND, TaskMode.OBSERVE_ONLY, "index")
    assert not t.is_imitation
    assert not t.is_nonimitative_execution


def test_example_mirror_neuron_classification() -> None:
    # neuron that fires substantially during observation qualifies as mirror neuron
    mirror = NeuronResponse(neuron_id=1, rate_executing=40.0, rate_observing=25.0)
    assert is_mirror_neuron(mirror)

    non_mirror = NeuronResponse(neuron_id=2, rate_executing=40.0, rate_observing=5.0)
    assert not is_mirror_neuron(non_mirror)


def test_example_self_other_tagging() -> None:
    # executing with parietal operculum active → self
    assert tag_self_action(executing=True,  parietal_operculum_active=True)  == "self"
    # observing → other (parietal operculum quiet)
    assert tag_self_action(executing=False, parietal_operculum_active=False) == "other"


def test_example_imitation_contrast_positive() -> None:
    # imitation signal should exceed control signals on average
    rng = np.random.default_rng(0)
    imitation = (rng.normal(10.0, 1.0, 12)).tolist()
    symbolic  = (rng.normal(7.0,  1.0, 12)).tolist()
    spatial   = (rng.normal(7.0,  1.0, 12)).tolist()
    diff = imitation_vs_nonimitation_contrast(imitation, symbolic, spatial)
    assert diff > 0


def test_example_scan_block_trial_count() -> None:
    block = ScanBlock(label="imitation", duration_s=24.0)
    assert block.n_trials == 8   # paper: 8 trials per 24-s task period


def test_example_frontal_cluster_properties() -> None:
    # BA44 fires during both observation AND execution — hallmark of direct matching
    assert LEFT_FRONTAL_OPERCULUM.active_during_observation
    assert LEFT_FRONTAL_OPERCULUM.active_during_execution
    assert LEFT_FRONTAL_OPERCULUM.brodmann_area == "BA44"


def test_example_parietal_operculum_execution_only() -> None:
    # parietal operculum is sensory/reafferent — active during execution, not observation
    assert not RIGHT_PARIETAL_OPERCULUM.active_during_observation
    assert RIGHT_PARIETAL_OPERCULUM.active_during_execution


def test_example_matching_system_modalities() -> None:
    system = DirectMatchingSystem(
        modalities      = [MatchingModality.MANUAL_GESTURE, MatchingModality.SPEECH],
        frontal_region  = "BA44",
        parietal_region = "PE/PC",
    )
    assert system.supports(MatchingModality.MANUAL_GESTURE)
    assert system.supports(MatchingModality.SPEECH)
    assert not system.supports(MatchingModality.FACIAL_GESTURE)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: fMRI signal preprocessing (Gaussian filtering, rigid-body registration,
#            nonlinear warping) — image processing pipeline; not the paper's conceptual
#            contribution.
# uncovered: ANOVA statistical model details (Worsley spatial-multiple-comparisons
#            correction, Bonferroni across comparisons) — statistical machinery; code
#            would not add insight beyond what ContrastResult captures.
# uncovered: hemodynamic response delay correction (first volume excluded, first rest
#            volume included) — acquisition artifact workaround; doesn't illuminate the
#            imitation mechanism.
# uncovered: mirror configuration (right hand imitating left-hand action) — task design
#            detail noted to avoid laterality confounds; no conceptual model needed.
# uncovered: neonatal imitation (Meltzoff & Moore 1977) — cited as motivating evidence
#            for early resonance but not part of this paper's empirical contribution.
