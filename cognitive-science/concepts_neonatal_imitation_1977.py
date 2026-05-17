"""
Meltzoff & Moore (1977) — "Imitation of Facial and Manual Gestures by Human Neonates"
Science, Vol. 198, No. 4312, pp. 75-78.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple
import numpy as np

# ── Gesture taxonomy ──────────────────────────────────────────────────────────

class GestureType(Enum):
    """The four gestures used in Experiment 1 (paper: "four gestures in random order")."""
    LIP_PROTRUSION         = auto()   # paper: "lip protrusion" — pursing lips outward
    MOUTH_OPENING          = auto()   # paper: "mouth opening"  — fully opening mouth
    TONGUE_PROTRUSION      = auto()   # paper: "tongue protrusion" — tongue thrust beyond lips
    SEQUENTIAL_FINGER_MOV  = auto()   # paper: "sequential finger movement" — open/close hand by serially moving fingers

class ModalityType(Enum):
    """The two perceptual channels involved in the supramodal matching hypothesis."""
    VISUAL        = auto()   # paper: "visually perceived gesture" — what the infant sees
    PROPRIOCEPTIVE = auto()  # paper: "proprioceptively perceived information" — own body state

# ── Experimental trial structure ───────────────────────────────────────────────

@dataclass
class TrialPeriod:
    """One time-window within a trial.  Paper uses fixed 150-second response windows
    and 15-second (max 3×) stimulus-presentation periods."""
    label:        str    # "baseline", "stimulus", "response"
    duration_sec: int
    pacifier_in:  bool   # Experiment 2: pacifier state controls response contamination

@dataclass
class Experiment1Trial:
    """Experiment 1 design: single-exposure, within-subject comparison of 4 gestures.

    Infants: n=6, age 12-17 days (mean 14.3).
    Each infant saw all four gestures in a different random order.
    Separated by 70-second passive-face intervals to reset arousal baseline.
    """
    infant_id:       int
    gesture_order:   list[GestureType]   # paper: "different random order"
    passive_face_gap_sec: int = 70       # paper: "70-second passive-face period separated…"

    # Scoring: 6 face coders + 6 hand coders; both sets blind to gesture shown
    # Output: ranked judgment collapsed to binary "yes"/"no" (top-2 vs bottom-2 ranks)

@dataclass
class Experiment2Trial:
    """Experiment 2 design: pacifier technique, repeated-measures, 2 gestures.

    Infants: n=12, age 16-21 days (mean 19.3).
    Pacifier prevents infant from responding during stimulus presentation —
    experimenter cannot read incipient imitation and adjust timing (§ key controls).
    """
    infant_id:        int
    gesture_order:    tuple[GestureType, GestureType]   # counterbalanced across subjects

    # Fixed period structure (Fig. 3 schematic):
    baseline_period_sec: int = 150    # paper: "150-second baseline period"
    response_period_sec: int = 150    # paper: "150-second response period"
    pacifier_washout_sec: int = 3     # paper: "3-second interval…not included in analyses"

# ── Blind scoring scheme ───────────────────────────────────────────────────────

class JudgmentLabel(Enum):
    YES = auto()   # top-2 ranks: likely imitating
    NO  = auto()   # bottom-2 ranks: unlikely imitating

@dataclass
class BlindJudgment:
    """A single coder's judgment for one response-period segment.

    Both experiments used coders uninformed of the gesture demonstrated
    (paper: "observers who were uninformed of the gesture shown to the infant").
    Coders in Exp 1 rank-ordered all four gestures; ranks then collapsed to binary.
    """
    coder_id:       int
    infant_id:      int
    scored_gesture: GestureType   # which gesture the coder was assessing
    label:          JudgmentLabel

def collapse_ranks_to_binary(ranks: list[int], n_gestures: int = 4) -> list[JudgmentLabel]:
    """Paper: 'two highest ranks and the two lowest ranks were collapsed' into yes/no.

    ranks: rank assigned to each gesture (1 = most likely imitating).
    Returns a JudgmentLabel per gesture position.
    """
    threshold = n_gestures // 2   # top half → YES
    return [
        JudgmentLabel.YES if r <= threshold else JudgmentLabel.NO
        for r in ranks
    ]

# ── Response counting (Experiment 2) ──────────────────────────────────────────

class ResponseCount(NamedTuple):
    """Raw frequency tallies per 150-second period for one infant.
    Paper (ref 5): tongue protrusion scored only when tongue thrust 'clearly beyond lips';
    mouth opening scored only when infant 'fully opened his mouth'.
    Interobserver agreement: TP 93%, MO 92%.
    """
    tongue_protrusions: int   # paper: "TP"
    mouth_openings:     int   # paper: "MO"

@dataclass
class Experiment2Record:
    """Full data record for one infant in Experiment 2."""
    infant_id:       int
    baseline:        ResponseCount          # paper: "B" condition in Fig. 4
    response_after_tp: ResponseCount        # paper: "TP" response period — after tongue-protrusion demo
    response_after_mo: ResponseCount        # paper: "MO" response period — after mouth-opening demo

def compute_differential_imitation(record: Experiment2Record) -> dict[str, float]:
    """Differential imitation: specific gesture increases relative to baseline AND
    relative to the other gesture condition (cross-condition contrast).

    Paper uses Wilcoxon matched-pairs signed-ranks tests; this stub shows the
    contrast structure rather than the nonparametric test itself.

    Key result (Fig. 4):
      TP responses: highest after TP demo (p<.005 vs baseline; p<.005 vs MO period)
      MO responses: highest after MO demo (p<.05 vs baseline; p<.05 vs TP period)
    """
    return {
        "tp_vs_baseline":   record.response_after_tp.tongue_protrusions - record.baseline.tongue_protrusions,
        "tp_vs_mo_period":  record.response_after_tp.tongue_protrusions - record.response_after_mo.tongue_protrusions,
        "mo_vs_baseline":   record.response_after_mo.mouth_openings     - record.baseline.mouth_openings,
        "mo_vs_tp_period":  record.response_after_mo.mouth_openings     - record.response_after_tp.mouth_openings,
    }

# ── Arousal confound control ───────────────────────────────────────────────────

@dataclass
class ArousalControlDesign:
    """The paper's primary methodological insight: ruling out 'global arousal response'.

    Naive concern: a dynamic human face excites oral activity in general.
    Control: compare infant's response to gesture X against response to gesture Y
    (same adult, same distance, same rate of movement).  If imitation is mere arousal,
    no differential effect across gesture types is expected.

    Paper (§ methodological difficulties): 'If differential imitation occurs, it
    cannot be attributed to a mere arousal of oral activity by a dynamic, human face.'
    """
    within_subject:   bool = True   # same infant sees multiple gesture types
    same_demonstrator: bool = True  # controls adult face as arousal stimulus
    same_rate:         bool = True   # controls movement dynamics as arousal driver
    blind_scoring:     bool = True   # coders uninformed of gesture shown

# ── Innate releasing mechanism (Lorenz-Tinbergen) vs. active matching ─────────

class ImitationMechanismHypothesis(Enum):
    """Three candidate mechanisms discussed in the paper (final section)."""
    CONDITIONING         = auto()   # shaping by experimenter or parent reinforcement
    INNATE_RELEASE       = auto()   # paper (ref 6): Lorenz & Tinbergen fixed-action patterns
    ACTIVE_SUPRAMODAL    = auto()   # paper: "active matching process mediated by an abstract representational system"

@dataclass
class SupramodalRepresentationHypothesis:
    """The hypothesis the authors favor (§ final section).

    The neonate can represent visually perceived gesture and proprioceptively
    perceived motor state in a 'form common to both modalities' (paper: supramodal,
    following Bower 1974).  Imitation = matching own unseen motor output against
    this shared representation.

    Implication: intermodal equivalence is *innate*, not the product of months of
    postnatal development as Piaget supposed.  The paper's youngest observed imitator
    was 60 minutes old.
    """
    modalities:          list[ModalityType] = field(default_factory=lambda: [
        ModalityType.VISUAL, ModalityType.PROPRIOCEPTIVE
    ])
    representation_type: str = "supramodal"   # paper: "not particular to one sensory modality"
    match_is_active:     bool = True           # paper: "accomplished through an active matching process"
    innate:              bool = True           # paper: "an innate ability of humans"

    def why_not_innate_release(self) -> str:
        """Paper's argument against the Lorenz-Tinbergen interpretation."""
        return (
            "Imitation lacks stereotypy expected of fixed-action patterns; "
            "four distinct gestures would each require a separate releasing mechanism, "
            "rendering the account 'unwieldy'."
        )

# ── Pacifier technique ─────────────────────────────────────────────────────────

@dataclass
class PacifierTechnique:
    """Experiment 2 procedural innovation: pacifier suppresses response during demo.

    Two problems it solves simultaneously (paper §Exp 2):
    1. Experimenter cannot see imitative response while gesturing → cannot
       adjust rhythm/timing as a function of infant behavior.
    2. Experimenter can demonstrate until infant has 'watched for 15 seconds'
       without that assessment being contaminated by knowledge of the response.

    Observation: infants did not drop the pacifier during mouth-opening demo,
    nor push it out during tongue-protrusion demo — they sucked actively.
    This rules out response-eliciting during the stimulus phase itself.
    """
    suppresses_response_during_demo:     bool = True
    prevents_experimenter_timing_bias:   bool = True
    washout_interval_sec:                int  = 3     # post-removal sucking artifact excluded

# ── Delayed imitation ──────────────────────────────────────────────────────────

@dataclass
class DelayedImitation:
    """A secondary finding: infants imitate after the model gesture has ended.

    Paper (§ Exp 2 results): 'the infants had to delay their imitation until after
    the gesture to be imitated had vanished from the perceptual field.'

    This implies short-term retention of a supramodal representation —
    not purely reactive, stimulus-locked motor mirroring.
    """
    response_period_sec: int = 150   # response scored during passive-face period, not during demo
    stimulus_absent:     bool = True  # paper: gesture "vanished from the perceptual field"

# ── Piaget milestone revision ──────────────────────────────────────────────────

@dataclass
class PiagetMilestoneRevision:
    """The developmental-psychology implication (§ introduction & conclusion).

    Prior consensus (Piaget, Werner & Kaplan, Uzgiris & Hunt):
      facial gesture imitation emerges ~8-12 months; requires prior visuomotor
      experience to link seen gesture to own unseen body.

    Meltzoff & Moore finding:
      12-21 day-old infants imitate 4 gesture types.
      Youngest observed imitator: 60 minutes old.

    Implication: intermodal matching ability is the *starting point* of
    psychological development, not its culmination.
    """
    piaget_predicted_age_months:   int = 8     # paper: "approximately 8 to 12 months"
    observed_age_days_min:         int = 12    # Experiment 1 youngest subject
    observed_age_days_max:         int = 21    # Experiment 2 oldest subject
    newborn_observed_age_minutes:  int = 60    # paper: "one only 60 minutes old"

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_arousal_vs_differential_imitation() -> None:
    # Demonstrates why within-subject cross-gesture comparison rules out arousal
    design = ArousalControlDesign()
    assert design.within_subject
    assert design.same_demonstrator
    assert design.blind_scoring
    # If imitation were global arousal, ALL gesture conditions would elevate
    # the same response type equally — no differential effect expected.

def test_example_rank_collapse() -> None:
    # Experiment 1 scoring: rank-ordered judgments → binary yes/no
    # Four gestures, coder assigns ranks 1-4 (1 = most likely imitating)
    # ranks = [1, 3, 2, 4] means: LP most likely, SFM least likely
    ranks = [1, 3, 2, 4]  # for LP, MO, TP, SFM
    labels = collapse_ranks_to_binary(ranks, n_gestures=4)
    assert labels[0] == JudgmentLabel.YES   # rank 1 → top-2 → YES
    assert labels[1] == JudgmentLabel.NO    # rank 3 → bottom-2 → NO
    assert labels[2] == JudgmentLabel.YES   # rank 2 → top-2 → YES
    assert labels[3] == JudgmentLabel.NO    # rank 4 → bottom-2 → NO

def test_example_differential_imitation_contrast() -> None:
    # Experiment 2: tongue protrusions should be highest after TP demonstration
    record = Experiment2Record(
        infant_id=1,
        baseline=ResponseCount(tongue_protrusions=2, mouth_openings=3),
        response_after_tp=ResponseCount(tongue_protrusions=12, mouth_openings=4),
        response_after_mo=ResponseCount(tongue_protrusions=3,  mouth_openings=14),
    )
    contrasts = compute_differential_imitation(record)
    # TP response elevated after TP demo (positive contrast both ways)
    assert contrasts["tp_vs_baseline"]  > 0
    assert contrasts["tp_vs_mo_period"] > 0
    # MO response elevated after MO demo
    assert contrasts["mo_vs_baseline"]  > 0
    assert contrasts["mo_vs_tp_period"] > 0

def test_example_supramodal_hypothesis() -> None:
    # The favored mechanistic account: one abstract representation bridges two modalities
    hyp = SupramodalRepresentationHypothesis()
    assert ModalityType.VISUAL         in hyp.modalities
    assert ModalityType.PROPRIOCEPTIVE in hyp.modalities
    assert hyp.innate
    assert hyp.match_is_active
    # Contrast: innate-release account would require 4 separate sign-stimulus→FAP links
    refutation = hyp.why_not_innate_release()
    assert "four" in refutation

def test_example_pacifier_technique() -> None:
    # Experiment 2 methodological innovation: pacifier decouples observation from response
    pt = PacifierTechnique()
    assert pt.suppresses_response_during_demo
    assert pt.prevents_experimenter_timing_bias
    assert pt.washout_interval_sec == 3

def test_example_delayed_imitation() -> None:
    # Secondary finding: imitation occurs in the *absence* of the model stimulus
    di = DelayedImitation()
    assert di.stimulus_absent
    assert di.response_period_sec == 150

def test_example_piaget_revision() -> None:
    # Core claim: neonates imitate far earlier than Piaget's timeline predicts
    rev = PiagetMilestoneRevision()
    observed_days_max = rev.observed_age_days_max
    piaget_days_min = rev.piaget_predicted_age_months * 30   # rough lower bound
    assert observed_days_max < piaget_days_min   # 21 days << 240 days

def test_example_experiment2_trial_structure() -> None:
    # Counterbalanced order: half see TP first, half see MO first
    trial_a = Experiment2Trial(
        infant_id=1,
        gesture_order=(GestureType.TONGUE_PROTRUSION, GestureType.MOUTH_OPENING),
    )
    trial_b = Experiment2Trial(
        infant_id=2,
        gesture_order=(GestureType.MOUTH_OPENING, GestureType.TONGUE_PROTRUSION),
    )
    # Counterbalancing: first gesture in one trial is second in the other
    assert trial_a.gesture_order[0] == trial_b.gesture_order[1]
    assert trial_a.gesture_order[1] == trial_b.gesture_order[0]
    assert trial_a.baseline_period_sec == 150
    assert trial_a.response_period_sec == 150

def test_example_exp1_gesture_coverage() -> None:
    # Experiment 1 tests all four gesture types (facial and manual)
    gestures = list(GestureType)
    facial  = {GestureType.LIP_PROTRUSION, GestureType.MOUTH_OPENING, GestureType.TONGUE_PROTRUSION}
    manual  = {GestureType.SEQUENTIAL_FINGER_MOV}
    assert facial | manual == set(gestures)   # covers both body regions

def test_example_numpy_response_distribution() -> None:
    # Simulate "yes" judgment counts across 6 infants × 6 judges = 36 max per gesture
    # Paper Fig. 2: shaded bars (imitative condition) peak highest in each panel
    rng = np.random.default_rng(42)
    n_judges, n_infants = 6, 6
    # Higher "yes" count when gesture matches demonstration (imitative condition shaded)
    imitative_yes   = rng.integers(20, 36, size=1)[0]   # near ceiling for matching gesture
    nonimitative_yes = rng.integers(2, 12, size=3)       # near floor for non-matching
    all_counts = np.array([imitative_yes, *nonimitative_yes])
    assert all_counts.max() == imitative_yes   # imitative condition dominates

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Cochran Q test — nonparametric test for k related proportions used in Exp 1;
#            implementing it adds no conceptual insight beyond the contrast structure already shown
# uncovered: Wilcoxon matched-pairs signed-ranks test — standard nonparametric test; scipy
#            implementation is trivial and not the paper's contribution
# uncovered: interobserver reliability calculation — ratio of agreements to agreements+disagreements;
#            the result (93% TP, 92% MO) is a quality check, not a core concept
# uncovered: experimenter-face videotape audit — procedural control verifying no reinforcement
#            smiles or vocalizations; important for validity but no interesting structure to model
# uncovered: Fig. 1 photographs — the iconic image of neonates imitating; inherently visual,
#            no code representation adds insight
