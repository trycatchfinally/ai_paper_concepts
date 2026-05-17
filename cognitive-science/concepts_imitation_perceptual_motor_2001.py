"""
Heyes (2001) — "Causes and consequences of imitation"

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

# ── Core definition of imitation ──────────────────────────────────────────────

# Box 1: imitation = copying a feature of the *body movement* of a model.
# Two exclusions:
#   (1) fo caused by a property other than fm (e.g. ball falling, not hand shape)
#   (2) fm not specific to fo (chameleon-like general arousal also produces fo)

@dataclass
class MovementFeature:
    """A feature of a body movement, observed (fm) or executed (fo). Box 1."""
    body_part:  str          # e.g. "hand", "tongue", "beak"
    descriptor: str          # e.g. "raised", "protruded", "closed-peck"

@dataclass
class ImitationCheck:
    """
    Determines whether an observer's action counts as imitation. Box 1.

    True iff:
      - fo.body_part == fm.body_part  (same feature was copied)
      - causation is specific (not mediated by object movement or general arousal)
    """
    fm: MovementFeature           # modelled movement feature
    fo: MovementFeature           # observer's executed movement feature
    caused_by_fm_specifically: bool   # rules out emulation and arousal confounds

    def is_imitation(self) -> bool:
        same_feature = (self.fm.body_part == self.fo.body_part and
                        self.fm.descriptor == self.fo.descriptor)
        return same_feature and self.caused_by_fm_specifically

# ── Imitation vs. emulation distinction ───────────────────────────────────────

class ObservationTarget(Enum):
    """What the observer fixates on during model observation. Box 1, mature section."""
    BODY_MOVEMENT   = auto()   # leads to imitation
    OBJECT_MOVEMENT = auto()   # leads to emulation (Box 1 definition c)
    END_POINT       = auto()   # eye-tracking default; biases toward emulation

@dataclass
class ActionObservation:
    """
    Transitive action observation; emulation may overshadow imitation when
    the observer fixates the object end-point rather than the limb. Box 1.
    """
    model_body_movement:   MovementFeature
    model_object_movement: str                    # e.g. "stopper removed"
    observer_fixation:     ObservationTarget

    def likely_outcome(self) -> str:
        if self.observer_fixation == ObservationTarget.BODY_MOVEMENT:
            return "imitation"
        return "emulation"                        # default when fixating end-point

# ── Phylogeny: experience-dependence ──────────────────────────────────────────

@dataclass
class Species:
    """Phylogeny section: taxa and the training required for imitation."""
    name:                  str
    explicit_training_req: bool    # chimps need training; some birds do not
    human_contact_req:     bool    # enculturated chimps show more imitation
    demonstrated:          bool

PHYLOGENY: list[Species] = [
    Species("Chimpanzee",        explicit_training_req=True,  human_contact_req=True,  demonstrated=True),
    Species("Japanese quail",    explicit_training_req=False, human_contact_req=False, demonstrated=True),
    Species("European starling", explicit_training_req=False, human_contact_req=False, demonstrated=True),
    Species("Human neonate",     explicit_training_req=False, human_contact_req=False, demonstrated=False),  # only tongue protrusion
]

# ── Neonatal imitation and the innate releasing mechanism ─────────────────────

class NeonatalMechanism(Enum):
    """Two competing accounts of tongue-protrusion matching in neonates. Development section."""
    INNATE_RELEASING   = auto()   # Anisfeld (1991, 1996): stimulus-response reflex
    COMPLEX_IMITATION  = auto()   # Meltzoff & Moore (1997): supramodal copying

@dataclass
class NeonatalData:
    """
    Summary of the empirical debate. Development section.
    Anisfeld's re-analysis: only tongue protrusion replicates reliably (§Dev).
    """
    gesture:            str
    reliable_replication: bool
    plausible_mechanism:  NeonatalMechanism

NEONATAL_CORPUS: list[NeonatalData] = [
    NeonatalData("tongue_protrusion", reliable_replication=True,  plausible_mechanism=NeonatalMechanism.INNATE_RELEASING),
    NeonatalData("lip_protrusion",    reliable_replication=False, plausible_mechanism=NeonatalMechanism.INNATE_RELEASING),
    NeonatalData("mouth_opening",     reliable_replication=False, plausible_mechanism=NeonatalMechanism.INNATE_RELEASING),
]

# ── Perceptual transparency ────────────────────────────────────────────────────

class PerceptualOpacity(Enum):
    """
    Central distinction for perceptual-motor translation theories. Causes section.
    Transparent: sensory input is similar when observed and executed (e.g. hand wave).
    Opaque:      sensory modality/coordinate frame differs (e.g. facial expression
                 seen from outside vs. felt proprioceptively from inside).
    """
    TRANSPARENT = auto()   # can match on shared sensory coordinates
    OPAQUE      = auto()   # requires cross-modal or cross-frame mapping

@dataclass
class MovementClass:
    body_part: str
    opacity:   PerceptualOpacity

MOVEMENT_TAXONOMY: list[MovementClass] = [
    MovementClass("hand",             PerceptualOpacity.TRANSPARENT),
    MovementClass("arm",              PerceptualOpacity.TRANSPARENT),
    MovementClass("facial_expression",PerceptualOpacity.OPAQUE),
    MovementClass("tongue",           PerceptualOpacity.OPAQUE),
]

# ── Active Intermodal Mapping (AIM) ───────────────────────────────────────────

@dataclass
class AIMTheory:
    """
    Meltzoff & Moore (1997) AIM theory. Causes section, Fig. 1a.

    Pipeline:
      visual_input → supramodal_representation (organ relations)
                   → compare with proprioceptive_feedback
                   → select motor variants that match
    AIM is innate and transformational; it posits a dedicated imitation mechanism.
    Weakness: poor fit with experience-dependence of chimp imitation and with
    the chameleon effect (unintentional adult imitation). Causes section.
    """
    innate:              bool = True
    supramodal_encoding: str  = "organ_relations"    # paper term; modality-neutral

    def translate(self, visual_input: MovementFeature) -> MovementFeature:
        """
        Transforms observed movement to motor command via supramodal comparison.
        AIM specifies neither the encoding format nor the comparison mechanism. §Causes
        """
        # stub: AIM does not specify how organ relations are derived
        return visual_input   # placeholder

    def fits_opaque_movements(self) -> bool:
        return True   # claimed, but mechanism unspecified

    def fits_experience_dependence(self) -> bool:
        return False  # inconsistent with chimp data; AIM implies innate capacity

# ── Associative Sequence Learning (ASL) ───────────────────────────────────────

@dataclass
class VerticalAssociation:
    """
    Bidirectional sensory↔motor link for a movement unit. Causes section, Fig. 1b.
    'Vertical' because it crosses representation levels (sensory ↔ motor).
    """
    movement_unit:   str
    is_innate:       bool    # tongue protrusion, smiling, yawning — innate in humans
    strength:        float   # [0, 1]; grows with correlated experience
    is_direct:       bool    # True: no intermediate representation; False: via word/symbol

@dataclass
class ASLModel:
    """
    Heyes & Ray (2000) Associative Sequence Learning theory. Causes section.

    Core claim: the perceptual-motor translation mechanism is a set of bidirectional
    sensory↔motor associations (vertical associations) built by co-activation —
    *not* an innate supramodal transformer (contra AIM).

    Experience pathways for opaque movements (§Causes):
      - mirror exposure   → observer sees own face while executing movement
      - being imitated    → synchronises fm and fo from the inside
      - synchronous group movement (flocking, liturgy, drill)
    """
    associations: list[VerticalAssociation] = field(default_factory=list)

    def add_innate(self, movement_unit: str) -> None:
        """Reflexive links present at birth (tongue protrusion, yawning). §Causes"""
        self.associations.append(
            VerticalAssociation(movement_unit, is_innate=True, strength=1.0, is_direct=True)
        )

    def learn_from_correlated_experience(
        self,
        movement_unit:    str,
        n_co_activations: int,
        learning_rate:    float = 0.1,
    ) -> None:
        """
        Hebbian-style update: strength grows with co-occurrence of seeing and doing.
        Co-activation sources: mirror, being-imitated, synchronous action. §Causes
        """
        existing = next((a for a in self.associations if a.movement_unit == movement_unit), None)
        if existing is None:
            assoc = VerticalAssociation(movement_unit, is_innate=False, strength=0.0, is_direct=True)
            self.associations.append(assoc)
            existing = assoc
        # Hebbian accumulation (simplified)
        delta = learning_rate * n_co_activations * (1.0 - existing.strength)
        existing.strength = min(1.0, existing.strength + delta)

    def imitate(self, fm: MovementFeature) -> Optional[MovementFeature]:
        """
        Activate the motor representation corresponding to fm via its vertical link.
        Returns None if no association is strong enough. §Causes
        """
        assoc = next(
            (a for a in self.associations if a.movement_unit == fm.body_part), None
        )
        if assoc is None or assoc.strength < 0.5:
            return None
        return MovementFeature(fm.body_part, fm.descriptor)  # matched output

    def fits_experience_dependence(self) -> bool:
        return True   # ASL predicts: imitation capacity ∝ co-activation history

    def fits_opaque_movements(self) -> bool:
        return True   # opaque movements learnable via mirror/being-imitated pathways

# ── Experience sources and their co-activation types ─────────────────────────

class CoActivationSource(Enum):
    """Pathways through which vertical associations for opaque movements develop. §Causes"""
    TRANSPARENT_SELF_OBSERVATION = auto()  # watch own hand while moving it
    MIRROR                       = auto()  # see own face while making facial gesture
    BEING_IMITATED               = auto()  # model copies you; fm and fo co-occur
    SYNCHRONOUS_GROUP_ACTION     = auto()  # flocking birds, drill, liturgy
    VERBAL_MEDIATION             = auto()  # indirect assoc: word co-occurs with fm and fo

@dataclass
class CoActivationEvent:
    movement_unit:  str
    source:         CoActivationSource
    n_repetitions:  int

def update_asl_from_experience(
    model: ASLModel,
    events: list[CoActivationEvent],
    learning_rate: float = 0.05,
) -> None:
    """Apply a sequence of co-activation events to an ASL model."""
    for event in events:
        model.learn_from_correlated_experience(
            event.movement_unit, event.n_repetitions, learning_rate
        )

# ── Chameleon effect (unintentional adult imitation) ──────────────────────────

@dataclass
class ChameleonEffect:
    """
    Chartrand & Bargh (1999): adults unintentionally mirror interactants'
    gestures and expressions. Mature Characteristics section.

    Consequences:
      - model likes imitator more
      - interaction perceived as smoother
    ASL predicts this naturally (vertical associations fire without intent).
    AIM is incompatible (AIM emphasises intentional, goal-directed imitation).
    """
    imitator_empathy_score: float   # high empathy → stronger chameleon effect
    model_liking_rating:    float   # 1-7 scale
    smoothness_rating:      float   # 1-7 scale

    def imitator_advantage(self) -> float:
        """Higher empathy → more unintentional imitation → higher social ratings."""
        return self.imitator_empathy_score * 0.4 + 0.5   # illustrative linear relation

# ── Autism imitation deficit ───────────────────────────────────────────────────

@dataclass
class AutismImitationProfile:
    """
    Atypical Development section. Autism is associated with broad imitation deficits,
    not purely motor-control or visual-memory failures. §Atypical Development
    """
    age_group:                str
    meaningless_gestures_ok:  bool    # most controlled studies: impaired
    symbolic_movements_ok:    bool    # impaired (Baron-Cohen 1988 originally: only symbolic)
    transitive_actions_ok:    bool    # body-movement (imitation) impaired; object-movement (emulation) intact
    single_posture_ok:        bool
    sequence_ok:              bool

AUTISM_PROFILES: list[AutismImitationProfile] = [
    AutismImitationProfile(
        age_group="20-month infants",
        meaningless_gestures_ok=False,
        symbolic_movements_ok=False,
        transitive_actions_ok=False,   # Charman 1997: spontaneous imitation impaired
        single_posture_ok=False,
        sequence_ok=False,
    ),
    AutismImitationProfile(
        age_group="9-18 year group (Hobson & Lee 1999)",
        meaningless_gestures_ok=False,
        symbolic_movements_ok=False,
        transitive_actions_ok=False,   # body movement impaired; emulation intact
        single_posture_ok=False,
        sequence_ok=False,
    ),
]

# ASL's account: reduced vertical associations due to:
#   (1) early inattention to social stimuli → less being-imitated experience
#   (2) joint-attention deficits → less synchronous action → less co-activation
# This is a *developmental* prediction, not a structural one.

# ── Neural mechanisms: IFG / mirror-neuron debate ─────────────────────────────

class IFGHypothesis(Enum):
    """
    Box 3: two interpretations of left inferior frontal gyrus (IFG) activation.
    IFG = Brodmann Areas 44/45 = human homologue of monkey F5.
    """
    IMITATION_ROUTE = auto()     # IFG translates perception → matching motor output
    RECOGNITION     = auto()     # IFG mediates body-movement recognition; imitation
                                 # recruits it only when recognition mediates imitation

@dataclass
class NeuralEvidence:
    """Box 3 evidence summary for IFG involvement."""
    method: str                       # "fMRI" | "MEG" | "PET"
    condition_contrast: str           # what was compared
    ba44_45_elevated: bool
    favours: IFGHypothesis

NEURAL_EVIDENCE: list[NeuralEvidence] = [
    NeuralEvidence(
        method="PET (Grezes 1998)",
        condition_contrast="passive meaningful arm observation vs static hands",
        ba44_45_elevated=True,
        favours=IFGHypothesis.RECOGNITION,     # activation without imitation instruction
    ),
    NeuralEvidence(
        method="PET (Grezes 1998)",
        condition_contrast="instructed imitation vs passive observation (meaningless)",
        ba44_45_elevated=False,
        favours=IFGHypothesis.RECOGNITION,     # no elevation for meaningless movements
    ),
    NeuralEvidence(
        method="fMRI (Iacoboni 1999)",
        condition_contrast="finger-lift cued by video vs static dot cue",
        ba44_45_elevated=True,
        favours=IFGHypothesis.IMITATION_ROUTE, # originally cited for imitation hypothesis
    ),
]

# Box 3: mirror neurons in monkey F5 fire for same *goal* not same body movement.
# This also supports recognition hypothesis over IFG-as-imitation-translator.

# ── Forward and reverse model accounts (computational / robotic) ───────────────

@dataclass
class ForwardModel:
    """
    Demeris & Hayes (1999); Wolpert & Kawato (1998): forward model predicts
    sensory consequences of motor primitives; compared with observed input. §Causes
    Works for transparent movements (shared sensory coordinates).
    Fails for opaque movements — coordinate-frame mismatch unsolved.
    """
    motor_primitives: list[str]

    def predict_sensory(self, primitive: str) -> np.ndarray:
        """Stub: forward pass from motor command to predicted percept."""
        rng = np.random.default_rng(hash(primitive) % 2**31)
        return rng.random(10)          # illustrative 10-dim sensory vector

@dataclass
class ReverseModel:
    """
    Schaal (1999): reverse model maps observed input to motor command. §Causes
    Same limitation: adequate for transparent, not opaque, movements.
    """
    def invert(self, observed: np.ndarray) -> np.ndarray:
        """Stub: inverse kinematics / inverse dynamics from percept to motor."""
        return observed * 0.5          # placeholder linear map

# ── Theory-of-mind / intention attribution ────────────────────────────────────

@dataclass
class IntentionExperiment:
    """
    Box 2: Meltzoff (1995) and Carpenter et al. (1998) dumbbell / 'There!'/'Woops!' studies.
    Tests whether 18-month-olds imitate intended vs. accidental acts. §Consequences
    """
    condition: str                   # "target" | "intention" | "mechanical_slippage"
    vocalization: Optional[str]      # "There!" | "Woops!" | None
    p_target_action: float           # proportion of infants producing target act

    def supports_intention_attribution(self) -> bool:
        """
        Paper's verdict: equivocal. Alternative learning account cannot be ruled out.
        'There!' vs 'Woops!' modulation may reflect reward-history, not intention-reading.
        """
        return False   # current evidence does not conclusively establish intention reading

DUMBBELL_CONDITIONS: list[IntentionExperiment] = [
    IntentionExperiment("target",              vocalization=None,    p_target_action=0.64),
    IntentionExperiment("intention",           vocalization=None,    p_target_action=0.64),  # same rate → claimed to show intention inference
    IntentionExperiment("mechanical_slippage", vocalization=None,    p_target_action=0.20),  # lower; but confound (adult refrained)
    IntentionExperiment("there",               vocalization="There!",p_target_action=0.70),
    IntentionExperiment("woops",               vocalization="Woops!",p_target_action=0.30),
]

# ── Imitation → Theory of Mind pathway (Consequences) ─────────────────────────

class ToMPathway(Enum):
    """
    Three proposed relationships between imitation and theory of mind (ToM). §Consequences
    """
    IMITATION_REQUIRES_TOM    = auto()   # Tomasello et al. 1993: imitation defined as intention-guided
    SHARED_METAREPRESENTATION = auto()   # both draw on same metarep. capacity; Rogers & Pennington 1991
    IMITATION_GENERATES_TOM   = auto()   # Barresi & Moore; Meltzoff & Moore: imitating builds 1st/3rd person understanding

@dataclass
class ToMAccount:
    pathway: ToMPathway
    empirically_supported: bool
    key_weakness: str

TOM_ACCOUNTS: list[ToMAccount] = [
    ToMAccount(
        ToMPathway.IMITATION_REQUIRES_TOM,
        empirically_supported=False,
        key_weakness="Chameleon effect and autism data show imitation without intention attribution",
    ),
    ToMAccount(
        ToMPathway.SHARED_METAREPRESENTATION,
        empirically_supported=True,   # consistent with autism data
        key_weakness="Working memory and inhibition required by many tasks; relationship not specific",
    ),
    ToMAccount(
        ToMPathway.IMITATION_GENERATES_TOM,
        empirically_supported=False,
        key_weakness="Neonatal imitation unlikely; infants' first-order copy intentions unconfirmed",
    ),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_imitation_check() -> None:
    # Illustrates Box 1 exclusion criteria — ball-pushing scenario
    fm = MovementFeature("hand", "push_lateral")
    fo = MovementFeature("hand", "push_lateral")

    # True imitation: same feature, specifically caused
    check_yes = ImitationCheck(fm, fo, caused_by_fm_specifically=True)
    assert check_yes.is_imitation()

    # Emulation case: fo caused by ball_falling, not fm
    check_no = ImitationCheck(fm, fo, caused_by_fm_specifically=False)
    assert not check_no.is_imitation()

    # Wrong body part
    fo_wrong = MovementFeature("mouth", "push_lateral")
    check_wrong = ImitationCheck(fm, fo_wrong, caused_by_fm_specifically=True)
    assert not check_wrong.is_imitation()

def test_example_asl_learning() -> None:
    # Illustrates ASL vertical association growth through correlated experience
    asl = ASLModel()
    asl.add_innate("tongue_protrusion")    # present at birth (§Causes)

    # Facial expression: initially no association (opaque movement)
    result_before = asl.imitate(MovementFeature("smile", "lip_corners_raised"))
    assert result_before is None

    # After mirror experience and being-imitated (opaque pathway)
    events = [
        CoActivationEvent("smile", CoActivationSource.MIRROR, n_repetitions=50),
        CoActivationEvent("smile", CoActivationSource.BEING_IMITATED, n_repetitions=30),
    ]
    update_asl_from_experience(asl, events, learning_rate=0.05)

    result_after = asl.imitate(MovementFeature("smile", "lip_corners_raised"))
    assert result_after is not None
    assert result_after.body_part == "smile"

def test_example_asl_vs_aim_on_experience_dependence() -> None:
    # Phylogeny section: chimp imitation depends on human contact → supports ASL
    aim = AIMTheory()
    asl = ASLModel()

    assert not aim.fits_experience_dependence()   # AIM is innate; can't account for this
    assert asl.fits_experience_dependence()       # ASL predicts it directly

def test_example_phylogeny_profile() -> None:
    # Confirms PHYLOGENY list encodes the experience-dependence gradient
    chimp = next(s for s in PHYLOGENY if s.name == "Chimpanzee")
    assert chimp.explicit_training_req
    assert chimp.human_contact_req
    assert chimp.demonstrated

    starling = next(s for s in PHYLOGENY if s.name == "European starling")
    assert not starling.explicit_training_req   # flock foraging = natural co-activation

def test_example_neural_recognition_hypothesis() -> None:
    # Box 3: PET evidence favours recognition over imitation hypothesis for IFG
    recognition_evidence = [e for e in NEURAL_EVIDENCE if e.favours == IFGHypothesis.RECOGNITION]
    assert len(recognition_evidence) >= 2
    # Passive observation of meaningful movements elevates BA 44/45 without imitation instruction
    passive_pet = next(e for e in recognition_evidence if "passive" in e.condition_contrast)
    assert passive_pet.ba44_45_elevated

def test_example_autism_body_vs_object() -> None:
    # Atypical Development: Hobson & Lee (1999) — body movement impaired, emulation intact
    hobson_profile = AUTISM_PROFILES[1]
    assert not hobson_profile.transitive_actions_ok   # body-movement component impaired

def test_example_forward_model_limitation() -> None:
    # Causes section: forward models work for transparent, not opaque, movements
    fm = ForwardModel(motor_primitives=["hand_wave", "finger_lift"])
    pred = fm.predict_sensory("hand_wave")
    assert pred.shape == (10,)
    # Paper's point: cannot use same coordinates for facial expression (opaque)
    facial = ForwardModel(motor_primitives=["smile"])
    pred_face = facial.predict_sensory("smile")
    assert pred_face.shape == (10,)   # shape parses; coordinate mismatch is the *conceptual* gap

def test_example_tom_accounts_summary() -> None:
    # Consequences: only shared-metarepresentation hypothesis has empirical support
    supported = [a for a in TOM_ACCOUNTS if a.empirically_supported]
    assert len(supported) == 1
    assert supported[0].pathway == ToMPathway.SHARED_METAREPRESENTATION

def test_example_chameleon_effect() -> None:
    # Mature Characteristics: high-empathy imitators get better social ratings
    low_emp  = ChameleonEffect(imitator_empathy_score=0.2, model_liking_rating=4.0, smoothness_rating=4.0)
    high_emp = ChameleonEffect(imitator_empathy_score=0.9, model_liking_rating=6.5, smoothness_rating=6.5)
    assert high_emp.imitator_advantage() > low_emp.imitator_advantage()

def test_example_neonatal_releasing_mechanism() -> None:
    # Development: only tongue protrusion replicates; plausible as innate reflex
    tongue = next(n for n in NEONATAL_CORPUS if n.gesture == "tongue_protrusion")
    assert tongue.reliable_replication
    assert tongue.plausible_mechanism == NeonatalMechanism.INNATE_RELEASING

    lip = next(n for n in NEONATAL_CORPUS if n.gesture == "lip_protrusion")
    assert not lip.reliable_replication

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: string parsing theory (Byrne 1999) — peripheral account not endorsed by paper; one-line mention only
# uncovered: response facilitation hypothesis (Byrne & Russon 1998) — similarly dismissed; no mechanism detail in paper
# uncovered: via-point method (Miyamoto 1996) — robotic inverse-kinematics detail; not the paper's contribution
# uncovered: Barresi & Moore first/third-person simultaneity argument — philosophical; code adds no insight over the prose
# uncovered: fMRI / MEG activation maps (Box 3 Fig I & II) — neuroimaging data; spatial coordinates not meaningful to model
# uncovered: skill-learning schedule and S-R compatibility effects — motor-learning literature; tangential to main theory
