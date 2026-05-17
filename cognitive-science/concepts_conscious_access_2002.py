"""
Baars (2002) — "The conscious access hypothesis: Origins and recent evidence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Global Workspace Theory (GWT) Core Hypothesis ────────────────────────────
# Paper §Introduction: "consciousness facilitates widespread access between
# otherwise independent brain functions."
# GWT proposes a central, fleeting workspace:
#   - limited capacity: only ONE consistent content dominant at any moment
#   - dominant content is broadcast widely across the brain
#   - specialized unconscious processors compete for workspace access

class AccessLevel(str, Enum):
    UNCONSCIOUS = "unconscious"   # local, module-restricted processing
    CONSCIOUS   = "conscious"     # content in the global workspace; widely broadcast

@dataclass
class BrainRegion:
    """
    A specialized, informationally-encapsulated processor (§Introduction).
    Most brain processing is unconscious: parallel, specialized, high-capacity.
    """
    name:         str
    modality:     str           # e.g. "visual", "auditory", "motor", "memory"
    activation:   float = 0.0
    access_level: AccessLevel = AccessLevel.UNCONSCIOUS

@dataclass
class GlobalWorkspace:
    """
    Central information exchange with limited capacity (§Introduction).
    Implements the 'theater' metaphor from Baars 1988: a spotlight of attention
    broadcasts one content at a time to the whole 'audience' of processors.
    NOTE: the paper explicitly says this is NOT a Cartesian theater (§General criticisms).
    """
    current_content: str | None = None    # the one dominant conscious representation
    active_regions:  list[str] = field(default_factory=list)  # which processors are recruited

    def broadcast(self, content: str, recruited: list[str]) -> None:
        """
        Make content globally accessible (paper: §Introduction — 'widely distributed').
        Conscious content becomes available to perception, memory, executive, and motor systems.
        """
        self.current_content = content
        self.active_regions  = list(recruited)

    def is_conscious(self) -> bool:
        return self.current_content is not None


# ── Seven Empirical Predictions ───────────────────────────────────────────────
# §"Seven predictions": each was controversial 20 years ago; now supported.
# These predictions form the empirical core of the conscious access hypothesis.

class ConsciousAccessPrediction(str, Enum):
    WIDE_ACTIVATION      = "1-wide-activation"    # conscious > unconscious cortical spread
    NOVEL_COMPREHENSION  = "2-novel-comprehension" # multi-word understanding requires consciousness
    WORKING_MEMORY       = "3-working-memory"      # WM rehearsable elements are conscious
    LEARNING_GATING      = "4-learning-gating"     # long-term learning requires conscious events
    VOLUNTARY_CONTROL    = "5-voluntary-control"   # volition needs conscious goals + feedback
    ATTENTION_SELECTION  = "6-attention-selection" # selective attention = selection for consciousness
    SELF_ACCESS          = "7-self-access"          # consciousness enables executive/self functions

@dataclass
class EmpiricalTest:
    """
    One contrastive analysis experiment (paper: §Introduction — 'contrastive analysis').
    Compares matched conscious vs. unconscious conditions.
    """
    prediction:       ConsciousAccessPrediction
    method:           str     # e.g. "fMRI", "MEG", "binocular rivalry"
    conscious_result: str     # what is observed when content is conscious
    unconscious_result: str   # what is observed when content is unconscious


# ── Contrastive Analysis Method ───────────────────────────────────────────────
# §Introduction: "studying conscious functions by comparison with closely matched
# unconscious processes." Key pairs: subliminal vs. supraliminal stimuli,
# masked vs. unmasked words, attended vs. unattended streams.

class MaskingCondition(str, Enum):
    MASKED   = "backward-masked"   # stimulus not consciously perceived
    UNMASKED = "unmasked"          # stimulus consciously perceived

@dataclass
class ContrastPair:
    """
    Matched conscious/unconscious stimulus pair used in contrastive analysis (§Introduction).
    Paper's paradigm example: Dehaene et al. — masked vs. visible words in fMRI.
    """
    stimulus:      str
    masked:        MaskingCondition
    cortical_extent: AccessLevel  # does activation spread beyond sensory cortex?

def predict_cortical_spread(pair: ContrastPair) -> AccessLevel:
    """
    Prediction 1 (§Seven predictions): conscious stimuli activate wider cortex.
    Masked (unconscious) input is confined to early sensory areas;
    unmasked (conscious) input spreads to parietal and frontal cortex.
    """
    if pair.masked == MaskingCondition.UNMASKED:
        return AccessLevel.CONSCIOUS   # wide parietal + frontal activation
    return AccessLevel.UNCONSCIOUS     # restricted to visual cortex


# ── Working Memory and Consciousness ─────────────────────────────────────────
# §Prediction 3: "Working memory depends on conscious elements, including
# conscious perception, inner speech and visual imagery."
# Baddeley's WM components (phonological loop, visuospatial sketchpad) are
# themselves conscious rehearsal processes.

class WMComponent(str, Enum):
    PHONOLOGICAL_LOOP    = "phonological-loop"         # inner speech rehearsal
    VISUOSPATIAL_SKETCH  = "visuospatial-sketchpad"    # visual imagery
    EPISODIC_BUFFER      = "episodic-buffer"            # multi-modal integration
    CENTRAL_EXECUTIVE    = "central-executive"          # attentional control

@dataclass
class WorkingMemorySystem:
    """
    Standard WM model (Baddeley, cited in §Prediction 3).
    Paper argues: active WM elements are reportable → they are CONSCIOUS events.
    Conscious access enables the widespread cortical interactions needed for rehearsal.
    """
    capacity:    int = 7            # Miller's 7±2 chunk limit (implicit)
    active_items: list[str] = field(default_factory=list)

    def rehearse(self, item: str) -> bool:
        """
        Conscious rehearsal (§Prediction 3).
        Only reportable (conscious) items can be actively maintained.
        """
        if len(self.active_items) < self.capacity:
            self.active_items.append(item)
            return True
        return False  # capacity exceeded; item lost


# ── Learning Gate ─────────────────────────────────────────────────────────────
# §Prediction 4: "long-term learning requires conscious information."
# Implicit learning paradigms require subjects to attend (consciously) to stimuli;
# the statistical regularities are extracted unconsciously, but the INPUT is conscious.
# Hippocampus is specialized for encoding conscious episodes.

@dataclass
class LearningEvent:
    """
    A trial that can enter long-term memory (§Prediction 4).
    Conscious exposure → hippocampal encoding → long-term trace.
    Unconscious (subliminal) exposure: NO robust long-term learning observed.
    """
    content:        str
    was_conscious:  bool    # was the stimulus above threshold / attended?
    learning_type:  str     # "explicit", "implicit", "procedural"


def can_encode_long_term(event: LearningEvent) -> bool:
    """
    Conscious gating of long-term encoding (§Prediction 4).
    Paper: 'no robust evidence so far for long-term learning of unconscious input.'
    """
    return event.was_conscious


# ── Voluntary Control and Feedback ───────────────────────────────────────────
# §Prediction 5: "voluntary control is enabled by conscious goals and perception of results."
# Evidence: biofeedback enables voluntary control of single motor units when
# auditory feedback (conscious) is provided; unconscious feedback cannot do this.

@dataclass
class FeedbackLoop:
    """
    Voluntary control via conscious perception of results (§Prediction 5).
    Only conscious feedback enables fine-grained control (e.g., single motor unit drumrolls).
    """
    signal_type:  str   # e.g. "auditory", "visual", "proprioceptive"
    is_conscious: bool  # is the feedback above threshold?

    def enables_voluntary_control(self) -> bool:
        """
        Paper: 'no evidence that unconscious feedback can do this' (§Prediction 5).
        Conscious feedback provides access to the global workspace → widespread adjustment.
        """
        return self.is_conscious


# ── Self and Executive Access ─────────────────────────────────────────────────
# §Prediction 7: "consciousness enables access to 'self': executive interpretation."
# Cases of Dissociative Identity Disorder, split-brain, and hypnosis show
# that conscious content is BOUND to self/executive functions.

@dataclass
class ExecutiveInterpreter:
    """
    An executive self-system that integrates conscious content (§Prediction 7).
    Split-brain patients have two interpreters, each with access to one visual half-field.
    Each interpreter exerts voluntary control over its consciously accessed content.
    """
    hemisphere:        str          # "left" or "right"
    visual_half_field: str          # which visual field this interpreter accesses
    conscious_access:  list[str] = field(default_factory=list)

    def can_act_on(self, content: str) -> bool:
        """Only consciously accessed content can be voluntarily controlled (§Prediction 7)."""
        return content in self.conscious_access


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_broadcast_and_access() -> None:
    # §Introduction: conscious content is broadcast to multiple specialized regions
    gw = GlobalWorkspace()
    gw.broadcast("word:APPLE", recruited=["visual", "language", "memory", "motor"])
    assert gw.is_conscious()
    assert "language" in gw.active_regions


def test_example_contrastive_analysis_spread() -> None:
    # §Prediction 1 / Dehaene et al.: unmasked word → wide activation
    masked_word = ContrastPair("word:CAT",   MaskingCondition.MASKED,   AccessLevel.UNCONSCIOUS)
    visible_word = ContrastPair("word:CAT",  MaskingCondition.UNMASKED,  AccessLevel.CONSCIOUS)
    assert predict_cortical_spread(masked_word) == AccessLevel.UNCONSCIOUS
    assert predict_cortical_spread(visible_word) == AccessLevel.CONSCIOUS


def test_example_learning_gating() -> None:
    # §Prediction 4: only conscious events enter long-term memory robustly
    conscious_event   = LearningEvent("face:Smith", was_conscious=True,  learning_type="explicit")
    subliminal_event  = LearningEvent("face:Jones", was_conscious=False, learning_type="implicit")
    assert can_encode_long_term(conscious_event)
    assert not can_encode_long_term(subliminal_event)


def test_example_voluntary_control_via_feedback() -> None:
    # §Prediction 5: conscious auditory feedback → single motor unit control
    conscious_fb   = FeedbackLoop("auditory", is_conscious=True)
    unconscious_fb = FeedbackLoop("auditory", is_conscious=False)
    assert conscious_fb.enables_voluntary_control()
    assert not unconscious_fb.enables_voluntary_control()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: neural mechanisms of global access (§Possible mechanisms) —
#            Dehaene/Changeux frontal, Edelman/Tononi thalamocortical complexity,
#            Singer gamma synchrony, Llinas thalamic hub; paper treats these as
#            candidate mechanisms, not as a single structure to model
# uncovered: Dissociative Identity Disorder / split-brain data (§Prediction 7) —
#            clinical case descriptions; the ExecutiveInterpreter dataclass
#            captures the structural point
# uncovered: MEG binocular rivalry study (§Table 1, Tononi et al.) — the 50-80%
#            higher power for conscious streams is empirical measurement;
#            the structural point is captured by ContrastPair above
# uncovered: implicit learning paradigms (§Prediction 4 detail) — serial reaction
#            time, artificial grammar; examples of the learning-gate principle,
#            not new architectural concepts
