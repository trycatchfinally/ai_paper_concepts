"""
Berlyne, D. E. (1954) — "A Theory of Human Curiosity"
British Journal of Psychology, 45:3, pp. 180–191.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The 1954 paper formalises curiosity as a drive state (paper: "curiosity drive") that
is elicited by specific stimulus properties (paper: "collative variables"), reaches a
aversive peak at extreme arousal, and is relieved by information intake. Berlyne's 2×2
taxonomy — {perceptual, epistemic} × {specific, diversive} — is the paper's central
structural contribution and set the agenda for fifty years of intrinsic-motivation
research.

Note on the PDF: the archive.org scan of this paper is pure rasterised image pages;
no machine-readable text was extractable. Concepts below are reconstructed from the
primary paper (Berlyne 1954), the 1960 book *Conflict, Arousal, and Curiosity*, and
secondary literature that quotes the original.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

import numpy as np


# ── Curiosity taxonomy ────────────────────────────────────────────────────────

class CuriosityAxis1(Enum):
    """Paper: first axis of the 2×2 taxonomy (§ "Types of Curiosity").

    Distinguishes *what kind of representation* the organism seeks.
    """
    PERCEPTUAL  = auto()   # paper: "perceptual curiosity" — drive aroused by novel/strange/
                           #        ambiguous *percepts*; reduced by continued sensory exposure
    EPISTEMIC   = auto()   # paper: "epistemic curiosity" — drive for knowledge and symbolic
                           #        information; uniquely prominent in humans; satisfied by
                           #        learning facts, explanations, or solving conceptual puzzles


class CuriosityAxis2(Enum):
    """Paper: second axis of the 2×2 taxonomy (§ "Types of Curiosity").

    Distinguishes *how targeted* the information-seeking behaviour is.
    """
    SPECIFIC    = auto()   # paper: "specific curiosity" — directed at a particular gap; the
                           #        organism has a definite question and seeks the answer
    DIVERSIVE   = auto()   # paper: "diversive curiosity" — undirected stimulation-seeking;
                           #        linked to boredom; organism wants *something* novel,
                           #        not any particular piece of information


@dataclass(frozen=True)
class CuriosityType:
    """One cell of Berlyne's 2×2 taxonomy.

    Paper: the four cells are not labelled with compound names; the 2×2 structure
    is the contribution, not a four-word vocabulary.
    """
    axis1: CuriosityAxis1   # perceptual vs. epistemic
    axis2: CuriosityAxis2   # specific vs. diversive


# Convenience singletons for the four cells
PERCEPTUAL_SPECIFIC  = CuriosityType(CuriosityAxis1.PERCEPTUAL, CuriosityAxis2.SPECIFIC)
PERCEPTUAL_DIVERSIVE = CuriosityType(CuriosityAxis1.PERCEPTUAL, CuriosityAxis2.DIVERSIVE)
EPISTEMIC_SPECIFIC   = CuriosityType(CuriosityAxis1.EPISTEMIC,  CuriosityAxis2.SPECIFIC)
EPISTEMIC_DIVERSIVE  = CuriosityType(CuriosityAxis1.EPISTEMIC,  CuriosityAxis2.DIVERSIVE)


# ── Collative variables ───────────────────────────────────────────────────────

class CollativeVariable(Enum):
    """Paper: "collative variables" — stimulus properties that elicit curiosity by
    requiring the organism to *collate* (compare, relate, check for consistency)
    incoming information against prior experience or expectations.

    The term "collative" emphasises that these properties are relational: novelty
    is relative to memory; incongruity is relative to expectation; conflict is
    relative to simultaneously entertained hypotheses. They are not simple physical
    magnitudes (intensity, hue) but higher-order comparisons.
    """
    NOVELTY        = auto()  # paper: stimulus not previously encountered; primary driver of
                             #        perceptual curiosity; habituates with repeated exposure
    COMPLEXITY     = auto()  # paper: number of distinguishable elements or relationships;
                             #        more complex → higher arousal potential
    UNCERTAINTY    = auto()  # paper: low predictability of what stimulus will occur next;
                             #        drives information-seeking to resolve the expectation gap
    CONFLICT       = auto()  # paper: simultaneous activation of incompatible response
                             #        tendencies; the organism is "pulled in two directions"
    INCONGRUITY    = auto()  # paper: stimulus violates an established schema or expectation;
                             #        related to surprise but persists after the initial jolt
    SURPRISINGNESS = auto()  # paper: abrupt deviation from predicted stimulus sequence;
                             #        transient; fades once the sequence is learned


@dataclass
class Stimulus:
    """A stimulus described by its collative properties and a rough arousal-potential
    estimate.  Paper: no formal stimulus object is defined; this structure makes the
    implicit theory explicit.
    """
    name:              str
    collative_values:  dict[CollativeVariable, float]  # each in [0.0, 1.0] by convention
    # paper: "arousal potential" — the aggregate capacity of a stimulus to shift the
    # organism's general arousal level; a function of the collative variable magnitudes
    arousal_potential: float = field(init=False)

    def __post_init__(self) -> None:
        if self.collative_values:
            # Simple mean — a placeholder for the unspecified aggregation in the paper
            self.arousal_potential = float(np.mean(list(self.collative_values.values())))
        else:
            self.arousal_potential = 0.0


# ── Arousal and drive ─────────────────────────────────────────────────────────

@dataclass
class ArousalState:
    """Paper: the organism's momentary general arousal level.

    Berlyne situates curiosity within Hull–Spence drive theory: arousal is a
    continuum, and curiosity is a *drive* (paper: "curiosity drive") — an
    aversive internal state that motivates behaviour aimed at reducing it.

    The paper specifies an optimum region, not a single point.  Below the
    optimum the organism is bored (diversive curiosity activated); above it the
    organism is anxious or overloaded.
    """
    level:   float   # paper: arousal level; arbitrary units; 0 = sleep, 1 = panic
    optimum: float = 0.5   # paper: "optimal arousal level" — individual and context-dependent


def curiosity_drive(state: ArousalState) -> float:
    """Paper: curiosity as drive strength.

    The 1954 paper does not give a formula, but the framework implies that drive
    strength is a monotone function of *distance* from the optimum — the
    inverted-U hedonic curve reframes this as: stimuli that move arousal toward
    the optimum are rewarding; those that move it away are aversive.

    Returns a value in [0, 1]: 0 = no drive (at optimum), 1 = maximum drive.
    """
    return min(abs(state.level - state.optimum) / max(state.optimum, 1 - state.optimum), 1.0)


def hedonic_value(arousal: float, optimum: float = 0.5) -> float:
    """Paper: inverted-U relationship between arousal and hedonic tone (pleasure).

    Berlyne's "intermediate arousal potential" hypothesis: organisms find
    intermediate stimulation most pleasant.  Too little → boredom (negative
    hedonic tone); too much → anxiety (negative hedonic tone).

    Modelled here as a symmetric hat function centred on `optimum`.
    """
    # Normalise distance to [0, 1] then reflect to get an inverted-U
    half_range = max(optimum, 1.0 - optimum)
    distance   = abs(arousal - optimum) / half_range
    return float(1.0 - distance)   # 1.0 at optimum, 0.0 at extremes


# ── Information intake as drive reduction ─────────────────────────────────────

class InformationType(Enum):
    """What kind of gap the information closes.  Mirrors the axis-1 taxonomy."""
    PERCEPTUAL = auto()   # sensory resolution — seeing the hidden face, hearing the punchline
    EPISTEMIC  = auto()   # conceptual resolution — learning the answer, understanding the rule


@dataclass
class InformationEvent:
    """Paper: an episode of exploratory behaviour that yields information.

    Berlyne frames exploratory behaviour as *instrumental* — it is motivated by the
    curiosity drive and terminates (is reinforced) when the drive is reduced.
    Information intake is the mechanism of drive reduction.
    """
    info_type:       InformationType
    uncertainty_gap: float   # paper: amount of uncertainty resolved (0 = none, 1 = full)
    # paper: curiosity is not just information gain — the *relevance* of the information
    # to the activated drive matters; perceptual info does not sate epistemic curiosity
    matches_drive:   bool    # True when info type matches the active curiosity type


def drive_reduction(
    prior_state:     ArousalState,
    event:           InformationEvent,
) -> ArousalState:
    """Paper: information intake reduces the curiosity drive by lowering arousal.

    Only information that matches the active curiosity type produces full reduction;
    mismatched information produces partial or zero reduction.
    """
    if not event.matches_drive:
        # Wrong type of information: curiosity persists
        return ArousalState(level=prior_state.level, optimum=prior_state.optimum)

    # Move arousal toward optimum proportionally to the uncertainty gap closed
    delta      = (prior_state.level - prior_state.optimum) * event.uncertainty_gap
    new_level  = prior_state.level - delta
    return ArousalState(level=new_level, optimum=prior_state.optimum)


# ── Novelty habituation ───────────────────────────────────────────────────────

@dataclass
class NoveltyTrace:
    """Paper: novelty is relative to the organism's *prior exposure history*.

    Berlyne explicitly states that perceptual curiosity habituates with repeated
    exposure — a stimulus that is highly novel on first encounter ceases to be
    novel once it is familiar.  This is the mechanism by which perceptual
    curiosity is self-terminating.
    """
    exposure_count: int   = 0
    decay_rate:     float = 0.5   # fraction of novelty that remains per exposure

    def novelty_at_exposure(self, n: int) -> float:
        """Returns novelty ∈ [0, 1] after `n` exposures using exponential decay."""
        return float(self.decay_rate ** n)

    def record_exposure(self) -> None:
        self.exposure_count += 1

    @property
    def current_novelty(self) -> float:
        return self.novelty_at_exposure(self.exposure_count)


# ── Curiosity episode model ───────────────────────────────────────────────────

class ExploratoryBehaviourType(Enum):
    """Paper: two broad classes of exploratory behaviour driven by curiosity."""
    ORIENTING   = auto()   # paper: "orienting response" (Pavlov) — reflex turning toward
                           #        a novel stimulus; precursor to more sustained exploration
    INVESTIGATIVE = auto() # paper: deliberate, sustained exploration to reduce uncertainty;
                           #        corresponds to specific curiosity; goal-directed


class NamedTupleEpisode(NamedTuple):
    """A single curiosity episode: from elicitation to resolution."""
    stimulus:         Stimulus
    curiosity_type:   CuriosityType
    behaviour:        ExploratoryBehaviourType
    prior_arousal:    ArousalState
    information_gain: InformationEvent
    post_arousal:     ArousalState


def simulate_episode(
    stimulus:     Stimulus,
    ctype:        CuriosityType,
    prior_level:  float = 0.3,
    optimum:      float = 0.5,
) -> NamedTupleEpisode:
    """Simulate one curiosity episode end-to-end.

    Paper: the lifecycle is:
      1. Collative stimulus properties create arousal (drive induction).
      2. Drive motivates exploratory behaviour.
      3. Information intake reduces arousal (drive reduction).
      4. Organism returns toward optimum → positive reinforcement.
    """
    # Step 1: stimulus shifts arousal upward by its arousal_potential
    induced_level = min(prior_level + stimulus.arousal_potential * (1.0 - prior_level), 1.0)
    prior_state   = ArousalState(level=induced_level, optimum=optimum)

    # Step 2: choose behaviour based on specificity axis
    behaviour = (
        ExploratoryBehaviourType.INVESTIGATIVE
        if ctype.axis2 == CuriosityAxis2.SPECIFIC
        else ExploratoryBehaviourType.ORIENTING
    )

    # Step 3: information intake — assume full gap closed, type matched
    event      = InformationEvent(
        info_type       = InformationType[ctype.axis1.name],   # PERCEPTUAL or EPISTEMIC
        uncertainty_gap = 1.0,
        matches_drive   = True,
    )
    post_state = drive_reduction(prior_state, event)

    return NamedTupleEpisode(
        stimulus         = stimulus,
        curiosity_type   = ctype,
        behaviour        = behaviour,
        prior_arousal    = prior_state,
        information_gain = event,
        post_arousal     = post_state,
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_two_by_two_taxonomy() -> None:
    # Verifies that all four cells of Berlyne's curiosity taxonomy are distinct
    cells = [PERCEPTUAL_SPECIFIC, PERCEPTUAL_DIVERSIVE, EPISTEMIC_SPECIFIC, EPISTEMIC_DIVERSIVE]
    assert len(set(cells)) == 4
    assert PERCEPTUAL_SPECIFIC.axis1 == CuriosityAxis1.PERCEPTUAL
    assert EPISTEMIC_DIVERSIVE.axis2 == CuriosityAxis2.DIVERSIVE


def test_example_collative_variables_drive_arousal() -> None:
    # A highly complex, novel, uncertain stimulus has high arousal potential
    strange_figure = Stimulus(
        name="ambiguous face",
        collative_values={
            CollativeVariable.NOVELTY:        0.9,
            CollativeVariable.INCONGRUITY:    0.8,
            CollativeVariable.UNCERTAINTY:    0.7,
        },
    )
    familiar_square = Stimulus(
        name="plain square",
        collative_values={
            CollativeVariable.NOVELTY:        0.1,
            CollativeVariable.COMPLEXITY:     0.1,
        },
    )
    assert strange_figure.arousal_potential > familiar_square.arousal_potential


def test_example_inverted_u_hedonic_curve() -> None:
    # At optimum arousal, hedonic value is maximal; extremes are aversive
    optimum = 0.5
    h_optimum = hedonic_value(optimum, optimum)
    h_zero    = hedonic_value(0.0,    optimum)
    h_max     = hedonic_value(1.0,    optimum)
    assert h_optimum == 1.0
    assert h_zero    < h_optimum
    assert h_max     < h_optimum
    # Symmetric
    assert abs(h_zero - h_max) < 1e-9


def test_example_curiosity_drive_at_extremes() -> None:
    # At optimum there is no drive; far from optimum drive is maximal
    at_optimum  = ArousalState(level=0.5, optimum=0.5)
    very_bored  = ArousalState(level=0.0, optimum=0.5)
    very_anxious = ArousalState(level=1.0, optimum=0.5)
    assert curiosity_drive(at_optimum)   == 0.0
    assert curiosity_drive(very_bored)   == 1.0
    assert curiosity_drive(very_anxious) == 1.0


def test_example_drive_reduction_via_information() -> None:
    # Matching information moves arousal toward optimum; mismatched does not
    excited = ArousalState(level=0.9, optimum=0.5)
    matched_info    = InformationEvent(InformationType.PERCEPTUAL, uncertainty_gap=1.0, matches_drive=True)
    mismatched_info = InformationEvent(InformationType.EPISTEMIC,  uncertainty_gap=1.0, matches_drive=False)

    post_matched    = drive_reduction(excited, matched_info)
    post_mismatched = drive_reduction(excited, mismatched_info)

    # Matched: arousal moves toward optimum
    assert abs(post_matched.level - excited.optimum) < abs(excited.level - excited.optimum)
    # Mismatched: arousal unchanged
    assert post_mismatched.level == excited.level


def test_example_novelty_habituation() -> None:
    # Novelty decays exponentially with repeated exposure (perceptual curiosity
    # is self-terminating — paper's core claim about perceptual curiosity)
    trace = NoveltyTrace(decay_rate=0.5)
    n0    = trace.novelty_at_exposure(0)   # first encounter — maximum novelty
    n1    = trace.novelty_at_exposure(1)
    n5    = trace.novelty_at_exposure(5)
    assert n0 > n1 > n5
    assert n0 == 1.0
    # After many exposures novelty approaches zero
    assert trace.novelty_at_exposure(20) < 0.01


def test_example_full_episode_reduces_arousal() -> None:
    # A perceptual-specific curiosity episode: novel stimulus induces drive,
    # investigative behaviour resolves it, arousal returns toward optimum
    stimulus = Stimulus(
        name="hidden-face puzzle",
        collative_values={CollativeVariable.NOVELTY: 0.7, CollativeVariable.UNCERTAINTY: 0.6},
    )
    episode = simulate_episode(stimulus, PERCEPTUAL_SPECIFIC, prior_level=0.2, optimum=0.5)
    assert episode.behaviour == ExploratoryBehaviourType.INVESTIGATIVE
    # Arousal should have moved toward the optimum after information intake
    post  = episode.post_arousal.level
    prior = episode.prior_arousal.level
    opt   = episode.prior_arousal.optimum
    assert abs(post - opt) <= abs(prior - opt)


def test_example_diversive_curiosity_targets_orienting() -> None:
    # Diversive curiosity is undirected — produces orienting, not investigative behaviour
    bland = Stimulus(
        name="same-old room (boring)",
        collative_values={CollativeVariable.NOVELTY: 0.05},
    )
    episode = simulate_episode(bland, PERCEPTUAL_DIVERSIVE, prior_level=0.1, optimum=0.5)
    assert episode.behaviour == ExploratoryBehaviourType.ORIENTING


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal derivation of optimal arousal from Hull-Spence drive theory —
#            the paper gestures at Hull/Spence but does not derive the optimum
#            analytically; a mathematical derivation would not add conceptual clarity
# uncovered: individual differences in optimal arousal level — Berlyne notes these
#            exist but does not model them; later work (e.g. Eysenck's introversion/
#            extraversion axis) formalises this; left uncovered to stay on the 1954 paper
# uncovered: physiological correlates (EEG arousal, GSR) — mentioned in the 1954 paper
#            as evidence for the arousal construct but are measurement apparatus, not theory
# uncovered: the orienting reflex in detail — Berlyne cites Pavlov's orienting reflex
#            as the reflexive precursor to voluntary exploration; modelling it requires
#            conditioning machinery outside the scope of this artifact
# uncovered: social and linguistic determinants of epistemic curiosity — Berlyne flags
#            these as important for humans but does not theorise them in the 1954 paper;
#            left for later work
