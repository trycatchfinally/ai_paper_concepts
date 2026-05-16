"""
Chomsky (1959) — "A Review of B.F. Skinner's Verbal Behavior"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Sequence

# ── Skinner's Behaviorist Schema ───────────────────────────────────────────
# §II: Skinner's two-category decomposition of animal responses.

class ResponseType(Enum):
    RESPONDENT = auto()   # paper: purely reflex response elicited by a stimulus
    OPERANT    = auto()   # paper: emitted response with no obvious prior stimulus


@dataclass
class ReinforcementEvent:
    """The bar-press / food-pellet paradigm that anchors all of Skinner's claims."""
    stimulus:     str
    response:     str
    reinforcer:   str        # e.g. "food_pellet" — increases operant strength
    is_secondary: bool = False  # paper: secondary reinforcer — associated with primary


@dataclass
class OperantStrength:
    """
    paper: "strength of an operant" defined by rate of response during extinction (§II).
    Not a simple probability but an empirical rate over time.
    """
    operant: str
    extinction_rate: float   # responses per unit time after last reinforcement


# ── Stimulus Discrimination and Differentiation ────────────────────────────
# §II: two flavours of operant conditioning used to build complex behaviour.

@dataclass
class StimulusDiscrimination:
    """paper: discriminated operant — response emitted only when a specific stimulus present."""
    controlling_stimulus: str
    operant:              str   # emitted if and only if stimulus is present


@dataclass
class ResponseDifferentiation:
    """paper: successive approximation shaping — only responses meeting a criterion reinforced."""
    criterion: Callable[[str], bool]  # e.g. "bar-press of required duration"
    operant:   str


# ── Chomsky's Core Critique: Stimulus Control Collapses ────────────────────
# §III: Chomsky shows that when "stimulus control" is extended to real speech,
# the term loses all objectivity — any response can be "explained" by
# inventing the appropriate property of the stimulus.

@dataclass
class SkinnerianExplanation:
    """
    The pattern Chomsky attacks: post-hoc stimulus naming.
    paper: "This device is as simple as it is empty" (§III).
    """
    response:              str
    invented_property:     str   # e.g. "chairness", "redness", "Dutch-ness"
    # Chomsky's point: properties are free for the asking; the term "stimulus"
    # has been driven back into the organism and lost all objectivity.


def skinnerian_explain(response: str) -> SkinnerianExplanation:
    """
    Stub: manufacture a stimulus property to "explain" any verbal response.
    Illustrates the vacuousness of unconstrained stimulus naming.
    """
    return SkinnerianExplanation(
        response=response,
        invented_property=f"{response}_ness",  # trivially invented
    )


# ── Verbal Operant Taxonomy ────────────────────────────────────────────────
# §VI–X: Skinner's proposed verbal operant types, each claimed to reduce verbal
# behaviour to stimulus-response-reinforcement chains.
# Chomsky's objection: each label is a metaphoric extension, not a technical concept.

class VerbalOperant(Enum):
    MAND      = auto()   # paper: verbal operant reinforced by characteristic consequence
    TACT      = auto()   # paper: verbal operant under "control" of a non-verbal stimulus
    ECHOIC    = auto()   # paper: repeating another's verbal behaviour
    INTRAVERBAL = auto() # paper: verbal response to prior verbal stimulus (e.g. word-association)
    AUTOCLITICS = auto() # paper: verbal behaviour that modifies other verbal behaviour


@dataclass
class VerbalResponse:
    operant_type: VerbalOperant
    form:         str
    # paper: "functional analysis" — identification of controlling variables (§I)
    claimed_controlling_variables: list[str] = field(default_factory=list)


# ── The Contribution of the Organism ──────────────────────────────────────
# §I and §XI: Chomsky's alternative claim — internal structure of the organism
# (inborn mechanisms, maturation, innate endowment) is the dominant factor,
# not the history of external reinforcement.

@dataclass
class OrganismContribution:
    """
    paper: "contribution of the organism" — the internal structure that
    determines how input is processed, independent of reinforcement history.
    """
    innate_mechanisms:   list[str]   # e.g. ["syntactic faculty", "language acquisition device"]
    maturation_schedule: list[str]   # genetically determined developmental stages
    past_experience:     list[str]


# ── Productivity / Novel Sentences ────────────────────────────────────────
# §V and §XI: The key empirical argument for innateness.
# Speakers produce and understand indefinitely many novel sentences —
# no finite reinforcement history can account for this.

@dataclass
class ProductivityArgument:
    """
    paper: "the striking fact about the use of language is the absence of
    repetition: almost every sentence uttered is uttered for the first time."
    """
    encountered_sentences:  set[str]
    producible_sentences:   str = "infinite"  # paper: unbounded generative capacity
    # Skinnerian account requires: one entry per sentence in memory → impossible


# ── Reinforcement History as Insufficient Explanation ─────────────────────
# The function f(stimulus_history) → response is the Skinnerian model.
# Chomsky: this function is either undefined for real speech, or vacuous.

InputHistory = list[tuple[str, str]]  # [(stimulus, reinforcement), ...]

def skinnerian_predict(history: InputHistory, current_stimulus: str) -> str:
    """
    Stub: a Skinnerian predictor. In practice, Chomsky shows (§III),
    we cannot identify 'stimulus' until after the response is observed —
    making prediction circular.
    """
    _ = history
    _ = current_stimulus
    return "unpredictable_without_internal_structure"


# ── Examples ──────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number
# of illustrated examples per paper can be counted and audited.

def test_example_stimulus_control_vacuity() -> None:
    # illustrates the "empty" property-naming move (§III)
    result = skinnerian_explain("Dutch")
    assert result.invented_property == "Dutch_ness"


def test_example_verbal_operant_types() -> None:
    # Skinner's taxonomy is enumerable
    assert len(VerbalOperant) == 5


def test_example_productivity() -> None:
    # productive language use: encountered set is finite, producible is "infinite"
    p = ProductivityArgument(encountered_sentences={"the cat sat", "the dog ran"})
    assert len(p.encountered_sentences) == 2
    assert p.producible_sentences == "infinite"


def test_example_reinforcement_event() -> None:
    # bar-press paradigm
    e = ReinforcementEvent(
        stimulus="light_flash",
        response="bar_press",
        reinforcer="food_pellet",
    )
    assert e.reinforcer == "food_pellet"


# ── Uncovered ─────────────────────────────────────────────────────────────
# uncovered: intermittent reinforcement schedules (Ferster & Skinner 1957) —
#   empirical animal behaviour; not the conceptual target of Chomsky's critique
# uncovered: drive / deprivation variable (§II) — operationally defined by
#   hours of food withdrawal; not central to the linguistic argument
# uncovered: autoclitics in detail (§X) — Skinner's most complex verbal
#   operant; Chomsky's critique generalises; marginal added value to model separately
# uncovered: Chomsky's positive alternative theory (§XI sketch) —
#   only outlined in the review; fully developed in Syntactic Structures (1957)
