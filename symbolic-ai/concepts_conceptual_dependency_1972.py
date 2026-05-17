"""
Schank (1972/1975) — "Conceptual Dependency Theory"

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

# ── Primitive ACTs ────────────────────────────────────────────────────────────
# CD theory posits 11 primitive actions (ACTs) that can represent any sentence.
# The name of a primitive is meaningless on its own — its meaning consists of the
# inferences it licenses.

class PrimitiveACT(Enum):
    ATRANS  = "ATRANS"   # change an abstract relationship (e.g., ownership transfer)
    ATTEND  = "ATTEND"   # direct a sense organ toward a stimulus
    EXPEL   = "EXPEL"    # force something out of an animate object
    GRASP   = "GRASP"    # physically grasp an object
    INGEST  = "INGEST"   # take something inside an animate object (eating, breathing)
    MBUILD  = "MBUILD"   # create or combine thoughts (mental construction)
    MTRANS  = "MTRANS"   # transfer information mentally (telling, remembering)
    MOVE    = "MOVE"     # move a body part
    PROPEL  = "PROPEL"   # apply a force to an object
    PTRANS  = "PTRANS"   # change the physical location of an object
    SPEAK   = "SPEAK"    # produce a sound


# ── Conceptual Categories (conceptual roles / slot types) ─────────────────────
# These are the slots that can appear in a Conceptualization.

@dataclass
class PP:
    """Picture Producer — any physical object; actors must be animate PPs or natural forces."""
    name:       str
    animate:    bool = False
    attributes: dict[str, object] = field(default_factory=dict)  # PA: STATE(VALUE) pairs

@dataclass
class Location:
    """LOC — a spatial location."""
    description: str

@dataclass
class StateValue:
    """PA — an attribute-value pair, e.g., COLOR(red) or HEALTH(-5)."""
    attribute: str
    value:     object   # numeric on scale or absolute (COLOR, MASS, etc.)


# ── Conceptual Tenses ─────────────────────────────────────────────────────────
# CD encodes tense as single-character markers, not verb morphology.

class Tense(Enum):
    PRESENT     = "nil"  # unmarked
    PAST        = "p"
    FUTURE      = "f"
    NEGATION    = "/"
    TRANSITION_START = "ts"
    TRANSITION_END   = "tf"
    CONDITIONAL = "c"
    CONTINUOUS  = "k"
    INTERROGATIVE    = "?"
    TIMELESS    = "¥"


# ── Conceptualization ─────────────────────────────────────────────────────────
# A Conceptualization is the basic unit of the conceptual level — what a sentence
# is really "about", independent of the words used to encode it.

@dataclass
class Conceptualization:
    """
    The canonical representation of an event or state.
    Syntax rules (from the paper):
      PP ──ACT──> PP (object)
      ACT can have: object (PP), direction (LOC), recipient (PP), instrument (Conceptualization)
    """
    actor:       Optional[PP]                   = None   # performer of ACT
    act:         Optional[PrimitiveACT]         = None   # one of 11 primitives
    obj:         Optional[PP]                   = None   # thing acted upon
    recipient:   Optional[PP]                   = None   # R: receiver after ACT
    direction:   Optional[Location]             = None   # D: location ACT is directed toward
    source:      Optional[Location]             = None   # origin for PTRANS/ATRANS
    instrument:  Optional["Conceptualization"]  = None   # enabling sub-Conceptualization
    tense:       Tense                          = Tense.PRESENT
    state_changes: list[tuple[StateValue, StateValue]] = field(default_factory=list)
    # each entry is (state_before, state_after); captures causal result of ACT


# ── Canonical Representation (key theoretical claim) ─────────────────────────
# Different surface forms map to the SAME Conceptualization.
# "John gave Mary a book", "Mary received a book from John", "Mary took a book from John"
# all produce the same underlying structure.

def make_give_event(
    giver: PP,
    recipient: PP,
    obj: PP,
    tense: Tense = Tense.PAST,
) -> Conceptualization:
    """
    ATRANS models ownership transfer — the canonical ACT for 'give', 'take',
    'receive', 'donate', etc.  The surface verb is discarded; what remains is
    identical across all paraphrases.
    """
    return Conceptualization(
        actor=giver,
        act=PrimitiveACT.ATRANS,
        obj=obj,
        recipient=recipient,
        tense=tense,
    )


# ── State Scales ──────────────────────────────────────────────────────────────
# Object states are represented as numeric scales with named breakpoints.
# Some states are scales; others take absolute values (COLOR, MASS).

HEALTH_SCALE: dict[str, int] = {
    "dead":          -10,
    "gravely_ill":    -9,
    "sick":           -5,   # range -9 to -1
    "under_weather":  -2,
    "all_right":       0,
    "tip_top":         7,
    "perfect":        10,
}

FEAR_SCALE: dict[str, int] = {
    "terrified": -9,
    "scared":    -5,
    "anxious":   -2,
    "calm":       0,
}

CONSCIOUSNESS_SCALE: dict[str, int] = {
    "unconscious":        0,
    "asleep":             5,
    "awake":             10,
    "higher_drug_state": 11,   # paper: "higher drug consciousness" > 10
}

# Relational states (not scales) — binary or object-pair relationships
RELATIONAL_STATES = [
    "CONTROL",     # agent controls object
    "PART",        # inalienable possession (body parts)
    "POSS",        # possession
    "OWNERSHIP",
    "CONTAIN",
    "PROXIMITY",
]


# ── Inference Engine (simplified) ─────────────────────────────────────────────
# The meaning of a primitive ACT is constituted by the inferences it licenses.
# Forward inferences: what follows from an ACT.
# Backward inferences: what likely caused a state.

@dataclass
class Inference:
    description: str
    probability: float   # < 1 by definition (certainty = part of conceptualization itself)
    direction:   str     # "forward" | "backward"

# "but-not" test: if "X but not Y" is absurd, Y is part of the base conceptualization
# (not an inference).  If sensible, Y is a valid inference with probability < 1.

PTRANS_INFERENCES: list[Inference] = [
    Inference("object is located at destination",             probability=1.0,  direction="forward"),
    Inference("object is no longer at source",                probability=1.0,  direction="forward"),
    Inference("actor intended to act at destination",         probability=0.8,  direction="forward"),
    Inference("actor expected to enjoy being at destination", probability=0.6,  direction="forward"),
]

PROPEL_INFERENCES: list[Inference] = [
    Inference("PTRANS is inferred (object moves)",            probability=0.9,  direction="forward"),
    Inference("destination may be physically affected",       probability=0.7,  direction="forward"),
    Inference("if destination is human, actor may be angry",  probability=0.5,  direction="forward"),
    Inference("if object is brittle, it breaks",              probability=0.8,  direction="forward"),
]

INGEST_INFERENCES: list[Inference] = [
    Inference("PTRANS inferred (object enters body)",         probability=1.0,  direction="forward"),
    Inference("object ceases to exist in usual form",         probability=1.0,  direction="forward"),
    Inference("if edible, actor is nourished",                probability=0.9,  direction="forward"),
    Inference("if inedible, actor becomes sick",              probability=0.8,  direction="forward"),
    Inference("if tasty, actor is pleased",                   probability=0.6,  direction="forward"),
]

def forward_inferences(act: PrimitiveACT) -> list[Inference]:
    """Look up the forward inference chain for a given primitive ACT."""
    table: dict[PrimitiveACT, list[Inference]] = {
        PrimitiveACT.PTRANS:  PTRANS_INFERENCES,
        PrimitiveACT.PROPEL:  PROPEL_INFERENCES,
        PrimitiveACT.INGEST:  INGEST_INFERENCES,
    }
    return table.get(act, [])


# ── Object-based vs ACT-based Inferences ─────────────────────────────────────
# Inferences about an object (e.g., liquor → drunk) are stored WITH the object,
# not with the ACT.  ACT inferences are universal; object inferences are specific.

OBJECT_INFERENCES: dict[str, list[str]] = {
    "liquor":    ["actor may become drunk"],
    "candy":     ["actor may get bad teeth"],
    "medicine":  ["actor may feel better"],
    "poison":    ["actor becomes sick"],   # overrides general INGEST nourishment inference
}


# ── Instrument Chains ─────────────────────────────────────────────────────────
# Complex verbs are decomposed into a main ACT with an enabling instrument
# Conceptualization.  "John flew to New York" decomposes: John PTRANS'd himself
# to NY, using a plane (PROPEL'd by engine, etc.).

def make_fly_event(actor: PP, destination: Location) -> Conceptualization:
    """
    "John flew to New York" — PTRANS with an inferred instrument sub-chain.
    The instrument Conceptualization represents the means (plane + propulsion).
    """
    plane = PP(name="plane", animate=False)
    propel_plane = Conceptualization(
        act=PrimitiveACT.PROPEL,
        obj=plane,
        direction=destination,
    )
    return Conceptualization(
        actor=actor,
        act=PrimitiveACT.PTRANS,
        direction=destination,
        instrument=propel_plane,
    )


# ── MTRANS / MBUILD (mental ACTs) ─────────────────────────────────────────────
# Mental transfers and constructions; these underlie verbs like "tell", "see", "know".

def make_see_event(actor: PP, obj: PP) -> Conceptualization:
    """
    "John saw Mary" — ATTEND (sense organ toward stimulus) enables MTRANS
    (information into LTM — long-term memory in the paper).
    """
    attend = Conceptualization(
        actor=actor,
        act=PrimitiveACT.ATTEND,
        obj=obj,
    )
    return Conceptualization(
        actor=actor,
        act=PrimitiveACT.MTRANS,
        obj=obj,
        instrument=attend,
    )

def make_know_event(actor: PP, fact: Conceptualization) -> Conceptualization:
    """
    "Mary knows that Clinton is president" — MTRANS with the fact as object,
    destination = LTM (represented as a PP with name 'LTM').
    """
    ltm = PP(name="LTM", animate=False)   # paper: Long Term Memory
    return Conceptualization(
        actor=actor,
        act=PrimitiveACT.MTRANS,
        obj=PP(name=repr(fact)),   # fact as pseudo-PP; paper uses nested CD notation
        recipient=ltm,
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_canonical_give() -> None:
    # "John gave Mary a book" and "Mary received a book from John" produce
    # the same Conceptualization — the central claim of canonical representation.
    john  = PP(name="John",  animate=True)
    mary  = PP(name="Mary",  animate=True)
    book  = PP(name="book",  animate=False)

    give    = make_give_event(giver=john, recipient=mary, obj=book)
    receive = Conceptualization(
        actor=john,              # source of ATRANS is still John
        act=PrimitiveACT.ATRANS,
        obj=book,
        recipient=mary,
        tense=Tense.PAST,
    )
    # structural equality holds; surface verb is irrelevant
    assert give.act      == receive.act
    assert give.obj      == receive.obj
    assert give.recipient == receive.recipient

def test_example_ptrans_inferences() -> None:
    # "John went to New York" licenses four forward inferences.
    inferences = forward_inferences(PrimitiveACT.PTRANS)
    assert len(inferences) == 4
    # The first two have probability 1.0 — they are always true given the ACT.
    certain = [i for i in inferences if i.probability == 1.0]
    assert len(certain) == 2

def test_example_ingest_poison() -> None:
    # "John ate poison" — INGEST + object inference overrides the generic nourishment rule.
    poison_inferences = OBJECT_INFERENCES.get("poison", [])
    assert "actor becomes sick" in poison_inferences
    # General INGEST nourishment inference still stored on ACT; object inference takes precedence.
    act_inferences = forward_inferences(PrimitiveACT.INGEST)
    nourishment = [i for i in act_inferences if "nourished" in i.description]
    assert len(nourishment) == 1

def test_example_fly_instrument_chain() -> None:
    # "John flew to New York" — PTRANS with an instrument sub-Conceptualization.
    john = PP(name="John", animate=True)
    ny   = Location("New York")
    event = make_fly_event(actor=john, destination=ny)
    assert event.act == PrimitiveACT.PTRANS
    assert event.instrument is not None
    assert event.instrument.act == PrimitiveACT.PROPEL

def test_example_see_attend_mtrans() -> None:
    # "John saw Mary" decomposes into ATTEND (instrument) enabling MTRANS.
    john = PP(name="John", animate=True)
    mary = PP(name="Mary", animate=True)
    event = make_see_event(actor=john, obj=mary)
    assert event.act == PrimitiveACT.MTRANS
    assert event.instrument is not None
    assert event.instrument.act == PrimitiveACT.ATTEND

def test_example_but_not_test() -> None:
    # Illustrates the "but-not" test for distinguishing inferences from entailments.
    # "John went to New York, but he didn't get there." — sensible → PTRANS arrival is inference.
    # "John arrived in New York, but he didn't get there." — absurd → arrival is entailment.
    ptrans_inferences = forward_inferences(PrimitiveACT.PTRANS)
    # All listed as inferences (probability < 1 except certain consequences already implied by
    # the logical definition of PTRANS — in CD theory these are borderline but still listed).
    assert all(isinstance(i, Inference) for i in ptrans_inferences)

def test_example_state_scales() -> None:
    # States are scalar; "shocked" is a combination of SURPRISE(-6) and DISGUST(-5).
    assert HEALTH_SCALE["dead"]    == -10
    assert HEALTH_SCALE["perfect"] ==  10
    assert FEAR_SCALE["calm"]      ==   0
    assert CONSCIOUSNESS_SCALE["awake"] == 10
    # Compound emotions are sums / combinations of component scale values.
    shocked = FEAR_SCALE["scared"] + (-1)   # SURPRISE component (illustrative)
    assert shocked < 0  # negatively valenced

def test_example_object_vs_act_inference() -> None:
    # INGEST of "liquor" invokes object-stored inference, not ACT-stored inference.
    liquor_infs = OBJECT_INFERENCES.get("liquor", [])
    assert "actor may become drunk" in liquor_infs
    # This inference is NOT in the INGEST ACT inferences.
    act_infs = forward_inferences(PrimitiveACT.INGEST)
    assert not any("drunk" in i.description for i in act_infs)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: conceptual syntax diagrams — graphical arrow notation from paper; not easily modeled as typed Python without a graph library
# uncovered: AA (action aider) — modifications of ACT features (e.g., speed factor in PROPEL); minor slot omitted for brevity
# uncovered: backward inference chaining — structured search over cause hypotheses; would need a small inference engine to illustrate properly
# uncovered: ISA hierarchy / ontology — explicitly noted as missing from CD (a documented weakness); no structure to model
# uncovered: quantification — no method in CD; listed as weakness, no representation to demonstrate
# uncovered: higher-level script/frame integration — Schank later extended CD into scripts (MOPs, TOPs); that work belongs in separate concepts files
# uncovered: interlingual machine translation — CD's language-independence is argued, not algorithmically specified in this paper
