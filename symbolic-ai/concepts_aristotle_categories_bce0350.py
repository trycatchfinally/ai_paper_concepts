"""
Aristotle (350 BCE) — "Categories" (trans. E. M. Edghill)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the text.

The Categories is the first text of the Organon. It establishes the basic vocabulary
of predication that underwrites all of Aristotle's later logic and metaphysics.
Sections (chapters) are cited as e.g. §1, §5.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ── Linguistic preliminaries (§1) ─────────────────────────────────────────────

class NamingRelation(Enum):
    SYNONYMOUS  = auto()   # §1: same name, same definition — e.g. both a man and an ox are "animals"
    HOMONYMOUS  = auto()   # §1: same name, different definition — e.g. a real man and a painted man
    PARONYMOUS  = auto()   # §1: derived name — e.g. "grammatical" from "grammar", "brave" from "bravery"


@dataclass
class Term:
    name:        str
    definition:  str            # paper: "account of the essence" (logos tēs ousias)
    relation_to: Optional["Term"] = None
    naming:      Optional[NamingRelation] = None


def naming_relation(a: Term, b: Term) -> NamingRelation:
    # §1: Synonymous if name and definition match; homonymous if name matches but definition differs
    if a.name == b.name and a.definition == b.definition:
        return NamingRelation.SYNONYMOUS
    if a.name == b.name and a.definition != b.definition:
        return NamingRelation.HOMONYMOUS
    # Paronymy check requires inspecting derivational morphology — stubbed here
    return NamingRelation.PARONYMOUS


# ── Simple vs. complex expressions (§2) ───────────────────────────────────────

class ExpressionKind(Enum):
    SIMPLE   = auto()   # §2: no combination — e.g. "man", "runs"
    COMBINED = auto()   # §2: combination — e.g. "man runs"; admits truth/falsehood


# ── The two ontological distinctions (§2) ─────────────────────────────────────
# Aristotle crosses two binary cuts to produce four ontological kinds:
#   said-of a subject  (predicated universally)
#   present-in a subject  (inheres as an attribute, not predicable as essence)

@dataclass
class Entity:
    name:       str
    said_of:    bool   # §2: "said of" a subject — universal predicates (secondary substances, species, genera)
    present_in: bool   # §2: "present in" a subject — attributes that cannot exist independently
    # Neither said_of nor present_in  → primary substance (individual, e.g. "this man")
    # said_of but not present_in      → secondary substance (species/genus, e.g. "man", "animal")
    # present_in but not said_of      → individual quality (e.g. this particular white)
    # both                            → universal attribute (e.g. knowledge-in-general)


PRIMARY_SUBSTANCE   = Entity("Socrates",  said_of=False, present_in=False)  # §5: most properly substance
SECONDARY_SUBSTANCE = Entity("man",       said_of=True,  present_in=False)  # §5: secondary substance
INDIVIDUAL_QUALITY  = Entity("this-white",said_of=False, present_in=True)   # §2: individual attribute
UNIVERSAL_QUALITY   = Entity("knowledge", said_of=True,  present_in=True)   # §2: universal attribute


# ── The ten categories (§4, §§5–9) ───────────────────────────────────────────
# Each category is a highest genus; predicates that fall under different categories
# cannot form a genuine definitional chain across category boundaries.

class Category(Enum):
    SUBSTANCE  = "substance"    # §5: ousia — primary and secondary; answers "what is it?"
    QUANTITY   = "quantity"     # §6: posotēs — discrete (number, speech) vs. continuous (line, time, place)
    QUALITY    = "quality"      # §8: poiotēs — four species: habit/disposition, capacity, affective quality, shape
    RELATION   = "relation"     # §7: pros ti — defined relative to something else (double, half, greater)
    PLACE      = "place"        # §4: pou — where? (in the Lyceum, in the market)
    TIME       = "time"         # §4: pote — when? (yesterday, last year)
    POSITION   = "position"     # §4: keisthai — is lying, is sitting
    STATE      = "state"        # §4: echein — has shoes on, has armour on
    ACTION     = "action"       # §4: poiein — cuts, burns
    PASSION    = "passion"      # §4: paschein — is cut, is burned


@dataclass
class Predicate:
    expression: str
    category:   Category   # every simple predicate belongs to exactly one category (§4)


# ── Substance (§5) ────────────────────────────────────────────────────────────

@dataclass
class Substance:
    """Primary substance: individual; secondary substance: species or genus."""
    name:      str
    is_primary: bool        # §5: primary = individual; secondary = species/genus
    species:   Optional["Substance"] = None   # §5: species is more properly substance than genus
    genus:     Optional["Substance"] = None

    def said_of_subject(self, subject: "Substance") -> bool:
        # §5: whatever is said of the species is also said of the individual
        # i.e. secondary substance predicates cascade down to primary substances
        return not self.is_primary and subject.is_primary


# §5: Key properties of substance
# 1. No contrary (nothing is contrary to "this man")
# 2. Does not admit of more and less (Socrates is not "more a substance" than Callias)
# 3. Admits of contraries through time — the same individual can be pale then dark


# ── Quantity (§6) ─────────────────────────────────────────────────────────────

class QuantityKind(Enum):
    DISCRETE   = auto()   # §6: number, speech — parts share no common boundary
    CONTINUOUS = auto()   # §6: line, surface, body, time, place — parts join at a common limit


@dataclass
class Quantity:
    kind:     QuantityKind
    has_position: bool    # §6: parts of a line have position relative to each other; number parts do not

    # §6: No quantity has a contrary (there is no contrary to "two cubits long")
    # §6: Quantities do not admit of more and less (3 is not "more 3" than 2 is "2")
    # §6: Equal/unequal is the distinctive characteristic of quantity


# ── Relation (§7) ─────────────────────────────────────────────────────────────

@dataclass
class Relative:
    """§7: A relative is what it is in relation to something else (pros ti)."""
    name:           str
    correlative:    str    # §7: the correlative must be correctly stated — "wing of a bird" not "wing of an animal"
    # §7: relatives are simultaneous by nature (if there is a double there is a half)
    # §7: revised definition: those things are relatives for which being is the same as being-related-to


# ── Quality (§8) ──────────────────────────────────────────────────────────────

class QualitySpecies(Enum):
    HABIT_DISPOSITION  = auto()  # §8: hexis/diathesis — habit (stable) vs. disposition (transient)
    CAPACITY           = auto()  # §8: natural ability or inability — boxer, runner
    AFFECTIVE_QUALITY  = auto()  # §8: sweetness, bitterness, pallor — named from the affection they produce
    SHAPE_FORM         = auto()  # §8: straight, curved, triangular


@dataclass
class Quality:
    name:    str
    species: QualitySpecies
    # §8: qualities admit of more and less (more or less white, more or less just)
    # §8: one quality can be contrary to another (justice vs. injustice)
    # §8: paronymous naming — the qualified thing is named from its quality (grammatical from grammar)


# ── Opposites (§10–11) ────────────────────────────────────────────────────────

class OppositionKind(Enum):
    CORRELATIVE   = auto()   # §10: double and half — defined relative to each other
    CONTRARY      = auto()   # §10: good and evil — farthest apart within a genus; may have intermediates
    PRIVATION_POSSESSION = auto()  # §10: sight and blindness — privation of a natural possession
    AFFIRMATION_NEGATION = auto()  # §10: "Socrates is sick" / "Socrates is not sick"


@dataclass
class Opposition:
    kind:      OppositionKind
    first:     str
    second:    str
    # §11: contraries may or may not have intermediates (good/evil has none; white/black has grey)
    has_intermediate: Optional[bool] = None   # None when kind is not CONTRARY


# ── Priority (§12) ────────────────────────────────────────────────────────────

class PrioritySense(Enum):
    TEMPORAL   = auto()   # §12: prior in time — older is prior
    IMPLICATION = auto()  # §12: prior in being — man exists implies animal exists, but not vice versa
    ORDER       = auto()  # §12: prior by position — first in a series
    EXCELLENCE  = auto()  # §12: prior in worth — the more honourable
    CAUSAL      = auto()  # §12: prior as cause — the fact causes the true statement, not vice versa


# ── Simultaneity (§13) ────────────────────────────────────────────────────────

class SimultaneityKind(Enum):
    TEMPORAL   = auto()   # §13: come into being at the same time
    CORRELATIVE = auto()  # §13: relatives are simultaneous by nature — double implies half


# ── Motion / Change (§14) ─────────────────────────────────────────────────────

class MotionKind(Enum):
    GENERATION   = auto()   # §14: coming to be
    DESTRUCTION  = auto()   # §14: passing away
    INCREASE     = auto()   # §14: growth
    DIMINUTION   = auto()   # §14: wasting away
    ALTERATION   = auto()   # §14: change in quality
    CHANGE_PLACE = auto()   # §14: locomotion


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_naming_relations() -> None:
    # Illustrates §1: synonymy vs. homonymy — the opening cut before ontology begins
    real_man   = Term("animal", "rational mortal creature")
    ox         = Term("animal", "rational mortal creature")
    painted    = Term("animal", "painted image of a creature")
    assert naming_relation(real_man, ox)     == NamingRelation.SYNONYMOUS
    assert naming_relation(real_man, painted) == NamingRelation.HOMONYMOUS


def test_example_four_ontological_kinds() -> None:
    # §2: the two binary cuts produce the four kinds; primary substance is the ground-floor individual
    socrates  = Entity("Socrates",   said_of=False, present_in=False)
    man       = Entity("man",        said_of=True,  present_in=False)
    this_white= Entity("this-white", said_of=False, present_in=True)
    assert not socrates.said_of and not socrates.present_in     # primary substance
    assert man.said_of and not man.present_in                   # secondary substance
    assert not this_white.said_of and this_white.present_in     # individual quality


def test_example_ten_categories() -> None:
    # §4: each predicate belongs to exactly one category
    predicates = [
        Predicate("man",      Category.SUBSTANCE),
        Predicate("four-foot",Category.QUANTITY),
        Predicate("white",    Category.QUALITY),
        Predicate("double",   Category.RELATION),
        Predicate("in Lyceum",Category.PLACE),
        Predicate("yesterday",Category.TIME),
        Predicate("lying",    Category.POSITION),
        Predicate("shod",     Category.STATE),
        Predicate("cuts",     Category.ACTION),
        Predicate("is cut",   Category.PASSION),
    ]
    assert len({p.category for p in predicates}) == 10


def test_example_secondary_substance_predicates_cascade() -> None:
    # §5: what is said of the species is also said of the individual
    man    = Substance("man",     is_primary=False)
    animal = Substance("animal",  is_primary=False)
    socrates = Substance("Socrates", is_primary=True)
    assert man.said_of_subject(socrates)      # "man" said of Socrates
    assert animal.said_of_subject(socrates)   # "animal" said of Socrates


def test_example_quantity_kinds() -> None:
    # §6: discrete vs continuous; position distinguishes line parts from number parts
    number = Quantity(kind=QuantityKind.DISCRETE,   has_position=False)
    line   = Quantity(kind=QuantityKind.CONTINUOUS, has_position=True)
    assert number.kind == QuantityKind.DISCRETE
    assert line.has_position


def test_example_opposition_kinds() -> None:
    # §10–11: four species of opposition
    oppositions = [
        Opposition(OppositionKind.CORRELATIVE,          "double",  "half",      has_intermediate=None),
        Opposition(OppositionKind.CONTRARY,             "good",    "evil",      has_intermediate=False),
        Opposition(OppositionKind.CONTRARY,             "white",   "black",     has_intermediate=True),
        Opposition(OppositionKind.PRIVATION_POSSESSION, "sight",   "blindness", has_intermediate=None),
        Opposition(OppositionKind.AFFIRMATION_NEGATION, "is sick", "not sick",  has_intermediate=None),
    ]
    contraries = [o for o in oppositions if o.kind == OppositionKind.CONTRARY]
    assert len(contraries) == 2
    assert any(c.has_intermediate for c in contraries)   # white/black has grey


def test_example_priority_senses() -> None:
    # §12: causal priority is Aristotle's own addition — the fact is prior to the true statement about it
    causal = PrioritySense.CAUSAL
    assert causal != PrioritySense.TEMPORAL


def test_example_quality_paronymy() -> None:
    # §8: the qualified thing takes its name derivatively from the quality (paronymy)
    quality = Quality("grammar", QualitySpecies.HABIT_DISPOSITION)
    derived = Term("grammatical", "possessing grammar", relation_to=Term(quality.name, "systematic knowledge"))
    assert derived.name.startswith("grammati")   # paronymous: "grammatical" from "grammar"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Having (hexis, §15) — final chapter on having as a ninth/tenth category; short and adds little structure
# uncovered: formal proof that categories are exactly ten — Aristotle does not prove exhaustiveness; neither can code
# uncovered: secondary literature on authenticity disputes (chapters 1–9 vs. Post-predicamenta) — not in the text itself
# uncovered: Porphyry's Isagoge introduction to categories — separate text, not part of this artifact
# uncovered: Greek Bekker numbering (1a1 etc.) — text-critical apparatus; not modelled here
