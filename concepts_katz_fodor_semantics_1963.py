"""
Katz & Fodor (1963) — "The Structure of a Semantic Theory"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple, Sequence

# ── The Projection Problem ────────────────────────────────────────────────
# §2: A fluent speaker can produce and understand indefinitely many novel
# sentences from a finite experience. Any adequate description must capture
# the rules that "project" from the finite encountered set to the infinite language.

@dataclass
class ProjectionProblem:
    """
    paper: "rules which project the finite set of sentences [the speaker] has
    fortuitously encountered to the infinite set of sentences of the language" (§2).
    """
    encountered:  set[str]    # finite set seen so far
    language_size: str = "infinite"  # the target set — unbounded


# ── Compositional Semantics ───────────────────────────────────────────────
# §2: Because sentences are infinite in number but built from a finite vocabulary,
# understanding must be compositional — meanings of parts determine meaning of whole.

@dataclass
class CompositionRule:
    """A rule that derives the meaning of a complex expression from its parts."""
    constructor:  str          # e.g. "NP + VP"
    left_meaning: str
    right_meaning: str

    def compose(self) -> str:
        """Stub: combine left and right meanings into a phrase meaning."""
        return f"[{self.left_meaning} + {self.right_meaning}]"


# ── Linguistic Description = Grammar + Semantics ──────────────────────────
# §3: Katz & Fodor's formula: "synchronic linguistic description minus grammar
# equals semantics." Grammar handles phonology, morphology, syntax.
# Semantics handles everything else needed to understand sentences.

@dataclass
class LinguisticDescription:
    grammar:   "Grammar"     # handles syntactic structure
    semantics: "SemanticTheory"  # handles meaning interpretation


@dataclass
class Grammar:
    """paper: generates structural descriptions of sentences (§3)."""
    rules: list[str] = field(default_factory=list)

    def structural_description(self, sentence: str) -> str:
        """Return the syntactic parse — does NOT determine meaning."""
        return f"SD({sentence})"


# ── Semantic Marker and Distinguisher ─────────────────────────────────────
# §4 (implied by the theory's goals): Katz & Fodor introduce semantic markers
# as the vocabulary of the theory. Markers capture systematic semantic properties;
# distinguishers capture idiosyncratic meaning residue.

class SemanticMarker(NamedTuple):
    label:    str   # e.g. "(Human)", "(Animate)", "(Physical Object)"
    polarity: bool  # True = present, False = absent


@dataclass
class LexicalEntry:
    """
    paper: a word's entry associates its syntactic category with an ordered
    list of readings, each reading consisting of semantic markers + a distinguisher.
    """
    word:           str
    syntactic_cat:  str           # e.g. "N", "V", "Adj"
    readings:       list["Reading"] = field(default_factory=list)


@dataclass
class Reading:
    """
    paper: one sense of a lexical item.
    Consists of semantic markers (shared, systematic) + a distinguisher (idiosyncratic).
    """
    markers:       list[SemanticMarker] = field(default_factory=list)
    distinguisher: str = ""   # paper: the residue of meaning not captured by markers


# ── Semantic Anomaly Detection ────────────────────────────────────────────
# §3: A speaker can detect that "The paint is silent" is anomalous, but
# grammar assigns it the same structural description as "The paint is wet."
# The semantic theory must mark the former as anomalous.

def is_semantically_anomalous(
    subject_reading: Reading,
    predicate_reading: Reading,
) -> bool:
    """
    Stub: check whether combining subject and predicate markers yields an anomaly.
    paper: markers must be compatible — a predicate requiring (Animate) applied to
    an (Inanimate) subject produces anomaly (§3 example: "The paint is silent").
    """
    subject_markers  = {m.label for m in subject_reading.markers}
    predicate_needs  = {m.label for m in predicate_reading.markers if m.polarity}
    # anomaly if predicate requires a feature the subject lacks
    return bool(predicate_needs - subject_markers)


# ── Semantic Ambiguity and Disambiguation ────────────────────────────────
# §3: "The bill is large" has two readings (invoice vs. beak).
# "The bill is large but need not be paid" disambiguates to invoice-reading only.

@dataclass
class SentenceInterpretation:
    sentence:  str
    readings:  list[Reading]  # all live readings before disambiguation

    def n_readings(self) -> int:
        return len(self.readings)


def disambiguate(
    interpretation: SentenceInterpretation,
    context_constraint: SemanticMarker,
) -> SentenceInterpretation:
    """
    paper: "a speaker can disambiguate parts of a sentence in terms of other parts"
    (§3). Eliminates readings that conflict with the constraint.
    """
    survivors = [
        r for r in interpretation.readings
        if context_constraint in r.markers
    ]
    return SentenceInterpretation(
        sentence=interpretation.sentence,
        readings=survivors,
    )


# ── Paraphrase Detection ──────────────────────────────────────────────────
# §3: Speakers can identify paraphrases even when the grammar assigns different
# structural descriptions. Semantic theory must account for this.

def are_paraphrases(a: SentenceInterpretation, b: SentenceInterpretation) -> bool:
    """
    Stub: two sentences are paraphrases if their reading sets overlap semantically.
    paper: "The dog bit the man" and "The man was bitten by the dog" (§3).
    """
    # real implementation: check set equality of amalgamated readings
    return bool(set(r.distinguisher for r in a.readings) &
                set(r.distinguisher for r in b.readings))


# ── Semantic Theory ───────────────────────────────────────────────────────
# The full semantic theory = a dictionary (lexical entries with readings) +
# projection rules that combine readings compositionally.

@dataclass
class SemanticTheory:
    """
    paper: metatheory characterising the FORM of a semantic theory (§1).
    Answers: domain, descriptive/explanatory goals, mechanisms, constraints.
    """
    dictionary:       dict[str, LexicalEntry] = field(default_factory=dict)
    projection_rules: list[CompositionRule]   = field(default_factory=list)

    def interpret(self, sentence: str) -> SentenceInterpretation:
        """Stub: return all readings for a sentence."""
        return SentenceInterpretation(sentence=sentence, readings=[])


# ── Setting-Independence Condition ────────────────────────────────────────
# §3: The key methodological constraint — semantic abilities studied must be
# exercisable WITHOUT reference to contextual setting or social situation.
# This distinguishes the proper domain of semantics from pragmatics.

@dataclass
class SettingIndependenceCondition:
    """
    paper: "IF SPEAKERS POSSESS AN ABILITY THAT ENABLES THEM TO APPREHEND
    THE STRUCTURE OF ANY SENTENCE IN THE INFINITE SET OF SENTENCES OF A
    LANGUAGE WITHOUT REFERENCE TO INFORMATION ABOUT SETTINGS AND WITHOUT
    SIGNIFICANT VARIATION FROM SPEAKER TO SPEAKER, THEN THAT ABILITY IS
    PROPERLY THE SUBJECT MATTER OF A SYNCHRONIC THEORY IN LINGUISTICS." (§3)
    """
    ability_name:          str
    requires_setting_info: bool   # must be False to fall within semantics
    varies_by_speaker:     bool   # must be False to fall within semantics

    def is_in_semantic_domain(self) -> bool:
        return not self.requires_setting_info and not self.varies_by_speaker


# ── Examples ──────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number
# of illustrated examples per paper can be counted and audited.

def test_example_ambiguity_detection() -> None:
    # "the bill is large" — two readings
    invoice_reading = Reading(
        markers=[SemanticMarker("Count", True), SemanticMarker("Document", True)],
        distinguisher="order_to_pay",
    )
    beak_reading = Reading(
        markers=[SemanticMarker("Animate", True), SemanticMarker("BodyPart", True)],
        distinguisher="bird_beak",
    )
    s = SentenceInterpretation(sentence="The bill is large", readings=[invoice_reading, beak_reading])
    assert s.n_readings() == 2


def test_example_disambiguation() -> None:
    # "but need not be paid" forces invoice reading
    invoice_reading = Reading(
        markers=[SemanticMarker("Document", True)],
        distinguisher="order_to_pay",
    )
    beak_reading = Reading(
        markers=[SemanticMarker("BodyPart", True)],
        distinguisher="bird_beak",
    )
    s = SentenceInterpretation(sentence="The bill is large but need not be paid",
                               readings=[invoice_reading, beak_reading])
    doc_constraint = SemanticMarker("Document", True)
    result = disambiguate(s, doc_constraint)
    assert result.n_readings() == 1
    assert result.readings[0].distinguisher == "order_to_pay"


def test_example_anomaly() -> None:
    # "The paint is silent" — predicate requires Animate, subject lacks it
    paint = Reading(markers=[SemanticMarker("Inanimate", True)], distinguisher="wet_material")
    silent_pred = Reading(markers=[SemanticMarker("Animate", True)], distinguisher="produces_no_sound")
    assert is_semantically_anomalous(paint, silent_pred)


def test_example_setting_independence() -> None:
    ability = SettingIndependenceCondition(
        ability_name="detect_ambiguity",
        requires_setting_info=False,
        varies_by_speaker=False,
    )
    assert ability.is_in_semantic_domain()


# ── Uncovered ─────────────────────────────────────────────────────────────
# uncovered: full projection rule algebra — rules for combining readings over
#   an entire parse tree; the paper only sketches their form
# uncovered: upper bound on semantic theory domain (non-linguistic context,
#   pragmatics, speaker intentions) — methodological argument, not a model
# uncovered: formal notation for structural descriptions — Chomsky's
#   transformational grammar machinery; not this paper's contribution
# uncovered: empirical constraints on the metatheory (§1) —
#   philosophical discussion of adequacy criteria; no algorithm
