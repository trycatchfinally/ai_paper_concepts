"""
Sap et al. (2018) — "ATOMIC: An Atlas of Machine Commonsense for If-Then Reasoning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Literal

# ── Relation taxonomy ─────────────────────────────────────────────────────────

# paper §"If-Then Relation Types": nine dimensions grouped into three high-level types
RelationDimension = Literal[
    # If-Event-Then-Mental-State (causes / effects on mind)
    "xIntent",   # PersonX's inferred intention before the event
    "xReact",    # PersonX's likely emotional reaction after the event
    "oReact",    # Others' likely emotional reaction after the event
    # If-Event-Then-Event (causal event chains)
    "xNeed",     # precondition: what PersonX needs to do before the event
    "xWant",     # voluntary post-effect: what PersonX wants to do next
    "xEffect",   # involuntary post-effect on PersonX
    "oWant",     # voluntary post-effect on others
    "oEffect",   # involuntary post-effect on others
    # If-Event-Then-Persona (stative / characterization)
    "xAttr",     # attribute describing PersonX as perceived from the event
]

# paper §"An Alternative Hierarchy": orthogonal classification by causal direction
CausalCategory = Literal["causes", "effects", "stative"]

# paper §"An Alternative Hierarchy": who the relation focuses on
AgentFocus = Literal["agent", "theme"]  # agent = PersonX; theme = PersonY / others


# ── Knowledge triple ───────────────────────────────────────────────────────────

@dataclass
class AtomicTriple:
    """One (event, relation, inference) triple in the ATOMIC knowledge graph.

    paper §Data: "Triples represent distinct <event, relation, event>"
    """
    event:     str              # base event phrase, e.g. "PersonX pays PersonY a compliment"
    relation:  RelationDimension
    inference: str              # crowdsourced free-text annotation, e.g. "to be nice"

    # Variables: PersonX is the agent; PersonY/Z are implied participants (§"Compiling Base Events")
    # Blank placeholders ("___") stand in for omitted arguments


# ── Base event ────────────────────────────────────────────────────────────────

@dataclass
class BaseEvent:
    """A seed event phrase used to anchor crowdsourcing.

    paper §"Compiling Base Events": extracted from stories, books, Google Ngrams, Wiktionary idioms
    """
    text:         str        # e.g. "PersonX buys PersonY coffee"
    participants: list[str]  # e.g. ["PersonX", "PersonY"] — resolved via coreference annotation


# ── Knowledge graph ───────────────────────────────────────────────────────────

@dataclass
class AtomicGraph:
    """The full ATOMIC atlas: 877K triples over 309K nodes sourced from 24K base events.

    paper §"ATOMIC Statistics" (Table 2): 877,108 triples total
    """
    triples:     list[AtomicTriple]
    base_events: list[BaseEvent]

    def triples_for(self, event: str) -> list[AtomicTriple]:
        """Return all triples sharing the given base event phrase."""
        return [t for t in self.triples if t.event == event]

    def nodes_for_relation(self, rel: RelationDimension) -> list[str]:
        """Return unique inference nodes for one relation dimension."""
        return list({t.inference for t in self.triples if t.relation == rel})


# ── Annotation quality ────────────────────────────────────────────────────────

@dataclass
class AnnotationTask:
    """MTurk crowdsourcing setup for gathering free-text if-then annotations.

    paper §"Crowdsourcing Framework": four task variants covering four dimension groups
    """
    dimensions:      list[RelationDimension]  # dimensions collected in this task
    workers_per_hit: int = 3                  # up to 3 workers per event/dimension
    answers_per_worker: int = 4               # up to 4 plausible annotations each

    # Relevance gate: for xIntent, xNeed, oReact, oEffect, oWant — workers first
    # confirm the dimension applies to the event before providing annotations (§Data)


# ── Encoder-decoder inference model ───────────────────────────────────────────

@dataclass
class InferenceModel:
    """Seq2seq model that generates inferences conditioned on (event, relation).

    paper §Methods: "conditional sequence generation problem: given event e and
    dimension c, model generates target t = f_θ(e, c)"
    """
    encoder_type: str = "biGRU"           # bidirectional GRU over GloVe+ELMo embeddings
    embed_dim:    int = 300               # GloVe static embedding size (§Encoder)
    elmo_dim:     int = 1024              # ELMo contextual embedding size (§Encoder)
    multitask:    bool = True             # shared encoder, dimension-specific decoders

    # paper names two multitask variants:
    #   9enc9dec (paper: singleencdec) — one encoder shared across all nine dimensions
    #   1enc9dec (paper: fullencdec)   — nine separate encoders, one per dimension


MultitaskVariant = Literal[
    "9enc9dec",   # paper: \singleencdec — shared encoder, 9 decoders (best overall)
    "1enc9dec",   # paper: \fullencdec   — 9 encoder-decoder pairs
    "Event2InvOlun",   # multitask grouping: voluntary vs involuntary events
    "Event2PersonXY",  # multitask grouping: agent vs theme focus
    "Event2PrePost",   # multitask grouping: pre-conditions vs post-conditions
]


# ── Training objective ────────────────────────────────────────────────────────

@dataclass
class GenerationSetup:
    """Conditional generation training and evaluation configuration.

    paper §Methods: generation conditioned on event phrase + dimension token
    """
    beam_size:    int = 10    # top-k beam search for generation (§Metrics)
    metric:       str = "BLEU-2"  # automatic evaluation; paper notes BLEU brittleness
    human_eval:   bool = True     # crowdsourced validity judgement; avg 86.2% valid


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_triple_taxonomy() -> None:
    # illustrate the nine relation dimensions using the paper's running example (Table 1)
    event = "PersonX pays PersonY a compliment"
    triples = [
        AtomicTriple(event, "xIntent",  "to be nice"),
        AtomicTriple(event, "xReact",   "feel good"),
        AtomicTriple(event, "oReact",   "feel flattered"),
        AtomicTriple(event, "xWant",    "to chat with PersonY"),
        AtomicTriple(event, "oEffect",  "smile"),
        AtomicTriple(event, "oWant",    "compliment PersonX back"),
        AtomicTriple(event, "xAttr",    "caring"),
        AtomicTriple(event, "xAttr",    "flattering"),
    ]
    assert all(t.event == event for t in triples)
    assert {t.relation for t in triples} <= set(RelationDimension.__args__)  # type: ignore[attr-defined]


def test_example_base_event_coreference() -> None:
    # "PersonX breaks PersonX's arm" vs "PersonX breaks PersonY's arm" have different implications
    # — coreference resolution task determines participant assignment (§"Compiling Base Events")
    e1 = BaseEvent("PersonX breaks PersonX's arm", participants=["PersonX"])
    e2 = BaseEvent("PersonX breaks PersonY's arm", participants=["PersonX", "PersonY"])
    assert e1.participants != e2.participants


def test_example_graph_query() -> None:
    # build a tiny graph and query inferences for a single event
    triples = [
        AtomicTriple("PersonX calls the police", "xIntent", "to report a crime"),
        AtomicTriple("PersonX calls the police", "oReact",  "worried"),
        AtomicTriple("PersonX calls the police", "xNeed",   "dial 911"),
        AtomicTriple("PersonX calls the police", "xAttr",   "lawful"),
    ]
    graph = AtomicGraph(triples=triples, base_events=[])
    results = graph.triples_for("PersonX calls the police")
    assert len(results) == 4


def test_example_multitask_hierarchy() -> None:
    # paper §"An Alternative Hierarchy": relations cluster under causes/effects/stative
    # with further agent/theme branching
    hierarchical_grouping: dict[tuple[CausalCategory, AgentFocus | None], list[RelationDimension]] = {
        ("causes",   "agent"):  ["xIntent", "xNeed"],
        ("effects",  "agent"):  ["xWant",   "xEffect", "xReact", "xAttr"],
        ("effects",  "theme"):  ["oWant",   "oEffect", "oReact"],
        ("stative",  None):     ["xAttr"],   # xAttr appears under both effects and stative
    }
    assert "xIntent" in hierarchical_grouping[("causes", "agent")]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GloVe + ELMo embedding concatenation — standard embedding arithmetic, not the paper's idea
# uncovered: bidirectional GRU encoding details — implementation detail, not ATOMIC's contribution
# uncovered: BLEU-2 score tables — evaluation numbers, no code insight
# uncovered: human evaluation agreement scoring — crowdsourcing methodology, not modelable in code
# uncovered: blank-argument frequency thresholds — data-collection parameter, not a concept
