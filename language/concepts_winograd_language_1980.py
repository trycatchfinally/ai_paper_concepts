"""
Winograd (1980) — "What Does It Mean to Understand Language?"
Cognitive Science 4, 209–241.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Mapping, Optional

# ── §2  Basic AI model of language understanding ─────────────────────────────
# Figure 1: sentences → formal representation → deductive reasoning → action.
# The critical element distinguishing this from pre-AI work is explicit
# manipulation of formal structures (§2, "The Background").

class RepresentationStructure:
    """A formal structure corresponding to a fact about the world (§2)."""
    pass

@dataclass
class BasicAIModel:
    """Figure 1 pipeline — sentences in, representation out, reasoning applied."""
    # paper: "sentences in a natural language correspond to facts about the world"
    sentences:      list[str]                      = field(default_factory=list)
    # paper: "formal representation system" whose structures mirror world facts
    representation: list[RepresentationStructure]  = field(default_factory=list)

    def parse(self, sentence: str) -> RepresentationStructure:
        """Map sentence → representation structure (§2 assumption 2b)."""
        return RepresentationStructure()

    def reason(self) -> list[RepresentationStructure]:
        """Apply systematic formal operations — 'without introducing falsehoods' (§2)."""
        return list(self.representation)


# ── §2  SHRDLU's technical contributions ─────────────────────────────────────
# SHRDLU (Winograd, 1972) — blocks-world dialogue program, MIT 1968-1970.

class KnowledgeStyle(Enum):
    PROCEDURAL   = auto()   # paper: "procedural embedding of knowledge" (MicroPlanner)
    DECLARATIVE  = auto()   # paper: structures passed to a general deductive process

@dataclass
class LexicalItem:
    """Word whose meaning is a procedure, not a static lookup chunk (§2)."""
    surface_form: str
    # paper: "representation of lexical meaning based on procedures that operate
    #         in the building of representation structures" (§2)
    meaning_procedure: object = None   # callable in the actual system

@dataclass
class CognitiveContext:
    """Explicit context model required for resolving referring expressions (§2)."""
    # paper: "model of the text" — what has been said or acted on recently
    focus_list:     list[str] = field(default_factory=list)
    # paper: "model of the speaker/hearer" — hypothesized internal state (Figure 2)
    speaker_model:  dict[str, object] = field(default_factory=dict)

@dataclass
class SHRDLUModel:
    """Extended model adding text and speaker/hearer structures (Figure 2)."""
    basic:            BasicAIModel    = field(default_factory=BasicAIModel)
    context:          CognitiveContext = field(default_factory=CognitiveContext)
    knowledge_style:  KnowledgeStyle  = KnowledgeStyle.PROCEDURAL

    def resolve_reference(self, noun_phrase: str) -> Optional[str]:
        """Use focus_list to identify referent of e.g. 'the red block' (§2)."""
        # paper: "the most recently mentioned thing fitting the description was
        #         assumed to be the referent" — covers many cases but not all
        for candidate in reversed(self.context.focus_list):
            if noun_phrase.lower() in candidate.lower():
                return candidate
        return None

    def meaning_as_command(self, utterance: str) -> str:
        """Represent every utterance as a program command to do something (§2).

        paper: "A question was a command to generate an answer, and even a
        statement like 'I own the biggest red pyramid' was represented as a
        program for adding information to a data base."
        Winograd later critiques this as "clearly unworkable" in its naive form.
        """
        ...
        return f"EXECUTE({utterance})"


# ── §3  Shortcomings of SHRDLU / word definition problem ─────────────────────

@dataclass
class ChecklistDefinition:
    """Classical necessary-and-sufficient conditions for word applicability (§3)."""
    # paper: "a natural language categorization cannot be equated with a finite
    #         set of logical predicates" (§3, Word Definition)
    term:       str
    conditions: list[str]   # e.g. ["unmarried", "adult", "human", "male"] for "bachelor"

    def applies(self, entity: dict[str, object]) -> bool:
        """Returns True iff all conditions hold — the paper shows this is wrong."""
        return all(entity.get(c) for c in self.conditions)
        # counterexample: Pope satisfies conditions but "bachelor" is inapplicable (§3)

@dataclass
class ContextDependentMeaning:
    """Winograd's point: applicability of a word requires knowing the purpose (§3).

    paper: 'The question "Is X a bachelor?" cannot be answered without asking
    "Why do you want to know?"'
    """
    term:     str
    # paper: word meaning is open-ended; checklist approach breaks down for
    # almost every noun in "The administration's dishonesty provoked a crisis"
    purpose:  Optional[str] = None
    context:  Optional[str] = None


# ── §4  KRL — Knowledge Representation Language ───────────────────────────────
# Built jointly with Daniel Bobrow at Xerox PARC (§4, "The Formalism").
# Designed to support natural, resource-limited reasoning — not pure deduction.

class KRLPrinciple(Enum):
    RESOURCE_LIMITED_REASONING = auto()  # paper: §4 property 1 — finite processing budget
    LOGIC_MEMORY_SEPARATION    = auto()  # paper: §4 property 2 — logical ≠ memory form
    META_KNOWLEDGE             = auto()  # paper: §4 property 3 — partial self-description
    PROTOTYPE_MATCHING         = auto()  # paper: §4 property 4 — matching drives control

@dataclass
class KRLChunk:
    """A unit of stored knowledge with separable logical and memory dimensions (§4).

    paper: "Two pieces of information may be logically equivalent but differ
    in how easily they can be accessed or stored."
    """
    logical_content:  str
    # paper: memory "chunking" depends on history of entry, not just content
    memory_form:      str
    acquisition_history: list[str] = field(default_factory=list)

@dataclass
class Prototype:
    """KRL prototype — replaces classical definition for word meaning (§4).

    paper: "A word is associated with a 'prototype' in the representation
    formalism ... unlike a definition, this further description is not taken
    to be sufficient or necessary for determining the applicability."
    """
    label:           str
    descriptions:    list[str]   # typical features — not necessary conditions
    # paper: applicability is decided by resource-limited matching against
    # these descriptions; context determines which to examine

    def match(self, entity: Mapping[str, object], resource_budget: int) -> bool:
        """Resource-limited matching — examine only as many descriptions as budget allows.

        paper: "After a limited amount of processing, it makes a decision on the
        basis of what has been examined so far." (§4, Reasoning and Language)
        """
        examined = 0
        for desc in self.descriptions:
            if examined >= resource_budget:
                break   # jump to conclusion on partial evidence
            if not entity.get(desc):
                return False
            examined += 1
        return True

@dataclass
class KRLSystem:
    """A system of prototypes operating via resource-limited matching (§4)."""
    prototypes: dict[str, Prototype] = field(default_factory=dict)
    # paper: can be viewed simultaneously as a formal logical system AND as
    # carrying out informal reasoning — the paradox resolved by meta-description
    meta_chunks: list[KRLChunk]     = field(default_factory=list)

    def apply_prototype(self, label: str, entity: Mapping[str, object],
                        budget: int = 5) -> Optional[bool]:
        proto = self.prototypes.get(label)
        if proto is None:
            return None
        return proto.match(entity, budget)


# ── §5  Hermeneutic circle and pre-understanding ──────────────────────────────
# Drawing on Gadamer (1976) and Palmer (1969) (§5, "The Hermeneutic Connection").

@dataclass
class PreUnderstanding:
    """The background of schemas a system brings to any act of interpretation (§5).

    paper: "we begin with a system of understanding that provides a basis within
    which to generate an interpretation. This pre-understanding in turn arises
    and evolves through the acts of interpretation."
    """
    schemas: list[str]          # stored discourse and reasoning patterns

    def interpret(self, utterance: str) -> Optional[str]:
        """Attempt to fit utterance as an instance of a hypothesized schema (§5).

        paper: "Some feature of an utterance, together with the current context,
        can trigger a hypothesis that an instance of some particular schema is
        being conveyed."
        """
        for schema in self.schemas:
            if schema.lower() in utterance.lower():
                return schema   # paper: hypothesis confirmed — interpret in schema's frame
        return None             # no match; pre-understanding must evolve

@dataclass
class HermeneuticCircle:
    """The circular relationship between understanding and interpretation (§5).

    paper: "understanding is necessary for interpretation, which in turn creates
    understanding" — the schemas evolve through use.
    """
    pre_understanding: PreUnderstanding

    def update(self, new_schema: str) -> None:
        """Extend pre-understanding based on a new successful interpretation (§5)."""
        self.pre_understanding.schemas.append(new_schema)


# ── §5  Maturana's structure-determined system ────────────────────────────────
# Maturana (1977) — nervous system as closed, plastic, structure-determined (§5).

@dataclass
class StructureDeterminedSystem:
    """Model of Maturana's view of the nervous system (§5).

    paper: "its activity at any moment is fully determined by the structure (or
    state) at that moment" — 'structure-determined'.
    Plastic: structure can be changed by activity, so history matters.
    Closed: cannot be understood as a reflection of an external world it perceives.
    """
    state:   dict[str, object]    # current structure — fully determines behavior
    history: list[dict[str, object]] = field(default_factory=list)

    def perturb(self, perturbation: object) -> None:
        """Handle an utterance as a perturbation, not a description (§5).

        paper: "An utterance is a 'perturbation' to an active ongoing cognitive
        system that is trying to make sense of things."
        """
        self.history.append(dict(self.state))
        # paper: the focus shifts to changes in ongoing activity, not the
        # external structure that caused the perturbation
        ...

    def reification_error(self) -> str:
        """Maturana's error: step 3 of the domain-confusion pattern (§6).

        paper: "The organism is assumed to 'have' the representation, in order
        to be able to exhibit the regularities." — a confusion of phenomenic domains.
        """
        return ("Scientist observes pattern → devises formal schema → "
                "assumes organism 'has' the schema → looks for mechanism. "
                "The error is reifying the schema at step 3.")


# ── §7  Four phenomenic domains for language ─────────────────────────────────

class LanguageDomain(Enum):
    LINGUISTIC_STRUCTURE  = auto()   # paper: domain of traditional linguistics (§7)
    CORRESPONDENCE        = auto()   # paper: structures ↔ states of affairs in world (§7)
    COGNITIVE_PROCESSES   = auto()   # paper: cognitive structures of speaker/hearer (§7)
    HUMAN_ACTION          = auto()   # paper: Winograd's fourth domain — speech acts (§7)

@dataclass
class DomainChoice:
    """Choosing a domain determines which phenomena become visible (§7).

    paper: "For any choice, there are some phenomena that become more easily
    describable, and others that become more obscure."
    """
    domain: LanguageDomain
    # paper: each domain is a valid "paradigm" in Kuhn's sense — questions
    # asked and phenomena noticed depend on the framing domain


# ── §7  Speech acts and illocutionary force ───────────────────────────────────
# Drawing on Austin (1962) and Searle (1970, 1975) (§7).

class IllocutionaryPoint(Enum):
    """Searle's (1975) universal taxonomy of five basic illocutionary points (§8)."""
    ASSERTIVE    = auto()   # commit speaker to truth of proposition
    DIRECTIVE    = auto()   # attempt to get hearer to do something
    COMMISSIVE   = auto()   # commit speaker to future action (e.g. promise)
    EXPRESSIVE   = auto()   # express psychological state
    DECLARATIVE  = auto()   # bring about the state described

@dataclass
class SpeechAct:
    """An utterance understood as an act with consequences, not a description (§7).

    paper: "an utterance is a linguistic act that has consequences for the
    participants, leading to other immediate actions and to commitments for
    future action."
    """
    utterance:           str
    illocutionary_point: IllocutionaryPoint
    # paper: "propositional content" — what the act is about
    propositional_content: str = ""
    # paper: "felicity conditions" — what must hold for the act to be appropriate
    felicity_conditions: list[str] = field(default_factory=list)

    def is_felicitous(self, context: Mapping[str, object]) -> bool:
        """Check whether the speech act is appropriate given current context (§7).

        paper: "It is not relevant to ask whether the promise is 'true' or 'false,'
        but rather whether it is appropriate, or, to use Austin's term, 'felicitous.'"
        """
        return all(context.get(cond) for cond in self.felicity_conditions)

@dataclass
class Commitment:
    """What a statement-as-speech-act commits the speaker to (§7).

    paper: "In making a statement I am doing something like making a promise —
    committing myself to acting in appropriate ways in the future."
    """
    speaker:    str
    statement:  str
    # paper: on breakdown, speaker must provide grounding — an account of why
    # the statement should be accepted
    grounding_available: bool = True


# ── §8  Three types of grounding ──────────────────────────────────────────────
# A "calculus of language acts" needs a taxonomy of argumentation (§8).

class GroundingType(Enum):
    EXPERIENTIAL = auto()   # paper: "Go outside and look!" — instructions to concur (§8)
    FORMAL       = auto()   # paper: deductive rules taken for granted in a language game (§8)
    SOCIAL       = auto()   # paper: "pass the buck" — inherited authority of another speaker (§8)

@dataclass
class GroundingMove:
    """A response to a breakdown — justifying a statement via further speech acts (§8).

    paper: "When I make a statement, I am making a commitment to provide some
    kind of 'grounding' in case of a 'breakdown.'"
    """
    grounding_type: GroundingType
    justification:  str
    # paper: grounding is itself a speech act in a situational context;
    # demands for grounding can recurse (formal and social types especially)
    recursive:      bool = False


# ── §6  Objective / subjective dichotomy ─────────────────────────────────────

@dataclass
class ObjectivitySubjectivityDichotomy:
    """The tension Winograd identifies and attempts to dissolve (§6).

    paper objectivity: "an utterance has meaning by virtue of corresponding to
    a state of affairs."
    paper subjectivity: "an utterance has meaning by virtue of triggering
    processes within a hearer whose cognitive structure depends on prior history."

    The domain of human action dissolves the dichotomy by focusing on
    inter-subjective interaction patterns rather than either pole (§7).
    """
    objectivity_view:   str = ("meaning = correspondence to states of affairs; "
                               "language study = analyzing structure-to-world mapping")
    subjectivity_view:  str = ("meaning = triggering processes in a particular hearer; "
                               "language study = analyzing cognitive structures")
    action_view:        str = ("meaning = pattern of social actions and commitments; "
                               "language study = analyzing interaction and breakdown")


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_basic_ai_pipeline() -> None:
    # Illustrates Figure 1: sentence → formal structure → reasoning (§2)
    model = BasicAIModel(sentences=["The big red block is on the table."])
    _ = model.parse("The big red block is on the table.")
    _ = model.reason()

def test_example_shrdlu_reference_resolution() -> None:
    # Illustrates SHRDLU's use of focus list for pronoun/definite-NP resolution (§2)
    # Items are stored as they appear in the domain description (e.g. "red block 1")
    ctx = CognitiveContext(focus_list=["red block 1", "green pyramid 2"])
    shrdlu = SHRDLUModel(context=ctx)
    referent = shrdlu.resolve_reference("red block")
    assert referent == "red block 1"

def test_example_checklist_bachelor() -> None:
    # Illustrates why the classical checklist definition fails for "bachelor" (§3)
    defn = ChecklistDefinition(
        term="bachelor",
        conditions=["unmarried", "adult", "human", "male"],
    )
    pope: dict[str, object] = {"unmarried": True, "adult": True, "human": True, "male": True}
    # The Pope satisfies all conditions yet calling him a "bachelor" is inapplicable
    _ = defn.applies(pope)   # returns True — the paper's counter-example

def test_example_krl_prototype_matching() -> None:
    # Illustrates resource-limited prototype matching for word applicability (§4)
    bachelor_proto = Prototype(
        label="bachelor",
        descriptions=["unmarried", "adult", "male", "independent_lifestyle"],
    )
    entity = {"unmarried": True, "adult": True, "male": True}
    # With budget=2, only first two descriptions are checked before deciding
    result = bachelor_proto.match(entity, resource_budget=2)
    assert result is True

def test_example_krl_system_lookup() -> None:
    # Illustrates a KRL system applying prototypes with adjustable budgets (§4)
    system = KRLSystem()
    system.prototypes["bird"] = Prototype(
        label="bird",
        descriptions=["has_feathers", "lays_eggs", "can_fly", "has_beak"],
    )
    penguin: dict[str, object] = {"has_feathers": True, "lays_eggs": True, "can_fly": False}
    # With budget=2 penguin looks like a bird; with budget=3 it doesn't
    shallow = system.apply_prototype("bird", penguin, budget=2)
    deep    = system.apply_prototype("bird", penguin, budget=3)
    assert shallow is True
    assert deep    is False

def test_example_hermeneutic_circle_update() -> None:
    # Illustrates how pre-understanding evolves through interpretation (§5)
    pre = PreUnderstanding(schemas=["greeting", "question", "command"])
    circle = HermeneuticCircle(pre_understanding=pre)
    # A new discourse pattern encountered during an interpretation is added
    circle.update("offer-negotiation-acceptance")
    assert "offer-negotiation-acceptance" in circle.pre_understanding.schemas

def test_example_maturana_perturbation() -> None:
    # Illustrates the structure-determined system responding to utterance (§5)
    sys = StructureDeterminedSystem(state={"activation": 0.3})
    sys.perturb("There's an animal in the bushes.")
    assert len(sys.history) == 1   # previous state recorded; current state may change

def test_example_speech_act_promise() -> None:
    # Illustrates a commissive speech act and its felicity conditions (§7)
    promise = SpeechAct(
        utterance="I'll be there.",
        illocutionary_point=IllocutionaryPoint.COMMISSIVE,
        propositional_content="speaker attends tomorrow's meeting",
        felicity_conditions=["meeting_is_scheduled", "speaker_is_able"],
    )
    ctx = {"meeting_is_scheduled": True, "speaker_is_able": True}
    assert promise.is_felicitous(ctx) is True

def test_example_four_domains() -> None:
    # Illustrates the shift from domain 2 (correspondence) to domain 4 (action) (§7)
    domains = [
        DomainChoice(LanguageDomain.LINGUISTIC_STRUCTURE),
        DomainChoice(LanguageDomain.CORRESPONDENCE),
        DomainChoice(LanguageDomain.COGNITIVE_PROCESSES),
        DomainChoice(LanguageDomain.HUMAN_ACTION),  # Winograd's proposed fourth
    ]
    assert domains[-1].domain == LanguageDomain.HUMAN_ACTION

def test_example_grounding_types() -> None:
    # Illustrates the three grounding strategies for defending a statement (§8)
    moves = [
        GroundingMove(GroundingType.EXPERIENTIAL, "Go outside and look at the snow."),
        GroundingMove(GroundingType.FORMAL,       "All Swedes are blonde; Sven is Swedish.",
                      recursive=True),
        GroundingMove(GroundingType.SOCIAL,       "The textbook says water is H2O.",
                      recursive=True),
    ]
    assert len(moves) == 3

def test_example_meaning_as_command_critique() -> None:
    # Illustrates SHRDLU's naive meaning-as-command view and its limits (§3)
    shrdlu = SHRDLUModel()
    # Sentence 1 in §3: "Tom has never failed a student in Linguistics 265."
    # The command representation cannot capture the pragmatic implication
    # that Tom has taught the course — the "bad faith" inference.
    cmd = shrdlu.meaning_as_command("Tom has never failed a student.")
    assert cmd.startswith("EXECUTE(")   # naive encoding; ignores implicature

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: MicroPlanner formalism — implementation detail of SHRDLU's planner; code doesn't add insight beyond the procedural/declarative distinction already modeled
# uncovered: Montague Grammar formalization — formal analog of function application for word meaning; proof-theoretic structure not illuminated by Python code
# uncovered: Searle-vanDerVeken illocutionary logic — formal taxonomy extensions; mathematical structure is the contribution, not an algorithm
# uncovered: Ethnomethodology / Garfinkel's background analysis — sociological method; no algorithmic content to model
# uncovered: legal reasoning analogy (§8) — illustrative argument by Winograd, not a formal system
# uncovered: nonmonotonic logic connection (§3 footnote) — referenced but not developed in this paper; see Winograd (1980) in Artificial Intelligence journal
# uncovered: "offer-negotiation-acceptance" composite speech act syntax — mentioned as future work; no formal structure given in the paper
