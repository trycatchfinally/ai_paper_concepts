"""
Winograd (1972/1980) — "Understanding Natural Language" / "What Does It Mean to Understand Language?"

The artifact is Winograd's 1980 Cognitive Science retrospective on SHRDLU and his evolving
views on what it means for a program (or person) to understand language. It covers four
major phases: the basic AI model of language understanding, SHRDLU's design, KRL's
knowledge representation formalism, and a final turn toward language as social action
(speech acts, hermeneutics, Maturana's biology of cognition).

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Mapping, Optional

# ── §2  Basic AI model of language understanding ───────────────────────────────

# The paper's Figure 1: sentences → representation structures → reasoning → action.
# All early AI NLU programs share these three core assumptions (§2, Fig. 1).
@dataclass
class BasicAILanguageModel:
    """Paper: Figure 1 — the implicit model shared by all early AI NLU programs."""
    # Assumption 1: sentences correspond to facts about the world
    sentence_to_fact: bool = True
    # Assumption 2a: every relevant fact has a representation structure
    complete_coverage: bool = True
    # Assumption 2b: a systematic mapping exists between sentences and representations
    systematic_mapping: bool = True
    # Assumption 2c: formal operations on representations constitute "reasoning"
    formal_reasoning: bool = True

    # Critical distinction from pre-AI programs: the explicit manipulation of
    # a formal representation — this is what gave AI programs their claim to "understand"
    # rather than "manipulate without understanding" (§2)
    explicit_representation: bool = True


# ── §2  SHRDLU ─────────────────────────────────────────────────────────────────

@dataclass
class BlocksWorldObject:
    """One object in SHRDLU's tabletop world (§2)."""
    name: str
    color: str
    shape: str          # "block", "pyramid", "box"
    x: float = 0.0     # paper: position used to compute "big" — sum X+Y+Z > 600
    y: float = 0.0
    z: float = 0.0

    def is_big(self) -> bool:
        # paper: "big" was defined as X+Y+Z > 600 display units — an acknowledged
        # stopgap; the paper flags this as a symptom of the word-definition problem (§3)
        return (self.x + self.y + self.z) > 600.0


@dataclass
class CognitiveContext:
    """Paper: Figure 2 — extended model adding model-of-text and model-of-speaker (§2)."""
    # model of the text: recently-mentioned objects, discourse history
    focus_list: list[str] = field(default_factory=list)   # paper: "focus list"
    # model of the speaker/hearer: hypothesized internal state of dialog partner
    speaker_beliefs: dict[str, bool] = field(default_factory=dict)
    # domain world facts
    world_facts: dict[str, object] = field(default_factory=dict)


def resolve_definite_np(
    description: str,
    ctx: CognitiveContext,
) -> Optional[str]:
    """
    Resolve a definite noun phrase like "the red block" using the focus list.
    Paper: "the most recently mentioned thing fitting the description" (§3).
    This heuristic covers many cases but fails for cases requiring world knowledge
    (the "opening the box" example — §3).
    """
    for obj in reversed(ctx.focus_list):
        if description in obj:   # stub: real match uses property lookup
            return obj
    return None


# ── §2  Procedural vs. declarative knowledge ───────────────────────────────────

# SHRDLU used MicroPlanner — Hewitt's Planner — for "procedural embedding of knowledge"
# Facts about the world were encoded as procedures, not as declarative structures
# to be queried by a general deductive engine. (§2)

class KnowledgeStyle(Enum):
    DECLARATIVE  = auto()   # classic logic: facts → general deducer
    PROCEDURAL   = auto()   # Planner/SHRDLU: facts embedded as runnable procedures

@dataclass
class ProcedureEmbeddedFact:
    """
    Paper: a fact encoded directly as a procedure in MicroPlanner (§2).
    The difference between declarative and procedural is a source of much
    subsequent AI debate (§2, footnote 4).
    """
    name: str
    # The fact is represented as a callable test/action rather than a stored predicate
    body: Callable[..., bool]


# ── §2  Meaning-as-command ──────────────────────────────────────────────────────

class SentenceType(Enum):
    STATEMENT  = auto()    # paper: command to add formula to data base
    QUESTION   = auto()    # paper: command to generate a sentence satisfying constraints
    COMMAND    = auto()    # paper: command to carry out physical action

@dataclass
class SHRDLUUtterance:
    """
    SHRDLU represented every sentence as a command (imperative form).
    Paper §3: "meaning-as-command" — the good part was treating utterances as
    triggering activity; the bad part was the analogy with programming languages.
    """
    text: str
    sentence_type: SentenceType
    # the procedural representation — a callable that acts on the world state
    procedure: Callable[..., None]


# ── §3  Shortcomings of the approach ───────────────────────────────────────────

@dataclass
class WordDefinitionProblem:
    """
    Paper §3: word definitions as procedures still could not capture context-dependence.
    The "bachelor" example: no checklist of any length stably determines applicability.
    Meaning of "big", "crisis", "dishonesty" all require knowing the speaker's purpose.
    """
    word: str
    # naive definition — what SHRDLU used
    naive_definition: str
    # the actual phenomenon: definition requires knowing why the question is asked
    requires_purpose: bool = True

    @staticmethod
    def bachelor_example() -> "WordDefinitionProblem":
        return WordDefinitionProblem(
            word="bachelor",
            naive_definition="unmarried adult human male",
            # Fails for: the Pope, monogamous homosexual couples, independent career women
            requires_purpose=True,
        )


class NaturalReasoningStyle(Enum):
    """
    Paper §3: most human reasoning is not deductive logic.
    Systems need to handle "default" / "jump to conclusion" reasoning,
    not just formal deduction. This motivates KRL.
    """
    DEDUCTIVE   = auto()   # classical logic — error-free but incomplete
    DEFAULT     = auto()   # paper: "natural reasoning" — conclusion from partial evidence
    ABDUCTIVE   = auto()   # best-explanation inference (related, not named)


# ── §4  KRL — Knowledge Representation Language ────────────────────────────────

@dataclass
class KRLDesignPrinciple:
    """
    Paper §4: four design principles for KRL (Winograd & Bobrow, Xerox PARC).
    KRL was a "calculus" of natural reasoning, not a solution to NLU per se.
    """
    name: str
    description: str

# The four KRL principles (§4):
KRL_PRINCIPLES: list[KRLDesignPrinciple] = [
    KRLDesignPrinciple(
        name="resource_limited_processing",
        # paper: "a finite quantity of processing resources"; ability to conclude
        # from partial evidence is a feature, not a bug
        description="Reasoning is bounded; conclusions are drawn from what has been processed so far",
    ),
    KRLDesignPrinciple(
        name="separation_of_logical_and_memory_form",
        # paper: two logically-equivalent representations can differ in how easily
        # they are accessed or stored — memory chunking is separable from content
        description="Logical content and memory chunking are independent dimensions",
    ),
    KRLDesignPrinciple(
        name="meta_knowledge_integration",
        # paper: formal structures can represent other structures of the same form
        # (self-description), enabling algorithms for resource-limited processing
        description="System can partially self-describe, enabling meta-level reasoning",
    ),
    KRLDesignPrinciple(
        name="matching_based_control",
        # paper: choice of what to do at each step is driven by matching stored
        # "prototypes" against current inputs — not a fixed deductive proof tree
        description="Control flow is driven by prototype matching, not fixed inference rules",
    ),
]


@dataclass
class KRLPrototype:
    """
    Paper §4: a KRL word definition is a "prototype" — not necessary/sufficient
    conditions but a set of typical features checked in a context-dependent, resource-limited way.
    Contrasts with classical: definition = necessary + sufficient conditions, no circularity.
    """
    word: str
    # further descriptions — typical but not required; checked partially depending on context
    typical_features: list[str] = field(default_factory=list)
    # which features matter depends on current purpose and background
    context_weight: dict[str, float] = field(default_factory=dict)

    def applies(self, obj: Mapping[str, object], purpose: str, budget: int) -> bool:
        """
        Resource-limited applicability check (§4).
        Examine only `budget` features; choose which based on `purpose`.
        Paper: "after a limited amount of processing, makes a decision based on what
        has been examined so far."
        """
        examined = 0
        for feature in self.typical_features:
            if examined >= budget:
                break
            # stub: actual matching would use the KRL pattern engine
            if feature not in obj:
                return False
            examined += 1
        return True


# ── §5  The Hermeneutic Connection ─────────────────────────────────────────────

@dataclass
class MaturanaClosedSystem:
    """
    Paper §5: Maturana's biology of cognition — the nervous system as a
    closed, plastic, structure-determined system.
    """
    # "structure-determined": activity at any moment fully determined by current structure
    structure_determined: bool = True
    # "plastic": structure changes through activity — state is product of entire history
    history_dependent: bool = True
    # "closed": system acts only according to its own structure;
    # perception is not a mapping of external world but a perturbation of structure
    closed: bool = True


@dataclass
class HermeneuticCircle:
    """
    Paper §5: hermeneutics — interpretation requires pre-understanding, which
    is itself the product of prior interpretations. KRL's stored schemas are
    a system's "pre-understanding." (Gadamer 1976; Palmer 1969)
    """
    # pre-understanding: stored schemas that bias how new input is interpreted
    schemas: list[str] = field(default_factory=list)

    def interpret(self, utterance: str) -> str:
        """
        Interpretation loop (§5):
        1. a feature of the utterance triggers a schema hypothesis
        2. remaining utterance is tested as an instance of that schema
        3. the schema biases what is noticed — hermeneutic circle
        """
        # stub — real process is circular and history-dependent
        return f"interpreted via {self.schemas}"


# ── §6-§7  Four phenomenic domains for language ────────────────────────────────

class LanguageDomain(Enum):
    """
    Paper §7: four distinct phenomenic domains for studying language (after Maturana).
    Each domain makes certain phenomena tractable and others obscure.
    """
    LINGUISTIC_STRUCTURE    = auto()  # traditional linguistics: phoneme/word/phrase patterns
    CORRESPONDENCE_TO_WORLD = auto()  # semantics: truth-conditional correspondence
    COGNITIVE_PROCESS       = auto()  # cognitive science / AI: mental representations
    HUMAN_ACTION            = auto()  # speech act theory: language as social action


@dataclass
class ObjectivitySubjectivityDilemma:
    """
    Paper §6: the fork between objectivity and subjectivity in meaning (§6).
    Neither horn is satisfactory on its own.
    """
    # Objectivity: utterance has meaning by corresponding to a state of affairs
    objective_meaning: str = "utterance corresponds to fact"
    # Subjectivity: utterance has meaning by triggering processes in a particular hearer
    subjective_meaning: str = "utterance triggers hearer-specific cognitive process"
    # The paper argues for a third view: meaning in the domain of social interaction
    resolution: str = "meaning as social action and commitment (domain of interaction)"


# ── §7  Speech Acts and language as action ─────────────────────────────────────

class IllocutionaryPoint(Enum):
    """
    Searle (1975) taxonomy of illocutionary points — cited in §7.
    Winograd adopts this as the entry point to the fourth domain.
    """
    ASSERTIVE   = auto()   # commits speaker to truth of proposition
    DIRECTIVE   = auto()   # attempts to get hearer to do something
    COMMISSIVE  = auto()   # commits speaker to future action (e.g. promise)
    EXPRESSIVE  = auto()   # expresses psychological state
    DECLARATIVE = auto()   # brings about the state of affairs it describes


@dataclass
class SpeechAct:
    """
    Paper §7: an utterance is not a description or command but a social act
    that creates commitments for speaker and hearer.
    Key distinction: felicity conditions, not truth conditions.
    """
    utterance: str
    illocutionary_force: IllocutionaryPoint
    propositional_content: str          # what it is about
    # felicity conditions: the background assumptions required for the act to succeed
    felicity_conditions: list[str] = field(default_factory=list)

    def is_felicitous(self, background: dict[str, bool]) -> bool:
        """
        Paper §7: a speech act is evaluated for felicity, not truth.
        "It is not relevant to ask whether the promise is 'true' or 'false'."
        """
        return all(background.get(cond, False) for cond in self.felicity_conditions)


@dataclass
class Commitment:
    """
    Paper §7: statements as speech acts initiating commitment.
    Making a statement is like making a promise — it creates accountability
    for grounding in case of breakdown.
    """
    speaker: str
    content: str
    # If challenged, speaker must provide grounding
    grounding_type: "GroundingType"

class GroundingType(Enum):
    """
    Paper §8: three basic kinds of grounding for statements (§8).
    """
    EXPERIENTIAL = auto()   # instructions leading observer to same conclusion ("Go look!")
    FORMAL       = auto()   # deductive argument from shared axioms
    SOCIAL       = auto()   # appeal to authority / shared testimony ("someone told us")


# ── §8  Illocutionary logic and breakdown ──────────────────────────────────────

@dataclass
class BreakdownEvent:
    """
    Paper §8: reasoning is triggered by breakdown — when something assumed
    obvious fails. Connects to Heidegger (1962): "logic of breaking down."
    The analog in KRL: resource-limited reasoning stops when budget is exhausted
    or when a contradiction surfaces.
    """
    description: str
    # prior background assumption that failed
    failed_assumption: str
    # the dialog that unfolds to elucidate the background
    elucidation_dialog: list[str] = field(default_factory=list)


# ── §3  Conversational implicature examples ────────────────────────────────────

@dataclass
class ImplicatureExample:
    """
    Paper §3: natural language meaning depends on more than literal content.
    Three examples illustrating that "meaning-as-command" is insufficient.
    """
    utterance: str
    literal_content: str
    # what a hearer actually infers (Gricean implicature, not named but used)
    hearer_inference: str
    # why the inference is warranted even though not stated
    explanation: str


IMPLICATURE_EXAMPLES: list[ImplicatureExample] = [
    ImplicatureExample(
        utterance="Tom has never failed a student in Linguistics 265.",
        literal_content="Tom's failure rate in Ling 265 is zero.",
        hearer_inference="Tom has taught Linguistics 265.",
        explanation="Relevance maxim: why mention the course if it was never taught?",
    ),
    ImplicatureExample(
        utterance="I'm sorry I missed the meeting. My car had a flat tire.",
        literal_content="Two independent facts about the speaker.",
        hearer_inference="The flat tire caused the missed meeting.",
        explanation="Coherence assumption: connected discourse implies causal relevance.",
    ),
    ImplicatureExample(
        utterance="There's an animal over there in the bushes.",
        literal_content="Some animal is in the bushes.",
        hearer_inference="Speaker does not know (or cannot identify) the species.",
        explanation="Quantity maxim: use the most specific term you can justify.",
    ),
]


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_blocks_world_object() -> None:
    # illustrates SHRDLU's ad-hoc definition of "big" (§3)
    small = BlocksWorldObject("A", "red", "block", x=100, y=100, z=100)
    big   = BlocksWorldObject("B", "blue", "pyramid", x=300, y=200, z=200)
    assert not small.is_big()
    assert big.is_big()


def test_example_basic_ai_model() -> None:
    # illustrates the three assumptions underlying early AI NLU (§2, Fig. 1)
    model = BasicAILanguageModel()
    assert model.explicit_representation
    assert model.formal_reasoning


def test_example_definite_np_resolution() -> None:
    # illustrates SHRDLU's focus-list heuristic for pronoun/definite-NP resolution (§3)
    ctx = CognitiveContext(focus_list=["red block", "blue pyramid", "green block"])
    result = resolve_definite_np("green block", ctx)
    assert result == "green block"
    # fails for "the box" in "opening the box" — no prior mention, needs world knowledge
    missing = resolve_definite_np("box", ctx)
    assert missing is None


def test_example_bachelor_word_definition() -> None:
    # illustrates the word-definition problem — no finite checklist works (§3)
    b = WordDefinitionProblem.bachelor_example()
    assert b.requires_purpose
    assert b.naive_definition == "unmarried adult human male"


def test_example_krl_prototype_applicability() -> None:
    # illustrates resource-limited, context-dependent word applicability (§4)
    bachelor = KRLPrototype(
        word="bachelor",
        typical_features=["adult", "male", "unmarried", "not_pope", "not_in_committed_relationship"],
        context_weight={"dating_context": 1.0, "legal_context": 0.5},
    )
    obj = {"adult": True, "male": True, "unmarried": True}
    # with budget=3, only first 3 features are checked — passes
    assert bachelor.applies(obj, purpose="dating_context", budget=3)


def test_example_speech_act_promise() -> None:
    # illustrates that a promise is evaluated for felicity, not truth (§7)
    promise = SpeechAct(
        utterance="I'll be there.",
        illocutionary_force=IllocutionaryPoint.COMMISSIVE,
        propositional_content="speaker attends meeting",
        felicity_conditions=["meeting_held_as_scheduled", "speaker_has_capacity"],
    )
    background = {"meeting_held_as_scheduled": True, "speaker_has_capacity": True}
    assert promise.is_felicitous(background)
    # Katmandu scenario: meeting moved → felicity condition fails
    background["meeting_held_as_scheduled"] = False
    assert not promise.is_felicitous(background)


def test_example_grounding_types() -> None:
    # illustrates the three grounding types for statements-as-commitments (§8)
    stmt = Commitment(
        speaker="Winograd",
        content="Snow is white.",
        grounding_type=GroundingType.EXPERIENTIAL,  # "Go outside and look!"
    )
    assert stmt.grounding_type == GroundingType.EXPERIENTIAL


def test_example_four_domains() -> None:
    # illustrates Winograd's taxonomy of phenomenic domains (§7)
    domains = list(LanguageDomain)
    assert LanguageDomain.HUMAN_ACTION in domains       # the fourth, new domain
    assert LanguageDomain.COGNITIVE_PROCESS in domains  # the AI/cognitive science domain


def test_example_hermeneutic_circle() -> None:
    # illustrates how stored schemas bias interpretation (§5)
    h = HermeneuticCircle(schemas=["gift_scenario", "opening_schema"])
    result = h.interpret("He was opening the box.")
    assert "gift_scenario" in result or "opening_schema" in result


def test_example_implicature() -> None:
    # illustrates that natural language meaning exceeds literal content (§3)
    assert len(IMPLICATURE_EXAMPLES) == 3
    flat_tire = IMPLICATURE_EXAMPLES[1]
    assert "flat tire" in flat_tire.utterance
    assert "causal" in flat_tire.explanation


def test_example_maturana_closed_system() -> None:
    # illustrates Maturana's view that perception is perturbation, not mapping (§5)
    ns = MaturanaClosedSystem()
    assert ns.closed
    assert ns.history_dependent


def test_example_objectivity_subjectivity_dilemma() -> None:
    # illustrates the dilemma Winograd navigates toward speech-act resolution (§6)
    d = ObjectivitySubjectivityDilemma()
    assert "social action" in d.resolution


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: MicroPlanner / Planner language implementation details — the paper
#   describes the effect but not the mechanics; implementing a Planner evaluator
#   adds no insight beyond the procedural/declarative distinction already shown
# uncovered: Searle-vanDerVeken illocutionary logic formalism — the paper cites
#   it as future work; the taxonomy enum captures the conceptual content
# uncovered: KRL matching algorithm internals — only a partial second implementation
#   existed; the paper explicitly says it cannot be evaluated in its current form
# uncovered: ethnomethodology (Garfinkel) — mentioned as parallel work on
#   unarticulated background; a code model adds no insight over the text description
# uncovered: Maturana's autopoiesis / full biology-of-cognition argument — the paper
#   uses it as philosophical motivation; the ClosedSystem dataclass captures what matters
# uncovered: the "boxes/blocks" referent-ambiguity examples (refrigerator door §3) —
#   these are linguistic puzzles whose point is already illustrated by the NP-resolution
#   example; a separate dataclass would be redundant
# uncovered: management and education applications (§8) — discursive; no formal
#   structure to model
