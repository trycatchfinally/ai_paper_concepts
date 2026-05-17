"""
Levesque (2012) — "The Winograd Schema Challenge"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Literal

# ── Core schema structure ──────────────────────────────────────────────────────

AnswerIndex = Literal[0, 1]  # 0 = first party, 1 = second party (paper: Answer 0 / Answer 1)

@dataclass
class WinogradSchema:
    """
    A Winograd Schema (WS): a pair of questions differing in one word, with
    opposite correct answers. Four required features (paper §"The Winograd
    Schema Challenge"):
      1. Two parties mentioned by noun phrases.
      2. A pronoun referentially ambiguous between the two parties.
      3. Question asks which party the pronoun refers to.
      4. A special/alternate word pair that flips the correct answer.
    """
    sentence_template: str      # sentence with <WORD> placeholder for special/alternate
    question_template: str      # question with <WORD> placeholder
    party0: str                 # first party mentioned; correct answer when special word used
    party1: str                 # second party mentioned; correct answer when alternate word used
    special: str                # special word → Answer 0 is correct
    alternate: str              # alternate word → Answer 1 is correct

    def sentence(self, use_alternate: bool = False) -> str:
        word = self.alternate if use_alternate else self.special
        return self.sentence_template.replace("<WORD>", word)

    def question(self, use_alternate: bool = False) -> str:
        word = self.alternate if use_alternate else self.special
        return self.question_template.replace("<WORD>", word)

    def correct_answer(self, use_alternate: bool = False) -> str:
        return self.party1 if use_alternate else self.party0

    def correct_index(self, use_alternate: bool = False) -> AnswerIndex:
        return 1 if use_alternate else 0  # paper: Answer 0 ↔ special, Answer 1 ↔ alternate


# ── Standard library of schemas ───────────────────────────────────────────────

TROPHY_SUITCASE = WinogradSchema(
    sentence_template="The trophy would not fit in the brown suitcase because it was too <WORD>.",
    question_template="What was too <WORD>?",
    party0="the trophy",
    party1="the suitcase",
    special="big",
    alternate="small",
)

JOAN_SUSAN = WinogradSchema(
    sentence_template="Joan made sure to thank Susan for all the help she had <WORD>.",
    question_template="Who had <WORD> the help?",
    party0="Joan",
    party1="Susan",
    special="given",
    alternate="received",
)

TOWN_COUNCILLORS = WinogradSchema(
    # paper: original Winograd (1972) example; requires background social knowledge
    sentence_template="The town councillors refused to give the angry demonstrators a permit because they <WORD> violence.",
    question_template="Who <WORD> violence?",
    party0="the town councillors",
    party1="the angry demonstrators",
    special="feared",
    alternate="advocated",
)

STEEL_STYROFOAM = WinogradSchema(
    # paper: "intermediate" difficulty — requires knowing styrofoam is light
    sentence_template="The large ball crashed right through the table because it was made of <WORD>.",
    question_template="What was made of <WORD>?",
    party0="the ball",
    party1="the table",
    special="steel",
    alternate="styrofoam",
)


# ── Pitfall classification ─────────────────────────────────────────────────────

PitfallKind = Literal["selectional_restriction", "strong_association", "ambiguous_alternate", "ok"]

@dataclass
class PitfallAnalysis:
    """
    Quality check for candidate WS questions (paper §"What is obvious?").
    A valid WS must avoid both pitfalls.
    """
    schema: WinogradSchema
    pitfall: PitfallKind  # paper: "Pitfall 1" = selectional_restriction or strong_association
    note: str             # human explanation of why the schema passes/fails


PREGNANT_PILLS_PITFALL = PitfallAnalysis(
    schema=WinogradSchema(
        sentence_template="The women stopped taking the pills because they were <WORD>.",
        question_template="Which individuals were <WORD>?",
        party0="the women",
        party1="the pills",
        special="pregnant",
        alternate="carcinogenic",
    ),
    pitfall="selectional_restriction",
    # paper §Pitfall1: "pregnant" can only apply to women, "carcinogenic" only to pills;
    # anaphora resolved by selectional restrictions alone, not world-knowledge reasoning
    note="Special/alternate words select for only one party; no sentence-level reasoning required.",
)

RACECAR_PITFALL = PitfallAnalysis(
    schema=WinogradSchema(
        sentence_template="The racecar zoomed by the school bus because it was going so <WORD>.",
        question_template="What was going so <WORD>?",
        party0="the racecar",
        party1="the school bus",
        special="fast",
        alternate="slow",
    ),
    pitfall="strong_association",
    # paper §Pitfall1: statistical co-occurrence of "racecar" + "fast" biases the answer;
    # replacing racecar → delivery truck removes the association
    note="Strong lexical association between 'racecar' and 'fast' leaks the answer.",
)

FRANK_PLEASED_PITFALL = PitfallAnalysis(
    schema=WinogradSchema(
        sentence_template="Frank was pleased when Bill said that he was the winner of the competition.",
        question_template="Who was the winner?",
        party0="Frank",
        party1="Bill",
        special="pleased",
        alternate="jealous",
    ),
    pitfall="ambiguous_alternate",
    # paper §Pitfall2: "pleased" doesn't unambiguously flip the answer;
    # Frank could be pleased because Bill won (vicariously)
    note="Alternate word does not clearly force a flip; sentence remains ambiguous.",
)


# ── Difficulty levels ──────────────────────────────────────────────────────────

DifficultyLevel = Literal["child", "general_adult", "university"]

@dataclass
class StagedWS:
    """
    WS difficulty scales with background knowledge required, not surface form
    (paper §"Incremental Progress"). Unlike RTE, easier WS items still require
    world-knowledge reasoning; they just require less of it.
    """
    schema: WinogradSchema
    difficulty: DifficultyLevel
    knowledge_required: str  # what a subject needs to know to answer correctly


STAGED_EXAMPLES: list[StagedWS] = [
    StagedWS(
        schema=TROPHY_SUITCASE,
        difficulty="child",
        # paper: "the vocabulary would be restricted enough that even a child would be able to answer"
        knowledge_required="Objects have sizes; a big object won't fit in a smaller container.",
    ),
    StagedWS(
        schema=STEEL_STYROFOAM,
        difficulty="general_adult",
        knowledge_required="Styrofoam is light and brittle; steel is heavy and strong.",
    ),
    StagedWS(
        schema=TOWN_COUNCILLORS,
        difficulty="university",
        # paper: original Winograd example — requires social/political background knowledge
        knowledge_required="Groups that fear violence refuse permits; groups that advocate violence are denied them.",
    ),
]


# ── Test administration ────────────────────────────────────────────────────────

import random

@dataclass
class WSTestItem:
    schema: WinogradSchema
    use_alternate: bool   # randomly chosen at test time (paper §"A library in standard format")

    @property
    def prompt(self) -> str:
        return f"{self.schema.sentence(self.use_alternate)}\n{self.schema.question(self.use_alternate)}"

    @property
    def answer0(self) -> str:
        return self.schema.party0

    @property
    def answer1(self) -> str:
        return self.schema.party1

    @property
    def correct_index(self) -> AnswerIndex:
        return self.schema.correct_index(self.use_alternate)


@dataclass
class WSTest:
    """
    A randomly assembled WS test (paper §"A library in standard format").
    Administration and grading are fully automated; no expert judge required.
    """
    items: list[WSTestItem] = field(default_factory=list)

    @classmethod
    def build(cls, schemas: list[WinogradSchema], rng: random.Random | None = None) -> WSTest:
        r = rng or random.Random()
        items = [WSTestItem(s, use_alternate=r.choice([True, False])) for s in schemas]
        return cls(items=items)

    def score(self, responses: list[AnswerIndex]) -> float:
        """Fraction correct; >0.5 with N≥20 rules out guessing (paper §Incremental Progress)."""
        if not self.items:
            return 0.0
        correct = sum(r == item.correct_index for r, item in zip(responses, self.items))
        return correct / len(self.items)


# ── Turing Test comparison ─────────────────────────────────────────────────────

@dataclass
class TuringTestCritique:
    """
    Levesque's four criticisms of the Turing Test (paper §"The trouble with Turing").
    """
    issue: str
    detail: str

TURING_CRITIQUES: list[TuringTestCritique] = [
    TuringTestCritique(
        issue="deception_required",
        detail="Machine must assume a false identity to answer personal questions (height, parents).",
    ),
    TuringTestCritique(
        issue="evasion_possible",
        detail="Free conversation allows wordplay and deflection (cf. ELIZA, Loebner competition).",
    ),
    TuringTestCritique(
        issue="grading_unreliable",
        detail="Two interrogators viewing the same transcript may reach opposite verdicts.",
    ),
    TuringTestCritique(
        issue="no_incremental_progress",
        detail="Open-ended conversation offers no clear gradient for measuring partial success.",
    ),
]


@dataclass
class WSAdvantage:
    """
    Properties of the WS challenge that address the Turing Test critiques
    (paper §"The Winograd Schema Challenge", §Discussion).
    """
    property_name: str
    explanation: str

WS_ADVANTAGES: list[WSAdvantage] = [
    WSAdvantage("no_deception", "Subject answers binary questions; no false identity needed."),
    WSAdvantage("no_evasion", "Binary format prevents verbal smokescreens."),
    WSAdvantage("automated_grading", "Correct answer is unambiguous; no expert judge required."),
    WSAdvantage("google_proof",
                "Special/alternate word pair has similar corpus statistics; corpus lookup won't flip the answer."),
    WSAdvantage("incremental_progress",
                "Difficulty staged by background knowledge required; researchers can target sub-tasks."),
]


# ── ── Examples ────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_schema_word_swap() -> None:
    # Trophy/suitcase: special word → Answer 0, alternate word → Answer 1
    assert TROPHY_SUITCASE.correct_answer(use_alternate=False) == "the trophy"
    assert TROPHY_SUITCASE.correct_answer(use_alternate=True)  == "the suitcase"
    assert TROPHY_SUITCASE.correct_index(use_alternate=False) == 0
    assert TROPHY_SUITCASE.correct_index(use_alternate=True)  == 1


def test_example_town_councillors_requires_world_knowledge() -> None:
    # Demonstrates that statistical word properties cannot flip the answer
    item = WSTestItem(TOWN_COUNCILLORS, use_alternate=False)
    assert "feared" in item.prompt
    assert item.correct_index == 0   # "the town councillors" feared violence

    item_alt = WSTestItem(TOWN_COUNCILLORS, use_alternate=True)
    assert "advocated" in item_alt.prompt
    assert item_alt.correct_index == 1  # "the angry demonstrators" advocated violence


def test_example_pitfall1_selectional_restriction() -> None:
    # PREGNANT_PILLS_PITFALL: answer determinable without reading the sentence
    assert PREGNANT_PILLS_PITFALL.pitfall == "selectional_restriction"
    # "pregnant" co-occurs almost exclusively with women in any large corpus


def test_example_staged_difficulty() -> None:
    levels = [s.difficulty for s in STAGED_EXAMPLES]
    assert "child" in levels
    assert "university" in levels
    # All levels require world-knowledge reasoning; they differ only in how much


def test_example_automated_test_build() -> None:
    rng = random.Random(42)
    schemas = [TROPHY_SUITCASE, JOAN_SUSAN, TOWN_COUNCILLORS]
    test = WSTest.build(schemas, rng=rng)
    assert len(test.items) == 3
    # Perfect score
    perfect = [item.correct_index for item in test.items]
    assert test.score(perfect) == 1.0
    # Chance score (all Answer 0)
    all_zero: list[AnswerIndex] = [0, 0, 0]
    # Score depends on how many correct answers happen to be 0; between 0 and 1
    chance = test.score(all_zero)
    assert 0.0 <= chance <= 1.0


def test_example_turing_critiques_and_ws_responses() -> None:
    # Paper claims WS addresses all four Turing Test problems
    assert len(TURING_CRITIQUES) == 4
    assert any(a.property_name == "google_proof" for a in WS_ADVANTAGES)
    assert any(a.property_name == "no_deception" for a in WS_ADVANTAGES)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: RTE (Recognizing Textual Entailment) comparison — the paper contrasts WS
#   with the PASCAL RTE challenge; modelling the entailment predicate adds little beyond
#   a boolean wrapper and the comparison is best understood in prose.
# uncovered: CAPTCHA comparison — discussed as a foil (too narrow in scope); the
#   distorted-digit recognizer is not modelled because it's a negative example.
# uncovered: knowledge-based approach (McCarthy 1968 "advice taker") — cited as the
#   best known architecture for WS, but no implementation is attempted; code would
#   require a logic reasoner well outside the scope of this concepts file.
# uncovered: Searle Chinese Room / philosophical discussion — the paper rebuts Searle
#   (1980) but the argument is philosophical; code adds no insight here.
# uncovered: vocabulary pre-release for incremental progress — paper proposes publishing
#   all words before a test run; this is an administration detail, not a data structure.
