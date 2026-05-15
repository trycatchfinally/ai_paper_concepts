"""
John R. Searle (1980) — "Minds, Brains, and Programs"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Sequence

# ── Strong vs Weak AI Distinction ─────────────────────────────────────────────

class AIStrength(Enum):
    WEAK   = "weak"    # paper: computer is a tool for studying mind; no genuine cognition
    STRONG = "strong"  # paper: appropriately programmed computer literally has cognitive states

@dataclass
class AIPosition:
    """Searle's taxonomy of AI claims (opening section)."""
    strength: AIStrength
    claim: str
    searle_response: str

WEAK_AI  = AIPosition(
    AIStrength.WEAK,
    "the computer is a powerful tool for formulating and testing hypotheses about mind",
    "no objection from Searle — this paper argues only against strong AI",
)
STRONG_AI = AIPosition(
    AIStrength.STRONG,
    "an appropriately programmed computer literally has cognitive states; "
    "the program is itself the explanation of human cognition",
    "Searle's target: programs do not produce genuine intentionality",
)

# ── Intentionality and Syntax/Semantics Gap ───────────────────────────────────

@dataclass
class IntentionalityThesis:
    """
    Searle's two propositions (abstract) that together entail his conclusion.
    Proposition 1: Brain processes are causally sufficient for intentionality.
    Proposition 2: Instantiating a program is never sufficient for intentionality.
    Together they yield: the brain cannot produce intentionality *by* running a program.
    """
    proposition_1: str = (
        "intentionality in humans (and animals) is a product of causal features of the brain"
    )
    proposition_2: str = (
        "instantiating a computer program is never by itself a sufficient condition "
        "of intentionality"
    )

    def conclusion_3(self) -> str:
        """Logical consequence: (strict) how the brain produces intentionality ≠ running a program."""
        return (
            "The explanation of how the brain produces intentionality cannot be "
            "that it does it by instantiating a computer program  (follows from 1 and 2)"
        )

    def conclusion_4(self) -> str:
        """Any mechanism capable of producing intentionality must have causal powers = brain."""
        return "Any mechanism capable of producing intentionality must have causal powers equal to those of the brain"

    def conclusion_5(self) -> str:
        """Strong AI (program-only approach) cannot succeed in creating genuine intentionality."""
        return (
            "Any attempt to create intentionality artificially could not succeed "
            "just by designing programs; it would have to duplicate causal powers of the brain"
        )

# ── The Chinese Room ──────────────────────────────────────────────────────────

Symbol = str   # an uninterpreted formal token (paper: 'Chinese squiggles')

@dataclass
class ChineseRoomSimulation:
    """
    Searle's Gedankenexperiment (§ Chinese room section):
    A person in a room processes Chinese symbols using English-language rules.
    From outside the room the outputs are indistinguishable from a native speaker.
    The person inside understands nothing of Chinese.

    - script: first batch of Chinese symbols (paper: 'a script')
    - story:  second batch ('a story')
    - questions: third batch ('questions')
    - rulebook: English-language correlations between batches ('the program')
    """
    script: list[Symbol]
    story: list[Symbol]
    questions: list[Symbol]
    rulebook: Callable[[list[Symbol], list[Symbol], list[Symbol]], list[Symbol]]
    operator_understands_chinese: bool = False   # always False by construction

    def respond(self) -> list[Symbol]:
        """Produce answers by formal symbol manipulation — no understanding involved."""
        return self.rulebook(self.script, self.story, self.questions)

    @property
    def passes_turing_test(self) -> bool:
        """Outputs are indistinguishable from a native speaker (from outside)."""
        return True   # stipulated in the thought experiment

    @property
    def has_intentionality(self) -> bool:
        """Searle's claim: formal manipulation ≠ genuine understanding."""
        return False  # the person inside understands nothing of Chinese

# ── Objections and Replies ────────────────────────────────────────────────────

@dataclass
class Objection:
    """
    Searle considers four main objections to the Chinese Room (§ Replies section).
    Each has a geographic nickname from the AI community who raised it.
    """
    name: str
    statement: str
    searle_reply: str

OBJECTIONS: Sequence[Objection] = [
    Objection(
        "systems reply (Berkeley)",
        "The individual doesn't understand Chinese, but the whole system (person + rules + data) does.",
        "Internalise the entire system: have the person memorise the rulebook and all data. "
        "They still walk outside, still understand nothing. The system reply changes nothing.",
    ),
    Objection(
        "robot reply (Yale)",
        "If the program were connected to sensory/motor inputs (a robot body) it would understand.",
        "Causal connection to the world via transducers doesn't add intentionality — "
        "the symbol manipulations inside would still be purely formal.",
    ),
    Objection(
        "brain simulator reply (Berkeley/MIT)",
        "Simulate the actual neuron-by-neuron firing patterns of a Chinese speaker's brain.",
        "A program simulating neuron firing is still a formal symbol manipulation. "
        "Simulation of a fire is not itself hot; simulation of intentionality is not intentionality.",
    ),
    Objection(
        "other minds reply (Yale)",
        "We can't verify other humans have intentionality either; why hold AI to a higher standard?",
        "We have strong behavioural and physiological evidence for other human minds. "
        "We have no evidence that programs have the relevant causal substrate.",
    ),
]

# ── Syntax/Semantics Distinction ──────────────────────────────────────────────

@dataclass
class SyntaxSemanticsPair:
    """
    Searle's core structural point: programs are defined over syntax (formal shapes);
    minds have semantics (meanings / intentionality). Syntax alone is never sufficient
    for semantics — this is the fundamental gap.
    """
    syntax: str   # formal, shape-based manipulation rules
    semantics: str # the meaning relationship to a world

    @property
    def syntax_sufficient_for_semantics(self) -> bool:
        """Searle's answer: always False."""
        return False

FORMAL_SYMBOL_MANIPULATION = SyntaxSemanticsPair(
    syntax="rules over formally-specified elements (shape-based)",
    semantics="intentional content, reference, truth conditions",
)

# ── Causal Powers Argument ─────────────────────────────────────────────────────

@dataclass
class CausalPowersArgument:
    """
    Conclusion 4 of the abstract: whatever mechanism produces intentionality
    must have 'causal powers equal to those of the brain'. Brains have special
    biological causal powers; programs are substrate-independent formal objects.
    """
    brain_has_causal_powers: bool = True
    program_has_same_causal_powers: bool = False
    machines_could_have_causal_powers: bool = True   # only if physically equivalent to brains
    note: str = (
        "'Could a machine think?' — yes, but only a very special kind of machine: "
        "brains and machines with internal causal powers equivalent to brains"
    )

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_chinese_room_passes_turing_test_but_lacks_intentionality() -> None:
    def dummy_rulebook(
        script: list[Symbol],
        story: list[Symbol],
        questions: list[Symbol],
    ) -> list[Symbol]:
        return ["答案"]   # formal output; meaning unknown to the operator

    room = ChineseRoomSimulation(
        script=["的", "是"],
        story=["男人", "吃", "饭"],
        questions=["他", "吃", "了", "吗"],
        rulebook=dummy_rulebook,
    )
    assert room.passes_turing_test
    assert not room.has_intentionality
    assert not room.operator_understands_chinese

def test_example_intentionality_thesis_conclusions() -> None:
    thesis = IntentionalityThesis()
    c3 = thesis.conclusion_3()
    assert "instantiating" in c3 or "program" in c3

def test_example_syntax_never_sufficient() -> None:
    pair = FORMAL_SYMBOL_MANIPULATION
    assert not pair.syntax_sufficient_for_semantics

def test_example_all_objections_have_replies() -> None:
    for obj in OBJECTIONS:
        assert len(obj.searle_reply) > 0

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Schank's story-understanding programs (STUDENT, SHRDLU, ELIZA) as motivating
#            examples — the paper surveys them as evidence for strong AI; code would
#            not illuminate Searle's philosophical argument
# uncovered: 26 peer commentaries published alongside the paper in BBS — those are
#            other authors' positions, outside Searle's own text
# uncovered: full debate about degrees of understanding — Searle explicitly sets aside
#            gradations; modelling them would misrepresent his argument
# uncovered: mathematical proofs of syntax/semantics non-identity — Searle treats this
#            as an intuitive argument, not a formal derivation
