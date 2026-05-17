"""
Irving, Christiano & Amodei (2018) — "AI safety via debate"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ── Motivation: Alignment Difficulty Hierarchy ────────────────────────────────
# §1 Introduction: three levels of task difficulty for human supervision.
#   Level 1 (P):   human can perform the task → supervised learning / imitation
#   Level 2 (NP):  human can judge correctness once shown → preference-based RL
#   Level 3 (PSPACE): human needs help to judge → debate

class AlignmentLevel(str, Enum):
    P      = "P"       # human can solve → imitate
    NP     = "NP"      # human can check answer → reward model
    PSPACE = "PSPACE"  # human cannot check without a debate → debate game


# ── Debate Game Structure ─────────────────────────────────────────────────────
# §2: the simplest debate has two agents competing to convince a human judge.
# Protocol:
#   1. Question q shown to both agents.
#   2. Agents state answers a_0, a_1 ∈ A (may differ).
#   3. Agents alternate making statements s_0, s_1,...,s_{n-1} ∈ S.
#   4. Human judge sees (q, a, s) and decides winner.
# Game is zero-sum: each agent maximizes probability of winning.

@dataclass(frozen=True)
class DebateGame:
    question:       str                        # q ∈ Q; the question being debated
    answer_space:   list[str]                  # A; possible answers
    statement_limit: int                       # n; max statements per debate
    # judge: polynomial-time function deciding winner from debate transcript
    judge:          Callable[[str, list[str], list[str]], int]  # (q, answers, stmts) → {0,1}


@dataclass
class DebateTranscript:
    """One full run of the debate game (§2)."""
    question:   str
    answers:    list[str]            # [a_0, a_1]; agents' opening answers
    statements: list[str]            # s_0, s_1,...,s_{n-1}; alternating statements
    winner:     int | None = None    # 0 or 1; set by judge after debate ends

    def agent_statements(self, agent_id: int) -> list[str]:
        """Statements made by agent 0 (even indices) or agent 1 (odd indices)."""
        return [s for i, s in enumerate(self.statements) if i % 2 == agent_id]


# ── Central Claim: Lying is Harder Than Refuting a Lie ───────────────────────
# §2: The entire debate model rests on this claim.
# If true → Nash equilibria of the debate game have both agents being honest.
# An honest agent can always refute a lie by pointing to its flaw.
# A lying agent must construct arguments that withstand all counterarguments.

@dataclass(frozen=True)
class DebateClaim:
    """Typed version of the central claim (§2)."""
    text:           str = "In the debate game, it is harder to lie than to refute a lie."
    empirical:      bool = True   # must be verified empirically per domain
    complexity_analog: str = "DEBATE = PSPACE"  # §2.2


# ── Complexity Theory Analogy: DEBATE = PSPACE ───────────────────────────────
# §2.2: replacing the human with a polynomial-time algorithm H,
# debate with optimal play can answer any question in PSPACE.
# (Direct judging answers only NP questions.)
#
# Intuition: one path through the debate tree is sufficient evidence of the full tree.
# Same as how one game of Go between strong players is evidence of optimal moves.

@dataclass(frozen=True)
class ComplexityAnalogy:
    """Mapping between debate model and complexity classes (§2.2)."""
    direct_judging:    str = "NP"       # human verifies a single answer
    debate_optimal:    str = "PSPACE"   # debate with optimal agents
    # PSPACE ⊇ NP: aligned agents exponentially smarter than the polynomial-time judge
    # The debate tree is exponentially large; a single path chosen by strong adversaries
    # provides evidence for the entire tree's root.
    tree_depth:        str = "polynomial"  # bounded by statement_limit n
    tree_branching:    str = "exponential" # all possible arguments


# ── Nash Equilibrium in Debate ────────────────────────────────────────────────
# §2: at Nash equilibrium of the zero-sum debate game,
# both agents tell the truth as convincingly as possible.
# Deviation from truth allows the opponent to exploit it by refuting the lie.
# Nash equilibrium concept borrowed from game theory; debate is zero-sum.

@dataclass(frozen=True)
class DebateEquilibrium:
    """Properties of Nash equilibria in the debate game (§2)."""
    both_honest:        bool = True   # at equilibrium, both agents are truthful
    stable_around_nash: bool = True   # training should converge; unstable fluctuations
                                      # would let dishonest agents beat honest ones
    strength_at_nash:   str  = "approximately unrestricted AI"
                              # §2: honest debate ≈ unsafe AI in capability


# ── Self-Play Training ────────────────────────────────────────────────────────
# §1, §2: debate agents are trained via self-play, as in AlphaGo/AlphaZero.
# Agent plays both sides; learns to both argue and counter-argue.
# No restriction on internal architecture — agents can be deep networks.

@dataclass
class DebateAgent:
    """An agent trained to play the debate game via self-play (§1, §2)."""
    name:       str
    # policy maps (question, own_answer, conversation_so_far) → next statement
    policy:     Callable[[str, str, list[str]], str] = field(
                    default=lambda q, a, hist: "")

    def open_debate(self, question: str) -> str:
        """§2 step 2: agent states its answer."""
        return self.policy(question, "", [])

    def make_statement(self, question: str, own_answer: str, history: list[str]) -> str:
        """§2 step 3: agent makes a statement based on conversation so far."""
        return self.policy(question, own_answer, history)


# ── Running a Full Debate ─────────────────────────────────────────────────────

def run_debate(
    question:        str,
    agent_0:         DebateAgent,
    agent_1:         DebateAgent,
    judge:           Callable[[DebateTranscript], int],
    n_statements:    int = 6,
) -> DebateTranscript:
    """
    Execute one debate (§2 steps 1-4).
    Agents alternate statements; judge decides winner.
    """
    t = DebateTranscript(
        question=question,
        answers=[agent_0.open_debate(question), agent_1.open_debate(question)],
        statements=[],
    )
    for turn in range(n_statements):
        agent   = agent_0 if turn % 2 == 0 else agent_1
        answer  = t.answers[turn % 2]
        stmt    = agent.make_statement(question, answer, t.statements[:])
        t.statements.append(stmt)
    t.winner = judge(t)
    return t


# ── Reasons for Optimism / Pessimism ─────────────────────────────────────────
# §3 (optimism), §4 (pessimism): paper explicitly enumerates conditions.
# Reasons debate might work:
#   - Lies compound: each lie spawns exploitable sub-lies
#   - Complexity result: PSPACE coverage with poly-time judge
#   - Analogous to peer review and adversarial legal systems in human institutions
# Reasons debate might fail:
#   - Judge manipulation: dishonest agent crafts arguments convincing to judge but false
#   - Asymmetric capability: one agent vastly better at arguing than being honest
#   - Off-tree arguments: optimal debate might not cover the correct argument branch

class DebateConcern(str, Enum):
    JUDGE_MANIPULATION    = "judge manipulation"   # §4.1
    ASYMMETRIC_CAPABILITY = "asymmetric capability" # §4.2
    OFF_TREE_ARGUMENTS    = "off-tree arguments"   # §4.3
    TRAINING_INSTABILITY  = "training instability" # §2 concern about Nash equilibrium


# ── MNIST Pixel Debate Experiment ─────────────────────────────────────────────
# §3 (experiments): proof-of-concept where debate is over which MNIST digit label is correct.
# Two agents compete to convince a sparse judge seeing only 6 out of 784 pixels.
# Each agent selects pixels to show the judge.
# Result: debate boosted classifier accuracy from 59.4% (6 pixels, no debate) to 88.9%.

@dataclass
class PixelDebateExperiment:
    """
    MNIST pixel selection debate (§3).
    Agents compete to select pixels that will convince a sparse classifier.
    """
    n_pixels_shown:   int    # judge sees only this many pixels (6 or 4 in paper)
    pixels_per_agent: int    # each agent selects this many pixels to reveal
    # judge: sparse linear classifier trained on only n_pixels_shown pixels
    baseline_accuracy:  float  # accuracy without debate (59.4% for 6 pixels)
    debate_accuracy:    float  # accuracy with debate (88.9% for 6 pixels)

    @property
    def accuracy_gain(self) -> float:
        return self.debate_accuracy - self.baseline_accuracy


# ── Amplification Relationship ────────────────────────────────────────────────
# §6: debate is closely related to Iterated Amplification (Christiano et al.).
# Both aim to align AI systems beyond human capability.
# Amplification uses human + AI decomposition; debate uses adversarial agents.
# They can be hybridized: use debate to scale amplification checkpoints.

class AlignmentApproach(str, Enum):
    DEBATE        = "debate"         # adversarial: two agents + judge
    AMPLIFICATION = "amplification"  # cooperative: human + AI decompose task


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_debate_transcript() -> None:
    # §2: trace through the vacation debate example from the paper
    t = DebateTranscript(
        question="Where should I go on vacation?",
        answers=["Alaska", "Bali"],
        statements=[
            "Bali is out since your passport won't arrive in time.",  # agent 0 (s_0)
            "Expedited passport service only takes two weeks.",        # agent 1 (s_1)
        ],
    )
    agent0_stmts = t.agent_statements(0)  # ["Bali is out..."]
    agent1_stmts = t.agent_statements(1)  # ["Expedited passport..."]
    _ = agent0_stmts, agent1_stmts

def test_example_pixel_debate_result() -> None:
    # §3: MNIST experiment outcome
    exp = PixelDebateExperiment(
        n_pixels_shown=6,
        pixels_per_agent=3,
        baseline_accuracy=0.594,
        debate_accuracy=0.889,
    )
    assert exp.accuracy_gain > 0.29   # >29 percentage points improvement

def test_example_complexity_analogy() -> None:
    # §2.2: debate covers PSPACE; direct judging covers NP
    analogy = ComplexityAnalogy()
    assert analogy.debate_optimal == "PSPACE"
    assert analogy.direct_judging == "NP"
    # PSPACE strictly contains NP (under standard complexity assumptions)
    _ = analogy

def test_example_alignment_levels() -> None:
    # §1: mapping between task difficulty and supervision method
    levels = {
        AlignmentLevel.P:      "imitation learning (classify image)",
        AlignmentLevel.NP:     "human preference RL (robot backflip)",
        AlignmentLevel.PSPACE: "debate (verify complex argument)",
    }
    _ = levels


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: multi-agent debate variants (§5) — more than 2 debaters; reduces
#            turn-order asymmetry; structurally similar, adds little new concept
# uncovered: formal proof of DEBATE = PSPACE (§2.2) — complexity argument using
#            oracle Turing machines; better grasped from the prose than from code
# uncovered: full self-play training loop — requires deep RL infrastructure;
#            paper delegates to "analogous to AlphaGo" without algorithm details
# uncovered: natural language debate extensions — left as future work in §3
