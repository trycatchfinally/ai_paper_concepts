"""
Yao et al. (2022) — "ReAct: Synergizing Reasoning and Acting in Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Action Space ───────────────────────────────────────────────────────────────

class StepType(Enum):
    """ReAct interleaves two kinds of steps in a single LLM context (§2)."""
    THOUGHT = "thought"   # paper: "reasoning trace" — free-form language that updates the agent's plan
    ACTION  = "action"    # paper: "task-specific action" — call to an external tool or environment


@dataclass
class Step:
    """One element of a ReAct trajectory (§2).

    Thought and action steps alternate. A thought is never executed; an action
    produces an observation that is appended to the context.
    """
    step_type:   StepType
    content:     str        # the natural language text of the thought, OR the action string
    observation: str = ""   # result returned by the environment; only set when step_type == ACTION


# ── Trajectory ────────────────────────────────────────────────────────────────

@dataclass
class ReActTrajectory:
    """A full task episode under the ReAct prompting scheme (§2, Fig.1).

    The LLM generates ⟨Thought, Act, Obs, Thought, Act, Obs, …⟩ until it
    emits a 'Finish' action with the final answer.  The complete trajectory
    is kept in the LLM's context window for the duration of the episode.
    """
    question: str
    steps:    list[Step] = field(default_factory=list)

    def add_thought(self, text: str) -> None:
        """Append a reasoning trace (no environment call)."""
        self.steps.append(Step(StepType.THOUGHT, text))

    def add_action(self, action_str: str, observation: str) -> None:
        """Append an action and the environment's response."""
        self.steps.append(Step(StepType.ACTION, action_str, observation))

    def is_finished(self) -> bool:
        return any(
            s.step_type == StepType.ACTION and s.content.startswith("Finish")
            for s in self.steps
        )


# ── Tool Interface ─────────────────────────────────────────────────────────────

class WikipediaAPI:
    """The external knowledge tool used for HotpotQA and FEVER tasks (§3).

    ReAct overcomes hallucination by letting the model query Wikipedia rather
    than relying solely on parametric knowledge.  Three actions are supported.
    """
    def search(self, entity: str) -> str:           # Search[entity] → top-1 paragraph
        return f"<Wikipedia passage about {entity}>"

    def lookup(self, keyword: str) -> str:          # Lookup[keyword] → next mention in cached passage
        return f"<next sentence containing '{keyword}'>"

    def finish(self, answer: str) -> str:           # Finish[answer] → terminates episode
        return answer


# ── Comparison Baselines ───────────────────────────────────────────────────────

class BaselineType(Enum):
    """Conditions compared against ReAct (§3, §4)."""
    STANDARD_PROMPTING    = "standard"   # direct Q→A, no intermediate steps
    CHAIN_OF_THOUGHT      = "cot"        # reasoning only, no external actions (Wei et al. 2022)
    ACT_ONLY              = "act"        # actions only, no interleaved thought (pure tool use)
    IMITATION_LEARNING    = "il"         # behavioral cloning for ALFWorld / WebShop (§4)
    REINFORCEMENT_LEARNING = "rl"        # RL-trained policy for ALFWorld / WebShop (§4)
    REACT                 = "react"      # interleaved thought + action (this paper)


@dataclass
class EvalResult:
    """Aggregate accuracy for one method on one benchmark (§3–§4, Tables 1–4)."""
    method:    BaselineType
    benchmark: str    # e.g. "HotpotQA", "FEVER", "ALFWorld", "WebShop"
    metric:    str    # e.g. "EM", "accuracy", "success rate"
    score:     float


# ── ReAct Failure Modes ────────────────────────────────────────────────────────

@dataclass
class FailureMode:
    """Qualitative error categories from trajectory analysis (§3.3, §4)."""
    name:        str
    description: str


REACT_FAILURE_MODES: list[FailureMode] = [
    FailureMode(
        "search formulation error",
        "Agent searches for a paraphrase that does not appear in Wikipedia, "
        "fails to find the relevant passage.",
    ),
    FailureMode(
        "lost in long observation",
        "Observation is lengthy; the agent skips relevant facts and generates "
        "an incorrect subsequent thought.",
    ),
    FailureMode(
        "repetitive action loop",
        "Agent repeatedly issues the same action after receiving unhelpful observations.",
    ),
]


# ── Human-in-the-Loop Editing ─────────────────────────────────────────────────

@dataclass
class HumanEditedTrajectory:
    """ReAct enables interpretable error correction by humans (§3.3).

    Because thought steps are human-readable, an operator can spot the first
    wrong thought in a failed trajectory and rewrite it, giving the model a
    corrected context from which to continue.  This is not possible with
    action-only or hidden-state agents.
    """
    original:         ReActTrajectory
    edit_step_index:  int             # index of the step that was rewritten
    corrected_thought: str
    continued_steps:  list[Step] = field(default_factory=list)


# ── Decision-Making Task Interface ────────────────────────────────────────────

class ALFWorldEnv:
    """Abstract interface to the ALFWorld text-based household simulator (§4).

    ReAct outperforms IL by 34% absolute success rate with only 1–2 in-context
    examples, versus 105 IL episodes.
    """
    def step(self, action: str) -> tuple[str, bool]:
        # returns (observation_text, done_flag)
        return ("<environment response>", False)

    def reset(self) -> str:
        return "<initial observation>"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_react_trajectory() -> None:
    # illustrates ⟨Thought, Act, Obs⟩ interleaving for HotpotQA (§3, Fig.1)
    traj = ReActTrajectory(question="Were Scott Derrickson and Ed Wood of the same nationality?")
    traj.add_thought(
        "I need to search Scott Derrickson and find his nationality."
    )
    traj.add_action(
        action_str  = "Search[Scott Derrickson]",
        observation = "Scott Derrickson is an American director, screenwriter...",
    )
    traj.add_thought(
        "Scott Derrickson is American. I need to search Ed Wood and find his nationality."
    )
    traj.add_action(
        action_str  = "Search[Ed Wood]",
        observation = "Edward Davis Wood Jr. was an American filmmaker...",
    )
    traj.add_thought("Both are American. The answer is yes.")
    traj.add_action("Finish[yes]", observation="")
    assert traj.is_finished()
    thoughts = [s for s in traj.steps if s.step_type == StepType.THOUGHT]
    actions  = [s for s in traj.steps if s.step_type == StepType.ACTION]
    assert len(thoughts) == 3
    assert len(actions) == 3


def test_example_thought_prevents_hallucination() -> None:
    # CoT-only agents generate facts that contradict Wikipedia; ReAct looks them up (§3)
    cot_only = ReActTrajectory(question="Apple Remote original function?")
    cot_only.add_thought("Apple Remote controls Apple TV, so the answer is Apple TV.")  # hallucination
    cot_only.add_action("Finish[Apple TV]", observation="")

    react = ReActTrajectory(question="Apple Remote original function?")
    react.add_thought("I should search to confirm what Apple Remote was designed for.")
    react.add_action("Search[Apple Remote]", observation="Apple Remote is a remote for iTunes and Front Row.")
    react.add_thought("The original function was to interact with Front Row.")
    react.add_action("Finish[Front Row]", observation="")
    assert react.is_finished()


def test_example_comparison_results() -> None:
    # key numbers from Tables 1 and 3 (§3, §4)
    results = [
        EvalResult(BaselineType.CHAIN_OF_THOUGHT,      "HotpotQA", "EM",           33.4),
        EvalResult(BaselineType.REACT,                 "HotpotQA", "EM",           35.1),
        EvalResult(BaselineType.IMITATION_LEARNING,    "ALFWorld", "success rate", 37.0),
        EvalResult(BaselineType.REACT,                 "ALFWorld", "success rate", 71.0),
    ]
    react_alf = next(r for r in results if r.method == BaselineType.REACT and r.benchmark == "ALFWorld")
    il_alf    = next(r for r in results if r.method == BaselineType.IMITATION_LEARNING)
    assert react_alf.score - il_alf.score > 30   # ~34% absolute gain claimed in abstract


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: WebShop environment details (§4.2) — domain-specific wrapper, not architectural
# uncovered: fine-tuning experiments (§3.3) — shows fine-tuned ReAct beats prompting-only, but same architecture
# uncovered: FEVER fact-verification specifics — same pattern as HotpotQA, no new concepts
# uncovered: few-shot prompt text (Appendix) — long illustrative text, not data structures
