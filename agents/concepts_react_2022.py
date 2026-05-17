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


# ── The ReAct Insight ─────────────────────────────────────────────────────────
# §2: reasoning and acting are augmented jointly in the action space.
# Standard LLM action space A is extended to Â = A ∪ L, where L is the language space.
# Language-space actions (thoughts/reasoning traces) do not affect the external environment
# and produce no observation; they update the model's context for future reasoning.


# ── Trajectory Structure ──────────────────────────────────────────────────────
# §2: a ReAct trajectory = sequence of (thought?, action, observation) triples.
# For knowledge-intensive tasks: dense thoughts — alternate thought-action-observation.
# For decision-making tasks: sparse thoughts — LM decides where to insert thoughts.

class TrajectoryStepKind(str, Enum):
    THOUGHT      = "thought"       # a ∈ L; reasoning trace; no env feedback
    ACTION       = "action"        # a ∈ A; environment-affecting step
    OBSERVATION  = "observation"   # o from environment; follows an ACTION


@dataclass
class TrajectoryStep:
    kind:    TrajectoryStepKind
    content: str   # natural-language text for all three kinds


@dataclass
class ReActTrajectory:
    task:  str
    steps: list[TrajectoryStep]


# ── Action Space: Wikipedia API (HotpotQA / FEVER) ───────────────────────────
# §3.1: for knowledge-intensive tasks, ReAct uses a Wikipedia API with 3 action types.
# This is intentionally weaker than neural retrievers — forces explicit reasoning-guided retrieval.

class WikipediaActionType(str, Enum):
    SEARCH  = "search"    # retrieve first 5 sentences of an entity's Wikipedia page
    LOOKUP  = "lookup"    # return next sentence containing a string (simulates Ctrl+F)
    FINISH  = "finish"    # complete the task with a final answer


@dataclass(frozen=True)
class WikipediaAction:
    kind:     WikipediaActionType
    argument: str   # entity name for SEARCH, string for LOOKUP, answer for FINISH


def format_wikipedia_action(action: WikipediaAction) -> str:
    """
    Format action as it appears in ReAct trajectories (§3.1 Figure 1d).
    e.g. "search[PERI disk drive]", "lookup[author]", "finish[Yes]"
    """
    return f"{action.kind.value}[{action.argument}]"


# ── Context Update (Augmented Action Space) ───────────────────────────────────
# §2: thoughts update the context c_t → c_{t+1} = (c_t, thought) without
# environment feedback. This is what makes ReAct different from Act-only:
# thoughts can decompose goals, extract key info, handle exceptions, guide search.

@dataclass
class AgentContext:
    history: list[TrajectoryStep] = field(default_factory=list)   # accumulated trajectory

    def append_thought(self, thought_text: str) -> None:
        """§2: add a thought to context; no env observation follows."""
        self.history.append(TrajectoryStep(TrajectoryStepKind.THOUGHT, thought_text))

    def append_action(self, action_text: str) -> None:
        """§2: add an environment action; an observation will follow."""
        self.history.append(TrajectoryStep(TrajectoryStepKind.ACTION, action_text))

    def append_observation(self, obs_text: str) -> None:
        """§2: add environment feedback that follows an action."""
        self.history.append(TrajectoryStep(TrajectoryStepKind.OBSERVATION, obs_text))


# ── Baselines ─────────────────────────────────────────────────────────────────
# §3.2: ReAct is compared to four prompting methods (Figure 1 and Table 1).
# Standard: direct answer; CoT: reasoning-only; Act-only: actions without thoughts; ReAct: both.

class PromptMethod(str, Enum):
    STANDARD = "standard"    # (a) no thoughts, no explicit actions; just Q → A
    COT      = "chain_of_thought"  # (b) reasoning traces only; no environment interaction
    COT_SC   = "cot_self_consistency"  # CoT with 21 sampled paths, majority vote
    ACT      = "act_only"    # (c) environment actions, no reasoning traces
    REACT    = "react"        # (d) interleaved reasoning traces + environment actions


# ── Failure Mode Analysis ─────────────────────────────────────────────────────
# §3.3 Table 2: systematic study of success/failure modes for ReAct vs. CoT on HotpotQA.
# Key finding: ReAct reduces hallucination to 0% (from 56% for CoT) but has more
# reasoning errors (47% vs. 16% for CoT) and search result errors (23% unique to ReAct).

class FailureMode(str, Enum):
    REASONING_ERROR    = "reasoning_error"      # wrong inference, including repetitive loops
    SEARCH_RESULT_ERR  = "search_result_error"  # Wikipedia API returns empty or irrelevant result
    HALLUCINATION      = "hallucination"         # invented facts not grounded in evidence


@dataclass
class FailureModeStats:
    method:          PromptMethod
    hallucination:   float   # fraction of failures due to hallucination
    reasoning_error: float   # fraction of failures due to wrong reasoning
    search_error:    float   # fraction of failures due to bad search results (0 for CoT)


# Table 2 results
HOTPOTQA_FAILURE_STATS: list[FailureModeStats] = [
    FailureModeStats(PromptMethod.REACT, hallucination=0.00, reasoning_error=0.47, search_error=0.23),
    FailureModeStats(PromptMethod.COT,   hallucination=0.56, reasoning_error=0.16, search_error=0.00),
]


# ── Hybrid Strategies ─────────────────────────────────────────────────────────
# §3.2: combining ReAct and CoT-SC in two fallback patterns.
# ReAct → CoT-SC: if ReAct fails to finish in N steps, fall back to CoT-SC.
# CoT-SC → ReAct: if majority answer appears < n/2 times in CoT-SC, fall back to ReAct.

@dataclass
class HybridConfig:
    primary:            PromptMethod
    fallback:           PromptMethod
    react_step_limit:   int   # for ReAct→CoT-SC: 7 for HotpotQA, 5 for FEVER (§3.2)
    cot_sample_count:   int   # for CoT-SC→ReAct: n samples; fallback if majority < n/2


def should_fallback_react_to_cot(trajectory: ReActTrajectory, step_limit: int) -> bool:
    """§3.2 heuristic A: fall back if ReAct hasn't produced a FINISH action within step_limit."""
    action_steps = [s for s in trajectory.steps if s.kind == TrajectoryStepKind.ACTION]
    has_finished = any("finish" in s.content.lower() for s in action_steps)
    return not has_finished and len(action_steps) >= step_limit


def should_fallback_cot_to_react(cot_answers: list[str], n: int) -> bool:
    """§3.2 heuristic B: fall back if majority CoT answer appears fewer than n/2 times."""
    from collections import Counter
    if not cot_answers:
        return True
    most_common_count = Counter(cot_answers).most_common(1)[0][1]
    return most_common_count * 2 <= n  # tie or weak majority triggers fallback


# ── Decision-Making Tasks (ALFWorld / WebShop) ────────────────────────────────
# §4: ReAct is evaluated on two interactive tasks where acting dominates over dense reasoning.
# ALFWorld: text-based household navigation game. WebShop: product search + purchase.
# For these tasks, thoughts appear sparsely — LM decides when to reason vs. act.

@dataclass
class DecisionMakingResult:
    task_domain:    str     # "ALFWorld" or "WebShop"
    method:         PromptMethod
    success_rate:   float   # absolute success rate
    n_context_examples: int  # number of in-context examples used; ReAct uses 1-2


# Table 3/4 headline results — ReAct vs. SOTA RL/IL methods
DECISION_MAKING_RESULTS: list[DecisionMakingResult] = [
    DecisionMakingResult("ALFWorld", PromptMethod.REACT, 0.71, 2),   # +34% over IL baseline
    DecisionMakingResult("WebShop",  PromptMethod.REACT, 0.40, 1),   # +10% over RL baseline
]


# ── Key Results: Knowledge-Intensive Tasks ─────────────────────────────────────
# §3.3 Table 1: PaLM-540B prompting results on HotpotQA and FEVER.
# Best individual method: CoT-SC→ReAct on HotpotQA (EM 35.1) and ReAct→CoT-SC on FEVER (64.6).

HOTPOTQA_RESULTS: dict[PromptMethod, float] = {
    PromptMethod.STANDARD: 28.7,   # exact match
    PromptMethod.COT:      29.4,
    PromptMethod.COT_SC:   33.4,
    PromptMethod.ACT:      25.7,
    PromptMethod.REACT:    27.4,
}


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_react_trajectory() -> None:
    # §2: illustrate a ReAct trace for HotpotQA multi-hop QA
    traj = ReActTrajectory("Who directed the 1992 film that stars Macaulay Culkin?", [])
    ctx = AgentContext()
    ctx.append_thought("I need to find the 1992 Macaulay Culkin film, then find its director.")
    ctx.append_action(format_wikipedia_action(WikipediaAction(WikipediaActionType.SEARCH, "Macaulay Culkin")))
    ctx.append_observation("Macaulay Culkin starred in Home Alone (1990) and Home Alone 2 (1992).")
    ctx.append_thought("Home Alone 2 is from 1992. Now I need the director.")
    ctx.append_action(format_wikipedia_action(WikipediaAction(WikipediaActionType.SEARCH, "Home Alone 2")))
    ctx.append_observation("Home Alone 2: Lost in New York was directed by Chris Columbus.")
    ctx.append_action(format_wikipedia_action(WikipediaAction(WikipediaActionType.FINISH, "Chris Columbus")))
    assert len(ctx.history) == 7
    assert ctx.history[0].kind == TrajectoryStepKind.THOUGHT


def test_example_hallucination_reduction() -> None:
    # §3.3 Table 2: ReAct drives hallucination to 0%, CoT has 56% hallucination failures
    react_stats = HOTPOTQA_FAILURE_STATS[0]
    cot_stats   = HOTPOTQA_FAILURE_STATS[1]
    assert react_stats.hallucination == 0.00
    assert cot_stats.hallucination   == 0.56
    assert react_stats.method        == PromptMethod.REACT


def test_example_hybrid_fallback() -> None:
    # §3.2: react→cot fallback when ReAct doesn't finish within step limit
    traj = ReActTrajectory("Who was born first, Einstein or Newton?", [
        TrajectoryStep(TrajectoryStepKind.ACTION, "search[Einstein]"),
        TrajectoryStep(TrajectoryStepKind.ACTION, "search[Newton]"),
        TrajectoryStep(TrajectoryStepKind.ACTION, "lookup[born]"),
        TrajectoryStep(TrajectoryStepKind.ACTION, "lookup[Isaac Newton born]"),
        TrajectoryStep(TrajectoryStepKind.ACTION, "search[Newton birthdate]"),
        TrajectoryStep(TrajectoryStepKind.ACTION, "search[timeline]"),
        TrajectoryStep(TrajectoryStepKind.ACTION, "search[comparison]"),
    ])
    assert should_fallback_react_to_cot(traj, step_limit=7)   # 7 action steps = fallback


def test_example_cot_fallback_trigger() -> None:
    # §3.2: CoT→ReAct fallback when majority answer is weak
    cot_answers = ["Newton", "Newton", "Einstein", "Newton", "Einstein"]
    # majority = Newton (3/5) but n=5; threshold = 5/2 = 2.5; 3 > 2.5 → no fallback
    assert not should_fallback_cot_to_react(cot_answers, n=5)
    # weak majority: tie
    weak_answers = ["Newton", "Einstein", "Newton", "Einstein"]
    assert should_fallback_cot_to_react(weak_answers, n=4)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: ALFWorld / WebShop environment details (§4) — complex third-party
#            environments; the ReAct paradigm is the contribution, not the env setup
# uncovered: fine-tuning experiments on PaLM-8B/62B (§3.2) — bootstrapping from
#            3000 ReAct trajectories; promising but a secondary result, not the core idea
# uncovered: human thought editing / controllability (§4 Figure 5) — qualitative
#            demo of correcting agent behavior mid-trajectory; not a formal algorithm
# uncovered: full few-shot prompt designs per task (Appendix C) — trajectory examples
#            authored by humans; data rather than conceptual contribution
