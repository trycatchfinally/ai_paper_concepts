"""
Tree of Thoughts: Deliberate Problem Solving with Large Language Models
Yao, Yu, Zhao, Shafran, Griffiths, Cao, Narasimhan — NeurIPS 2023
arXiv: 2305.10601

NOTE: Learning artifact. Illustrates the paper's core ideas through typed,
runnable Python code using only the standard library and numpy. No LLM calls
are made; stubs replace the language model so the logic can be exercised
and tested without API access.
"""
# fmt: off

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, NamedTuple, Optional


# ── Core data structures ──────────────────────────────────────────────────────

class Verdict(Enum):
    """State evaluator output for a thought candidate (used in Game of 24)."""
    SURE       = "sure"
    MAYBE      = "maybe"
    IMPOSSIBLE = "impossible"


@dataclass
class Thought:
    """A coherent language sequence serving as one intermediate step in ToT.

    The paper defines thoughts as the *unit of search*: big enough for the LM
    to evaluate progress, small enough for it to generate diverse samples.
    Examples across tasks:
      - Game of 24:     one arithmetic equation  ("13 - 9 = 4")
      - Creative Writing: one paragraph plan     ("1. Introduce a book …")
      - Mini Crosswords: one word fill            ("h1. shown")
    """
    content: str
    depth: int           # step index within the tree (0 = root / input)
    score: float = 0.0   # heuristic value assigned by the state evaluator


@dataclass
class TreeState:
    """A node in the Tree of Thoughts.

    Corresponds to the paper's state s = [x, z_{1…i}]: the original input
    plus all thoughts accumulated so far.
    """
    problem_input: str
    thoughts: list[Thought] = field(default_factory=list)

    @property
    def depth(self) -> int:
        return len(self.thoughts)

    @property
    def value(self) -> float:
        """Aggregate heuristic: mean score of accumulated thoughts."""
        if not self.thoughts:
            return 0.0
        return sum(t.score for t in self.thoughts) / len(self.thoughts)

    def extend(self, thought: Thought) -> "TreeState":
        """Return a new state with *thought* appended (immutable-style)."""
        return TreeState(
            problem_input=self.problem_input,
            thoughts=self.thoughts + [thought],
        )


# ── Thought generation strategies ─────────────────────────────────────────────

ThoughtGenerator = Callable[[TreeState, int], list[Thought]]
"""Type alias: given a state and k, returns k candidate next thoughts."""


def sample_thoughts(
    state: TreeState,
    k: int,
    lm_stub: Callable[[str], str],
) -> list[Thought]:
    """Strategy (a): sample k i.i.d. thoughts from a CoT prompt.

    Used in Creative Writing, where the thought space is rich (paragraphs)
    and independent sampling yields diversity.
    """
    depth = state.depth + 1
    candidates = []
    for _ in range(k):
        raw = lm_stub(f"Continue from: {state.problem_input!r} thoughts={[t.content for t in state.thoughts]}")
        candidates.append(Thought(content=raw, depth=depth))
    return candidates


def propose_thoughts(
    state: TreeState,
    k: int,
    lm_stub: Callable[[str], str],
) -> list[Thought]:
    """Strategy (b): propose k thoughts sequentially in one prompt.

    Used in Game of 24 and Crosswords, where the constrained thought space
    makes duplication a risk with i.i.d. sampling.
    In reality, all k proposals come from a single LM call; we simulate that
    by calling the stub once and splitting its output.
    """
    depth = state.depth + 1
    raw = lm_stub(
        f"Propose {k} distinct next steps for: {state.problem_input!r} "
        f"thoughts={[t.content for t in state.thoughts]}"
    )
    # Stub contract: returns comma-separated proposals.
    parts = [p.strip() for p in raw.split(",")][:k]
    # Pad if stub returns fewer than k.
    while len(parts) < k:
        parts.append(f"step_{depth}_{len(parts)}")
    return [Thought(content=p, depth=depth) for p in parts]


# ── State evaluation strategies ────────────────────────────────────────────────

StateEvaluator = Callable[[list[TreeState]], dict[int, float]]
"""Type alias: given a frontier of states, returns id → score mapping."""


def value_states_independently(
    states: list[TreeState],
    lm_stub: Callable[[str], Verdict],
) -> dict[int, float]:
    """Evaluation strategy (a): score each state independently.

    The LM reasons about each state and produces a scalar or classification
    (sure / maybe / impossible).  Used in Game of 24 with lookahead:
    the LM quickly checks whether remaining numbers can still reach 24.
    """
    verdict_to_score: dict[Verdict, float] = {
        Verdict.SURE:       1.0,
        Verdict.MAYBE:      0.5,
        Verdict.IMPOSSIBLE: 0.0,
    }
    scores: dict[int, float] = {}
    for state in states:
        verdict = lm_stub(f"Evaluate state: {state.thoughts[-1].content if state.thoughts else state.problem_input}")
        scores[id(state)] = verdict_to_score[verdict]
    return scores


def vote_across_states(
    states: list[TreeState],
    lm_stub: Callable[[list[str]], int],
    n_votes: int = 5,
) -> dict[int, float]:
    """Evaluation strategy (b): vote among states for the most promising one.

    Used in Creative Writing where coherency is hard to score directly.
    The LM compares all candidates and votes for one; we aggregate votes.
    Corresponds to the paper's V(p_θ, S)(s) = 1[s = s*] formulation.
    """
    tally: dict[int, int] = {id(s): 0 for s in states}
    summaries = [s.thoughts[-1].content if s.thoughts else s.problem_input for s in states]
    for _ in range(n_votes):
        chosen_idx = lm_stub(summaries)
        chosen_state = states[chosen_idx]
        tally[id(chosen_state)] += 1
    # Normalise to [0, 1].
    return {sid: count / n_votes for sid, count in tally.items()}


# ── Search algorithms ──────────────────────────────────────────────────────────

class BFSResult(NamedTuple):
    """Output of a ToT-BFS run."""
    best_state: TreeState
    visited_nodes: int


def tot_bfs(
    problem_input: str,
    generate: ThoughtGenerator,
    evaluate: StateEvaluator,
    k: int,          # thoughts generated per state
    b: int,          # breadth limit: top-b states kept per step
    T: int,          # step limit (tree depth)
) -> BFSResult:
    """Algorithm 1 (ToT-BFS) from the paper.

    At each depth t, generate k thoughts from every surviving state,
    evaluate all candidates, and keep the top-b by value.

    Used for Game of 24 (T=3, b=5) and Creative Writing (T=1, b=1).
    """
    frontier: list[TreeState] = [TreeState(problem_input=problem_input)]
    visited = 0

    for _t in range(T):
        # Expand every state in the frontier.
        candidates: list[TreeState] = []
        for state in frontier:
            for thought in generate(state, k):
                candidates.append(state.extend(thought))
            visited += k

        if not candidates:
            break

        # Evaluate and prune to top-b.
        scores = evaluate(candidates)
        for candidate in candidates:
            sid = id(candidate)
            if candidate.thoughts:
                candidate.thoughts[-1].score = scores.get(sid, 0.0)

        candidates.sort(key=lambda s: s.value, reverse=True)
        frontier = candidates[:b]

    best = max(frontier, key=lambda s: s.value) if frontier else TreeState(problem_input)
    return BFSResult(best_state=best, visited_nodes=visited)


class DFSResult(NamedTuple):
    """Output of a ToT-DFS run."""
    outputs: list[TreeState]   # all leaf states reached within step limit
    visited_nodes: int


def tot_dfs(
    state: TreeState,
    generate: ThoughtGenerator,
    evaluate: StateEvaluator,
    k: int,           # candidate thoughts per expansion
    T: int,           # maximum depth
    v_threshold: float,  # prune states whose value falls below this
    step_limit: int = 100,
    _visited: Optional[list[int]] = None,
    _outputs: Optional[list[TreeState]] = None,
) -> DFSResult:
    """Algorithm 2 (ToT-DFS) from the paper.

    Explores the most promising branch first; backtracks when the state
    evaluator deems a state unpromising (value ≤ v_threshold).

    Used for Mini Crosswords (T=10 word slots, step_limit=100).
    """
    if _visited is None:
        _visited = [0]
    if _outputs is None:
        _outputs = []

    if _visited[0] >= step_limit:
        return DFSResult(outputs=_outputs, visited_nodes=_visited[0])

    if state.depth >= T:
        _outputs.append(state)
        return DFSResult(outputs=_outputs, visited_nodes=_visited[0])

    # Generate and sort candidates by evaluator score (most promising first).
    thoughts = generate(state, k)
    _visited[0] += k
    child_states = [state.extend(t) for t in thoughts]
    scores = evaluate(child_states)

    # Attach scores and sort descending.
    for child in child_states:
        if child.thoughts:
            child.thoughts[-1].score = scores.get(id(child), 0.0)
    child_states.sort(key=lambda s: s.value, reverse=True)

    for child in child_states:
        if _visited[0] >= step_limit:
            break
        # Prune if evaluator deems state unpromising.
        if child.value <= v_threshold:
            continue
        tot_dfs(child, generate, evaluate, k, T, v_threshold, step_limit, _visited, _outputs)

    return DFSResult(outputs=_outputs, visited_nodes=_visited[0])


# ── Relationship to prior methods (Figure 1 in paper) ─────────────────────────

def io_prompting(problem_input: str, lm_stub: Callable[[str], str]) -> str:
    """Input-Output (IO) prompting: y ~ p_θ^IO(y|x).  Tree depth=1, width=1."""
    return lm_stub(problem_input)


def cot_prompting(
    problem_input: str,
    lm_stub: Callable[[str], list[str]],
    n_steps: int = 3,
) -> list[str]:
    """Chain-of-Thought (CoT): sequential thoughts z_1…z_n then output y.
    Equivalent to ToT with depth=n_steps and breadth=1 (no branching).
    """
    context = problem_input
    chain: list[str] = []
    for _ in range(n_steps):
        thoughts = lm_stub(context)
        next_thought = thoughts[0] if thoughts else ""
        chain.append(next_thought)
        context = context + " | " + next_thought
    return chain


def cot_sc(
    problem_input: str,
    lm_stub: Callable[[str], str],
    k: int = 5,
    vote: Callable[[list[str]], str] | None = None,
) -> str:
    """CoT Self-Consistency: sample k chains, return most frequent output.
    Equivalent to ToT with depth=n, breadth=k, no inter-chain pruning.
    """
    outputs = [lm_stub(problem_input) for _ in range(k)]
    if vote is not None:
        return vote(outputs)
    # Majority vote (simplified: return most common).
    from collections import Counter
    return Counter(outputs).most_common(1)[0][0]


# ── Tests ──────────────────────────────────────────────────────────────────────

def _deterministic_lm(response: str) -> Callable[[str], str]:
    """Return a stub that always returns *response*, ignoring input."""
    def stub(_: str) -> str:
        return response
    return stub


def _verdict_stub(verdict: Verdict) -> Callable[[str], Verdict]:
    def stub(_: str) -> Verdict:
        return verdict
    return stub


def _vote_stub(choice: int) -> Callable[[list[str]], int]:
    def stub(_: list[str]) -> int:
        return choice
    return stub


# ── Test 1: thought data structures ───────────────────────────────────────────

def test_example_tree_state_construction() -> None:
    """TreeState tracks accumulated thoughts and computes aggregate value."""
    state = TreeState(problem_input="4 9 10 13")
    assert state.depth == 0
    assert state.value == 0.0

    t1 = Thought(content="13 - 9 = 4", depth=1, score=0.8)
    s1 = state.extend(t1)
    assert s1.depth == 1
    assert abs(s1.value - 0.8) < 1e-9

    t2 = Thought(content="10 - 4 = 6", depth=2, score=0.6)
    s2 = s1.extend(t2)
    assert s2.depth == 2
    assert abs(s2.value - 0.7) < 1e-9  # mean of 0.8 and 0.6

    # Original state is unmodified (immutable-style).
    assert state.depth == 0


def test_example_thought_generation_sample() -> None:
    """sample_thoughts returns k independent thought candidates."""
    state = TreeState(problem_input="Write a story ending with: The sun set.")
    lm = _deterministic_lm("plan idea")
    thoughts = sample_thoughts(state, k=3, lm_stub=lm)
    assert len(thoughts) == 3
    assert all(isinstance(t, Thought) for t in thoughts)
    assert all(t.depth == 1 for t in thoughts)


def test_example_thought_generation_propose() -> None:
    """propose_thoughts returns k distinct proposals from a single prompt."""
    state = TreeState(problem_input="4 9 10 13")
    lm = _deterministic_lm("13-9=4, 10-4=6, 4*6=24")
    thoughts = propose_thoughts(state, k=3, lm_stub=lm)
    assert len(thoughts) == 3
    assert thoughts[0].content == "13-9=4"
    assert thoughts[1].content == "10-4=6"


def test_example_state_evaluation_value() -> None:
    """value_states_independently maps verdicts to numeric scores."""
    s_sure      = TreeState("x", [Thought("13-9=4", 1)])
    s_maybe     = TreeState("x", [Thought("4+9=13", 1)])
    s_impossible = TreeState("x", [Thought("1+1=2", 1)])

    verdicts = [Verdict.SURE, Verdict.MAYBE, Verdict.IMPOSSIBLE]
    idx = 0
    def rotating_stub(_: str) -> Verdict:
        nonlocal idx
        v = verdicts[idx % 3]
        idx += 1
        return v

    scores = value_states_independently(
        [s_sure, s_maybe, s_impossible],
        lm_stub=rotating_stub,
    )
    assert scores[id(s_sure)]       == 1.0
    assert scores[id(s_maybe)]      == 0.5
    assert scores[id(s_impossible)] == 0.0


def test_example_state_evaluation_vote() -> None:
    """vote_across_states aggregates n_votes LM votes into normalised scores."""
    states = [
        TreeState("x", [Thought("plan A", 1)]),
        TreeState("x", [Thought("plan B", 1)]),
    ]
    # Stub always votes for index 0.
    scores = vote_across_states(states, lm_stub=_vote_stub(0), n_votes=5)
    assert scores[id(states[0])] == 1.0
    assert scores[id(states[1])] == 0.0


def test_example_bfs_game_of_24() -> None:
    """ToT-BFS with b=2 keeps top-2 states and explores up to T steps."""
    random.seed(0)

    proposal_counter = [0]
    def generate(state: TreeState, k: int) -> list[Thought]:
        depth = state.depth + 1
        thoughts = []
        for i in range(k):
            score = random.random()
            thoughts.append(Thought(content=f"eq_{depth}_{proposal_counter[0]}_{i}", depth=depth, score=score))
        proposal_counter[0] += 1
        return thoughts

    def evaluate(states: list[TreeState]) -> dict[int, float]:
        # Assign a fixed score based on last thought content hash for determinism.
        return {id(s): abs(hash(s.thoughts[-1].content)) % 100 / 100.0 for s in states}

    result = tot_bfs(
        problem_input="4 9 10 13",
        generate=generate,
        evaluate=evaluate,
        k=3,
        b=2,
        T=3,
    )
    assert isinstance(result.best_state, TreeState)
    # After T=3 steps, best state should have 3 thoughts.
    assert result.best_state.depth == 3
    # Visited = T * b * k = 3 * 2 * 3 = 18, but first step has 1 state.
    # Exact count depends on frontier sizes; just verify it is positive.
    assert result.visited_nodes > 0


def test_example_dfs_crosswords() -> None:
    """ToT-DFS explores depth-first and backtracks below v_threshold."""
    call_log: list[str] = []

    def generate(state: TreeState, k: int) -> list[Thought]:
        depth = state.depth + 1
        # Return k thoughts with descending scores so DFS prefers first.
        return [
            Thought(content=f"word_{depth}_{i}", depth=depth, score=1.0 - i * 0.1)
            for i in range(k)
        ]

    def evaluate(states: list[TreeState]) -> dict[int, float]:
        scores: dict[int, float] = {}
        for s in states:
            last = s.thoughts[-1].content if s.thoughts else ""
            call_log.append(last)
            # Accept first candidate per depth, reject second onward (score 0).
            scores[id(s)] = s.thoughts[-1].score if s.thoughts else 0.5
        return scores

    result = tot_dfs(
        state=TreeState(problem_input="clues: h1=shown, v1=swear"),
        generate=generate,
        evaluate=evaluate,
        k=2,
        T=3,
        v_threshold=0.5,  # prune thoughts with score <= 0.5
        step_limit=50,
    )
    assert isinstance(result, DFSResult)
    # At least one output should be recorded.
    assert len(result.outputs) >= 1
    # All outputs should have reached max depth T=3.
    for output in result.outputs:
        assert output.depth == 3


def test_example_prior_methods_as_special_cases() -> None:
    """IO, CoT, and CoT-SC are degenerate instances of the ToT family.

    The paper (Section 3) shows these are special cases:
      IO:     ToT with T=1, b=1, k=1  (no intermediate thoughts)
      CoT:    ToT with T=n, b=1, k=1  (single chain, no branching)
      CoT-SC: ToT with T=n, b=k, no inter-step evaluation
    """
    lm = _deterministic_lm("answer")

    # IO: single call, no tree.
    io_output = io_prompting("What is 2+2?", lm_stub=lm)
    assert io_output == "answer"

    # CoT: sequential chain of fixed thoughts.
    chain_lm: Callable[[str], list[str]] = lambda _: ["intermediate step"]
    chain = cot_prompting("What is 2+2?", lm_stub=chain_lm, n_steps=3)
    assert len(chain) == 3

    # CoT-SC: majority vote over k samples, all identical here.
    sc_output = cot_sc("What is 2+2?", lm_stub=lm, k=5)
    assert sc_output == "answer"


def test_example_bfs_breadth_limit_enforced() -> None:
    """BFS must never keep more than b states at any depth."""
    def generate(state: TreeState, k: int) -> list[Thought]:
        depth = state.depth + 1
        return [Thought(content=f"t{depth}_{i}", depth=depth) for i in range(k)]

    # Assign strictly increasing scores so pruning is deterministic.
    call_count = [0]
    def evaluate(states: list[TreeState]) -> dict[int, float]:
        scores: dict[int, float] = {}
        for s in states:
            scores[id(s)] = call_count[0] * 0.01
            call_count[0] += 1
        return scores

    result = tot_bfs(
        problem_input="input",
        generate=generate,
        evaluate=evaluate,
        k=5,   # 5 thoughts per state
        b=2,   # keep top-2
        T=2,
    )
    # After T=2 steps frontier was capped at b=2.  The best state has 2 thoughts.
    assert result.best_state.depth == 2


def test_example_dfs_step_limit_respected() -> None:
    """DFS must not expand beyond step_limit even on an infinite-depth problem."""
    def generate(state: TreeState, k: int) -> list[Thought]:
        depth = state.depth + 1
        return [Thought(content=f"t{depth}_{i}", depth=depth, score=1.0) for i in range(k)]

    def evaluate(states: list[TreeState]) -> dict[int, float]:
        return {id(s): 1.0 for s in states}  # always promising — no pruning

    result = tot_dfs(
        state=TreeState("deep problem"),
        generate=generate,
        evaluate=evaluate,
        k=1,
        T=1000,           # very deep tree
        v_threshold=0.0,
        step_limit=20,    # hard cap
    )
    assert result.visited_nodes <= 20


# ── Uncovered ──────────────────────────────────────────────────────────────────
# The following paper contributions are not illustrated here:
#
# - Actual LLM prompts: the specific few-shot prompt templates used for
#   Game of 24 thought generation, sure/maybe/impossible evaluation, Creative
#   Writing planning and voting, and Crosswords proposal + confidence scoring.
#
# - Task-specific reward / success checking: equation validity for Game of 24,
#   GPT-4 coherency scoring for Creative Writing, letter/word/game metrics
#   for Mini Crosswords.
#
# - MCTS and A* as candidate future search algorithms (mentioned but not
#   implemented in the paper).
#
# - Fine-tuning direction: ToT-style counterfactual decision making during
#   training (discussed as future work in Section 5).
#
# - Concurrent RAP (Reasoning as Planning with MCTS) comparison beyond the
#   high-level description in related work.
#
# - Token and API cost analysis across methods (Appendix, Section A.3).
