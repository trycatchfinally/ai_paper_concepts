"""
Yao et al. (2023) — "Tree of Thoughts: Deliberate Problem Solving with Large Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# ── Core concepts ──────────────────────────────────────────────────────────────

class ThoughtEval(Enum):
    """
    paper: self-evaluation of each thought — LM rates its own partial solution (§2)
    Used as the heuristic h(s) that guides tree search.
    """
    SURE     = "sure"     # thought is on a promising path
    MAYBE    = "maybe"    # thought might still lead to a solution
    IMPOSSIBLE = "impossible"  # thought cannot lead to a valid solution


@dataclass
class Thought:
    """
    paper: 'a coherent language sequence that serves as an intermediate step
    toward problem solving' (§2, Abstract)
    A thought is a semantic unit larger than a token; can be a word, sentence, or paragraph.
    """
    text:    str
    depth:   int              # distance from root in the tree
    score:   Optional[float]  # assigned by LM evaluator; None until evaluated
    eval:    Optional[ThoughtEval] = None


@dataclass
class ThoughtNode:
    """One node in the Tree of Thoughts; wraps a Thought and tracks children."""
    thought:  Thought
    parent:   Optional[ThoughtNode]           = None
    children: list[ThoughtNode]               = field(default_factory=list)

    def is_terminal(self, max_depth: int) -> bool:
        """paper: terminal nodes are either solutions or max-depth leaves (§2)"""
        return self.thought.depth >= max_depth


# ── Thought generation strategies ─────────────────────────────────────────────

class GenerationStrategy(Enum):
    """
    paper §2 — two ways to propose new thoughts from a current state s:
    SAMPLE  = sample k thoughts independently (i.i.d. from the LM)
    PROPOSE = prompt LM to propose k diverse next thoughts in one call
    """
    SAMPLE  = "sample"    # paper: p_θ^{CoT}(z_{i+1} | s)
    PROPOSE = "propose"   # paper: p_θ^{propose}(Z_{i+1} | s)  — returns ordered candidates


# ── Evaluation strategies ──────────────────────────────────────────────────────

class EvaluationStrategy(Enum):
    """
    paper §2 — two ways for the LM to evaluate states:
    VALUE   = independently score each state (suitable when states can be judged alone)
    VOTE    = compare states and vote for most promising (suitable for subjective tasks)
    """
    VALUE = "value"    # paper: V(p_θ, S)(s) ∈ {sure, likely, impossible, scalar}
    VOTE  = "vote"     # paper: argmax_s Σ_{z~p_θ^{vote}} 𝟙[z==s]


# ── Search algorithms ──────────────────────────────────────────────────────────

@dataclass
class BFSConfig:
    """
    paper: Breadth-First Search over the tree; keep top-b states at each depth (§2)
    Used for Game of 24 and Creative Writing tasks.
    """
    beam_width: int  = 5    # paper: b — number of states kept per level
    max_depth:  int  = 3    # paper: depends on problem; 3 for Game of 24


@dataclass
class DFSConfig:
    """
    paper: Depth-First Search with pruning; backtrack when a state is rated 'impossible' (§2)
    Used for Mini Crosswords task.
    """
    max_depth:  int   = 10
    prune_threshold: ThoughtEval = ThoughtEval.IMPOSSIBLE  # prune when eval == IMPOSSIBLE


def bfs_step(
    current_level: list[ThoughtNode],
    cfg:           BFSConfig,
    strategy:      GenerationStrategy,
) -> list[ThoughtNode]:
    """
    paper: BFS keeps top-b nodes by LM value score at each tree level (§2, Algorithm 1)
    For each state in current_level, generate candidates, evaluate, return top-b.
    """
    next_level: list[ThoughtNode] = []
    for node in current_level:
        # generate k candidate next thoughts (strategy=PROPOSE or SAMPLE)
        # evaluate each with LM scorer
        # collect into next_level
        ...  # generation + evaluation stubbed
    # keep top beam_width by score
    next_level.sort(key=lambda n: n.thought.score or 0.0, reverse=True)
    return next_level[: cfg.beam_width]


def dfs_step(
    node: ThoughtNode,
    cfg:  DFSConfig,
) -> Optional[ThoughtNode]:
    """
    paper: DFS explores depth-first; prunes branches where LM rates state as IMPOSSIBLE (§2)
    Returns a solution node or None if no solution found in this subtree.
    """
    if node.thought.eval == ThoughtEval.IMPOSSIBLE:
        return None   # prune this branch
    if node.is_terminal(cfg.max_depth):
        return node   # candidate solution
    # generate children, recurse
    for child in node.children:
        result = dfs_step(child, cfg)
        if result is not None:
            return result
    return None


# ── Contrast with prior methods ────────────────────────────────────────────────

@dataclass
class InputOutputPrompting:
    """
    paper: IO prompting — single prompt → single answer; no intermediate reasoning (§1, Table 1)
    paper calls this the baseline: x → y directly
    """
    prompt: str
    output: str


@dataclass
class ChainOfThought:
    """
    paper: CoT — single left-to-right reasoning chain; no exploration or backtracking (§1)
    Each thought is generated once in sequence; no evaluation or branching.
    """
    prompt:  str
    chain:   list[str]   # intermediate reasoning steps
    output:  str


@dataclass
class TreeOfThoughts:
    """
    paper: ToT maintains a tree; uses search + LM evaluation for deliberate problem solving (§2)
    Generalizes CoT: CoT is a degenerate tree (width=1, no evaluation).
    """
    root:         ThoughtNode
    gen_strategy: GenerationStrategy
    eval_strategy: EvaluationStrategy
    search:       BFSConfig | DFSConfig


# ── Task examples from the paper ──────────────────────────────────────────────

@dataclass
class Game24State:
    """
    paper: Game of 24 task — reach 24 using 4 numbers with +−×÷ (§3.1)
    Thought = one arithmetic step; state = remaining numbers after applying step.
    """
    remaining_numbers: list[int]
    equations_so_far:  list[str]

    def is_solved(self) -> bool:
        return len(self.remaining_numbers) == 1 and self.remaining_numbers[0] == 24


@dataclass
class CrosswordState:
    """
    paper: 5×5 Mini Crossword task — fill in letters for across/down clues (§3.3)
    Thought = one word assignment; DFS+pruning used because partial states can be
    checked for letter conflicts.
    """
    grid:         list[list[str]]   # 5×5 grid, '' means unfilled
    filled_words: list[str]

    def has_conflict(self) -> bool:
        """
        paper: LM evaluates each filled word; if impossible, prune (§3.3)
        Stubbed here — actual check uses LM or rule-based scoring.
        """
        ...
        return False


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_thought_evaluation() -> None:
    # illustrates: LM rates a thought as sure/maybe/impossible to guide search
    t1 = Thought(text="10 + 14 = 24", depth=3, score=1.0, eval=ThoughtEval.SURE)
    t2 = Thought(text="3 * 8 = 24", depth=3, score=1.0, eval=ThoughtEval.SURE)
    t3 = Thought(text="1 + 1 = 2 (stuck)", depth=2, score=0.0, eval=ThoughtEval.IMPOSSIBLE)
    assert t1.eval == ThoughtEval.SURE
    assert t3.eval == ThoughtEval.IMPOSSIBLE


def test_example_bfs_prunes_low_scoring() -> None:
    # illustrates: BFS keeps only top-b states; discards lower-scoring branches
    cfg = BFSConfig(beam_width=2, max_depth=3)
    nodes = [
        ThoughtNode(Thought("step A", depth=1, score=0.9)),
        ThoughtNode(Thought("step B", depth=1, score=0.3)),
        ThoughtNode(Thought("step C", depth=1, score=0.7)),
    ]
    nodes.sort(key=lambda n: n.thought.score or 0.0, reverse=True)
    kept = nodes[: cfg.beam_width]
    assert len(kept) == 2
    assert kept[0].thought.text == "step A"


def test_example_cot_is_degenerate_tot() -> None:
    # illustrates: CoT is a width-1 ToT with no evaluation
    cot = ChainOfThought(
        prompt = "Use 4, 9, 10, 13 to get 24.",
        chain  = ["13 - 9 = 4", "4 * 4 = 16", "16 + 10 - 2 = 24"],
        output = "16 + 10 - 2 = 24 (incorrect path)",
    )
    # ToT would have caught this via evaluation and backtracked
    assert len(cot.chain) == 3   # single path, no branching


def test_example_game24_state() -> None:
    # illustrates: Game of 24 state tracks remaining numbers after each arithmetic step
    state = Game24State(remaining_numbers=[4, 9, 10, 13], equations_so_far=[])
    assert not state.is_solved()
    solved = Game24State(remaining_numbers=[24], equations_so_far=["(13-9)*(10-4)=24"])
    assert solved.is_solved()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: actual LM prompts for thought generation and evaluation — prompt engineering detail
# uncovered: Creative Writing task (paragraph coherence scoring) — eval specifics, no new structure
# uncovered: GPT-4 API integration — infrastructure, not the core framework concept
# uncovered: System 1 / System 2 dual-process motivation (§1) — theoretical framing, not code
