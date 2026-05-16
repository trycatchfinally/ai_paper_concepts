"""
Shinn et al. (2023) — "Reflexion: Language Agents with Verbal Reinforcement Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple


# ── Core Intuition ────────────────────────────────────────────────────────────
#
# Traditional RL improves a policy by updating model weights via gradient descent.
# Reflexion improves behavior by appending a natural language self-critique
# (the "verbal reinforcement signal") to the agent's context before the next trial.
# No weight updates; the policy is parameterized as θ = {LLM parameters, mem buffer}.
#
# Paper analogy: humans learn complex tasks "in a few-shot manner — by reflecting
# on their previous failures to form an improved plan of attack." (§1)


# ── The Three Models ──────────────────────────────────────────────────────────

class ModelRole:
    """Three distinct LLM instantiations in the Reflexion framework (§3)."""
    ACTOR        = "actor"         # M_a: generates text / actions from current policy π_θ
    EVALUATOR    = "evaluator"     # M_e: scores the generated trajectory; produces reward signal
    SELF_REFLECT = "self_reflect"  # M_sr: converts sparse reward + trajectory → verbal summary


# ── Policy Representation ─────────────────────────────────────────────────────

@dataclass
class Policy:
    """Reflexion policy parameterized by LLM weights + episodic memory (§3, Alg.1).

    π_θ(a_i | s_i) where θ = {M_a, mem}
    The 'mem' buffer is the part that changes between trials — no weight update.
    """
    actor_model:  str                    # frozen LLM name, e.g. "gpt-4"
    mem:          list[str] = field(default_factory=list)  # paper: persistent memory buffer

    def act(self, state: str) -> str:
        """Stub: real call would prepend mem to context and sample from LLM."""
        context = "\n".join(self.mem) + "\n" + state
        _ = context  # context passed to LLM (not executed here)
        return "<action>"


# ── Trajectory and Feedback ───────────────────────────────────────────────────

@dataclass
class Trajectory:
    """One episode: a sequence of (action, observation) pairs (§3, Alg.1).

    paper notation: τ_t = [a_0, o_0, …, a_i, o_i]
    """
    trial_index: int
    steps:       list[tuple[str, str]] = field(default_factory=list)  # (action, observation)

    def add_step(self, action: str, observation: str) -> None:
        self.steps.append((action, observation))


class FeedbackType:
    """Three categories of feedback signal supported by Reflexion (§1, §3)."""
    BINARY_SCALAR     = "binary_scalar"     # success/fail flag from environment
    HEURISTIC         = "heuristic"         # pre-defined rule for common failures (ALFWorld)
    LLM_SELF_EVAL     = "llm_self_eval"     # LLM classifies its own output (decision / coding)
    UNIT_TEST_RESULT  = "unit_test_result"  # self-written tests for programming tasks (§4.3)


@dataclass
class RewardSignal:
    """Sparse reward from the environment or evaluator M_e (§3)."""
    trial_index:   int
    feedback_type: str           # one of FeedbackType constants
    value:         float | str   # scalar (0/1) or free-form language
    passed:        bool          # whether the episode succeeded


# ── Self-Reflection ───────────────────────────────────────────────────────────

@dataclass
class SelfReflection:
    """Verbal summary produced by M_sr from reward + trajectory + mem (§3).

    This is the core contribution: converting a sparse reward signal into a rich
    natural language description that includes:
    - which action in the trajectory was mistaken
    - what the correct action would have been
    - a general lesson for future trials

    The reflection is appended to mem and persists across trials.
    """
    trial_index:  int
    source_traj:  Trajectory
    reward:       RewardSignal
    text:         str   # the generated verbal reflection


# ── Episodic Memory Buffer ────────────────────────────────────────────────────

@dataclass
class EpisodicMemoryBuffer:
    """Sliding window of past self-reflections prepended to each new trial (§3, §3.1).

    paper: "maintain their own reflective text in an episodic memory buffer
    to induce better decision-making in subsequent trials" (abstract)

    Short-term memory: the current trajectory's fine-grained detail.
    Long-term memory: distilled reflections from previous trials.
    """
    max_reflections: int = 3   # the buffer is bounded to avoid context overflow
    reflections:     list[SelfReflection] = field(default_factory=list)

    def append(self, reflection: SelfReflection) -> None:
        self.reflections.append(reflection)
        if len(self.reflections) > self.max_reflections:
            self.reflections.pop(0)  # evict oldest; keep most recent k

    def as_context(self) -> str:
        """Serialize reflections into a string to prepend to the next trial."""
        return "\n".join(r.text for r in self.reflections)


# ── The Reflexion Loop ────────────────────────────────────────────────────────

@dataclass
class ReflexionAgent:
    """Full Reflexion agent: Actor + Evaluator + Self-Reflection model + memory (§3, Alg.1).

    Algorithm sketch:
      1. Initialize policy π_θ with empty mem.
      2. Generate trajectory τ_0 using π_θ.
      3. Evaluate τ_0 with M_e → reward r_0.
      4. Reflect with M_sr → sr_0; set mem = [sr_0].
      5. While M_e not pass and t < max_trials:
           Generate τ_t using π_θ (mem now contains sr_0, …, sr_{t-1})
           Evaluate τ_t → r_t
           Reflect → sr_t; append sr_t to mem
    """
    policy:   Policy
    memory:   EpisodicMemoryBuffer
    max_trials: int = 10

    def run_trial(self, task: str, trial_index: int) -> Trajectory:
        """Generate one episode; stub implementation."""
        traj = Trajectory(trial_index)
        context = self.memory.as_context() + "\nTask: " + task
        _ = context
        traj.add_step("<action>", "<observation>")
        return traj

    def reflect(self, traj: Trajectory, reward: RewardSignal) -> SelfReflection:
        """Generate a verbal self-reflection and store it in mem."""
        sr = SelfReflection(
            trial_index=traj.trial_index,
            source_traj=traj,
            reward=reward,
            text=f"Trial {traj.trial_index}: <LLM-generated verbal critique of failure>",
        )
        self.memory.append(sr)
        self.policy.mem.append(sr.text)
        return sr


# ── Task Domains ──────────────────────────────────────────────────────────────

class TaskDomain:
    """Three domains evaluated in the paper (§1, §4)."""
    SEQUENTIAL_DECISION = "sequential_decision"  # §4.1: ALFWorld text game
    CODING              = "coding"               # §4.3: HumanEval, LeetcodeHardGym
    LANGUAGE_REASONING  = "language_reasoning"   # §4.2: HotPotQA


@dataclass
class Benchmark:
    """One benchmark task and the key Reflexion result (§4)."""
    name:             str
    domain:           str
    baseline_score:   float
    reflexion_score:  float
    metric:           str


BENCHMARKS: list[Benchmark] = [
    Benchmark("ALFWorld",   TaskDomain.SEQUENTIAL_DECISION,  baseline_score=53.0, reflexion_score=75.0, metric="success rate (%)"),
    Benchmark("HotPotQA",   TaskDomain.LANGUAGE_REASONING,   baseline_score=60.0, reflexion_score=80.0, metric="EM (%)"),
    Benchmark("HumanEval",  TaskDomain.CODING,                baseline_score=80.0, reflexion_score=91.0, metric="pass@1 (%)"),
]


# ── Self-Generated Unit Tests (coding domain) ─────────────────────────────────

@dataclass
class SelfWrittenTestEvaluator:
    """In the programming domain, M_sr writes unit tests to evaluate its own code (§4.3).

    The generated test suite plays the role of the Evaluator M_e.
    This avoids reliance on ground-truth hidden test cases (preserving pass@1 eligibility).
    The tests are generated from the function signature and docstring alone.
    """
    function_signature: str
    docstring:          str
    generated_tests:    list[str] = field(default_factory=list)   # each test as Python source

    def run(self, implementation: str) -> bool:
        # stub: exec each test against the implementation
        _ = implementation
        return True  # True = all tests pass


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_reflexion_loop() -> None:
    # illustrates two-trial Reflexion loop with verbal memory accumulation (§3, Alg.1)
    agent = ReflexionAgent(
        policy=Policy(actor_model="gpt-4"),
        memory=EpisodicMemoryBuffer(max_reflections=3),
        max_trials=5,
    )
    task = "Find the silver cabinet in bedroom 1 and put it in safe."

    # Trial 0: fail
    traj0 = agent.run_trial(task, trial_index=0)
    reward0 = RewardSignal(0, FeedbackType.BINARY_SCALAR, value=0.0, passed=False)
    sr0 = agent.reflect(traj0, reward0)
    assert "Trial 0" in sr0.text
    assert len(agent.policy.mem) == 1

    # Trial 1: still fail — second reflection appended
    traj1 = agent.run_trial(task, trial_index=1)
    reward1 = RewardSignal(1, FeedbackType.BINARY_SCALAR, value=0.0, passed=False)
    agent.reflect(traj1, reward1)
    assert len(agent.policy.mem) == 2


def test_example_memory_buffer_capacity() -> None:
    # illustrates sliding-window eviction when max_reflections is exceeded (§3.1)
    buf = EpisodicMemoryBuffer(max_reflections=2)
    for i in range(4):
        traj = Trajectory(trial_index=i)
        reward = RewardSignal(i, FeedbackType.BINARY_SCALAR, 0.0, False)
        sr = SelfReflection(i, traj, reward, f"reflection {i}")
        buf.append(sr)
    assert len(buf.reflections) == 2
    assert buf.reflections[-1].text == "reflection 3"


def test_example_benchmark_gains() -> None:
    # illustrates the performance improvements reported in the paper (§4, abstract)
    for b in BENCHMARKS:
        assert b.reflexion_score > b.baseline_score

    humaneval = next(b for b in BENCHMARKS if b.name == "HumanEval")
    # paper: "91% pass@1, surpassing GPT-4 at 80%"
    assert humaneval.reflexion_score == 91.0
    assert humaneval.baseline_score == 80.0


def test_example_feedback_types() -> None:
    # illustrates that Reflexion accepts multiple feedback sources (§1, §3)
    binary = RewardSignal(0, FeedbackType.BINARY_SCALAR,    value=0.0, passed=False)
    heur   = RewardSignal(1, FeedbackType.HEURISTIC,        value="stuck_in_loop", passed=False)
    llm    = RewardSignal(2, FeedbackType.LLM_SELF_EVAL,    value="incorrect reasoning", passed=False)
    tests  = RewardSignal(3, FeedbackType.UNIT_TEST_RESULT, value=0.0, passed=False)
    for r in (binary, heur, llm, tests):
        assert not r.passed


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: ALFWorld environment specifics (§4.1) — game engine wrapper, not architecture
# uncovered: LeetcodeHardGym benchmark construction (§4.3) — dataset contribution, not algorithm
# uncovered: ablation over feedback types (§5) — empirical table, no code insight
# uncovered: comparison with Self-Refine, CodeRL (§2) — related work, separate systems
# uncovered: finetuning potential (§6) — future direction briefly mentioned, not implemented
