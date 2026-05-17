"""
Javed & Sutton (2024) — "The Big World Hypothesis and its Ramifications for Artificial Intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Sequence

import numpy as np


# ── §1  The Big World Hypothesis ──────────────────────────────────────────────

class AgentScale(Enum):
    """Taxonomy of agent-world size relationships (§1)."""
    OVERPARAMETERIZED = "overparameterized"   # agent has spare capacity; simple solution exists
    BIG_WORLD         = "big_world"           # agent is orders of magnitude smaller than world


@dataclass
class WorldProblem:
    """
    A decision-making problem categorized under the big world hypothesis (§1).

    The hypothesis is a *claim about the class of problems we care about*, not
    a universal fact about all decision-making problems (§1, para 3).
    """
    description:  str
    state_space:  int | None     # None = effectively infinite / unknown
    agent_params: int
    scale:        AgentScale

    @property
    def size_ratio(self) -> float | None:
        """Ratio of world states to agent parameters; None when state space is unknown."""
        if self.state_space is None:
            return None
        return self.state_space / self.agent_params

    def is_big_world(self) -> bool:
        """Return True when the agent cannot represent every state exactly (§1)."""
        return self.scale == AgentScale.BIG_WORLD


# Examples from §1
_POLYNOMIAL_ROOTS = WorldProblem(
    description="Finding roots of a quadratic polynomial",
    state_space=1,                      # closed-form solution; single correct answer
    agent_params=10,
    scale=AgentScale.OVERPARAMETERIZED,
)

_GO_VALUE_FUNCTION = WorldProblem(
    description="Value function for the game of Go",
    state_space=10**170,                # rough lower bound on legal Go positions
    agent_params=10**8,                 # typical policy-network parameter count
    scale=AgentScale.BIG_WORLD,
)


# ── §2  Reconciling Big World with Exponentially Growing Computation ───────────

@dataclass
class SensorGrowth:
    """
    Illustrates §2's argument that sensing capacity co-grows with compute,
    keeping the effective world size ahead of agent capacity.
    """
    year:              int
    pixels_per_second: int             # raw sensor throughput (§2, smartphone example)

    def world_data_per_week(self) -> int:
        """Bytes generated per week at this sensor rate (rough estimate)."""
        seconds_per_week = 7 * 24 * 3_600
        bytes_per_pixel  = 3                    # RGB, uncompressed
        return self.pixels_per_second * seconds_per_week * bytes_per_pixel


_PHONE_2014 = SensorGrowth(year=2014, pixels_per_second=7_000_000)    # 640×420 @ 30 fps
_PHONE_2024 = SensorGrowth(year=2024, pixels_per_second=500_000_000)  # 4K @ 60 fps
# §2: "a modern smartphone camera sensor in 2024 can generate more data in a week
#  than that used to train GPT-3"


@dataclass
class AdversarialComplexity:
    """
    §2's second argument: world complexity grows with compute when agents interact.
    Modelling opponent O requires representing O's policy exactly.
    """
    opponent_name:   str
    policy_params:   int | None   # None = simple / unknown; large = complex

    def model_requirement(self) -> str:
        """Description of what it takes to model this opponent's environment dynamics."""
        if self.policy_params is None or self.policy_params < 1_000:
            return "short program; dynamics are simple"
        return f"must represent ~{self.policy_params:,} policy parameters exactly"


_RANDOM_OPPONENT   = AdversarialComplexity("Random",     policy_params=None)
_ALPHAZERO_OPPONENT = AdversarialComplexity("AlphaZero", policy_params=10_000_000)


# ── §3  Evidence Consistent with the Big World Hypothesis ─────────────────────

@dataclass
class EvidenceCase:
    """Indirect empirical observations consistent with the hypothesis (§3)."""
    source:      str
    observation: str                   # what was found
    bwh_reading: str                   # interpretation under the big world hypothesis

_ALPHAGO_EVIDENCE = EvidenceCase(
    source="Silver et al. 2015 (AlphaGo)",
    observation="Decision-time tree search improved performance even after extensive training.",
    bwh_reading="Network lacked capacity to represent the optimal value function for all states; "
                "planner filled in the gaps.",
)

_GPT3_SCALING = EvidenceCase(
    source="Brown et al. 2020 (GPT-3)",
    observation="Train and validation loss kept falling as parameter count increased.",
    bwh_reading="Language is a big world; networks were not over-parameterized even at scale.",
)


# ── §4.1  Tracking — Online Continual Learning in Big Worlds ──────────────────

@dataclass
class KnowledgeItem:
    """An atomic piece of world knowledge the agent might retain or discard."""
    key:       str
    value:     float
    last_used: int     # timestep when this item was last accessed


class TrackingAgent:
    """
    Agent that learns continually and discards stale knowledge when capacity is full
    (§4.1 — "tracking").  Analogous to a CPU cache evicting least-recently-used lines.

    Tracking is only efficient when the environment has *temporal coherence* (§4.1):
    the agent encounters related states in consecutive timesteps, so recently-learned
    knowledge remains useful.
    """
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.memory:  dict[str, KnowledgeItem] = {}
        self.timestep: int = 0

    # paper: "tracking" — learn what is needed now, discard what is not
    def update(self, key: str, value: float) -> None:
        """Insert or refresh a knowledge item; evict LRU item when over capacity."""
        self.timestep += 1
        self.memory[key] = KnowledgeItem(key=key, value=value, last_used=self.timestep)
        if len(self.memory) > self.capacity:
            self._evict_lru()

    def _evict_lru(self) -> None:
        """Remove the least-recently-used item — the tracking agent's forgetting policy."""
        lru_key = min(self.memory, key=lambda k: self.memory[k].last_used)
        del self.memory[lru_key]

    def lookup(self, key: str) -> float | None:
        """Return value if present (cache hit), else None (cache miss)."""
        item = self.memory.get(key)
        if item is not None:
            item.last_used = self.timestep
        return item.value if item is not None else None

    def hit_rate(self, queries: Sequence[str]) -> float:
        """Fraction of queries answered from memory (analogous to cache hit ratio, §4.1)."""
        hits = sum(1 for q in queries if self.lookup(q) is not None)
        return hits / len(queries) if queries else 0.0


def temporal_coherence_score(access_sequence: list[str], window: int = 5) -> float:
    """
    Measure how often the same key is accessed within a short window (§4.1).
    High coherence -> tracking is effective; low coherence -> thrashing.
    """
    if len(access_sequence) <= 1:
        return 0.0
    reuse_count = 0
    for i in range(len(access_sequence)):
        recent = set(access_sequence[max(0, i - window):i])
        if access_sequence[i] in recent:
            reuse_count += 1
    return reuse_count / len(access_sequence)


# ── §4.2  Compute Budget Trade-off: Efficiency vs. Agent Size ─────────────────

@dataclass
class ComputeBudget:
    """
    Fixed per-step compute budget shared between learning algorithm overhead
    and agent parameters (§4.2).
    """
    total_flops: int   # per environment step

    def allocate(self, algorithm_overhead_fraction: float) -> tuple[int, int]:
        """
        Return (algorithm_flops, model_flops) given the fraction reserved for
        the learning algorithm.  Remaining flops go to a larger model.

        §4.2 example: halving mini-batch size doubles the network size available
        under a fixed compute budget (DQN mini-batch trade-off).
        """
        algo_flops  = int(self.total_flops * algorithm_overhead_fraction)
        model_flops = self.total_flops - algo_flops
        return algo_flops, model_flops


def efficiency_advantage(
    *,
    budget: ComputeBudget,
    exact_overhead:   float,   # fraction used by the exact (expensive) algorithm
    approx_overhead:  float,   # fraction used by the approximate (cheap) algorithm
) -> dict[str, int]:
    """
    Illustrate §4.2's empirical finding: efficient approximate algorithms can outperform
    exact algorithms in big worlds by freeing budget for a larger network.

    Javed et al. (2023) demonstrated this with tiny recurrent networks on the Arcade
    Learning Environment; all algorithms were fixed to identical per-step compute.
    """
    _, exact_model  = budget.allocate(exact_overhead)
    _, approx_model = budget.allocate(approx_overhead)
    return {"exact_model_flops": exact_model, "approx_model_flops": approx_model}


# ── §4.3  Benchmarking Big World Algorithms ────────────────────────────────────

class AgentConstraintStrategy(Enum):
    """Two strategies for designing big-world benchmarks (§4.3)."""
    LARGE_ENVIRONMENT = "large_environment"    # make env complex enough that agents never saturate
    CONSTRAINED_AGENT = "constrained_agent"   # cap agent resources; keep env size constant


@dataclass
class ResourceConstraint:
    """
    Axis along which an agent's capacity can be restricted in a benchmark (§4.3).
    No consensus exists on the right constraint; each has trade-offs.
    """
    axis:        str      # e.g. "parameters", "operations", "memory", "energy"
    limit:       float
    unit:        str      # e.g. "count", "FLOPs", "MB", "joules"
    drawback:    str      # paper-cited limitation of this choice

_OP_CONSTRAINT = ResourceConstraint(
    axis="operations", limit=1e9, unit="FLOPs per step",
    drawback="no consensus on what operations to count",
)
_ENERGY_CONSTRAINT = ResourceConstraint(
    axis="energy", limit=1.0, unit="joules per episode",
    drawback="difficult to isolate agent energy from OS and environment processes",
)


@dataclass
class AtariBenchmarkComparison:
    """
    Concrete DQN vs. environment speed asymmetry from §4.3.
    Used to illustrate that typical Atari benchmarks are already overparameterized.
    """
    env_fps:   int = 7_000    # ALE runs at ~7000 fps on a modern CPU core (§4.3)
    agent_fps: int = 300      # DQN runs at ~300 fps on a modern GPU (§4.3)

    def agent_is_overparameterized(self) -> bool:
        """True when agent uses more compute than the environment — i.e. NOT a big world."""
        return self.agent_fps < self.env_fps   # agent is slower => uses more compute per frame


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_world_scale_classification() -> None:
    # verify that WorldProblem classifies Go as a big world and quadratics as not
    assert _GO_VALUE_FUNCTION.is_big_world()
    assert not _POLYNOMIAL_ROOTS.is_big_world()
    ratio = _GO_VALUE_FUNCTION.size_ratio
    assert ratio is not None and ratio > 1e60   # world dwarfs agent parameters


def test_example_sensor_growth_argument() -> None:
    # §2: 2024 phone generates more data per week than GPT-3 training corpus (~45 TB)
    gpt3_bytes = 45 * 1_024**4   # ~45 TB estimate
    assert _PHONE_2024.world_data_per_week() > gpt3_bytes
    assert _PHONE_2024.pixels_per_second > _PHONE_2014.pixels_per_second


def test_example_adversarial_complexity() -> None:
    # §2: modelling AlphaZero requires representing its full policy
    random_req    = _RANDOM_OPPONENT.model_requirement()
    alphazero_req = _ALPHAZERO_OPPONENT.model_requirement()
    assert "short program" in random_req
    assert "10,000,000" in alphazero_req


def test_example_tracking_agent_lru_eviction() -> None:
    # §4.1: tracking agent discards stale knowledge to stay within capacity
    agent = TrackingAgent(capacity=3)
    for i in range(5):
        agent.update(f"state_{i}", float(i))
    assert len(agent.memory) == 3
    assert agent.lookup("state_0") is None   # evicted as LRU
    assert agent.lookup("state_4") is not None


def test_example_temporal_coherence() -> None:
    # §4.1: high-coherence access pattern has high reuse within a short window
    coherent_seq = ["A", "A", "B", "B", "A", "A", "B"]   # few distinct keys
    random_seq   = ["A", "B", "C", "D", "E", "F", "G"]   # all distinct
    assert temporal_coherence_score(coherent_seq) > temporal_coherence_score(random_seq)


def test_example_compute_budget_tradeoff() -> None:
    # §4.2: a cheaper algorithm frees more flops for a larger network
    budget = ComputeBudget(total_flops=10_000)
    result = efficiency_advantage(
        budget=budget,
        exact_overhead=0.6,
        approx_overhead=0.1,
    )
    assert result["approx_model_flops"] > result["exact_model_flops"]


def test_example_atari_is_not_big_world() -> None:
    # §4.3: DQN vs. ALE — agent uses more compute than env, so benchmark is overparameterized
    bench = AtariBenchmarkComparison()
    assert bench.agent_is_overparameterized()


def test_example_benchmark_constraint_strategies() -> None:
    # §4.3: two valid strategies; energy has a well-known drawback
    assert set(AgentConstraintStrategy) == {AgentConstraintStrategy.CONSTRAINED_AGENT, AgentConstraintStrategy.LARGE_ENVIRONMENT}
    assert "difficult to isolate" in _ENERGY_CONSTRAINT.drawback


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Sutton (2020) "embrace approximation" argument — philosophical position, code adds no insight
# uncovered: Dong et al. (2022) theoretical RL analysis — mathematical proof; code wouldn't illuminate it
# uncovered: Kumar et al. (2023) continual learning as constrained RL — covered by a separate paper in this topic
# uncovered: Javed et al. (2023) columnar-constructive networks — covered by a separate paper in this topic
# uncovered: formal definition of temporal coherence (Markov / spectral) — paper cites empirical intuition only
