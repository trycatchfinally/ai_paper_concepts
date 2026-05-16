"""
Park et al. (2023) — "Generative Agents: Interactive Simulacra of Human Behavior"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple


# ── Memory Stream ──────────────────────────────────────────────────────────────

@dataclass
class MemoryRecord:
    """One entry in an agent's memory stream (§4.1).

    All experiences — observations, reflections, and plans — are stored as
    natural language strings together with metadata used for retrieval scoring.
    """
    content:     str              # natural language description of the experience
    timestamp:   int              # simulation time-step when the memory was created
    importance:  float            # paper: "poignancy" score 1–10, assigned by the LLM (§4.1)
    last_access: int              # time-step of the most recent retrieval (§4.1 recency)
    is_reflection: bool = False   # True if this is a higher-level synthesized reflection (§4.2)


@dataclass
class MemoryStream:
    """Complete long-term memory store for one agent (§4.1).

    The stream grows without bound; retrieval selects which memories become
    context for the LLM at any given moment.
    """
    records: list[MemoryRecord] = field(default_factory=list)

    def add(self, content: str, timestamp: int, importance: float) -> MemoryRecord:
        rec = MemoryRecord(content, timestamp, importance, last_access=timestamp)
        self.records.append(rec)
        return rec


# ── Retrieval Scoring ─────────────────────────────────────────────────────────

def recency_score(record: MemoryRecord, current_time: int, decay: float = 0.99) -> float:
    """Exponential decay over time since last access (§4.1).

    paper formula: recency = decay^(Δt)  where Δt is hours since last retrieval
    """
    delta = current_time - record.last_access
    return decay ** delta


def relevance_score(record: MemoryRecord, query_embedding: list[float],
                    memory_embedding: list[float]) -> float:
    """Cosine similarity between query and memory embeddings (§4.1)."""
    dot   = sum(q * m for q, m in zip(query_embedding, memory_embedding))
    norm_q = math.sqrt(sum(q * q for q in query_embedding))
    norm_m = math.sqrt(sum(m * m for m in memory_embedding))
    if norm_q == 0 or norm_m == 0:
        return 0.0
    return dot / (norm_q * norm_m)


def retrieval_score(record: MemoryRecord, current_time: int,
                    relevance: float) -> float:
    """Weighted sum of recency, importance, and relevance (§4.1).

    All three components are normalized to [0,1] before summing; equal weights
    are used in the paper's implementation.
    """
    recency    = recency_score(record, current_time)
    importance = record.importance / 10.0   # normalize 1–10 to [0,1]
    return recency + importance + relevance


def retrieve_top_k(stream: MemoryStream, current_time: int,
                   query_embedding: list[float],
                   memory_embeddings: list[list[float]],
                   k: int = 5) -> list[MemoryRecord]:
    """Return the k memories with the highest composite retrieval score (§4.1)."""
    scored = [
        (retrieval_score(rec, current_time, relevance_score(rec, query_embedding, emb)), rec)
        for rec, emb in zip(stream.records, memory_embeddings)
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    for _, rec in scored[:k]:
        rec.last_access = current_time
    return [rec for _, rec in scored[:k]]


# ── Reflection ────────────────────────────────────────────────────────────────

@dataclass
class ReflectionTrigger:
    """Reflection fires when accumulated importance exceeds a threshold (§4.2).

    The paper uses a threshold of 150 total importance points since the last
    reflection pass.  When triggered, the LLM is asked to generate insights
    from the most important recent memories.
    """
    threshold:              float = 150.0
    accumulated_importance: float = 0.0

    def should_reflect(self) -> bool:
        return self.accumulated_importance >= self.threshold

    def record_observation(self, importance: float) -> None:
        self.accumulated_importance += importance

    def reset(self) -> None:
        self.accumulated_importance = 0.0


@dataclass
class Reflection(MemoryRecord):
    """A higher-level insight synthesized from a cluster of recent memories (§4.2).

    Reflections are themselves added to the memory stream with their own importance
    scores, enabling multi-level abstraction (reflections on reflections).
    Evidence contains the source memory records that motivated the insight.
    """
    evidence: list[MemoryRecord] = field(default_factory=list)

    def __init__(self, content: str, timestamp: int, importance: float,
                 evidence: list[MemoryRecord]) -> None:
        super().__init__(content, timestamp, importance, last_access=timestamp,
                         is_reflection=True)
        self.evidence = evidence


# ── Planning ──────────────────────────────────────────────────────────────────

@dataclass
class DailyPlan:
    """Coarse daily schedule generated each morning (§4.3).

    The LLM generates a broad hourly outline conditioned on the agent's
    identity description and most recent memories.  This plan is later
    decomposed recursively into finer-grained sub-tasks.
    """
    date:      int            # simulation day
    agent_id:  str
    outline:   list[str]      # e.g. ["wake up 6am", "eat breakfast 7am", "work 9am-12pm"]


@dataclass
class ActionPlan:
    """Fine-grained 5-minute action derived by recursive decomposition of DailyPlan (§4.3).

    paper: "the agent recursively decomposes the plan into finer-grained actions"
    """
    start_time: int           # simulation minutes from midnight
    duration:   int           # minutes
    description: str          # e.g. "Isabella Rodriguez is writing in her journal"
    location:   str           # target location in the Smallville world graph


# ── World Model ───────────────────────────────────────────────────────────────

@dataclass
class WorldNode:
    """Node in the hierarchical Smallville environment tree (§5, Fig.2).

    root → areas (house, cafe, park) → sub-areas (kitchen) → objects (stove).
    Each agent maintains a personal sub-graph of the parts of the world they
    have visited, keeping observed object states current.
    """
    name:     str
    status:   str = "idle"         # mutable object state; can be set by users or agents
    children: list[WorldNode] = field(default_factory=list)


# ── Agent Identity ─────────────────────────────────────────────────────────────

@dataclass
class AgentIdentity:
    """Seed description that bootstraps an agent's initial memory (§5.1, §3.1).

    The paragraph-length identity description is split on semicolons and each
    clause is inserted into the memory stream as an initial memory with a
    moderate importance score.
    """
    name:        str
    description: str   # the single natural-language paragraph authored per agent

    def seed_memories(self, timestamp: int = 0) -> list[MemoryRecord]:
        """Split description into clauses and create one MemoryRecord per clause."""
        clauses = [c.strip() for c in self.description.split(";") if c.strip()]
        return [MemoryRecord(c, timestamp, importance=5.0, last_access=timestamp)
                for c in clauses]


# ── Social Dynamics ────────────────────────────────────────────────────────────

class EmergentBehavior(NamedTuple):
    """Documented emergent social behavior from the Smallville experiment (§3.3)."""
    name:        str
    description: str


EMERGENT_BEHAVIORS: list[EmergentBehavior] = [
    EmergentBehavior(
        "information diffusion",
        "Agents spread news (Sam's mayoral candidacy) through natural conversation "
        "without explicit broadcast; information propagates organically (§3.3.1).",
    ),
    EmergentBehavior(
        "relationship memory",
        "Agents remember prior interactions and reference them in later conversations, "
        "forming ongoing relationships (§3.3.2).",
    ),
    EmergentBehavior(
        "coordination",
        "One agent's intent to throw a Valentine's Day party propagates via invitations; "
        "multiple agents self-organize to attend (§3.3.3).",
    ),
]


# ── Ablation Design ───────────────────────────────────────────────────────────

class AblationCondition:
    """Controlled ablations used to isolate the contribution of each component (§7.1)."""
    FULL              = "full"              # all three components active
    NO_MEMORY         = "no_memory"         # observation only; no retrieval, reflection, or planning
    NO_REFLECTION     = "no_reflection"     # memory + planning but no higher-level synthesis
    NO_PLANNING       = "no_planning"       # memory + reflection but no daily plan generation
    # Result: each component independently boosts believability scores in interview evaluation


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_memory_stream_and_retrieval() -> None:
    # illustrates how memories accumulate and are scored for retrieval (§4.1)
    stream = MemoryStream()
    stream.add("John chatted with Eddy about his music composition", timestamp=10, importance=7.0)
    stream.add("Isabella plans a Valentine's Day party",              timestamp=20, importance=9.0)
    stream.add("The pharmacy opened at 9 am",                         timestamp=5,  importance=3.0)
    assert len(stream.records) == 3
    high_importance = [r for r in stream.records if r.importance >= 7.0]
    assert len(high_importance) == 2


def test_example_reflection_trigger() -> None:
    # illustrates the importance-threshold trigger for reflection synthesis (§4.2)
    trigger = ReflectionTrigger(threshold=150.0)
    for _ in range(15):
        trigger.record_observation(10.0)  # 15 * 10 = 150
    assert trigger.should_reflect()
    trigger.reset()
    assert not trigger.should_reflect()


def test_example_daily_plan_to_action() -> None:
    # illustrates recursive plan decomposition: broad outline → 5-minute action (§4.3)
    daily = DailyPlan(
        date=1, agent_id="John Lin",
        outline=["wake up 6am", "eat breakfast 7am", "open pharmacy 9am"],
    )
    action = ActionPlan(
        start_time=540,          # 9 * 60 minutes
        duration=30,
        description="John Lin is opening the pharmacy counter at the Willow Market",
        location="Willow Market and Pharmacy",
    )
    assert action.start_time == 540
    assert "pharmacy" in daily.outline[2]


def test_example_seed_memories() -> None:
    # illustrates how the one-paragraph identity seeds the initial memory stream (§5.1)
    identity = AgentIdentity(
        name="John Lin",
        description="John Lin is a pharmacy shopkeeper; John Lin loves his family; "
                    "John Lin has known Sam Moore for a few years",
    )
    memories = identity.seed_memories(timestamp=0)
    assert len(memories) == 3
    assert all(m.timestamp == 0 for m in memories)


def test_example_world_graph() -> None:
    # illustrates the hierarchical world representation (§5, Fig.2)
    stove     = WorldNode("stove", status="turned on")
    kitchen   = WorldNode("kitchen", children=[stove])
    apartment = WorldNode("Isabella's apartment", children=[kitchen])
    # user can rewrite object state; agent perceives the change on next tick
    stove.status = "burning"
    assert apartment.children[0].children[0].status == "burning"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: actual LLM prompt templates (Appendix A) — long illustrative text, not structure
# uncovered: interview evaluation methodology (§7) — survey/Likert scoring, no code insight
# uncovered: Smallville Unity/Phaser engine integration (§5) — game-engine specifics
# uncovered: embedding model details — implementation choice, not architectural concept
