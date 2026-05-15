"""
James Lighthill (1973) — "Artificial Intelligence: A General Survey"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

# ── ABC Taxonomy ───────────────────────────────────────────────────────────────

class AICategory(Enum):
    A = "Advanced Automation"          # paper §2: replace humans by machines for specific purposes
    B = "Bridge / Building Robots"     # paper §2: mimic human functions; links A and C
    C = "Computer-based CNS Research"  # paper §2: theoretical models of the central nervous system

# Topic-to-category mapping as Lighthill partitions the field (§2)
TOPIC_CATEGORIES: dict[str, AICategory] = {
    "pattern recognition":        AICategory.A,   # character / speech / image
    "speech recognition":         AICategory.A,
    "machine translation":        AICategory.A,
    "theorem proving":            AICategory.A,
    "information retrieval":      AICategory.A,
    "graph search":               AICategory.A,
    "decision making":            AICategory.A,
    "robot building":             AICategory.B,   # bridge activity (§2, category B)
    "eye-hand coordination":      AICategory.B,
    "scene analysis":             AICategory.B,
    "natural language in robots": AICategory.B,
    "neural net models":          AICategory.C,
    "visual cortex modelling":    AICategory.C,
    "associative recall":         AICategory.C,
    "psycholinguistics":          AICategory.C,
    "learning theory (CNS)":      AICategory.C,
}

# ── Combinatorial Explosion ────────────────────────────────────────────────────

@dataclass
class StateSpaceAnalysis:
    """
    Lighthill's central technical critique (§3): the combinatorial explosion.
    State-space (graph traversal) methods grow exponentially — the 'number of
    nodes that must be explored grows as some high power or even exponentially
    with the depth of search' (§3).
    """
    branching_factor: int      # average successor count per node
    depth: int                 # depth of search tree
    pruning_fraction: float    # fraction of nodes eliminated by heuristics (0–1)

    def naive_node_count(self) -> int:
        """Unpruned nodes visited: b^d (§3, combinatorial explosion)."""
        result: int = self.branching_factor ** self.depth
        return result

    def pruned_node_count(self) -> float:
        """
        After pruning, effective count scales by (1 - pruning_fraction) per level.
        Lighthill argues pruning does not tame the explosion for complex domains.
        """
        return self.naive_node_count() * ((1.0 - self.pruning_fraction) ** self.depth)

# ── Knowledge Base and Problem Solving Themes ─────────────────────────────────

@dataclass
class KnowledgeBase:
    """
    §2, category A: both dominant themes — knowledge storage and problem solving
    depend on the 'file structure' of the knowledge base.
    """
    facts: dict[str, object] = field(default_factory=dict)   # stored facts / data
    file_structure: str = "flat"                              # index organization strategy

    def retrieve(self, query: str) -> object | None:
        return self.facts.get(query)

# ── Research Area Assessment ───────────────────────────────────────────────────

@dataclass
class ResearchAreaVerdict:
    """
    Lighthill's per-area assessment structure (§3 and §4).
    Each topic is rated for past progress and future promise.
    """
    topic: str
    category: AICategory
    past_progress: str         # e.g. "good" | "disappointing" | "very disappointing"
    future_prospects: str      # e.g. "limited" | "promising" | "speculative"
    note: str = ""

LIGHTHILL_VERDICTS: Sequence[ResearchAreaVerdict] = [
    ResearchAreaVerdict(
        "printed character recognition",  AICategory.A,
        "good", "promising",
        "explicitly praised in §2 as a clear success",
    ),
    ResearchAreaVerdict(
        "speech recognition",             AICategory.A,
        "very disappointing", "limited",
        "cited in §3 as a major failure despite economic incentives",
    ),
    ResearchAreaVerdict(
        "machine translation",            AICategory.A,
        "very disappointing", "limited",
        "ALPAC report context; progress far below expectations",
    ),
    ResearchAreaVerdict(
        "robot building (category B)",    AICategory.B,
        "disappointing", "speculative",
        "Lighthill's strongest critique: bridge category lacks rigorous justification (§3)",
    ),
    ResearchAreaVerdict(
        "neural net / CNS modelling",     AICategory.C,
        "modest", "promising",
        "viewed as scientifically defensible within life sciences (§2)",
    ),
]

# ── Bridge-Category Critique ───────────────────────────────────────────────────

@dataclass
class BridgeCategoryArgument:
    """
    Lighthill's main structural critique (§3): category B (robots) is justified
    by its claimed ability to feed into A and C. Lighthill finds these arguments
    unconvincing — the 'table-top world' is too narrow to transfer to real A tasks,
    and the mimicry does not produce CNS insight.
    """
    claimed_benefit_to_A: str            # stated by AI researchers
    claimed_benefit_to_C: str
    lighthill_rebuttal_A: str            # Lighthill's counter (§3)
    lighthill_rebuttal_C: str

BRIDGE_CRITIQUE = BridgeCategoryArgument(
    claimed_benefit_to_A="generalised automation knowledge emerges from robot research",
    claimed_benefit_to_C="devices mimicking human functions assist CNS theory",
    lighthill_rebuttal_A=(
        "robots operate in toy 'table-top' or game universes too narrow "
        "to generalise to real-world automation problems (§3)"
    ),
    lighthill_rebuttal_C=(
        "mimicking a function sheds no guaranteed light on how the CNS achieves it; "
        "the same surface behaviour can arise from entirely different mechanisms (§3)"
    ),
)

# ── Report Structure ───────────────────────────────────────────────────────────

@dataclass
class LighthillReport:
    """Top-level structure mirroring the report's four sections."""
    section_1_introduction: str = "commission by Science Research Council; lay-person perspective"
    section_2_abc: dict[str, AICategory] = field(default_factory=lambda: dict(TOPIC_CATEGORIES))
    section_3_disappointments: list[ResearchAreaVerdict] = field(default_factory=list)
    section_4_future: str = "limited optimism for A and C; category B largely unjustified"

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_combinatorial_explosion() -> None:
    # illustrates why graph search fails at realistic depth (§3)
    chess_like = StateSpaceAnalysis(branching_factor=30, depth=10, pruning_fraction=0.9)
    naive  = chess_like.naive_node_count()   # 30^10 ≈ 6e14
    pruned = chess_like.pruned_node_count()  # still large despite 90% pruning
    assert naive > pruned
    assert pruned > 0

def test_example_category_lookup() -> None:
    # verifies that the ABC taxonomy covers all three categories
    categories = {v for v in TOPIC_CATEGORIES.values()}
    assert AICategory.A in categories
    assert AICategory.B in categories
    assert AICategory.C in categories

def test_example_knowledge_base_retrieval() -> None:
    kb = KnowledgeBase(facts={"mass_spectrometry": "chemical structure inference"})
    assert kb.retrieve("mass_spectrometry") is not None
    assert kb.retrieve("speech") is None

def test_example_bridge_critique() -> None:
    # confirms the rebuttal fields are populated (structural smoke-test)
    assert "table-top" in BRIDGE_CRITIQUE.lighthill_rebuttal_A
    assert "CNS" in BRIDGE_CRITIQUE.lighthill_rebuttal_C

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: specific game-playing programs (chess, draughts) — mentioned as examples of
#            category B universes; too anecdotal to model usefully in code
# uncovered: Lighthill's discussion of learning — treated as elusive; no formal model given
# uncovered: §4 future-possibilities timeline (25-year horizon) — speculative prose, not
#            a formal structure worth encoding
# uncovered: responses from AI researchers (Michie, McCarthy, etc.) included in the SRC
#            publication — outside Lighthill's own report text
