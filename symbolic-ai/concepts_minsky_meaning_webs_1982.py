"""
Marvin Minsky (1982) — "Why People Think Computers Can't"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Sequence

# ── Do-Now vs Do-If-Needed Programming ────────────────────────────────────────

class ProgrammingParadigm:
    """
    Minsky's historical taxonomy of AI programming approaches (§ Problem Solving).
    - do_now:     explicit sequential lists of commands (BASIC, FORTRAN)
    - do_if_needed: condition-triggered rules; programs exceed programmer anticipation
                  (GPS / Newell-Shaw-Simon means-ends analysis, late 1950s)
    - do_sensible: pattern-matching over memory to decide next action (current AI, 1982)
    """
    DO_NOW         = "do now"           # BASIC / FORTRAN era
    DO_IF_NEEDED   = "do if needed"     # GPS, means-ends analysis
    DO_SENSIBLE    = "do something sensible"  # pattern-match over memory

@dataclass
class MeansEndsRule:
    """
    GPS-style production rule (§ Problem Solving):
    'If the difference between what you have and what you want is of kind D,
    then try to change that difference by using method M.'
    """
    difference_kind: str   # paper: 'kind D'
    method: str            # paper: 'method M'

SAMPLE_MEANS_ENDS_RULES: Sequence[MeansEndsRule] = [
    MeansEndsRule("object-not-at-goal-location", "move-object"),
    MeansEndsRule("operator-not-applicable",     "transform-to-applicable-form"),
    MeansEndsRule("goal-not-achieved",           "apply-relevant-operator"),
]

# ── Creativity as Ordinary Thinking ───────────────────────────────────────────

@dataclass
class GeniusModel:
    """
    Minsky's anti-mystical account of creativity (§ Can Machines Be Creative?):
    genius is a combination of ordinary ingredients, not a magical 'gift'.
    """
    intense_concern_with_subject: bool    = True
    high_proficiency_in_subject: bool     = True   # paper: 'craftsmanship'
    self_confidence_against_peers: bool   = True   # paper: 'stubbornness'
    common_sense: bool                    = True
    higher_order_learning_skills: bool    = True   # paper: 'tricks of higher-order expertise'
    note: str = (
        "any ordinary person who understands an ordinary conversation has most of "
        "what geniuses have; the difference is degree, not kind"
    )

# ── Meaning as Web of Processes ───────────────────────────────────────────────

@dataclass
class MeaningNode:
    """
    A concept in Minsky's 'web of meaning' (§ Webs of Meaning).
    Meaning is not a single definition but a set of processes (tricks) that
    mutually support each other. Each node links to related nodes.
    """
    label: str
    # paper: 'webs of circular definitions — each gives meaning to the rest'
    linked_to: list[str] = field(default_factory=list)
    processes: list[str] = field(default_factory=list)  # ways to use / recognise the concept

    @property
    def meaning_strength(self) -> int:
        """
        More links and processes = richer meaning.
        Paper: 'the more such links, the more a thing will mean to us'.
        """
        return len(self.linked_to) + len(self.processes)

# Example: Minsky's analysis of what 'Three' means (§ Webs of Meaning)
THREE_NODE = MeaningNode(
    label="Three",
    linked_to=["One", "Two", "Four", "Five", "counting", "matching", "groups"],
    processes=[
        "recite sequence and touch each object once",      # ordinal counting
        "match against a standard set of three objects",   # one-to-one correspondence
        "group as Two + One",                              # decomposition
        "use familiar visual shape (triangle, etc.)",      # perceptual recognition
    ],
)

# ── Chain vs Web Knowledge Structures ─────────────────────────────────────────

@dataclass
class KnowledgeStructure:
    """
    Minsky contrasts two knowledge organisation styles (§ Castles in the Air):
    - chain: each definition depends on as few others as possible (mathematics style)
      fragile — a single broken link collapses the whole
    - web:   multiply-connected; when one path fails, others remain
      robust — better for ordinary thought and AI systems
    """
    style: str   # "chain" | "web"
    robustness: str   # "low (fragile)" | "high (robust)"
    suitable_for: str

CHAIN_KNOWLEDGE = KnowledgeStructure(
    style="chain",
    robustness="low (fragile) — collapses at weakest link",
    suitable_for="mathematics, formal proofs (fragility is a feature: errors surface immediately)",
)
WEB_KNOWLEDGE = KnowledgeStructure(
    style="web",
    robustness="high (robust) — alternative routes available when one fails",
    suitable_for="ordinary cognition, AI systems, child learning",
)

@dataclass
class SemanticNetwork:
    """
    A simple multiply-connected meaning web (paper: knowledge-nets).
    Each concept maps to its neighbours and associated process-handles.
    """
    nodes: dict[str, MeaningNode] = field(default_factory=dict)

    def add(self, node: MeaningNode) -> None:
        self.nodes[node.label] = node

    def reachable(self, start: str, target: str, visited: set[str] | None = None) -> bool:
        """Can we reach target from start through the web? (models 'switching meanings')"""
        if visited is None:
            visited = set()
        if start == target:
            return True
        visited.add(start)
        node = self.nodes.get(start)
        if node is None:
            return False
        for neighbour in node.linked_to:
            if neighbour not in visited:
                if self.reachable(neighbour, target, visited):
                    return True
        return False

# ── Why Rigid Definitions Fail ─────────────────────────────────────────────────

@dataclass
class DefinitionTrap:
    """
    Minsky's critique of 'clear and simple logic definitions' for machine knowledge
    (§ Castles in the Air).
    Russell-Whitehead set theory tried to give numbers perfect definitions —
    led to paradox, and was impractical for everyday cognition.
    """
    approach: str
    failure_mode: str
    minsky_alternative: str

LOGIC_DEFINITION_TRAP = DefinitionTrap(
    approach="single, rigid, formal definitions for each concept",
    failure_mode=(
        "paradox (Russell's set-of-all-sets); impracticality for common sense; "
        "breaks at any contradiction instead of routing around it"
    ),
    minsky_alternative=(
        "multiply-connected meaning webs; accept contradictions; "
        "'make our machines that careful' rather than demanding consistency"
    ),
)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_meaning_strength_scales_with_connections() -> None:
    # a well-connected node is richer in meaning than an isolated one
    rich  = MeaningNode("five", linked_to=["four", "six", "pentagon"],
                        processes=["count", "match", "group-2-and-3"])
    poor  = MeaningNode("glorp", linked_to=[], processes=[])
    assert rich.meaning_strength > poor.meaning_strength

def test_example_web_reachability() -> None:
    net = SemanticNetwork()
    net.add(MeaningNode("Three", linked_to=["counting", "matching"]))
    net.add(MeaningNode("counting", linked_to=["numbers"]))
    net.add(MeaningNode("matching", linked_to=["numbers"]))
    net.add(MeaningNode("numbers", linked_to=[]))
    assert net.reachable("Three", "numbers")
    assert not net.reachable("Three", "justice")

def test_example_means_ends_rule_lookup() -> None:
    rule_map = {r.difference_kind: r.method for r in SAMPLE_MEANS_ENDS_RULES}
    assert rule_map["goal-not-achieved"] == "apply-relevant-operator"

def test_example_chain_vs_web_robustness() -> None:
    assert "fragile" in CHAIN_KNOWLEDGE.robustness
    assert "robust"  in WEB_KNOWLEDGE.robustness

def test_example_genius_model_all_ordinary() -> None:
    g = GeniusModel()
    # Minsky's point: all components are individually ordinary
    assert g.intense_concern_with_subject
    assert g.high_proficiency_in_subject
    assert g.common_sense

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: STUDENT (Bobrow 1965) word-problem solver — described as an example
#            of 'understanding through tricks'; would require its own algebra-parsing
#            simulation which is not the paper's contribution
# uncovered: Russell-Whitehead paradoxes in detail — mathematical existence arguments;
#            code would not add insight
# uncovered: evolutionary / genetic argument for rarity of genius (§ Can Machines Be
#            Creative?) — speculative biology, not a computational structure
# uncovered: analogy-based reasoning systems (briefly mentioned as too-few researchers)
#            — not formalised in the paper
