"""
Collins & Loftus (via Quillian 1966) — "A Spreading Activation Theory of Semantic Processing"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Semantic network structure
# ---------------------------------------------------------------------------

@dataclass
class Link:
    target: str        # concept node name
    criteriality: float    # how criterial this property is (0.0–1.0); §Extended Theory assumption 1
    accessibility: float   # how often/quickly activation travels this link; correlated but distinct


@dataclass
class ConceptNode:
    name: str
    links: list[Link] = field(default_factory=list)

    def add_link(self, target: str, criteriality: float = 0.5, accessibility: float = 0.5) -> None:
        self.links.append(Link(target=target, criteriality=criteriality, accessibility=accessibility))


class SemanticNetwork:
    """Directed graph of concept nodes connected by typed, weighted links.

    Quillian (1966): links carry criteriality tags; the full meaning of a
    concept is the whole network as accessed from its node.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, ConceptNode] = {}

    def add_concept(self, name: str) -> ConceptNode:
        if name not in self.nodes:
            self.nodes[name] = ConceptNode(name=name)
        return self.nodes[name]

    def add_link(
        self,
        source: str,
        target: str,
        criteriality: float = 0.5,
        accessibility: float = 0.5,
    ) -> None:
        src = self.add_concept(source)
        self.add_concept(target)
        src.add_link(target, criteriality=criteriality, accessibility=accessibility)


# ---------------------------------------------------------------------------
# Spreading activation — §Extended Theory processing assumptions 1–4
# ---------------------------------------------------------------------------

@dataclass
class ActivationTag:
    """Tag left at each node during spreading search; records path for reconstruction."""
    source: str         # starting concept that released this activation
    predecessor: str    # node immediately before this one on the path
    depth: int          # hops from source


def spread_activation(
    network: SemanticNetwork,
    starting_concepts: list[str],
    decay: float = 0.7,          # activation attenuated as it travels outward (assumption 1)
    threshold: float = 0.05,     # activation below this is too weak to propagate (assumption 4)
    max_depth: int = 5,
) -> dict[str, list[ActivationTag]]:
    """Breadth-first spreading activation from multiple starting nodes in parallel.

    Returns: mapping from node name → list of tags (one per source that reached it).

    Assumption 1: activation decreases with distance (modeled by decay ** depth).
    Assumption 4: intersection fires when summated activation reaches threshold.
    """
    # activation_at[node] = {source: strength}
    activation_at: dict[str, dict[str, float]] = {n: {} for n in network.nodes}
    tags: dict[str, list[ActivationTag]] = {n: [] for n in network.nodes}

    queue: deque[tuple[str, str, str, int, float]] = deque()
    # (current_node, source_concept, predecessor, depth, strength)
    for start in starting_concepts:
        if start in network.nodes:
            queue.append((start, start, start, 0, 1.0))

    while queue:
        node_name, source, pred, depth, strength = queue.popleft()
        if node_name not in network.nodes:
            continue
        if strength < threshold:
            continue
        # Record activation tag at this node
        tags[node_name].append(ActivationTag(source=source, predecessor=pred, depth=depth))
        activation_at[node_name][source] = max(
            activation_at[node_name].get(source, 0.0), strength
        )
        if depth >= max_depth:
            continue
        node = network.nodes[node_name]
        for link in node.links:
            # accessibility modulates effective travel strength (§extended assumptions)
            next_strength = strength * decay * link.accessibility
            queue.append((link.target, source, node_name, depth + 1, next_strength))

    return tags


def find_intersections(
    tags: dict[str, list[ActivationTag]],
    required_sources: list[str],
) -> list[str]:
    """Return nodes where activation from all required sources has converged.

    Quillian (1966): when a tag from another starting node is encountered an
    intersection has been found; the path can be reconstructed by following tags.
    """
    intersections: list[str] = []
    source_set = set(required_sources)
    for node, node_tags in tags.items():
        sources_reached = {t.source for t in node_tags}
        if source_set.issubset(sources_reached):
            intersections.append(node)
    return intersections


def test_example_spreading_activation() -> None:
    net = SemanticNetwork()
    # Canonical example: robin → bird → animal
    net.add_link("robin",  "bird",   criteriality=0.9, accessibility=0.9)   # superordinate link
    net.add_link("bird",   "animal", criteriality=0.9, accessibility=0.8)
    net.add_link("robin",  "fly",    criteriality=0.6, accessibility=0.7)   # characteristic property
    net.add_link("bird",   "fly",    criteriality=0.7, accessibility=0.8)
    net.add_link("canary", "bird",   criteriality=0.9, accessibility=0.85)
    net.add_link("canary", "yellow", criteriality=0.5, accessibility=0.6)

    # Searching between "canary" and "fly": activation from canary reaches "fly" via bird.
    # The "fly" node itself is also a starting point, so the intersection occurs at "fly".
    # (In the paper's BFS model, activation from both sources converges wherever a shared
    # node is first reached; here canary→bird→fly meets fly's own source tag.)
    tags = spread_activation(net, starting_concepts=["canary", "fly"])
    intersections = find_intersections(tags, required_sources=["canary", "fly"])
    assert "fly" in intersections


# ---------------------------------------------------------------------------
# Cognitive economy (weak theory) — §Common Misinterpretations
# ---------------------------------------------------------------------------

# Weak theory: properties stored at the most general level they apply.
# Inference is needed to retrieve a property from a specific instance.
# Retrieval time increases with hierarchical distance (Collins & Quillian 1969).

def retrieval_time_estimate(hierarchy_distance: int, base_ms: float = 100.0) -> float:
    """Predict RT for property verification as a function of semantic distance.

    Collins & Quillian (1969): RT increases ~75–100 ms per hierarchy level.
    """
    return base_ms + hierarchy_distance * 85.0   # milliseconds


def test_example_cognitive_economy() -> None:
    # "A robin can fly" — fly is stored at bird (1 hop up from robin)
    rt_fly = retrieval_time_estimate(hierarchy_distance=1)
    # "A robin is an animal" — animal is 2 hops up
    rt_animal = retrieval_time_estimate(hierarchy_distance=2)
    assert rt_animal > rt_fly


# ---------------------------------------------------------------------------
# Typicality and link accessibility — §Typicality and the Smith, Shoben & Rips model
# ---------------------------------------------------------------------------

# Accessibility of a superordinate link correlates with typicality ratings.
# Atypical instances (chicken → bird) have weaker superordinate links than
# typical instances (robin → bird), leading to slower categorization RT.

@dataclass
class TypicalityRecord:
    instance: str
    category: str
    typicality_rating: float   # 1.0 = maximally typical
    superordinate_accessibility: float   # mirrors typicality (§p. 481)


def predicted_categorization_rt(record: TypicalityRecord, base_ms: float = 300.0) -> float:
    """RT is inversely related to typicality / superordinate link accessibility."""
    # Low accessibility means activation must travel longer to reach threshold
    penalty = (1.0 - record.superordinate_accessibility) * 250.0
    return base_ms + penalty


def test_example_typicality() -> None:
    robin = TypicalityRecord("robin",   "bird", typicality_rating=0.9, superordinate_accessibility=0.9)
    chicken = TypicalityRecord("chicken","bird", typicality_rating=0.4, superordinate_accessibility=0.4)
    assert predicted_categorization_rt(robin) < predicted_categorization_rt(chicken)


# ---------------------------------------------------------------------------
# Decision strategies in categorization — §Table 1
# ---------------------------------------------------------------------------

def categorize(
    instance: str,
    category: str,
    network: SemanticNetwork,
    threshold_positive: float = 0.15,
    threshold_negative: float = 0.04,
) -> Optional[bool]:
    """Apply spreading activation to decide instance ∈ category.

    Returns True (yes), False (no), or None (insufficient information).
    Implements the superordinate-connection strategy from §Table 1.
    """
    tags = spread_activation(network, starting_concepts=[instance, category])
    intersections = find_intersections(tags, required_sources=[instance, category])

    if not intersections:
        # No-intersection strategy: answer "No" quickly
        return False

    # Evaluate summated activation strength at each intersection
    for node in intersections:
        node_tags = tags[node]
        sources = {t.source for t in node_tags}
        if instance in sources and category in sources:
            # Direct superordinate path found — positive decision
            return True

    return None  # exclusive-or or insufficient evidence


def test_example_categorization() -> None:
    net = SemanticNetwork()
    net.add_link("robin", "bird", criteriality=0.9, accessibility=0.9)
    result = categorize("robin", "bird", net)
    assert result is True

    net2 = SemanticNetwork()
    net2.add_concept("cafeteria")
    net2.add_concept("dog")
    # No shared path between cafeteria and dog → fast "No"
    result2 = categorize("cafeteria", "dog", net2)
    assert result2 is False


# ---------------------------------------------------------------------------
# Lexical network (separate from semantic network) — §Additional Structural Assumptions
# ---------------------------------------------------------------------------

# Assumption 6: names are stored in a phonemically organized lexical network,
# separate from the conceptual semantic network. Subjects can selectively prime
# the lexical, semantic, or both networks (§Loftus experiments).

@dataclass
class LexicalNode:
    word_form: str
    phoneme_features: list[str]      # e.g. ["b", "ɜː", "d"] for "bird"
    concept_pointer: Optional[str]   # links into semantic network


class LexicalNetwork:
    def __init__(self) -> None:
        self.nodes: dict[str, LexicalNode] = {}

    def add_word(self, word: str, phonemes: list[str], concept: Optional[str] = None) -> None:
        self.nodes[word] = LexicalNode(
            word_form=word, phoneme_features=phonemes, concept_pointer=concept
        )

    def neighbors_by_phoneme(self, word: str, overlap_threshold: int = 2) -> list[str]:
        """Return words sharing at least overlap_threshold phoneme features."""
        if word not in self.nodes:
            return []
        target_phonemes = set(self.nodes[word].phoneme_features)
        results: list[str] = []
        for other_word, node in self.nodes.items():
            if other_word == word:
                continue
            shared = len(target_phonemes & set(node.phoneme_features))
            if shared >= overlap_threshold:
                results.append(other_word)
        return results


def test_example_lexical_network() -> None:
    lex = LexicalNetwork()
    lex.add_word("bird",  ["b", "ɜː", "d"],       concept="bird")
    lex.add_word("birth", ["b", "ɜː", "θ"],       concept="birth")
    lex.add_word("word",  ["w", "ɜː", "d"],        concept="word")
    lex.add_word("apple", ["æ", "p", "ə", "l"],    concept="apple")

    neighbors = lex.neighbors_by_phoneme("bird", overlap_threshold=2)
    assert "birth" in neighbors
    assert "word" in neighbors
    assert "apple" not in neighbors


# uncovered: priming decay over time / intervening activity (assumptions 2–3) —
#            would require a simulation clock; structural point is clear from code
# uncovered: Wittgenstein strategy (comparison to known instances) —
#            requires a similarity metric over feature vectors; same core logic as Bayesian
# uncovered: exclusive-or categorization strategy — needs mutually-exclusive-link markup
#            on the network; secondary to the main spreading-activation contribution
# uncovered: SCHOLAR CAI system implementation — application, not the core theory
