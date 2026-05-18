"""
Collins and Quillian (1969) — "Retrieval Time from Semantic Memory"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from typing import ClassVar


# ---------------------------------------------------------------------------
# Memory structure: hierarchical semantic network
# ---------------------------------------------------------------------------

@dataclass
class MemoryNode:
    """One node in a hierarchical semantic network (Fig. 1 in the paper)."""
    name: str
    superset: "MemoryNode | None" = None          # IS-A link; following it costs ~75 ms per level
    properties: set[str] = field(default_factory=set)  # properties stored directly at this node


def build_animal_hierarchy() -> dict[str, MemoryNode]:
    """Construct the 3-level hierarchy illustrated in Fig. 1 (animal → bird → canary)."""
    animal = MemoryNode("animal", superset=None, properties={"has skin", "can move", "eats", "breathes"})
    bird   = MemoryNode("bird",   superset=animal, properties={"has wings", "can fly", "has feathers"})
    canary = MemoryNode("canary", superset=bird,   properties={"can sing", "is yellow"})
    ostrich = MemoryNode("ostrich", superset=bird, properties={"has long thin legs", "is tall", "cannot fly"})
    return {"animal": animal, "bird": bird, "canary": canary, "ostrich": ostrich}


# ---------------------------------------------------------------------------
# Retrieval: walking the hierarchy to verify a sentence
# ---------------------------------------------------------------------------

def retrieve_property(start: MemoryNode, target_property: str) -> tuple[bool, int]:
    """
    Simulate the model's property-retrieval process.

    Traverses upward through superset links until the property is found or
    the root is reached.  Returns (found, levels_traversed).

    Paper §introduction: levels_traversed maps to reaction-time cost.
    """
    node: MemoryNode | None = start
    levels = 0
    while node is not None:
        if target_property in node.properties:
            return True, levels
        node = node.superset
        levels += 1
    return False, levels


def classify_sentence(
    instance: MemoryNode,
    property_or_superset: str,
    kind: str,  # "P" (property) or "S" (superset)
) -> tuple[str, int]:
    """
    Assign a sentence type label (P0/P1/P2 or S0/S1/S2) and predict RT cost.

    Paper §introduction: labels encode number of superset-traversal steps.
    """
    if kind == "P":
        found, levels = retrieve_property(instance, property_or_superset)
        label = f"P{levels}" if found else "false"
        return label, levels

    # Superset check: count links from instance up to named superset
    node: MemoryNode | None = instance
    levels = 0
    while node is not None:
        if node.name == property_or_superset:
            return f"S{levels}", levels
        node = node.superset
        levels += 1
    return "false", levels


# ---------------------------------------------------------------------------
# RT prediction model
# ---------------------------------------------------------------------------

# Empirically estimated timing constants (paper §Results and Discussion)
LEVEL_TRAVERSAL_MS: float  = 75.0   # time to move one superset link upward
PROPERTY_RETRIEVAL_MS: float = 225.0  # additional time when a property is found at the target node

def predict_rt_ms(sentence_label: str) -> float:
    """
    Return predicted reaction time for a true sentence given its label.

    Paper §introduction: RT = baseline + levels * LEVEL_TRAVERSAL_MS
    Property sentences add PROPERTY_RETRIEVAL_MS on top of traversal cost.
    """
    if sentence_label.startswith("S"):
        levels = int(sentence_label[1])
        return levels * LEVEL_TRAVERSAL_MS
    elif sentence_label.startswith("P"):
        levels = int(sentence_label[1])
        return levels * LEVEL_TRAVERSAL_MS + PROPERTY_RETRIEVAL_MS
    return 0.0


# ---------------------------------------------------------------------------
# False-sentence hypotheses (§Deciding a Sentence is False)
# ---------------------------------------------------------------------------

def contradiction_hypothesis(instance: MemoryNode, stated_property: str) -> bool:
    """
    Return True if a direct contradiction is found at any level.

    Paper §Deciding a Sentence is False: the Contradiction Hypothesis predicts
    that RT for false P sentences should mirror the level structure of true ones.
    Experimental data showed this effect was negligibly small (7 ms), disconfirming
    the hypothesis as the primary mechanism.
    """
    node: MemoryNode | None = instance
    while node is not None:
        # A "contradiction" here is a property that explicitly negates the stated one.
        # We model this coarsely: if the node stores "cannot X" for "can X".
        negated = stated_property.replace("can ", "cannot ")
        if negated in node.properties:
            return True
        node = node.superset
    return False


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_example_hierarchy_retrieval() -> None:
    nodes = build_animal_hierarchy()
    canary = nodes["canary"]

    # P0: property stored directly at the node — 0 levels traversed
    found, levels = retrieve_property(canary, "can sing")
    assert found and levels == 0, "P0: 'can sing' should be at the canary node"

    # P1: property stored one level up (bird) — 1 level traversed
    found, levels = retrieve_property(canary, "can fly")
    assert found and levels == 1, "P1: 'can fly' should be found at bird level"

    # P2: property stored two levels up (animal) — 2 levels traversed
    found, levels = retrieve_property(canary, "has skin")
    assert found and levels == 2, "P2: 'has skin' should be found at animal level"


def test_example_sentence_labels() -> None:
    nodes = build_animal_hierarchy()
    canary = nodes["canary"]

    label, levels = classify_sentence(canary, "can sing", "P")
    assert label == "P0" and levels == 0

    label, levels = classify_sentence(canary, "can fly", "P")
    assert label == "P1" and levels == 1

    label, levels = classify_sentence(canary, "is a bird", "S")
    # classify_sentence for superset looks for node.name == "is a bird" which won't match;
    # caller should pass the target node name directly
    label, levels = classify_sentence(canary, "bird", "S")
    assert label == "S1" and levels == 1

    label, levels = classify_sentence(canary, "animal", "S")
    assert label == "S2" and levels == 2


def test_example_rt_predictions() -> None:
    # Paper's predicted RT ordering: P0 < P1 < P2, S1 < S2, and S < P at each level
    assert predict_rt_ms("P0") < predict_rt_ms("P1") < predict_rt_ms("P2")
    assert predict_rt_ms("S1") < predict_rt_ms("S2")
    # Property sentences take longer than superset sentences at same level
    assert predict_rt_ms("S1") < predict_rt_ms("P1")


def test_example_ostrich_exception() -> None:
    """
    Exceptions stored at lower levels override upward inheritance.

    Paper §introduction: 'An ostrich cannot fly' is stored directly at the
    ostrich node to block the inference that would otherwise propagate from bird.
    """
    nodes = build_animal_hierarchy()
    ostrich = nodes["ostrich"]

    # "cannot fly" is stored at the ostrich node itself — retrieved at level 0
    found, levels = retrieve_property(ostrich, "cannot fly")
    assert found and levels == 0

    # "can fly" (from bird) would be found at level 1, but the explicit exception
    # at level 0 takes precedence in any correct implementation
    found_fly, fly_levels = retrieve_property(ostrich, "can fly")
    assert found_fly and fly_levels == 1  # still findable; exception handling is caller's job


# uncovered: spreading-activation parallel search — paper §assumptions mentions properties
#            and superset traversal run in parallel; modelling this needs a scheduler
# uncovered: false-sentence RT variance — paper discusses larger SD for false sentences,
#            requires stochastic simulation not relevant to the structural model
# uncovered: experimental ANOVA results — statistical analysis of RT data across 3 experiments;
#            no code insight added beyond what the prediction model captures
# uncovered: Search and Destroy Hypothesis — requires counting shared paths between nodes;
#            the qualitative account is captured in contradiction_hypothesis stub
