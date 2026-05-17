"""
Garcez & Lamb (2020) — "Neurosymbolic AI: The 3rd Wave"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from enum import Enum, auto
from typing import NamedTuple

import numpy as np

# ── Kautz Taxonomy of Neurosymbolic Integration ────────────────────────────────
# (§3, "A taxonomy for neurosymbolic AI" introduced at AAAI-2020)

class NeurosymbolicType(Enum):
    """
    Henry Kautz's six-type taxonomy presented at AAAI-2020.

    Type 1 — Symbolic_Neuro_Symbolic: standard deep learning (input/output as symbols)
    Type 2 — Symbolic_Neuro:          hybrid, NN loosely coupled with symbolic solver
    Type 3 — Neuro_Semicolon_Symbolic: NN + symbolic solve complementary tasks
    Type 4 — Neuro_Colon_Symbolic:    symbolic knowledge compiled into NN training set
    Type 5 — Neuro_Symbolic:          symbolic rules as tensor embeddings (soft constraints)
    Type 6 — Neuro_Bracket_Symbolic:  fully integrated; symbolic reasoning inside neural engine
    """
    TYPE_1 = auto()   # standard DL; e.g. NMT treating text tokens as symbols
    TYPE_2 = auto()   # AlphaGo: NN + Monte Carlo tree search
    TYPE_3 = auto()   # deepProbLog, Neuro-Symbolic Concept Learner
    TYPE_4 = auto()   # symbolic knowledge compiled into weights; Logical Neural Nets
    TYPE_5 = auto()   # Logic Tensor Networks; tensorization methods
    TYPE_6 = auto()   # target: combinatorial reasoning inside neural engine


def classify_system(system_name: str) -> NeurosymbolicType:
    """
    Heuristic classifier using examples from §3 of the paper.

    In the paper the taxonomy is informal; this function illustrates the
    qualitative distinctions rather than providing a definitive algorithm.
    """
    mapping = {
        "AlphaGo":                  NeurosymbolicType.TYPE_2,
        "deepProbLog":              NeurosymbolicType.TYPE_3,
        "NeuroSymbolicConceptLearner": NeurosymbolicType.TYPE_3,
        "LogicTensorNetworks":      NeurosymbolicType.TYPE_5,
        "TensorProductRepresentations": NeurosymbolicType.TYPE_5,
        "LogicalNeuralNetworks":    NeurosymbolicType.TYPE_4,
        "NeuralTheoremProver":      NeurosymbolicType.TYPE_6,
    }
    return mapping.get(system_name, NeurosymbolicType.TYPE_1)


# ── Distributed vs. Localist Representation ────────────────────────────────────
# (§3 "Distributed and Localist Representation")

class RepresentationType(Enum):
    """
    Core axis of the paper's representational analysis (§3).

    DISTRIBUTED: continuous vectors; used by neural networks
    LOCALIST:    discrete identifiers; used by symbolic systems
    """
    DISTRIBUTED = "distributed"
    LOCALIST    = "localist"


def representation_strengths(rep: RepresentationType) -> dict[str, bool]:
    """
    Table of complementary strengths — directly from §3 and §4 summaries.

    Neural (distributed) excels at learning, handles noise, grounds symbols.
    Symbolic (localist) excels at reasoning, extrapolation, explainability.
    """
    if rep == RepresentationType.DISTRIBUTED:
        return {
            "gradient_learning": True,
            "noise_robustness": True,
            "symbol_grounding": True,
            "extrapolation": False,
            "explainability": False,
            "universal_quantification": False,  # hard to learn ∀xP(x)
        }
    return {
        "gradient_learning": False,
        "noise_robustness": False,
        "symbol_grounding": False,
        "extrapolation": True,
        "explainability": True,
        "universal_quantification": True,   # easy to reason; hard for NNs
    }


# ── Universal vs. Existential Quantification Duality ───────────────────────────
# (§5 "Challenges for the Principled Combination of Reasoning and Learning")

def learn_existential(examples: list[str], predicate_name: str) -> str | None:
    """
    Illustrates ∃xP(x): trivial to learn — just find one positive example.

    The paper notes "∃xP(x) is easy to learn from data by identifying at least
    one case P(a)".
    """
    for ex in examples:
        if ex:                    # any truthy example satisfies the existential
            return ex             # witness for ∃xP(x)
    return None


def reason_universal(rule: str, instances: list[str]) -> list[str]:
    """
    Illustrates ∀xP(x) reasoning: apply rule to all known instances.

    The paper notes this is "easy to reason about" symbolically but "hard to
    learn from data" (requires exposure to all possible instances of x).
    """
    # Symbolic reasoning over a universally quantified rule is just enumeration
    return [f"apply({rule}, {inst})" for inst in instances]


# ── Neurosymbolic Cycle: Compiler + Decompiler ─────────────────────────────────
# (§3 "Forms of Neurosymbolic Integration")

class NetworkWeights(NamedTuple):
    """Simplified representation of learned neural network parameters."""
    layers: list[np.ndarray]


class LogicRules(NamedTuple):
    """Simplified symbolic representation extracted from or compiled into a NN."""
    rules: list[str]    # e.g. ["A → B", "B ∧ C → D"]
    confidences: list[float]  # confidence value per rule (§5, "knows when it does not know")


def compile_rules_to_weights(rules: LogicRules, dim: int = 8) -> NetworkWeights:
    """
    Neural-symbolic compiler: encode prior knowledge as initial network weights (§3).

    "Logic can be seen as a language with which to compile a neural network."
    In the full CILP/C5 approach, Horn clause rules set up initial weights with
    correctness guarantees; here we illustrate the concept with random init.
    """
    layers: list[np.ndarray] = []
    rng = np.random.default_rng(sum(len(r) for r in rules.rules))
    for _ in rules.rules:
        layers.append(rng.standard_normal((dim, dim)) * 0.01)  # prior-guided init
    return NetworkWeights(layers=layers)


def decompile_weights_to_rules(weights: NetworkWeights, threshold: float = 0.5) -> LogicRules:
    """
    Neural-symbolic decompiler: extract symbolic descriptions from trained weights (§3, §5 XAI).

    "A decompiler whenever symbolic descriptions are extracted from a trained network."
    In practice, algorithms like CILP-pp or the RBM rule extractor (§5) do this extraction.
    Here we illustrate the concept: weights above threshold become positive rule atoms.
    """
    rules: list[str] = []
    confidences: list[float] = []
    for i, layer in enumerate(weights.layers):
        strong = float(np.mean(np.abs(layer)))
        conf = float(1.0 / (1.0 + math.exp(-strong * 5.0)))  # sigmoid scaling
        rules.append(f"rule_{i}(X, Y) :- feature_{i}(X, Y)")
        confidences.append(conf)
    return LogicRules(rules=rules, confidences=confidences)


# ── Pearl's Three-Level Causal Hierarchy in Neurosymbolic AI ───────────────────
# (§5 "Pearl's Causal Hierarchy")

class CausalLevel(Enum):
    """
    Pearl's 3-level hierarchy (§5).

    The paper argues neurosymbolic AI can satisfy all three levels,
    unlike pure statistical ML which stays at the association level.
    """
    ASSOCIATION      = 1  # P(y|x)          — standard ML
    INTERVENTION     = 2  # P(y|do(x))      — requires causal model
    COUNTERFACTUAL   = 3  # P(y_x | x', y') — retrospective reasoning


def capability_at_level(system_type: NeurosymbolicType, level: CausalLevel) -> bool:
    """
    Qualitative assessment from §5: can system_type address Pearl's causal level?

    Pure neural (Type 1-2) handles association well; neurosymbolic systems with
    symbolic extraction can in principle handle intervention and counterfactuals
    by querying the extracted symbolic description.
    """
    if level == CausalLevel.ASSOCIATION:
        return True   # all systems handle association
    if level == CausalLevel.INTERVENTION:
        return system_type.value >= NeurosymbolicType.TYPE_3.value
    # counterfactual requires symbolic descriptions (§5: "once A→B is associated with NN")
    return system_type.value >= NeurosymbolicType.TYPE_4.value


# ── XAI: Fidelity of Explanations ─────────────────────────────────────────────
# (§5 "A Note about Explainable AI")

def fidelity(
    model_predictions: list[float],
    explanation_predictions: list[float],
) -> float:
    """
    Fidelity: accuracy of the extracted knowledge w.r.t. the neural network (§5).

    "High fidelity is therefore fundamental whenever a student model is to be
    claimed to offer a good explanation for a (more complex) teacher model."

    Measured as mean absolute agreement between explanation outputs and model outputs.
    """
    assert len(model_predictions) == len(explanation_predictions)
    n = len(model_predictions)
    if n == 0:
        return 1.0
    total: float = 0.0
    for mp, ep in zip(model_predictions, explanation_predictions):
        total += 1.0 - abs(mp - ep)
    return total / n


# ── Five Ingredients of Neurosymbolic AI ──────────────────────────────────────
# (§6 "Ingredients of neurosymbolic AI")

NEUROSYMBOLIC_INGREDIENTS: list[str] = [
    "gradient_based_optimization",    # deep learning backbone (System 1 / fast)
    "modularity",                     # separate concerns; easier rule extraction
    "symbolic_language",              # first-order logic as canonical representation
    "reasoning",                      # exact or approximate; inside or outside NN
    "constraint_satisfaction",        # symbolic rules as constraints on further learning
]


def test_kautz_taxonomy() -> None:
    assert classify_system("AlphaGo") == NeurosymbolicType.TYPE_2
    assert classify_system("LogicTensorNetworks") == NeurosymbolicType.TYPE_5
    assert classify_system("unknown") == NeurosymbolicType.TYPE_1


def test_representation_strengths() -> None:
    dist = representation_strengths(RepresentationType.DISTRIBUTED)
    loca = representation_strengths(RepresentationType.LOCALIST)
    assert dist["gradient_learning"] is True
    assert dist["extrapolation"] is False
    assert loca["extrapolation"] is True
    assert loca["gradient_learning"] is False


def test_quantification_duality() -> None:
    # existential: trivially satisfied by first example
    witness = learn_existential(["cat", "dog"], "has_animal")
    assert witness == "cat"

    # universal: reasoning applies rule to all instances
    conclusions = reason_universal("ancestor(X,Y):-parent(X,Y)", ["alice", "bob"])
    assert len(conclusions) == 2


def test_neurosymbolic_cycle() -> None:
    rules = LogicRules(
        rules=["smoker(X)→healthy(X)", "friend(X,Y)→smoker(X)↔smoker(Y)"],
        confidences=[0.9, 0.7],
    )
    weights = compile_rules_to_weights(rules)
    extracted = decompile_weights_to_rules(weights)
    assert len(extracted.rules) == len(rules.rules)
    assert all(0.0 <= c <= 1.0 for c in extracted.confidences)


def test_causal_hierarchy() -> None:
    pure_nn = NeurosymbolicType.TYPE_1
    ns_type4 = NeurosymbolicType.TYPE_4

    assert capability_at_level(pure_nn,  CausalLevel.ASSOCIATION)    is True
    assert capability_at_level(pure_nn,  CausalLevel.INTERVENTION)   is False
    assert capability_at_level(ns_type4, CausalLevel.COUNTERFACTUAL) is True


def test_fidelity() -> None:
    preds = [0.9, 0.1, 0.8]
    expl  = [0.85, 0.15, 0.75]
    f = fidelity(preds, expl)
    assert 0.0 <= f <= 1.0
    # perfect explanation → fidelity = 1
    assert math.isclose(fidelity([0.5, 0.5], [0.5, 0.5]), 1.0)


def test_ingredients_complete() -> None:
    assert len(NEUROSYMBOLIC_INGREDIENTS) == 5


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: CILP / C5 neural-symbolic compiler proofs of correctness — formal guarantees; not codeable without full logic engine
# uncovered: Markov logic network inference — probabilistic; needs full MLN library
# uncovered: Nonmonotonic / modal logic embedding in recurrent networks — requires NSCS theorem proofs (§4)
# uncovered: RBM rule extraction algorithm (§5 Tran & Garcez) — deep belief network specific
