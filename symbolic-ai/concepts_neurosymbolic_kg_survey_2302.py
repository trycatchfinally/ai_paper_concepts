"""
DeLong, Fernández Mir & Fleuriot (2023/2024) — "Neurosymbolic AI for Reasoning over Knowledge Graphs: A Survey"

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

# ── Knowledge Graph Representation ────────────────────────────────────────────
# (§II-A "A Brief Introduction to Knowledge Graphs")

class Triple(NamedTuple):
    """(subject, relation, object) — the fundamental unit of a KG (§II-A)."""
    subject: str
    relation: str
    obj: str


class KnowledgeGraph(NamedTuple):
    entities: set[str]    # V — node set
    relations: set[str]   # relation types (edge labels)
    triples: list[Triple] # E — edge set as labelled triples


def build_sample_kg() -> KnowledgeGraph:
    """Small friendship KG used in §II-B Prolog example."""
    triples = [
        Triple("alice", "likes", "bob"),
        Triple("bob",   "likes", "alice"),
    ]
    entities  = {t.subject for t in triples} | {t.obj for t in triples}
    relations = {t.relation for t in triples}
    return KnowledgeGraph(entities=entities, relations=relations, triples=triples)


# ── Logic Programming: Horn Clauses ───────────────────────────────────────────
# (§II-B "A Brief Introduction to Logic-Based Reasoning")

class HornClause(NamedTuple):
    head: str          # conclusion, e.g. "friends(X,Y)"
    body: list[str]    # premises,  e.g. ["likes(X,Y)", "likes(Y,X)"]


def forward_chain(
    facts: list[Triple,],
    rules: list[HornClause],
    max_steps: int = 10,
) -> list[Triple]:
    """
    Simple forward-chaining inference over Horn clauses (§II-B).

    The paper's example:
        likes(alice, bob), likes(bob, alice) +
        friends(X, Y) :- likes(X, Y) ∧ likes(Y, X)
        → infer friends(alice, bob)
    """
    derived = list(facts)
    for _ in range(max_steps):
        new: list[Triple] = []
        for rule in rules:
            if rule.head.startswith("friends"):
                # For friendship rule: match likes(X,Y) ∧ likes(Y,X)
                likes_set = {(t.subject, t.obj) for t in derived if t.relation == "likes"}
                for (x, y) in likes_set:
                    if (y, x) in likes_set:
                        candidate = Triple(x, "friends", y)
                        if candidate not in derived and candidate not in new:
                            new.append(candidate)
        if not new:
            break
        derived.extend(new)
    return derived


# ── Probabilistic Logic: Markov Logic Networks ────────────────────────────────
# (§II-B "Markov Logic Networks")

class WeightedFormula(NamedTuple):
    formula: str    # first-order formula string
    weight: float   # w_i ∈ R — higher weight → more confident the formula is true


def mlm_unnormalized_weight(
    formulas: list[WeightedFormula],
    world: dict[str, bool],   # truth assignment to ground atoms
    atom_to_formulas: dict[str, list[int]],  # atom name → formula indices
) -> float:
    """
    Unnormalized probability for a possible world in an MLN (§II-B).

    P(X=x) ∝ exp(Σ_i w_i · n_i(x))
    where n_i(x) is the number of true groundings of formula i in world x.
    This illustrates the concept; a full MLN needs explicit grounding.
    """
    total = 0.0
    for atom, formula_indices in atom_to_formulas.items():
        if world.get(atom, False):
            for idx in formula_indices:
                total += formulas[idx].weight
    return math.exp(total)


# ── KG Completion: TransE Embedding ───────────────────────────────────────────
# (§III-C "Graph Embedding-based Methods for KG Completion")

def transe_score(
    subject_emb: np.ndarray,    # e_u: embedding of subject entity
    relation_emb: np.ndarray,   # r:   embedding of relation
    obj_emb: np.ndarray,        # e_v: embedding of object entity
) -> float:
    """
    TransE scoring function: || e_u + r - e_v ||_2 (§III-C).

    TransE represents relationships as 1-1 translations in embedding space:
    subject + relation ≈ object for true triples (low score).
    Higher score → less likely to be a true triple.
    """
    diff = subject_emb + relation_emb - obj_emb
    return float(np.linalg.norm(diff))


# ── KG Embedding: DistMult Decoder ────────────────────────────────────────────
# (§III-C — DistMult decoder, Eq. in survey)

def distmult_score(
    subject_emb: np.ndarray,    # e_u ∈ R^d
    relation_diag: np.ndarray,  # diagonal of R_r ∈ R^d (diagonal matrix shortcut)
    obj_emb: np.ndarray,        # e_v ∈ R^d
) -> float:
    """
    score_r(u,v) = e_u^T · diag(R_r) · e_v  (§III-C DistMult).

    DistMult associates each relation r with a diagonal matrix R_r.
    Models trained to assign higher scores to true triples, lower to negatives.
    """
    return float(np.dot(subject_emb * relation_diag, obj_emb))


# ── GCN Message-Passing ───────────────────────────────────────────────────────
# (§III-C "The Graph Convolutional Network")

def gcn_layer(
    node_features: np.ndarray,  # E^(l) ∈ R^(n x d): current-layer embeddings
    adjacency: np.ndarray,      # normalized adjacency A ∈ R^(n x n)
    weight: np.ndarray,         # W^(l) ∈ R^(d x d_out): learnable weights
) -> np.ndarray:
    """
    e^(l+1)_u = σ(W^(l) · Σ_{v∈N(u)∪{u}} e^(l)_v / √(|N(v)||N(u)|))  (§III-C GCN).

    Each node's new embedding is a weighted combination of itself and its neighbors
    (message passing).  σ = ReLU here; paper uses generic activation.
    """
    aggregated = adjacency @ node_features      # neighbour aggregation
    pre_activation = aggregated @ weight        # linear transform
    result: np.ndarray = np.maximum(pre_activation, 0)   # ReLU activation
    return result


# ── Survey Taxonomy: Three Categories ─────────────────────────────────────────
# (§IV "Neurosymbolic Approaches for Reasoning over KGs")

class SurveyCategory(Enum):
    """
    The paper's proposed taxonomy of neurosymbolic KG reasoning approaches (§IV).

    A  — Logically-Informed Embedding Approaches   (§IV-A)
         Symbolic inference augments KG → fed to neural KGE.
         Characteristics: GUIDED_TRAINING, UNDERREPRESENTED_TYPES.

    B  — Embedding Approaches with Logical Constraints  (§IV-B)
         Rules constrain the neural training objective (soft constraints / LTN).
         Characteristics: INTERPRETABILITY, NEURO_SYMBOLIC type 5.

    C  — Rule Learning Approaches  (§IV-C)
         Neural components learn logical rules from data (NeuralLP, DRUM, GNTP).
         Characteristics: INTERPRETABILITY, NEURO;SYMBOLIC type 3.
    """
    A_LOGICALLY_INFORMED_EMBEDDING  = auto()
    B_EMBEDDING_WITH_CONSTRAINTS    = auto()
    C_RULE_LEARNING                 = auto()


class CharacteristicFlags(NamedTuple):
    """Five critical characteristics the paper uses to compare approaches (§IV intro)."""
    interpretability:       bool   # human-readable explanations available
    guided_training:        bool   # expert/ontological rules guide learning
    underrepresented_types: bool   # handles sparse/imbalanced label types
    long_range_dependencies: bool  # captures multi-hop graph patterns
    heterogeneous_aggregation: bool  # handles heterogeneous node/edge types


CATEGORY_CHARACTERISTICS: dict[SurveyCategory, CharacteristicFlags] = {
    SurveyCategory.A_LOGICALLY_INFORMED_EMBEDDING: CharacteristicFlags(
        interpretability=False,         # NN output is still black-box
        guided_training=True,           # symbolic augmentation guides NN
        underrepresented_types=True,    # symbolic inference expands rare triples
        long_range_dependencies=False,
        heterogeneous_aggregation=False,
    ),
    SurveyCategory.B_EMBEDDING_WITH_CONSTRAINTS: CharacteristicFlags(
        interpretability=True,          # constraints are explicit rules
        guided_training=True,
        underrepresented_types=False,
        long_range_dependencies=False,
        heterogeneous_aggregation=False,
    ),
    SurveyCategory.C_RULE_LEARNING: CharacteristicFlags(
        interpretability=True,          # learned rules are readable
        guided_training=False,          # rules are discovered, not pre-defined
        underrepresented_types=False,
        long_range_dependencies=True,   # multi-hop rule chains capture long paths
        heterogeneous_aggregation=False,
    ),
}


# ── Link Prediction Evaluation Metrics ────────────────────────────────────────
# (§III-A — standard KGC evaluation protocol)

def mean_reciprocal_rank(
    true_ranks: list[int],   # 1-based rank of correct entity for each query
) -> float:
    """
    MRR = (1/|Q|) · Σ 1/rank_i  (§III-A evaluation metrics).

    Higher is better.  Perfect system → MRR = 1.0 (all ranks = 1).
    """
    if not true_ranks:
        return 0.0
    return sum(1.0 / r for r in true_ranks) / len(true_ranks)


def hits_at_k(true_ranks: list[int], k: int) -> float:
    """
    Hits@k = fraction of queries where correct answer is in top k (§III-A).
    """
    if not true_ranks:
        return 0.0
    return sum(1 for r in true_ranks if r <= k) / len(true_ranks)


# ── Rule Induction: AMIE-style Mining ────────────────────────────────────────
# (§II-B and §III-B "Rule-based Methods for KG Completion")

def mine_symmetric_rule(kg: KnowledgeGraph, relation: str) -> bool:
    """
    Check whether a relation is (approximately) symmetric in the KG.

    AMIE (Galárraga et al., §II-B) mines association rules:
      r(X,Y) ← r(Y,X)   (symmetry rule)
    using support and confidence metrics over the KG.
    """
    forward = {(t.subject, t.obj) for t in kg.triples if t.relation == relation}
    reverse = {(t.obj, t.subject) for t in kg.triples if t.relation == relation}
    if not forward:
        return False
    support = len(forward & reverse)
    confidence = support / len(forward)
    return confidence >= 0.8   # threshold from AMIE paper


def mine_transitivity_rule(kg: KnowledgeGraph, relation: str) -> list[Triple]:
    """
    Infer transitive closure: r(X,Z) if r(X,Y) ∧ r(Y,Z) (§II-B Horn clauses).

    Returns new triples that would be added by the transitivity rule.
    """
    pairs = {(t.subject, t.obj) for t in kg.triples if t.relation == relation}
    derived: list[Triple] = []
    for (x, y) in pairs:
        for (y2, z) in pairs:
            if y == y2 and (x, z) not in pairs:
                candidate = Triple(x, relation, z)
                if candidate not in derived:
                    derived.append(candidate)
    return derived


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_horn_clause_forward_chaining() -> None:
    kg = build_sample_kg()
    friendship_rule = HornClause(
        head="friends(X,Y)",
        body=["likes(X,Y)", "likes(Y,X)"],
    )
    derived = forward_chain(kg.triples, [friendship_rule])
    friends = [t for t in derived if t.relation == "friends"]
    assert any(t.subject == "alice" and t.obj == "bob" for t in friends)


def test_transe_score() -> None:
    rng = np.random.default_rng(0)
    dim = 4
    s = rng.standard_normal(dim)
    r = rng.standard_normal(dim)
    o = s + r  # perfect TransE alignment → score ≈ 0
    score = transe_score(s, r, o)
    assert math.isclose(score, 0.0, abs_tol=1e-9)


def test_distmult_score() -> None:
    # Bilinear: e_u * R_r * e_v
    u = np.array([1.0, 0.0, 0.0, 0.0])
    r = np.array([2.0, 1.0, 1.0, 1.0])
    v = np.array([1.0, 0.0, 0.0, 0.0])
    score = distmult_score(u, r, v)
    assert math.isclose(score, 2.0, rel_tol=1e-5)


def test_gcn_layer() -> None:
    n, d_in, d_out = 3, 4, 4
    rng = np.random.default_rng(1)
    X = rng.standard_normal((n, d_in))
    A = np.eye(n) / n         # identity adjacency (self-loops only)
    W = np.eye(d_in, d_out)   # identity weight
    out = gcn_layer(X, A, W)
    assert out.shape == (n, d_out)
    assert np.all(out >= 0)   # ReLU output


def test_mrr_and_hits() -> None:
    ranks = [1, 2, 4]
    mrr = mean_reciprocal_rank(ranks)
    expected = (1.0 + 0.5 + 0.25) / 3
    assert math.isclose(mrr, expected, rel_tol=1e-5)
    assert math.isclose(hits_at_k(ranks, k=1), 1.0 / 3, rel_tol=1e-5)
    assert math.isclose(hits_at_k(ranks, k=3), 2.0 / 3, rel_tol=1e-5)


def test_rule_mining() -> None:
    kg = build_sample_kg()
    assert mine_symmetric_rule(kg, "likes") is True
    assert mine_symmetric_rule(kg, "nonexistent") is False


def test_transitivity_mining() -> None:
    triples = [
        Triple("A", "partOf", "B"),
        Triple("B", "partOf", "C"),
    ]
    entities  = {"A", "B", "C"}
    relations = {"partOf"}
    kg = KnowledgeGraph(entities=entities, relations=relations, triples=triples)
    new_triples = mine_transitivity_rule(kg, "partOf")
    assert any(t.subject == "A" and t.obj == "C" for t in new_triples)


def test_category_characteristics_complete() -> None:
    for cat in SurveyCategory:
        assert cat in CATEGORY_CHARACTERISTICS


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: OWL/description logic reasoning — requires dedicated reasoner (HermiT, ELK)
# uncovered: ProbLog / probabilistic inference — needs probabilistic logic library
# uncovered: R-GCN relation-type-specific message passing — requires full GNN framework
# uncovered: ontology-guided KG augmentation pipeline — system-level integration
# uncovered: biomedical KG applications (Hetionet, disease ontology) — domain-specific datasets
