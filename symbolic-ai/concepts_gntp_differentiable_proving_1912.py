"""
Minervini et al. (2019) — "Differentiable Reasoning on Large Knowledge Bases and Natural Language"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import NamedTuple

import numpy as np

# ── Knowledge Base Representation ─────────────────────────────────────────────

class Atom(NamedTuple):
    predicate: str    # e.g. "locatedIn", "neighborOf"
    subject: str      # e.g. "LONDON"
    obj: str          # e.g. "UK"

class Rule(NamedTuple):
    head: tuple[str, str, str]   # (predicate_var, X_var, Y_var)  — "H :- B"
    body: list[tuple[str, str, str]]  # body literals

# A Datalog KB: ground facts + rules with variable templates (Section 3)
class KnowledgeBase(NamedTuple):
    facts: list[Atom]   # ground facts in the form [p, A, B]
    rules: list[Rule]   # rule templates for induction


def make_sample_kb() -> KnowledgeBase:
    """Small Countries-like KB used in paper examples (Appendix §Datasets)."""
    facts = [
        Atom("locatedIn",  "France",    "Europe"),
        Atom("locatedIn",  "WestEU",    "Europe"),
        Atom("locatedIn",  "France",    "WestEU"),
        Atom("neighborOf", "France",    "Germany"),
        Atom("neighborOf", "Germany",   "Austria"),
    ]
    rules: list[Rule] = []
    return KnowledgeBase(facts=facts, rules=rules)


# ── Differentiable Unification ─────────────────────────────────────────────────

def gaussian_kernel(a: np.ndarray, b: np.ndarray) -> float:
    """
    Differentiable unification score (Eq. in §Unification Module).

    NTP unification replaces discrete symbol equality with a Gaussian kernel
    over embedding vectors.  k(θ_locatedIn, θ_situatedIn) captures semantic
    similarity between predicate embeddings.
    """
    diff = a - b
    # σ=1 simplification; full NTP uses a learned bandwidth
    return float(np.exp(-0.5 * float(np.dot(diff, diff))))


class ProofState(NamedTuple):
    substitutions: dict[str, str]  # Sψ: variable → constant bindings
    score: float                   # Sρ: accumulated proof score ∈ [0,1]


def unify(
    goal_emb: np.ndarray,
    fact_emb: np.ndarray,
    state: ProofState,
    goal_args: tuple[str, str],
    fact_constants: tuple[str, str],
) -> ProofState:
    """
    unifyθ(H, G, S) → S'  (§Unification Module)

    Matches two atoms by comparing their embedding representations via a
    Gaussian kernel.  Updates variable bindings and multiplies into the proof
    score with a min (weakest-link) aggregation.
    """
    sim = gaussian_kernel(goal_emb, fact_emb)
    new_subs = dict(state.substitutions)
    # Bind free variables to constants found in the fact
    for var, const in zip(goal_args, fact_constants):
        if var.isupper():          # convention: uppercase = variable
            new_subs[var] = const
    new_score = min(state.score, sim)  # min-pooling along proof path
    return ProofState(substitutions=new_subs, score=new_score)


# ── OR / AND Modules ───────────────────────────────────────────────────────────

def or_module(
    goal: Atom,
    kb: KnowledgeBase,
    embeddings: dict[str, np.ndarray],
    depth: int,
    state: ProofState,
    k_facts: int = 2,
) -> list[ProofState]:
    """
    orKθ(G, d, S)  (Eq. 1 in §OR Module)

    Unifies the goal against KB facts and rule heads.  Returns all resulting
    proof states.  GNTP restriction: only the k_facts nearest facts are tried
    (§Fact Selection), reducing O(|K|) comparisons to O(k_facts).
    """
    results: list[ProofState] = []

    # --- Fact selection via k-NN over embedding similarity (§Efficient Inference)
    goal_emb = embeddings.get(goal.predicate, np.zeros(4))
    scored_facts = [
        (gaussian_kernel(goal_emb, embeddings.get(f.predicate, np.zeros(4))), f)
        for f in kb.facts
    ]
    scored_facts.sort(key=lambda x: x[0], reverse=True)
    top_facts = scored_facts[:k_facts]  # k-NN OR: prune to k_facts candidates

    for sim, fact in top_facts:
        if goal.predicate == fact.predicate:   # template match for rule grouping
            new_state = unify(
                goal_emb,
                embeddings.get(fact.predicate, np.zeros(4)),
                state,
                (goal.subject, goal.obj),
                (fact.subject, fact.obj),
            )
            results.append(new_state)

    return results


def and_module(
    body: list[Atom],
    kb: KnowledgeBase,
    embeddings: dict[str, np.ndarray],
    depth: int,
    state: ProofState,
) -> list[ProofState]:
    """
    andKθ(B:B, d, S)  (Eq. 2 in §AND Module)

    Recursively proves the conjunction of body literals.  Stops at depth 0
    (§Proof Aggregation, max depth d).
    """
    if depth == 0 or not body:
        return [state]
    first, *rest = body
    intermediate: list[ProofState] = []
    for s in or_module(first, kb, embeddings, depth - 1, state):
        intermediate.extend(and_module(rest, kb, embeddings, depth - 1, s))
    return intermediate


def ntp(
    goal: Atom,
    kb: KnowledgeBase,
    embeddings: dict[str, np.ndarray],
    max_depth: int = 2,
) -> float:
    """
    ntpKθ(G, d)  (Eq. 3 in §Proof Aggregation)

    Returns the maximum proof score over all bounded-depth proof paths.
    This is the final differentiable output used for link prediction.
    """
    init_state = ProofState(substitutions={}, score=1.0)
    states = or_module(goal, kb, embeddings, max_depth, init_state)
    if not states:
        return 0.0
    return float(max(s.score for s in states))   # max pooling over proof paths (Eq. 3)


# ── Training: Cross-Entropy Loss with Negative Sampling ───────────────────────

def corrupt_triple(atom: Atom, entities: list[str], rng: np.random.Generator) -> Atom:
    """
    corrupt(·)  (§Training)

    Generates a negative example by replacing subject or object with a random
    entity.  Used in Eq. 4 to form the cross-entropy training objective.
    """
    entity = rng.choice(entities)
    if rng.random() < 0.5:
        return Atom(atom.predicate, str(entity), atom.obj)
    return Atom(atom.predicate, atom.subject, str(entity))


def cross_entropy_loss(
    kb: KnowledgeBase,
    embeddings: dict[str, np.ndarray],
    entities: list[str],
    rng: np.random.Generator,
    depth: int = 1,
) -> float:
    """
    LK(θ)  (Eq. 4 in §Training)

    Loss = -Σ log ntp(F) - Σ log(1 - ntp(F̃))
    where F̃ is a corrupted triple.  Minimised via backprop in the full model.
    """
    loss = 0.0
    eps = 1e-9
    for fact in kb.facts:
        pos_score = ntp(fact, kb, embeddings, depth)
        loss -= math.log(pos_score + eps)
        neg_fact = corrupt_triple(fact, entities, rng)
        neg_score = ntp(neg_fact, kb, embeddings, depth)
        loss -= math.log(1.0 - neg_score + eps)
    return loss


# ── Attention Over Predicates ─────────────────────────────────────────────────

def attention_predicate_embedding(
    attention_weights: np.ndarray,   # ap: ∈ R^|R|, learnable
    predicate_matrix: np.ndarray,    # R ∈ R^(|R| x k), known predicate embeddings
) -> np.ndarray:
    """
    θp: = softmax(ap:)ᵀ R  (§Learning to Attend Over Predicates)

    Instead of learning a raw k-dimensional embedding per rule predicate (costly
    when k >> |R|), attend over known predicates.  Reduces c*k parameters to
    c*|R| per rule.  Enables efficient inductive rule learning.
    """
    weights = np.exp(attention_weights)
    weights /= float(np.sum(weights))   # softmax
    result: np.ndarray = weights @ predicate_matrix
    return result


# ── Textual Surface Pattern Encoding ──────────────────────────────────────────

def bag_of_embeddings_encode(
    tokens: list[str],
    token_emb: dict[str, np.ndarray],
    dim: int = 4,
) -> np.ndarray:
    """
    encodeθ(t) = (1/|t|) Σ_{w∈t} Vw·  (§Jointly Reasoning on KBs and NL)

    Mean-pooling over token embeddings.  Embeds textual surface patterns
    (e.g. "[arg1] is located in [arg2]") into the same space as predicate
    embeddings, enabling joint reasoning over facts and text mentions.
    """
    if not tokens:
        return np.zeros(dim)
    vecs = [token_emb.get(t, np.zeros(dim)) for t in tokens]
    result: np.ndarray = np.mean(vecs, axis=0)
    return result


# ── GNTP End-to-End Demo ────────────────────────────────────────────────────────

def test_gntp_link_prediction() -> None:
    """
    End-to-end demo: prove locatedIn(France, Europe) using GNTP logic with
    k-NN pruning.  Exercises: fact selection, unification, proof aggregation.
    """
    rng = np.random.default_rng(42)
    dim = 4

    # Random embeddings (in the paper these are learned via backprop)
    predicates = ["locatedIn", "neighborOf", "containedIn"]
    embeddings = {p: rng.standard_normal(dim) for p in predicates}

    kb = make_sample_kb()
    goal = Atom("locatedIn", "France", "Europe")

    score = ntp(goal, kb, embeddings, max_depth=1)
    assert 0.0 <= score <= 1.0, f"Proof score out of range: {score}"


def test_cross_entropy_loss_runs() -> None:
    rng = np.random.default_rng(0)
    dim = 4
    kb = make_sample_kb()
    predicates = {f.predicate for f in kb.facts}
    embeddings = {p: rng.standard_normal(dim) for p in predicates}
    entities = list({f.subject for f in kb.facts} | {f.obj for f in kb.facts})
    loss = cross_entropy_loss(kb, embeddings, entities, rng)
    assert math.isfinite(loss), f"Loss not finite: {loss}"


def test_attention_predicate_embedding() -> None:
    rng = np.random.default_rng(7)
    n_predicates = 5
    dim = 4
    R = rng.standard_normal((n_predicates, dim))
    a = rng.standard_normal(n_predicates)
    emb = attention_predicate_embedding(a, R)
    assert emb.shape == (dim,)


def test_bag_of_embeddings() -> None:
    token_emb = {
        "arg1": np.array([1.0, 0.0, 0.0, 0.0]),
        "is":   np.array([0.0, 1.0, 0.0, 0.0]),
        "in":   np.array([0.0, 0.0, 1.0, 0.0]),
        "arg2": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    vec = bag_of_embeddings_encode(["arg1", "is", "in", "arg2"], token_emb)
    expected = np.array([0.25, 0.25, 0.25, 0.25])
    assert np.allclose(vec, expected), f"Unexpected BoE result: {vec}"


def test_corrupt_triple() -> None:
    atom = Atom("locatedIn", "France", "Europe")
    # Use entities that cannot match the original values — guarantees a change
    other_entities = ["Germany", "UK", "Spain"]
    rng = np.random.default_rng(1)
    corrupted = corrupt_triple(atom, other_entities, rng)
    assert corrupted.predicate == atom.predicate
    # Since all entities differ from original, at least one argument must change
    changed = int(corrupted.subject != atom.subject) + int(corrupted.obj != atom.obj)
    assert changed >= 1


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: FAISS k-NN index integration — requires external C library (FAISS)
# uncovered: rule template partitioning P ∈ 2^K — complex bookkeeping; core idea shown via k_facts pruning
# uncovered: FB122 / WN18 benchmark evaluation — dataset-specific, not core algorithm
# uncovered: GPU batching and parallelism over rule groups — implementation detail
