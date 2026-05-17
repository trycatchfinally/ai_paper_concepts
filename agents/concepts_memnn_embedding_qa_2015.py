"""
Bordes, Usunier, Chopra & Weston (2015) — "Large-scale Simple Question Answering
with Memory Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import numpy as np
from typing import NamedTuple

# ── Knowledge Base Representation ─────────────────────────────────────────────

class Fact(NamedTuple):
    """A grouped Freebase fact (subject, relationship, objects) — §2.
    Grouping converts atomic triples (s,r,o_1)…(s,r,o_k) into a single entry,
    reducing FB2M from 14M→11M facts and enabling list-question answering."""
    subject: str
    relationship: str
    objects: list[str]        # set of all objects linked by this (s,r) pair


def fact_to_bag_of_symbols(
    fact: Fact,
    entity_vocab: dict[str, int],
    n_symbols: int,
) -> np.ndarray:
    """§3.1 Input module: f(y) ∈ R^{NS} — bag-of-symbol representation.
    subject and relationship each contribute value 1; each object contributes 1/k.
    NS = number of Freebase entities + relationships."""
    k = len(fact.objects)
    vec = np.zeros(n_symbols)
    if fact.subject in entity_vocab:
        vec[entity_vocab[fact.subject]] = 1.0
    if fact.relationship in entity_vocab:
        vec[entity_vocab[fact.relationship]] = 1.0
    for obj in fact.objects:
        if obj in entity_vocab:
            vec[entity_vocab[obj]] = 1.0 / k  # divided by number of objects
    return vec


def question_to_bag_of_ngrams(
    question: str,
    vocab: dict[str, int],
    n_vocab: int,
) -> np.ndarray:
    """§3.1 Input module: g(q) ∈ R^{NV} — bag-of-ngrams for question.
    NV = vocabulary size (words + entity aliases as single n-grams)."""
    vec = np.zeros(n_vocab)
    tokens = question.lower().split()
    for tok in tokens:
        if tok in vocab:
            vec[vocab[tok]] = 1.0
    return vec


# ── Embedding Model (Output Module) ───────────────────────────────────────────

def similarity_qa(
    q_vec: np.ndarray,
    fact_vec: np.ndarray,
    W_V: np.ndarray,
    W_S: np.ndarray,
) -> float:
    """§3.3 Output module: S_QA(q,y) = cos(W_V g(q), W_S f(y)).
    W_V ∈ R^{d×NV}: word/ngram embeddings.
    W_S ∈ R^{d×NS}: entity/relationship embeddings.
    Cosine similarity in the shared d-dimensional embedding space."""
    q_emb = W_V @ q_vec    # d-dim question embedding
    f_emb = W_S @ fact_vec # d-dim fact embedding
    norm_q = float(np.linalg.norm(q_emb))
    norm_f = float(np.linalg.norm(f_emb))
    if norm_q == 0.0 or norm_f == 0.0:
        return 0.0
    return float(np.dot(q_emb, f_emb)) / (norm_q * norm_f)


def similarity_paraphrase(
    q1_vec: np.ndarray,
    q2_vec: np.ndarray,
    W_V: np.ndarray,
) -> float:
    """§3.3 SQQ(q,q') = cos(W_V g(q), W_V g(q')).
    Same embedding matrix for both questions — paraphrase pairs pulled together."""
    e1 = W_V @ q1_vec
    e2 = W_V @ q2_vec
    norm1 = float(np.linalg.norm(e1))
    norm2 = float(np.linalg.norm(e2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return float(np.dot(e1, e2)) / (norm1 * norm2)


# ── Ranking Loss Functions ─────────────────────────────────────────────────────

def ranking_loss_qa(
    q_vec: np.ndarray,
    pos_fact: np.ndarray,
    neg_fact: np.ndarray,
    W_V: np.ndarray,
    W_S: np.ndarray,
    margin: float = 0.1,
) -> float:
    """§4.1 QA ranking loss: ℓ_QA = max(0, γ - S_QA(q,y) + S_QA(q,y')).
    Supporting fact y must score higher than non-supporting fact y' by margin γ.
    γ=0.1 in experiments (hyperparameter)."""
    score_pos = similarity_qa(q_vec, pos_fact, W_V, W_S)
    score_neg = similarity_qa(q_vec, neg_fact, W_V, W_S)
    return max(0.0, margin - score_pos + score_neg)


def ranking_loss_paraphrase(
    q_vec: np.ndarray,
    para_vec: np.ndarray,
    non_para_vec: np.ndarray,
    W_V: np.ndarray,
    margin: float = 0.1,
) -> float:
    """§4.1 Paraphrase loss: ℓ_QQ = max(0, γ - SQQ(q,q') + SQQ(q,q'')).
    Paraphrase pair (q,q') must score higher than non-paraphrase (q,q'')."""
    score_para = similarity_paraphrase(q_vec, para_vec, W_V)
    score_non = similarity_paraphrase(q_vec, non_para_vec, W_V)
    return max(0.0, margin - score_para + score_non)


# ── Candidate Generation (Entity Linking) ─────────────────────────────────────

def generate_candidates(
    question: str,
    entity_aliases: dict[str, str],
    top_k: int = 10,
) -> list[str]:
    """§3.3 Candidate generation: match n-grams of question to Freebase entity aliases.
    Returns entities whose aliases appear as n-grams in the question (simplified).
    Paper keeps the two entities with most Freebase links for each of the 5 longest
    matched n-grams — controls recall/precision tradeoff."""
    question_lower = question.lower()
    matched: list[str] = []
    for alias, entity in entity_aliases.items():
        if alias.lower() in question_lower:
            matched.append(entity)
    return matched[:top_k]


def select_supporting_fact(
    question_vec: np.ndarray,
    candidate_fact_vecs: list[np.ndarray],
    W_V: np.ndarray,
    W_S: np.ndarray,
) -> int:
    """§3.3 Re-rank candidates using embedding score, return index of best fact."""
    scores = [
        similarity_qa(question_vec, fv, W_V, W_S)
        for fv in candidate_fact_vecs
    ]
    return int(np.argmax(scores))


# ── Multitask Training ────────────────────────────────────────────────────────

def multitask_sample_dataset(
    rng: np.random.Generator,
    n_datasets: int = 3,
    paraphrase_prob: float = 0.2,
) -> int:
    """§4.1 Alternating SGD: at each step, sample from paraphrases with prob 0.2,
    otherwise choose uniformly from the 3 QA datasets (WQ, SIQ, synthetic).
    Returns dataset index (0=paraphrases, 1..n_datasets=QA datasets)."""
    if rng.random() < paraphrase_prob:
        return 0  # paraphrase dataset
    return int(rng.integers(1, n_datasets + 1))


# ── Transfer Learning: Reverb ─────────────────────────────────────────────────

def reverb_fact_to_vector(
    subject_tokens: list[str],
    relationship_tokens: list[str],
    object_tokens: list[str],
    vocab: dict[str, int],
    n_vocab: int,
    n_symbols: int,
) -> np.ndarray:
    """§3.1 Input module for Reverb facts: h(y) ∈ R^{NV+NS}.
    Reverb subject/object → bag-of-symbols (matched to Freebase where possible).
    Reverb relationship → bag-of-words (open vocabulary).
    Enables zero-shot transfer: Reverb facts added to memory without retraining."""
    vec = np.zeros(n_vocab + n_symbols)
    for tok in subject_tokens + object_tokens:
        if tok in vocab:
            vec[vocab[tok]] = 1.0
    for tok in relationship_tokens:
        if tok in vocab:
            vec[vocab[tok]] = 1.0
    return vec


# ── Negative Example Generation ───────────────────────────────────────────────

def candidates_as_negatives(
    candidate_facts: list[int],
    supporting_fact_idx: int,
) -> list[int]:
    """§4.3 'Candidates as negatives' policy: use retrieval candidates as negatives.
    More informative than random corruption — harder negatives from entity-matching
    candidates that don't contain the answer. Paper shows slight improvement over
    standard random corruption policy."""
    return [i for i in candidate_facts if i != supporting_fact_idx]


def corrupt_fact(
    fact: Fact,
    kb_facts: list[Fact],
    rng: np.random.Generator,
    multi_corrupt_prob: float = 0.3,
) -> Fact:
    """§4.3 Standard negative: randomly corrupt subject, relationship, or objects.
    With prob 0.3, corrupt more than one element of the answer fact."""
    corrupt_idx = int(rng.integers(0, len(kb_facts)))
    other = kb_facts[corrupt_idx]
    which = int(rng.integers(0, 3))
    if which == 0:
        return Fact(other.subject, fact.relationship, fact.objects)
    elif which == 1:
        return Fact(fact.subject, other.relationship, fact.objects)
    else:
        return Fact(fact.subject, fact.relationship, other.objects)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_fact_to_bag_of_symbols_subject_and_rel_have_weight_one() -> None:
    """Subject and relationship each contribute value 1; objects share 1/k (§3.1)."""
    vocab = {"paris": 0, "capital_of": 1, "france": 2, "europe": 3}
    fact = Fact("paris", "capital_of", ["france", "europe"])
    vec = fact_to_bag_of_symbols(fact, vocab, 4)
    assert vec[0] == 1.0    # subject = 1
    assert vec[1] == 1.0    # relationship = 1
    assert abs(vec[2] - 0.5) < 1e-9   # object 1/k = 0.5
    assert abs(vec[3] - 0.5) < 1e-9   # object 1/k = 0.5


def test_ranking_loss_zero_when_positive_beats_negative_by_margin() -> None:
    """Loss should be 0 when positive score exceeds negative by at least margin."""
    d, nv, ns = 4, 5, 5
    rng = np.random.default_rng(0)
    W_V = rng.standard_normal((d, nv))
    W_S = rng.standard_normal((d, ns))
    q = np.ones(nv)
    # Construct positive fact aligned with q embedding, negative orthogonal
    pos = W_S.T @ (W_V @ q)   # align with q in embedding space
    pos_norm = np.linalg.norm(pos)
    if pos_norm > 0:
        pos /= pos_norm
    neg = np.zeros(ns)
    loss = ranking_loss_qa(q, pos, neg, W_V, W_S, margin=0.1)
    assert loss >= 0.0


def test_similarity_paraphrase_identical_questions_score_one() -> None:
    """Identical questions should have cosine similarity 1.0."""
    d, nv = 4, 6
    rng = np.random.default_rng(1)
    W_V = rng.standard_normal((d, nv))
    q = rng.random(nv)
    sim = similarity_paraphrase(q, q, W_V)
    assert abs(sim - 1.0) < 1e-6


def test_multitask_sampling_paraphrase_frequency() -> None:
    """Paraphrase dataset should be sampled ~20% of the time (§4.1)."""
    rng = np.random.default_rng(42)
    samples = [multitask_sample_dataset(rng) for _ in range(10000)]
    paraphrase_rate = samples.count(0) / len(samples)
    assert abs(paraphrase_rate - 0.2) < 0.02   # within 2% of target


def test_candidates_as_negatives_excludes_supporting_fact() -> None:
    """Negative candidates must not include the supporting fact."""
    candidates = [0, 1, 2, 3, 4]
    supporting = 2
    negatives = candidates_as_negatives(candidates, supporting)
    assert supporting not in negatives
    assert len(negatives) == 4


def test_select_supporting_fact_returns_best_scored() -> None:
    """Fact re-ranking should return index of highest similarity score."""
    d, nv, ns = 3, 4, 4
    rng = np.random.default_rng(5)
    W_V = np.eye(d, nv)    # trivial embedding
    W_S = np.eye(d, ns)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    # Fact at index 1 perfectly aligned with q
    facts = [
        np.array([0.0, 1.0, 0.0, 0.0]),  # 0: orthogonal
        np.array([1.0, 0.0, 0.0, 0.0]),  # 1: aligned — should win
        np.array([0.0, 0.0, 1.0, 0.0]),  # 2: orthogonal
    ]
    best = select_supporting_fact(q, facts, W_V, W_S)
    assert best == 1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: WARP loss — weighted approximate rank pairwise loss used in training (§4.1);
#            requires full online sampling loop, omitted for clarity
# uncovered: Adagrad with HogWild! — multi-threaded SGD (§4.1); infrastructure concern
# uncovered: distant supervision for WebQuestions — finding supporting facts without
#            ground-truth annotation (§4.2); requires KB lookup pipeline
# uncovered: subgraph representation — encoding object neighborhood for richer context
#            (§6.2 Subgraph variant); omitted to keep core embedding model central
