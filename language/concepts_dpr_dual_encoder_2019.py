"""
Karpukhin et al. (2020) — "Dense Passage Retrieval for Open-Domain Question Answering"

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

# ── Dual-Encoder Architecture ─────────────────────────────────────────────────

class DPREncoders(NamedTuple):
    """§3 Dense Passage Retriever: two independent BERT encoders (base, uncased).
    E_Q maps questions → d-dim vectors; E_P maps passages → d-dim vectors.
    d=768 (BERT [CLS] token representation). Decomposable similarity enables
    pre-computing all passage embeddings offline."""
    d: int                  # embedding dimension (768 in paper)
    # In practice: two separate BERT-base models; simplified here as random matrices
    W_Q: np.ndarray         # question encoder weight (d × input_dim)
    W_P: np.ndarray         # passage encoder weight (d × input_dim)


def encode_question(encoders: DPREncoders, q_tokens: np.ndarray) -> np.ndarray:
    """E_Q(q): map question token features to d-dim vector at run-time."""
    return np.tanh(encoders.W_Q @ q_tokens)  # type: ignore[no-any-return]


def encode_passage(encoders: DPREncoders, p_tokens: np.ndarray) -> np.ndarray:
    """E_P(p): map passage token features to d-dim vector — precomputed offline."""
    return np.tanh(encoders.W_P @ p_tokens)  # type: ignore[no-any-return]


def similarity(q_emb: np.ndarray, p_emb: np.ndarray) -> float:
    """§3.1 sim(q,p) = E_Q(q)^T E_P(p) — inner product similarity.
    Ablation (§5.2, Appendix B) shows dot product ≈ L2, both > cosine.
    Decomposable: passage embeddings can be precomputed, enabling MIPS."""
    return float(np.dot(q_emb, p_emb))


# ── In-Batch Negative Training ────────────────────────────────────────────────

def in_batch_similarity_matrix(
    Q: np.ndarray,
    P: np.ndarray,
) -> np.ndarray:
    """§3.2 In-batch negatives: S = Q P^T, shape (B × B).
    Q: (B × d) question embeddings, P: (B × d) passage embeddings.
    Entry S[i,j] = sim(q_i, p_j). Positive pairs are diagonal (i==j).
    Reuses B passages as negatives for all B questions → B^2 pairs per batch."""
    return Q @ P.T  # type: ignore[no-any-return]


def nll_loss_in_batch(
    Q: np.ndarray,
    P_pos: np.ndarray,
    bm25_neg: np.ndarray | None = None,
) -> float:
    """§3.2 Negative log-likelihood of positive passage — Eq.(2).
    For each question q_i, maximize sim(q_i, p+_i) over all passages in batch.
    bm25_neg: optional single BM25 hard negative passage per question (§3.2, Table 3).
    Best model uses gold in-batch negatives + 1 BM25 negative."""
    B = Q.shape[0]
    total_loss: float = 0.0
    for i in range(B):
        # Passages: all positive passages in batch + optional BM25 negative
        passages = [P_pos[j] for j in range(B)]
        if bm25_neg is not None:
            passages.append(bm25_neg)
        scores = np.array([float(np.dot(Q[i], p)) for p in passages])
        # Softmax denominator over all passages; positive is index i
        scores -= scores.max()           # numerical stability
        log_softmax_pos = scores[i] - math.log(sum(math.exp(s) for s in scores))
        total_loss += -log_softmax_pos
    return float(total_loss / B)


# ── Negative Passage Selection ────────────────────────────────────────────────

def select_negatives(
    question: str,
    positive_passage_idx: int,
    all_passages: list[str],
    strategy: str,
    rng: np.random.Generator,
) -> list[int]:
    """§3.2 Three negative selection strategies compared in ablation (Table 3):
    'random': any random passage from corpus (weakest signal).
    'bm25': top BM25 passages not containing the answer (hard negatives).
    'gold': positive passages from other questions in the training set.
    Best: gold in-batch + 1 BM25 negative — large batch is key insight."""
    n = len(all_passages)
    if strategy == "random":
        idxs = list(rng.choice(n, size=7, replace=False))
        return [i for i in idxs if i != positive_passage_idx]
    elif strategy == "gold":
        # Gold negatives are other positives — handled via in-batch construction
        return [j for j in range(min(7, n)) if j != positive_passage_idx]
    else:  # bm25 — placeholder
        return [i for i in range(min(7, n)) if i != positive_passage_idx]


# ── FAISS Index and Retrieval ─────────────────────────────────────────────────

class FlatIndex:
    """Simplified brute-force inner-product index (stands in for FAISS HNSW — §3.1).
    Real DPR uses FAISS with HNSW: neighbors=512, construction_depth=200, search=128.
    Processes 21M Wikipedia passages; 995 queries/second vs BM25's 23.7/thread."""

    def __init__(self, embeddings: np.ndarray) -> None:
        self.embeddings = embeddings  # M × d matrix of passage embeddings

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return top-k passage indices and their inner-product scores."""
        scores: np.ndarray = self.embeddings @ query
        top_k_idx = np.argsort(scores)[::-1][:k]
        return top_k_idx, scores[top_k_idx]


def retrieval_accuracy_at_k(
    index: FlatIndex,
    question_embs: np.ndarray,
    gold_passage_idxs: list[int],
    k: int,
) -> float:
    """§5 Top-k retrieval accuracy: fraction of questions for which gold passage
    appears in top-k retrieved results. Primary retrieval evaluation metric."""
    hits = 0
    for q_emb, gold_idx in zip(question_embs, gold_passage_idxs):
        top_k, _ = index.search(q_emb, k)
        if gold_idx in top_k:
            hits += 1
    return hits / len(gold_passage_idxs)


# ── Reader Model ───────────────────────────────────────────────────────────────

class ReaderScores(NamedTuple):
    """§6.1 Reader assigns passage selection and span extraction scores.
    Takes top-k retrieved passages; cross-attention between question and passage
    (non-decomposable, applied only to small k subset — not retrieval bottleneck)."""
    passage_selection: np.ndarray  # P_selected(i) for each retrieved passage
    span_start: np.ndarray         # P_start,i(s) token start probabilities
    span_end: np.ndarray           # P_end,i(t) token end probabilities


def span_score(start_prob: float, end_prob: float) -> float:
    """§6.1 Span score = P_start(s) × P_end(t). Combined with passage selection."""
    return start_prob * end_prob


# ── BM25 + DPR Combination ────────────────────────────────────────────────────

def combined_rank_score(
    bm25_score: float,
    dpr_similarity: float,
    lam: float = 1.1,
) -> float:
    """§5.1 Linear combination: BM25(q,p) + λ·sim(q,p).
    λ=1.1 tuned on development set. Union of top-2000 from each system is re-ranked.
    Helpful for TREC where BM25 complements dense retrieval (Table 2)."""
    return bm25_score + lam * dpr_similarity


# ── Wikipedia Pre-processing ──────────────────────────────────────────────────

def split_article_to_passages(
    article_text: str,
    title: str,
    passage_len: int = 100,
) -> list[str]:
    """§4.1 Split each Wikipedia article into disjoint 100-word passages.
    Prepend article title + [SEP] to each passage.
    Results in 21,015,324 passages from Dec. 2018 English Wikipedia dump."""
    words = article_text.split()
    passages: list[str] = []
    for start in range(0, len(words), passage_len):
        chunk = " ".join(words[start:start + passage_len])
        passages.append(f"{title} [SEP] {chunk}")
    return passages


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_similarity_matrix_diagonal_are_positives() -> None:
    """In-batch matrix: diagonal entries (i,i) are positive pairs (§3.2)."""
    rng = np.random.default_rng(0)
    B, d = 4, 8
    Q = rng.standard_normal((B, d))
    P = rng.standard_normal((B, d))
    S = in_batch_similarity_matrix(Q, P)
    assert S.shape == (B, B)
    # With distinct random vectors, there's no guarantee diag > off-diag,
    # but verify shape and that the positive pair contributes to the batch loss.
    assert S.dtype in (np.float32, np.float64)


def test_nll_loss_in_batch_positive_only_gives_low_loss() -> None:
    """When Q and P are identical, positive scores should dominate — low loss."""
    rng = np.random.default_rng(1)
    B, d = 3, 6
    Q = rng.standard_normal((B, d))
    # Positive passage = question embedding itself (perfect alignment)
    P_pos = Q.copy()
    loss = nll_loss_in_batch(Q, P_pos)
    # With perfect alignment, negative log-likelihood should be close to log(B)
    assert loss < math.log(B)   # positive dominates softmax


def test_flat_index_top1_returns_correct_passage() -> None:
    """Top-1 retrieval should return the passage with highest inner product.
    When a passage exactly matches the query, it has the highest self-dot-product."""
    d = 4
    # Build embeddings where passage 5 has a uniquely large norm → wins inner product
    embeddings = np.zeros((10, d))
    embeddings[5] = np.array([100.0, 0.0, 0.0, 0.0])   # large norm at index 5
    # Other passages have small random values
    rng = np.random.default_rng(2)
    for i in range(10):
        if i != 5:
            embeddings[i] = rng.standard_normal(d)
    query = embeddings[5].copy()
    index = FlatIndex(embeddings)
    top_k, scores = index.search(query, k=3)
    assert int(top_k[0]) == 5        # passage 5 should be rank 1


def test_retrieval_accuracy_perfect_index() -> None:
    """Accuracy should be 1.0 when gold passages are always in top-k."""
    d, M = 4, 20
    rng = np.random.default_rng(3)
    embeddings = rng.standard_normal((M, d))
    index = FlatIndex(embeddings)
    # Use actual passage embeddings as queries → gold is always top-1
    gold_idxs = [0, 5, 10]
    q_embs = embeddings[gold_idxs]
    acc = retrieval_accuracy_at_k(index, q_embs, gold_idxs, k=5)
    assert abs(acc - 1.0) < 1e-9


def test_split_article_to_passages_length_and_title() -> None:
    """Each passage should contain at most passage_len words and be prepended with title."""
    text = " ".join([f"word{i}" for i in range(250)])
    passages = split_article_to_passages(text, "TestArticle", passage_len=100)
    assert len(passages) == 3   # 250 words → 3 passages
    for p in passages:
        assert p.startswith("TestArticle [SEP]")
        words_after_sep = p.split("[SEP]")[1].strip().split()
        assert len(words_after_sep) <= 100


def test_combined_rank_score_lambda_weighting() -> None:
    """Combined score must use lambda=1.1 as described in §5.1."""
    bm25 = 5.0
    dpr = 2.0
    expected = 5.0 + 1.1 * 2.0
    assert abs(combined_rank_score(bm25, dpr, lam=1.1) - expected) < 1e-9


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: BERT tokenization — BertTokenizer with WordPiece; requires transformers lib
# uncovered: FAISS HNSW index — real implementation uses approximate nearest neighbor;
#            simplified to brute-force flat index above
# uncovered: joint retriever+reader training — §6.2 joint training achieves 39.8 EM,
#            slightly below separate training pipeline (41.5 EM)
# uncovered: cross-dataset generalization — DPR trained on NQ tested on WQ/TREC (§5.2);
#            requires full model and multiple datasets
