"""
Lewis et al. (2020) — "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"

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

# ── Two RAG Formulations ─────────────────────────────────────────────────────

class RAGSequenceModel(NamedTuple):
    """§2.1 RAG-Sequence: same document responsible for the complete generated sequence.
    p(y|x) = Σ_z p_η(z|x) · p_θ(y|x,z) — marginalize over K retrieved docs.
    Top-K documents retrieved; generator scored for full sequence given each doc;
    scores marginalized to get final sequence probability."""
    K: int             # number of retrieved documents (5–50 depending on task)
    beam_size: int     # beam search width per document


class RAGTokenModel(NamedTuple):
    """§2.1 RAG-Token: different document can be used for each output token.
    p(y_i|x,y_{1:i-1}) = Σ_z p_η(z|x) · p_θ(y_i|x,z,y_{1:i-1}).
    Allows generator to draw from multiple documents within a single response.
    Better for Jeopardy generation (two facts from different documents)."""
    K: int             # number of retrieved documents


def rag_sequence_probability(
    doc_probs: np.ndarray,
    seq_probs_per_doc: np.ndarray,
) -> float:
    """§2.1 RAG-Sequence: p(y|x) = Σ_i p_η(z_i|x) · p_θ(y|x,z_i).
    doc_probs: K-dim vector, retrieval distribution over top-K docs.
    seq_probs_per_doc: K-dim vector, generator probability of y given each doc."""
    return float(np.dot(doc_probs, seq_probs_per_doc))


def rag_token_next_token_prob(
    doc_probs: np.ndarray,
    token_probs_per_doc: np.ndarray,
) -> np.ndarray:
    """§2.1 RAG-Token: p'_θ(y_i|x,y_{1:i-1}) = Σ_z p_η(z|x) · p_θ(y_i|x,z,y_{1:i-1}).
    doc_probs: K-dim retrieval distribution.
    token_probs_per_doc: K × vocab_size matrix of token probabilities per doc.
    Returns vocab-size distribution over next tokens — standard beam search input."""
    return doc_probs @ token_probs_per_doc  # type: ignore[no-any-return]


# ── Retriever: DPR ────────────────────────────────────────────────────────────

def dpr_retrieval_prob(
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    top_k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """§2.2 Retriever p_η(z|x) based on DPR bi-encoder — maximum inner product search.
    Returns top-K indices and their retrieval probabilities.
    Document encoder (BERT_d) fixed; only query encoder (BERT_q) fine-tuned (§2.4)."""
    scores = doc_embs @ query_emb          # all dot products
    top_k_idx = np.argsort(scores)[::-1][:top_k]
    top_scores = scores[top_k_idx]
    top_scores -= top_scores.max()         # numerical stability
    probs: np.ndarray = np.exp(top_scores)
    probs /= probs.sum()
    return top_k_idx, probs


# ── Generator: BART ────────────────────────────────────────────────────────────

def concatenate_question_and_passage(
    question: str,
    passage: str,
) -> str:
    """§2.3 Generator context: simply concatenate question and retrieved passage.
    BART-large (400M params) is the generator p_θ. Denoising pre-training objective
    makes BART especially well-suited for conditional text generation."""
    return f"{question} {passage}"


# ── Training: Marginal Log-Likelihood ─────────────────────────────────────────

def marginal_nll_loss(
    doc_probs: np.ndarray,
    answer_probs_per_doc: np.ndarray,
) -> float:
    """§2.4 Training objective: minimize -log Σ_j p_η(z_j|x) · p_θ(y|x,z_j).
    No direct supervision on which document to retrieve — latent variable approach.
    Document encoder and index fixed during fine-tuning (avoids periodic re-indexing)."""
    marginal = float(np.dot(doc_probs, answer_probs_per_doc))
    if marginal <= 0.0:
        return float("inf")
    return -math.log(marginal)


# ── RAG-Sequence Decoding ─────────────────────────────────────────────────────

def thorough_decoding(
    hypotheses: list[str],
    doc_probs: np.ndarray,
    hypothesis_probs: dict[str, np.ndarray],
) -> str:
    """§2.5 Thorough decoding for RAG-Sequence: run beam search per document,
    collect hypothesis set Y, then estimate p(y|x) by summing across documents.
    For docs where hypothesis y was not in beam, run additional forward pass.
    Preferred for short answers (QA) where hypothesis set is small."""
    best_hyp = ""
    best_score = float("-inf")
    for hyp in hypotheses:
        # Sum probability of hypothesis across all documents
        if hyp in hypothesis_probs:
            score = float(np.dot(doc_probs, hypothesis_probs[hyp]))
        else:
            score = 0.0
        if score > best_score:
            best_score = score
            best_hyp = hyp
    return best_hyp


def fast_decoding_approximation(
    hypotheses: list[str],
    doc_probs: np.ndarray,
    beam_probs: dict[str, np.ndarray],
) -> str:
    """§2.5 Fast decoding: assume p_θ(y|x,z_i) ≈ 0 if y not in beam for doc z_i.
    Avoids extra forward passes; approximate but often sufficient for generation tasks."""
    return thorough_decoding(hypotheses, doc_probs, beam_probs)


# ── Index Hot-Swapping ────────────────────────────────────────────────────────

class KnowledgeIndex:
    """§4.5 Non-parametric memory as swappable knowledge source.
    Parametric models (T5, BART) require retraining to update world knowledge.
    RAG: simply replace the FAISS index with a newer Wikipedia dump at test time."""

    def __init__(self, doc_embeddings: np.ndarray, timestamps: list[str]) -> None:
        self.embeddings = doc_embeddings
        self.timestamps = timestamps

    def hot_swap(self, new_embeddings: np.ndarray, new_timestamps: list[str]) -> None:
        """Replace document index without any model retraining.
        Paper demonstrates: 70% accuracy for 2016 leaders with 2016 index,
        vs 12% accuracy for 2016 leaders with 2018 index (wrong era)."""
        self.embeddings = new_embeddings
        self.timestamps = new_timestamps


# ── Retrieval Collapse Detection ─────────────────────────────────────────────

def detect_retrieval_collapse(
    retrieved_doc_ids: list[list[int]],
    n_queries: int = 100,
) -> bool:
    """§Appendix H: retrieval collapse — model always retrieves same docs regardless of input.
    Occurs when task doesn't require factual retrieval (e.g. story generation).
    Generator learns to ignore retrieved docs → model reduces to parametric BART."""
    if n_queries == 0:
        return False
    all_ids = [tuple(sorted(ids)) for ids in retrieved_doc_ids]
    unique_sets = len(set(all_ids))
    # If fewer than 10% of queries retrieve different sets → collapse
    return unique_sets < max(1, n_queries // 10)


# ── Generation Diversity ─────────────────────────────────────────────────────

def distinct_ngram_ratio(generated_texts: list[str], n: int = 3) -> float:
    """§4.5 Generation diversity: ratio of distinct n-grams to total n-grams.
    RAG-Sequence: 83.5% distinct tri-grams (MS-MARCO) vs BART's 70.7%.
    Non-parametric memory promotes specificity and reduces repetition (Table 5)."""
    all_ngrams: list[tuple[str, ...]] = []
    for text in generated_texts:
        words = text.split()
        ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
        all_ngrams.extend(ngrams)
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_rag_sequence_probability_weighted_sum() -> None:
    """RAG-Sequence probability should be weighted sum of per-doc seq probabilities."""
    doc_probs = np.array([0.5, 0.3, 0.2])
    seq_probs = np.array([0.8, 0.4, 0.6])
    expected = 0.5 * 0.8 + 0.3 * 0.4 + 0.2 * 0.6
    result = rag_sequence_probability(doc_probs, seq_probs)
    assert abs(result - expected) < 1e-9


def test_rag_token_next_token_prob_shape() -> None:
    """RAG-Token next-token probability should have vocab_size entries."""
    K, vocab = 5, 100
    doc_probs = np.ones(K) / K   # uniform over docs
    token_probs = np.random.default_rng(0).dirichlet(np.ones(vocab), size=K)
    result = rag_token_next_token_prob(doc_probs, token_probs)
    assert result.shape == (vocab,)
    assert abs(float(result.sum()) - 1.0) < 1e-6


def test_marginal_nll_loss_decreases_with_better_retrieval() -> None:
    """Loss should decrease when the retrieved document has higher answer probability."""
    doc_probs = np.array([0.8, 0.2])
    good_retrieval = np.array([0.9, 0.1])   # high-prob doc has high answer prob
    bad_retrieval = np.array([0.1, 0.9])    # high-prob doc has low answer prob
    loss_good = marginal_nll_loss(doc_probs, good_retrieval)
    loss_bad = marginal_nll_loss(doc_probs, bad_retrieval)
    assert loss_good < loss_bad


def test_distinct_ngram_ratio_monotone_with_diversity() -> None:
    """Identical texts should have ratio close to 0; diverse texts close to 1."""
    identical = ["the cat sat on the mat"] * 10
    diverse = [f"unique text number {i} has specific facts" for i in range(10)]
    ratio_identical = distinct_ngram_ratio(identical, n=3)
    ratio_diverse = distinct_ngram_ratio(diverse, n=3)
    assert ratio_identical < ratio_diverse


def test_detect_retrieval_collapse_all_same() -> None:
    """Collapse detected when all queries return identical document sets."""
    # Always retrieve docs [0, 1, 2]
    retrieved = [[0, 1, 2]] * 100
    assert detect_retrieval_collapse(retrieved, n_queries=100) is True


def test_detect_retrieval_collapse_varied() -> None:
    """No collapse when each query retrieves different documents."""
    rng = np.random.default_rng(5)
    # Each query retrieves a distinct random set of 5 documents
    retrieved = [list(rng.choice(100, size=5, replace=False)) for _ in range(100)]
    assert detect_retrieval_collapse(retrieved, n_queries=100) is False


def test_dpr_retrieval_prob_sums_to_one() -> None:
    """Retrieval distribution over top-K documents must sum to 1."""
    rng = np.random.default_rng(6)
    n_docs, d = 50, 8
    doc_embs = rng.standard_normal((n_docs, d))
    query = rng.standard_normal(d)
    _, probs = dpr_retrieval_prob(query, doc_embs, top_k=5)
    assert abs(float(probs.sum()) - 1.0) < 1e-6


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: BART generator — denoising seq2seq pre-training, beam search decoding;
#            requires HuggingFace Transformers
# uncovered: FEVER fact verification — classification via token generation + hidden
#            state marginalization (§3.4, Appendix E); task-specific architecture
# uncovered: MS-MARCO / Jeopardy generation — abstractive QA and question generation;
#            requires full model inference
# uncovered: BM25 retriever ablation — Table 6 compares learned vs fixed retrieval;
#            requires inverted index
