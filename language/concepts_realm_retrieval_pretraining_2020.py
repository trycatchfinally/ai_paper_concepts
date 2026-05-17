"""
Guu, Lee, Tung, Pasupat & Chang (2020) — "REALM: Retrieval-Augmented Language
Model Pre-Training"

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

# ── Generative Process ────────────────────────────────────────────────────────

def marginal_likelihood(
    likelihoods_given_doc: np.ndarray,
    retrieval_probs: np.ndarray,
) -> float:
    """§3.1 REALM's generative process: p(y|x) = Σ_z p(y|z,x) p(z|x) — Eq.(1).
    Marginalizes over all possible retrieved documents z ∈ Z.
    In practice, approximated by top-k documents (most have near-zero probability)."""
    return float(np.dot(likelihoods_given_doc, retrieval_probs))


def top_k_approximation(
    likelihoods: np.ndarray,
    retrieval_probs: np.ndarray,
    k: int,
) -> float:
    """§3.3 Practical approximation: sum only over top-k highest-probability docs.
    Reasonable because lower-ranked docs contribute negligible probability mass.
    k=8 during pre-training (plus null document); k=5 during fine-tuning."""
    top_k_idx = np.argsort(retrieval_probs)[::-1][:k]
    return float(np.dot(likelihoods[top_k_idx], retrieval_probs[top_k_idx]))


# ── Knowledge Retriever ────────────────────────────────────────────────────────

def embed_input(
    tokens: np.ndarray,
    W_input: np.ndarray,
) -> np.ndarray:
    """§3.2 Embed_input(x) = W_input · BERT_CLS(joinBERT(x)).
    BERT_CLS is the [CLS] token representation; W_input projects to d dimensions."""
    return W_input @ tokens  # type: ignore[no-any-return]


def embed_doc(
    title_tokens: np.ndarray,
    body_tokens: np.ndarray,
    W_doc: np.ndarray,
) -> np.ndarray:
    """§3.2 Embed_doc(z) = W_doc · BERT_CLS(joinBERT(z_title, z_body)).
    Title and body are joined with [SEP] tokens before encoding."""
    combined = np.concatenate([title_tokens, body_tokens])
    return W_doc @ combined  # type: ignore[no-any-return]


def retrieval_score(
    x_emb: np.ndarray,
    z_emb: np.ndarray,
) -> float:
    """§3.2 Relevance score f(x,z) = Embed_input(x)^T Embed_doc(z) — inner product.
    Ordering by f is equivalent to ordering by retrieval probability under softmax."""
    return float(np.dot(x_emb, z_emb))


def retrieval_distribution(
    x_emb: np.ndarray,
    doc_embeddings: np.ndarray,
) -> np.ndarray:
    """§3.2 p(z|x) = exp(f(x,z)) / Σ_{z'} exp(f(x,z')) — softmax over all docs.
    In practice computed over top-k (via MIPS) not all of Z."""
    scores = doc_embeddings @ x_emb      # dot product with each doc
    scores -= scores.max()               # numerical stability
    probs: np.ndarray = np.exp(scores)
    probs /= probs.sum()
    return probs


# ── Retriever Gradient Analysis ───────────────────────────────────────────────

def retriever_gradient_weight(
    p_y_given_z: float,
    p_y_given_x: float,
    p_z_given_x: float,
) -> float:
    """§3.3 / Appendix A: r(z) = (p(y|z,x)/p(y|x) - 1) · p(z|x).
    r(z) > 0 iff document z helps predict y better than expected → increase f(x,z).
    r(z) < 0 iff document z hurts → decrease f(x,z).
    Key insight: retrieval is rewarded exactly when it improves over the average."""
    if p_y_given_x == 0.0:
        return 0.0
    return (p_y_given_z / p_y_given_x - 1.0) * p_z_given_x


def gradient_update_direction(
    p_y_given_z: float,
    p_y_given_x: float,
) -> str:
    """§3.3 Whether to increase or decrease relevance score f(x,z)."""
    if p_y_given_z > p_y_given_x:
        return "increase"   # z performs better than expected → reward retrieval
    elif p_y_given_z < p_y_given_x:
        return "decrease"   # z performs worse than expected → penalize
    else:
        return "unchanged"


# ── Asynchronous MIPS Refresh ─────────────────────────────────────────────────

class MIPSIndex:
    """§3.3 MIPS index for Maximum Inner Product Search over document embeddings.
    Becomes stale after each gradient update to Embed_doc parameters θ.
    REALM solution: asynchronous refresh every ~500 training steps."""

    def __init__(self, doc_embeddings: np.ndarray) -> None:
        self.embeddings = doc_embeddings.copy()  # snapshot of doc embeddings
        self.is_stale = False

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Approximate k-nearest neighbors by inner product (simplified to exact here)."""
        scores: np.ndarray = self.embeddings @ query
        top_k_idx = np.argsort(scores)[::-1][:k]
        return top_k_idx, scores[top_k_idx]

    def refresh(self, new_embeddings: np.ndarray) -> None:
        """§3.3 Index builder job: re-embed all documents with updated θ, rebuild index.
        Runs in parallel with trainer job. ~500 steps between refreshes in practice."""
        self.embeddings = new_embeddings.copy()
        self.is_stale = False


def retrieval_utility(
    log_prob_with_z: float,
    log_prob_with_null: float,
) -> float:
    """§Appendix D: RU(z|x) = log p(y|z,x) - log p(y|∅,x).
    Measures how useful document z is relative to the null document ∅.
    Negative RU: z is less helpful than no retrieval at all.
    RU increases steadily over pre-training; more predictive of downstream QA than loss."""
    return log_prob_with_z - log_prob_with_null


# ── Inductive Biases ─────────────────────────────────────────────────────────

def is_salient_span(token: str, named_entities: set[str], dates: set[str]) -> bool:
    """§3.4 Salient span masking: mask named entities and dates rather than random tokens.
    These require world knowledge to predict (e.g., "Fermat" prime, "July 1969").
    Critical for REALM: learning signal depends on retrieval being useful."""
    return token in named_entities or token in dates


def has_trivial_retrieval(
    masked_sentence_doc_id: int,
    retrieved_doc_id: int,
) -> bool:
    """§3.4 Prohibiting trivial retrievals: if the retrieved document IS the source
    document of x, the encoder can trivially predict y by finding the unmasked version.
    REALM excludes this during pre-training to prevent string-matching collapse."""
    return masked_sentence_doc_id == retrieved_doc_id


# ── Knowledge-Augmented Encoder (Fine-tuning) ─────────────────────────────────

def span_probability(
    start_score: float,
    end_score: float,
) -> float:
    """§3.2 Open-QA fine-tuning: span score = MLP([h_START; h_END]).
    Probability of span s..t ∝ exp(MLP([h_start; h_end])).
    REALM marginalizes over spans in matching documents for final prediction."""
    return math.exp(start_score + end_score)


def open_qa_answer_prob(
    span_probs_per_doc: list[list[float]],
    retrieval_probs: np.ndarray,
) -> float:
    """§3.2 p(y|x) = Σ_z Σ_{s∈S(z,y)} p(span_s|z,x) · p(z|x).
    S(z,y): set of spans in document z that match answer string y."""
    total: float = 0.0
    for doc_idx, spans in enumerate(span_probs_per_doc):
        doc_contribution = sum(spans) * float(retrieval_probs[doc_idx])
        total += doc_contribution
    return total


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_marginal_likelihood_sums_contributions() -> None:
    """p(y|x) should be weighted average of p(y|z,x) over retrieval distribution."""
    likelihoods = np.array([0.8, 0.2, 0.5])
    probs = np.array([0.5, 0.3, 0.2])
    expected = 0.8 * 0.5 + 0.2 * 0.3 + 0.5 * 0.2
    result = marginal_likelihood(likelihoods, probs)
    assert abs(result - expected) < 1e-9


def test_top_k_approximation_close_to_full() -> None:
    """Top-k approximation should be close to full sum when distribution is peaked."""
    rng = np.random.default_rng(0)
    n_docs = 100
    # Peaked distribution: most mass on first 5 docs
    logits = np.full(n_docs, -10.0)
    logits[:5] = rng.standard_normal(5) + 5.0  # high-probability cluster
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    likelihoods = rng.random(n_docs)
    full = marginal_likelihood(likelihoods, probs)
    approx = top_k_approximation(likelihoods, probs, k=10)
    assert abs(full - approx) < 0.05   # within 5% for peaked distribution


def test_retriever_gradient_positive_when_doc_helps() -> None:
    """r(z) > 0 when document z predicts y better than average (§3.3)."""
    weight = retriever_gradient_weight(
        p_y_given_z=0.9,   # doc z is very helpful
        p_y_given_x=0.3,   # average is low
        p_z_given_x=0.2,
    )
    assert weight > 0.0


def test_retriever_gradient_negative_when_doc_hurts() -> None:
    """r(z) < 0 when document z hurts prediction — decrease relevance score."""
    weight = retriever_gradient_weight(
        p_y_given_z=0.1,   # doc z is misleading
        p_y_given_x=0.5,   # average is higher
        p_z_given_x=0.3,
    )
    assert weight < 0.0


def test_retrieval_utility_positive_when_doc_is_useful() -> None:
    """RU > 0 when document z helps more than null document (Appendix D)."""
    ru = retrieval_utility(log_prob_with_z=-0.5, log_prob_with_null=-2.0)
    assert ru > 0.0


def test_trivial_retrieval_detected_same_document() -> None:
    """Same-document retrieval must be detected and excluded during pre-training."""
    assert has_trivial_retrieval(42, 42) is True
    assert has_trivial_retrieval(42, 43) is False


def test_retrieval_distribution_sums_to_one() -> None:
    """Retrieval distribution p(z|x) must be a valid probability distribution."""
    rng = np.random.default_rng(3)
    n_docs, d = 20, 8
    doc_embs = rng.standard_normal((n_docs, d))
    x_emb = rng.standard_normal(d)
    probs = retrieval_distribution(x_emb, doc_embs)
    assert abs(float(probs.sum()) - 1.0) < 1e-6
    assert float(probs.min()) >= 0.0


def test_mips_index_search_returns_top_k() -> None:
    """MIPS search should return k documents with highest inner product scores."""
    d, n = 4, 10
    rng = np.random.default_rng(4)
    docs = rng.standard_normal((n, d))
    # Query is identical to doc 3 → doc 3 should win
    docs[3] = np.array([10.0, 0.0, 0.0, 0.0])
    query = np.array([10.0, 0.0, 0.0, 0.0])
    index = MIPSIndex(docs)
    top_k, scores = index.search(query, k=3)
    assert int(top_k[0]) == 3


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: ICT warm-start — Inverse Cloze Task pretraining for retriever initialization
#            (§3.4); prevents cold-start where encoder learns to ignore retrieval
# uncovered: BERT-based masked language model pre-training task — full MLM with REALM;
#            requires transformer implementation
# uncovered: knowledge corpus adaptation — replacing Wikipedia corpus post-training to
#            update world knowledge (Appendix C); demonstrates modularity benefit
# uncovered: gradient derivation (Appendix A) — formal proof that REALM gradient
#            reduces to supervised learning when one gold document exists
