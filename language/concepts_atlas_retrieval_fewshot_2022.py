"""
Izacard et al. (2022) — "Atlas: Few-shot Learning with Retrieval Augmented Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import Sequence
import numpy as np

# ── Architecture Overview ─────────────────────────────────────────────────────
#
# Atlas (§2) = dual-encoder retriever + Fusion-in-Decoder (FiD) language model.
#
# Inference pipeline:
#   1. Encode query q → q_vec  (query encoder, BERT-base Contriever)
#   2. Retrieve top-K docs by dot-product q_vec · d_vec  (approximate nearest-neighbor)
#   3. FiD encodes each (query + doc_k) independently in the encoder
#   4. Decoder cross-attends over concatenated encoder outputs → generates answer
#
# Key design decisions (§2.1):
#   - Query and document encoders are independent (dual-encoder) → documents can be
#     pre-indexed without knowing the query.
#   - Average pooling over last hidden layer → single vector per sequence.
#   - FiD scales encoder work linearly with K (O(K·L²) not O(KL)²), whereas naive
#     concatenation of all documents makes self-attention quadratic in K.


# ── Dual-Encoder Retriever ────────────────────────────────────────────────────

def dot_product_score(query_vec: np.ndarray, doc_vec: np.ndarray) -> float:
    """Relevance score between query and document (§2.1 Eq. 1, numerator).

    The retriever ranks documents by dot-product similarity between their dense
    embeddings.  Contriever is pre-trained with MoCo contrastive loss (unsupervised).
    """
    return float(np.dot(query_vec, doc_vec))


def retriever_distribution(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Softmax distribution over K documents for retriever (§2.1 Eq. 1).

    p_retr(d_k) = softmax(s(q, d_k) / θ)

    where s is the dot-product and θ is a temperature hyperparameter.
    Used as the retriever's predicted relevance distribution in all four
    retriever training objectives (§2.2).
    """
    scores = doc_vecs @ query_vec / temperature   # (K,)
    scores -= scores.max()                         # numerical stability
    exp_scores = np.exp(scores)
    return np.asarray(exp_scores / exp_scores.sum())


def top_k_retrieve(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return indices and scores of the top-K documents (§2.1).

    In practice this uses approximate nearest-neighbor search (FAISS), but the
    mathematical operation is just argmax over dot products.
    Returns (indices, scores) sorted descending by score.
    """
    scores = doc_vecs @ query_vec               # (N,)
    indices = np.argsort(scores)[::-1][:k]     # top-K indices
    return indices, scores[indices]


# ── Index Refresh Overhead ────────────────────────────────────────────────────

def index_refresh_overhead(
    n_docs: int,
    p_retr: int,
    p_lm: int,
    batch_size: int,
    k_docs: int,
    refresh_every_r_steps: int,
) -> float:
    """Fractional computational overhead of full index refresh (§2.4 Eq. 2).

    Atlas must periodically re-embed all N documents after retriever updates
    to keep the index fresh.  The overhead relative to LM training steps is:

        overhead = N * P_retr / (4 * B * K * P_lm * R)

    where:
      N            = number of documents in the index (37M Wikipedia passages)
      P_retr       = retriever parameter count (BERT-base ≈ 110M)
      P_lm         = language model parameter count (T5-XL ≈ 3B)
      B            = batch size (64 during pre-training)
      K            = documents retrieved per query (20)
      R            = steps between index refreshes (1000)
      factor 4     = accounts for backward pass + activation checkpointing

    With BERT-base / T5-XL, P_retr / P_lm ≈ 1/25, leading to ~30% overhead
    at the paper's default hyperparameters.
    """
    lm_cost_per_step = 4 * batch_size * k_docs * p_lm
    index_cost_per_refresh = n_docs * p_retr
    return index_cost_per_refresh / (lm_cost_per_step * refresh_every_r_steps)


def reranking_overhead(
    l_candidates: int,
    k_top: int,
    p_retr: int,
    p_lm: int,
    batch_size: int,
) -> float:
    """Fractional overhead of re-ranking strategy (§2.4).

    Retrieve top-L from stale index, re-embed and re-rank with fresh retriever,
    pass top-K to LM.  This avoids full index refresh at the cost of:

        overhead = (B * L * P_retr) / (4 * B * K * P_lm)
                 = L / (4 * K * P_lm / P_retr)
                 ≈ L / (100 * K)   when P_retr/P_lm ≈ 1/25

    With L = 10K, overhead is ~10% (compared to 30% for full index refresh).
    """
    return (batch_size * l_candidates * p_retr) / (4 * batch_size * k_top * p_lm)


# ── Retriever Training Objectives ─────────────────────────────────────────────
#
# All four objectives (§2.2) distill a "document importance" signal from the LM
# back into the retriever, without requiring annotated query-document pairs.
# The retriever loss is always KL(target || p_retr); only the target differs.
#
# Key: StopGradient is applied on the LM-derived target so that the LM itself
# is NOT updated by the retriever objective.


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-15) -> float:
    """KL(p || q) — measures divergence of retriever distribution from target.

    All four retriever objectives minimize KL(p_target || p_retr),
    just with different constructions of p_target.
    """
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.sum(p * np.log(p / q)))


def adist_target(
    attn_scores: np.ndarray,
    value_norms_sq: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Attention Distillation (ADist) target distribution (§2.2).

    Cross-attention scores alone do not capture document importance: the
    contribution of token n is α_n · ||v_n||², not α_n alone (§2.2).
    ADist aggregates α_n · ||v_n||² over all heads, layers, and tokens
    for each document, then applies Softmax.

    attn_scores  : (K,) — pre-aggregated attention score per document
    value_norms_sq: (K,) — pre-aggregated ||v_n||² per document
    """
    weighted = attn_scores * value_norms_sq
    # Softmax over weighted importance (temperature controls peakiness)
    weighted = weighted / temperature
    weighted -= weighted.max()
    exp_w = np.exp(weighted)
    return np.asarray(exp_w / exp_w.sum())


def emdr2_target(lm_log_probs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """EMDR² (EM over Documents) target distribution (§2.2, Sachan et al. 2021).

    Treats retrieved documents as latent variables and applies EM.
    The M-step target is: p_target(d_k) ∝ p_retr(d_k) * p_lm(answer | query, d_k).

    In practice (token-level EMDR²), the distribution that maximises the objective
    is an indicator on the document with highest p_lm, so the target becomes:

        p_target = softmax(log p_retr + log p_lm)

    Here we use only the LM log-probs term (retriever probability is folded into
    the KL objective; see paper Eq. 4), so the target concentrates on the most
    useful document.

    lm_log_probs: (K,) — log p_lm(answer | query, d_k) for each document
    """
    scaled = lm_log_probs / temperature
    scaled -= scaled.max()
    exp_s = np.exp(scaled)
    return np.asarray(exp_s / exp_s.sum())


def pdist_target(lm_log_probs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Perplexity Distillation (PDist) target distribution (§2.2).

    Simpler than EMDR2: uniform prior over documents, so the posterior is:

        p_target(d_k) proportional to p_lm(output | query, d_k)   (uniform prior)

    Equivalently:
        p_target = softmax(log p_lm(output | query, d_k) / theta)

    PDist was chosen for the final Atlas model: more stable than EMDR2 or ADist,
    more computationally efficient than LOOP (Table 1, §4.3).

    lm_log_probs: (K,) — log p_lm(answer | query, d_k) for each document
    """
    scaled = lm_log_probs / temperature
    scaled -= scaled.max()
    exp_s = np.exp(scaled)
    return np.asarray(exp_s / exp_s.sum())


def loop_target(
    lm_log_probs_leave_one_out: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Leave-One-Out Perplexity (LOOP) target distribution (§2.2).

    For each document d_k, compute the LM log-probability of the output when
    d_k is *removed* from the top-K context (i.e., using K-1 documents).
    A large drop in log-probability signals that d_k was important.

    p_target(d_k) proportional to softmax( -log p_lm(output | query, D_K setminus {d_k}) / theta )

    More faithful to how the LM uses documents (conditions on K-1 docs, same
    as training), but 2x more expensive than PDist/EMDR2 (K extra LM passes).

    lm_log_probs_leave_one_out: (K,) — log p_lm computed with each doc removed
    """
    importance = -lm_log_probs_leave_one_out   # higher drop → more important
    scaled = importance / temperature
    scaled -= scaled.max()
    exp_s = np.exp(scaled)
    return np.asarray(exp_s / exp_s.sum())


# ── Fusion-in-Decoder (FiD) ───────────────────────────────────────────────────

def fid_encoder_inputs(query: str, docs: Sequence[str]) -> list[str]:
    """Construct per-document encoder inputs for FiD (§2.1).

    Each document is encoded independently with the query prepended.
    The encoder runs K times (one per document), then the K outputs are
    concatenated before the decoder performs cross-attention over the full
    K*L_enc token sequence.  This is linear in K (unlike full-concat self-attention
    which is quadratic).
    """
    return [f"{query} {doc}" for doc in docs]


def fid_attention_complexity(k: int, l_enc: int) -> dict[str, int]:
    """Compare encoder attention complexity for FiD vs naive concatenation (§2.1).

    FiD encoder: K independent passes of length L_enc → O(K * L_enc²)
    Naive concat: one pass of length K * L_enc → O((K * L_enc)²) = O(K² * L_enc²)

    FiD decoder: cross-attention over K * L_enc tokens → O(L_dec * K * L_enc),
    which is linear in K.
    """
    return {
        "fid_encoder": k * l_enc ** 2,
        "naive_encoder": (k * l_enc) ** 2,
        "fid_speedup_factor": k,         # FiD is K× cheaper in the encoder
    }


# ── Query-Side Fine-Tuning ────────────────────────────────────────────────────

def query_side_finetuning_overhead(
    batch_size: int,
    l_candidates: int,
    p_retr: int,
    p_lm: int,
    k_top: int,
) -> float:
    """Overhead of query-side fine-tuning (§2.4).

    When only the query encoder is updated, document embeddings never change,
    so the index never needs refreshing → zero index-refresh overhead.

    The only extra cost is re-embedding L query-side candidates each step
    (same as the re-ranking strategy), so overhead ≈ reranking_overhead().
    In the 64-shot setting, query-side fine-tuning matches or slightly exceeds
    full fine-tuning accuracy (Table 4, §4.4).
    """
    return reranking_overhead(l_candidates, k_top, p_retr, p_lm, batch_size)


# ── Pre-training Tasks ─────────────────────────────────────────────────────────
#
# Three self-supervised tasks used to jointly pre-train retriever + LM (§2.3):
#
#   prefix_lm: split passage into two halves; retrieve on first, predict second.
#   masked_lm: mask 15% spans with sentinel tokens; predict masked spans.
#   title_to_section: query = article+section title; output = section text.
#
# Result: masked LM gave best average downstream performance (Table 2, §4.3).
# Atlas final model uses masked LM for pre-training.

def masked_lm_masking_ratio(total_tokens: int, span_avg_len: int = 3) -> int:
    """Number of spans to sample for 15% masking ratio (§2.3).

    15% of total_tokens masked; each span has average length span_avg_len.
    """
    target_masked = int(0.15 * total_tokens)
    return max(1, target_masked // span_avg_len)


# ── Product Quantization Index Compression ────────────────────────────────────

def pq_memory_reduction(
    n_docs: int,
    embed_dim: int,
    n_subvectors: int,
    n_centroids: int,
    dtype_bytes: int = 4,
) -> dict[str, float]:
    """Memory usage with and without product quantization (PQ) compression (§5).

    Product quantization (Johnson et al. 2019 / FAISS) splits each embedding
    into n_subvectors sub-vectors, each quantized to one of n_centroids centroids.
    Instead of storing embed_dim floats, store n_subvectors bytes (centroid index).

    Atlas achieves 5× memory reduction with PQ while preserving most accuracy
    (Table 8, §5).

    Returns dict with:
      dense_gb: uncompressed index size in GiB
      pq_gb:    PQ-compressed index size in GiB
      reduction_factor: dense_gb / pq_gb
    """
    dense_bytes = n_docs * embed_dim * dtype_bytes
    # PQ: n_subvectors bytes per vector (one centroid index per sub-vector,
    # assumes n_centroids ≤ 256 so fits in uint8)
    pq_bytes_per_vec = n_subvectors                # 1 byte per centroid index
    pq_bytes = n_docs * pq_bytes_per_vec
    dense_gb = dense_bytes / (1024 ** 3)
    pq_gb = pq_bytes / (1024 ** 3)
    return {
        "dense_gb": dense_gb,
        "pq_gb": pq_gb,
        "reduction_factor": dense_gb / pq_gb if pq_gb > 0 else float("inf"),
    }


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_retriever_distribution_sums_to_one() -> None:
    """p_retr must be a valid probability distribution."""
    rng = np.random.default_rng(0)
    query_vec = rng.standard_normal(64)
    doc_vecs = rng.standard_normal((10, 64))
    p = retriever_distribution(query_vec, doc_vecs)
    assert abs(p.sum() - 1.0) < 1e-9
    assert (p >= 0).all()


def test_top_k_retrieve_returns_k_docs() -> None:
    """top_k_retrieve must return exactly k results."""
    rng = np.random.default_rng(1)
    query_vec = rng.standard_normal(32)
    doc_vecs = rng.standard_normal((100, 32))
    indices, scores = top_k_retrieve(query_vec, doc_vecs, k=5)
    assert len(indices) == 5
    assert len(scores) == 5


def test_top_k_retrieve_descending_order() -> None:
    """Scores must be sorted descending."""
    rng = np.random.default_rng(2)
    query_vec = rng.standard_normal(32)
    doc_vecs = rng.standard_normal((50, 32))
    _, scores = top_k_retrieve(query_vec, doc_vecs, k=10)
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


def test_index_refresh_overhead_paper_example() -> None:
    """Reproduce the ~30% overhead from §2.4 with paper's default hyperparameters."""
    overhead = index_refresh_overhead(
        n_docs=37_000_000,
        p_retr=110_000_000,      # BERT-base
        p_lm=3_000_000_000,     # T5-XL (3B)
        batch_size=64,
        k_docs=20,
        refresh_every_r_steps=1000,
    )
    # Paper states overhead ≈ 30%; allow a reasonable range
    assert 0.25 <= overhead <= 0.40, f"Expected ~0.30, got {overhead:.3f}"


def test_reranking_lower_overhead_than_full_refresh() -> None:
    """Re-ranking top-100 should give lower overhead than full index refresh."""
    full = index_refresh_overhead(
        n_docs=37_000_000,
        p_retr=110_000_000,
        p_lm=3_000_000_000,
        batch_size=64,
        k_docs=20,
        refresh_every_r_steps=1000,
    )
    rerank = reranking_overhead(
        l_candidates=200,   # re-rank top 200
        k_top=20,
        p_retr=110_000_000,
        p_lm=3_000_000_000,
        batch_size=64,
    )
    assert rerank < full


def test_kl_divergence_zero_for_identical_distributions() -> None:
    """KL(p || p) must be zero."""
    p = np.array([0.1, 0.5, 0.4])
    assert abs(kl_divergence(p, p)) < 1e-9


def test_kl_divergence_nonnegative() -> None:
    """KL divergence is always non-negative (Gibbs inequality)."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        p = rng.dirichlet(np.ones(5))
        q = rng.dirichlet(np.ones(5))
        assert kl_divergence(p, q) >= -1e-12


def test_pdist_target_sums_to_one() -> None:
    """PDist target must be a valid probability distribution."""
    log_probs = np.array([-2.3, -1.1, -0.5, -3.0])
    target = pdist_target(log_probs)
    assert abs(target.sum() - 1.0) < 1e-9
    assert (target >= 0).all()


def test_pdist_highest_lm_prob_gets_highest_weight() -> None:
    """Document with best LM score should receive highest weight."""
    log_probs = np.array([-3.0, -0.5, -2.0, -1.5])
    target = pdist_target(log_probs)
    assert target.argmax() == 1   # index 1 has highest log_prob


def test_loop_removes_worst_doc_gets_lowest_importance() -> None:
    """Removing the least useful document should cause the smallest perplexity drop."""
    # If removing doc 2 causes the smallest drop (log prob barely changes),
    # doc 2 gets the lowest LOOP importance.
    leave_one_out = np.array([-1.0, -1.0, -0.6, -1.0])  # removing doc 2 → -0.6 (small drop)
    importance = -leave_one_out   # negated: smaller drop = lower importance
    target = loop_target(leave_one_out)
    assert target.argmin() == 2   # doc 2 had smallest drop → least important


def test_fid_encoder_inputs_length() -> None:
    """FiD produces one (query, doc) pair per document."""
    query = "What is the capital of France?"
    docs = ["Paris is the capital.", "France is in Europe.", "The Seine river flows through Paris."]
    inputs = fid_encoder_inputs(query, docs)
    assert len(inputs) == len(docs)
    for inp in inputs:
        assert query in inp


def test_fid_encoder_speedup_linear_in_k() -> None:
    """FiD encoder should be K times cheaper than naive concatenation."""
    k, l_enc = 20, 100
    complexities = fid_attention_complexity(k, l_enc)
    assert complexities["fid_speedup_factor"] == k
    assert complexities["fid_encoder"] * k == complexities["naive_encoder"]


def test_pq_compression_reduction_factor() -> None:
    """PQ with dim=768, M=96 sub-vectors should give ~32× reduction (768*4/96=32)."""
    result = pq_memory_reduction(
        n_docs=1_000_000,
        embed_dim=768,
        n_subvectors=96,
        n_centroids=256,
        dtype_bytes=4,
    )
    expected_reduction = 768 * 4 / 96   # = 32
    assert abs(result["reduction_factor"] - expected_reduction) < 0.01


def test_masked_lm_masking_ratio_approx_15pct() -> None:
    """Masked span count should target ~15% of tokens."""
    total = 200
    n_spans = masked_lm_masking_ratio(total)
    masked_tokens = n_spans * 3       # average span length = 3
    ratio = masked_tokens / total
    assert 0.10 <= ratio <= 0.20, f"Masking ratio {ratio:.2f} outside expected range"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Contriever pre-training with MoCo contrastive loss — requires deep learning framework
# uncovered: T5 Fusion-in-Decoder full forward/backward pass — requires transformers library
# uncovered: FAISS approximate nearest-neighbor index construction and querying
# uncovered: EMDR² token-level EM with StopGradient through p_lm — requires autograd
# uncovered: de-biased MMLU inference with cyclic answer-letter permutations (§4.5.1 Table 6)
# uncovered: temporal index update experiments (TempLAMA, §4.1) — dataset-specific
# uncovered: CCNet common crawl preprocessing pipeline (§4.2)
