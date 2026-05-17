"""
Borgeaud et al. (2022) — "Improving language models by retrieving from trillions of tokens"
(Retro — Retrieval-Enhanced Transformer)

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

# ── Chunked Sequence Representation ──────────────────────────────────────────

class RetroConfig(NamedTuple):
    """§2.2 Core Retro hyperparameters for chunked retrieval.
    n=2048 tokens per sequence, m=64 tokens per chunk → l=32 chunks.
    r=128 tokens per neighbour (64 neighbour + 64 continuation).
    k=2 neighbours retrieved per chunk during training (up to 40 at eval)."""
    n: int        # sequence length (2048)
    m: int        # chunk size (64)
    k: int        # number of retrieved neighbours (2 at training, up to 40 at eval)
    r: int        # neighbour + continuation length (128 = 64 + 64)


def split_sequence_into_chunks(
    tokens: np.ndarray,
    chunk_size: int,
) -> list[np.ndarray]:
    """§2.2 Split n-token sequence X into l = n/m chunks of size m.
    C_u = (x_{(u-1)m+1}, ..., x_{u*m}). Retrieval is chunk-level, not token-level.
    Key efficiency: chunk-level retrieval → database has T/m keys, not T keys.
    Paper uses m=64; contrast with kNN-LM which stores 1 key per token."""
    n = len(tokens)
    return [tokens[i:i + chunk_size] for i in range(0, n, chunk_size)]


def compute_n_chunks(sequence_len: int, chunk_size: int) -> int:
    """§2.2 l = n/m — number of chunks per sequence."""
    return sequence_len // chunk_size


# ── Frozen BERT Retriever ─────────────────────────────────────────────────────

def bert_chunk_embedding(
    chunk_tokens: np.ndarray,
    bert_weight: np.ndarray,
) -> np.ndarray:
    """§2.3 Key = BERT(N), averaged over time — frozen during all of Retro training.
    Frozen retriever avoids periodic re-indexing (unlike REALM which updates embeddings).
    L2 distance on BERT embeddings used for nearest-neighbour search (not dot product)."""
    # Simplified: project chunk to embedding space
    emb: np.ndarray = bert_weight @ chunk_tokens
    return emb / (float(np.linalg.norm(emb)) + 1e-8)   # mean-pool normalised


def l2_distance(
    query_emb: np.ndarray,
    doc_emb: np.ndarray,
) -> float:
    """§2.3 d(C, N) = ||BERT(C) - BERT(N)||^2_2 — L2 on BERT embeddings.
    Contrast with DPR/RAG which use dot product / cosine similarity.
    L2 used with SCaNN for approximate nearest-neighbour search in O(log T) time."""
    diff = query_emb - doc_emb
    return float(np.dot(diff, diff))


def retrieve_neighbours(
    chunk_emb: np.ndarray,
    database_embs: np.ndarray,
    k: int,
) -> np.ndarray:
    """§2.3 For each chunk C_u, retrieve k nearest neighbours from database D.
    Returns indices of top-k closest document chunks (by L2 on BERT embeddings).
    Each retrieved entry is [N_j, F_j]: neighbour (64 tokens) + continuation (64 tokens)."""
    n_docs = database_embs.shape[0]
    dists = np.array([l2_distance(chunk_emb, database_embs[i]) for i in range(n_docs)])
    return np.argsort(dists)[:k]


def filter_same_document(
    candidate_indices: np.ndarray,
    source_doc_id: int,
    candidate_doc_ids: np.ndarray,
) -> np.ndarray:
    """§2.3 Causal filtering: remove neighbours from same document as training sequence.
    Prevents trivial copy: model cannot retrieve its own context chunk during training.
    Same concept as REALM's 'prohibiting trivial retrievals' (§3.4 of REALM paper)."""
    mask = candidate_doc_ids[candidate_indices] != source_doc_id
    return candidate_indices[mask]  # type: ignore[no-any-return]


# ── Database Scaling ──────────────────────────────────────────────────────────

class DatabaseScaleResult(NamedTuple):
    """§4.1 / Fig.1 middle: Retro performance improves as database scales.
    Tokens in database, corresponding bits-per-byte (lower = better).
    Wikipedia (4B) → MassiveText (1.75T): dramatic gains in language modelling."""
    database_tokens: int        # number of tokens in retrieval database
    database_keys: int          # number of BERT chunk keys (= database_tokens / 64)
    bpb_wikitext103_test: float # bits-per-byte on Wikitext103 test (lower = better)


DATABASE_SCALING_CURVE: list[DatabaseScaleResult] = [
    DatabaseScaleResult(4_000_000_000,       60_000_000,    18.97),  # Wikipedia (4B)
    DatabaseScaleResult(18_000_000_000,      800_000_000,   20.33),  # MassiveText 1%
    DatabaseScaleResult(179_000_000_000,   4_000_000_000,   14.95),  # MassiveText 10%
    DatabaseScaleResult(1_792_000_000_000, 28_000_000_000,   3.92),  # MassiveText 100%
]


def database_key_count(database_tokens: int, chunk_size: int = 64) -> int:
    """§2.2 Number of BERT keys = database_tokens / m.
    Critical efficiency: kNN-LM needs 1 key per token (15TB for Wikipedia);
    Retro needs 1 key per chunk (215GB for Wikipedia — 70× smaller index)."""
    return database_tokens // chunk_size


def chunk_vs_token_index_memory_ratio(
    n_tokens: int,
    chunk_size: int,
    embedding_dim: int = 1024,
    bytes_per_float: int = 4,
) -> dict[str, float]:
    """§4.1 / Table 4: chunk-level indexing is ~chunk_size× smaller than token-level.
    kNN-LM: 1024 floats per token → 15 TB for Wikipedia (4B tokens).
    Retro: 1024 floats per chunk of 64 → ~215 GB for same Wikipedia."""
    token_level_gb = n_tokens * embedding_dim * bytes_per_float / 1e9
    chunk_level_gb = (n_tokens // chunk_size) * embedding_dim * bytes_per_float / 1e9
    return {
        "token_level_gb": token_level_gb,
        "chunk_level_gb": chunk_level_gb,
        "reduction_factor": float(chunk_size),
    }


# ── Chunked Cross-Attention (CCA) ─────────────────────────────────────────────

def chunked_cross_attention(
    H: np.ndarray,
    E: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    """§2.4 CCA operator: each 'attending chunk' H*_u cross-attends to encoded E_u.
    H: (n, d) decoder activations.  E: (l, k, r, d) encoded neighbour representations.
    Attending chunk H*_u spans [last token of C_u, first m-1 tokens of C_{u+1}].
    Causality: last token of C_u is the first that can see retrieved content for C_u.
    First m-1 tokens of sequence cannot attend to any neighbours → CCA = identity."""
    n, d = H.shape
    l = n // chunk_size
    output = H.copy()  # default: identity (positions with no available neighbours)

    for u in range(l - 1):
        # Attending chunk H*_u: last token of C_u plus first m-1 tokens of C_{u+1}
        start = u * chunk_size + (chunk_size - 1)    # last token of chunk u
        end = start + chunk_size                      # first m-1 tokens of chunk u+1
        if end > n:
            break
        H_star_u = H[start:end]                      # shape (m, d)
        E_u = E[u]                                   # shape (k, r, d)
        # Merge neighbour and time dimensions: (k*r, d)
        E_u_flat = E_u.reshape(-1, d)
        # Simplified single-head cross-attention
        scale = float(d) ** 0.5
        attn_scores = H_star_u @ E_u_flat.T / scale  # (m, k*r)
        attn_scores -= attn_scores.max(axis=1, keepdims=True)
        attn_weights = np.exp(attn_scores)
        attn_weights /= attn_weights.sum(axis=1, keepdims=True)
        output[start:end] = attn_weights @ E_u_flat  # (m, d)

    return output


def cca_attending_chunk_offset(chunk_size: int) -> int:
    """§2.4 The attending chunk H*_u starts at position u*m + (m-1) — the last token
    of C_u. This one-token overlap maintains strict autoregressivity (Eq.1):
    the i-th token of chunk u+1 only sees neighbours retrieved from chunk u."""
    return chunk_size - 1


# ── Retro Block vs Standard LM Block ─────────────────────────────────────────

def lm_block(H: np.ndarray) -> np.ndarray:
    """§2.4 Standard transformer block: Attn(H) + Ffw(H).
    Used in 2 out of every 3 decoder layers (non-Retro layers)."""
    return H + np.tanh(H)   # type: ignore[no-any-return]  # placeholder for Attn+Ffw


def retro_block(H: np.ndarray, E: np.ndarray, chunk_size: int) -> np.ndarray:
    """§2.4 Retro block: Attn(H) + Cca(H, E) + Ffw(H).
    Paper uses Retro-block every 3 layers starting from layer 6.
    CCA integrates encoded neighbours E into the decoder pathway."""
    attended = H + np.tanh(H)                              # Attn placeholder
    fused = chunked_cross_attention(attended, E, chunk_size)  # Cca
    return fused + np.tanh(fused)  # type: ignore[no-any-return]  # Ffw placeholder


# ── Retro-Fitting ─────────────────────────────────────────────────────────────

class RetrofitConfig(NamedTuple):
    """§4.2 Retro-fitting: freeze pre-trained transformer weights, train only CCA + encoder.
    Less than 10% of weights updated for the 7B model.
    Requires only 3% of pre-training sequences to recover full retrieval performance.
    Key property: Retro[OFF] performance = original baseline exactly (frozen weights)."""
    n_frozen_params: int      # pre-trained weights, unchanged
    n_new_params: int         # CCA + retrieval encoder, randomly initialized and trained
    training_sequences: int   # sequences used for fine-tuning (3% of full pre-training)


def retrofit_parameter_fraction(
    total_params: int,
    new_params: int,
) -> float:
    """§4.2 Fraction of weights updated during Retro-fitting.
    7B model: ~7B total, ~0.5B new → <10% updated.
    Contrast with REALM which trains the entire model end-to-end."""
    return new_params / total_params


# ── Dataset Leakage Filtering ─────────────────────────────────────────────────

def jaccard_similarity_minhash(
    train_doc_shingles: set[str],
    test_doc_shingles: set[str],
) -> float:
    """§2.1 13-gram Jaccard similarity used to detect train/test overlap.
    Training documents with Jaccard >= 0.8 vs any eval document are removed.
    MinHash scheme approximates Jaccard efficiently for trillion-token datasets."""
    if not train_doc_shingles and not test_doc_shingles:
        return 0.0
    intersection = len(train_doc_shingles & test_doc_shingles)
    union = len(train_doc_shingles | test_doc_shingles)
    return intersection / union if union > 0 else 0.0


def longest_common_substring_length(s1: list[int], s2: list[int]) -> int:
    """§2.6 Compute longest common token substring between evaluation chunk and neighbour.
    r(C) = s/m where s = longest common substring length, m = chunk size.
    r(C) ranges from 0 (no overlap) to 1 (chunk fully copied from training).
    Used to compute filtered bpb(alpha) — bits-per-byte on chunks with overlap < alpha."""
    m, n = len(s1), len(s2)
    best = 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
                best = max(best, dp[i][j])
    return best


def leakage_fraction(
    chunk: list[int],
    nearest_neighbour: list[int],
) -> float:
    """§2.6 r(C) = longest common substring length / chunk size.
    r(C) >= 0.125 means 8+ contiguous tokens shared — considered local leakage.
    Retro still outperforms baseline at all leakage levels including r < 0.125."""
    lcs = longest_common_substring_length(chunk, nearest_neighbour)
    return lcs / len(chunk) if chunk else 0.0


def filtered_bits_per_byte(
    chunk_losses: list[float],
    chunk_leakage_fractions: list[float],
    chunk_byte_counts: list[int],
    alpha: float,
) -> float:
    """§2.6 bpb(alpha) = sum of chunk losses for chunks with r(C) < alpha / sum of bytes.
    alpha=1.0 gives standard full-eval bpb. alpha=0.125 filters out chunks with
    more than 8 contiguous training tokens — a conservative no-leakage threshold."""
    total_loss = 0.0
    total_bytes = 0
    for loss, r, nbytes in zip(chunk_losses, chunk_leakage_fractions, chunk_byte_counts):
        if r < alpha:
            total_loss += loss
            total_bytes += nbytes
    if total_bytes == 0:
        return float("inf")
    return total_loss / total_bytes


# ── Scaling with Model Size ────────────────────────────────────────────────────

class ModelScaleResult(NamedTuple):
    """§4.1 / Fig.1 left: Retro gain is constant across model sizes (150M to 7B params).
    Retro 7.5B ≈ parametric model with 25× more parameters (GPT-3 175B) on some tasks.
    Key result: retrieval gain does not diminish as model scales."""
    baseline_params: int    # non-embedding parameter count
    retro_params: int       # baseline + CCA + retrieval encoder
    bpb_c4_baseline: float  # C4 bits-per-byte for baseline
    bpb_c4_retro: float     # C4 bits-per-byte for Retro (lower = better)


MODEL_SCALE_RESULTS: list[ModelScaleResult] = [
    ModelScaleResult(132_000_000,   172_000_000, 1.435, 1.358),   # approximate from paper
    ModelScaleResult(368_000_000,   425_000_000, 1.340, 1.272),
    ModelScaleResult(1_309_000_000, 1_451_000_000, 1.262, 1.202),
    ModelScaleResult(6_982_000_000, 7_532_000_000, 1.220, 1.157),
]


def retro_parameter_overhead(baseline_params: int, retro_params: int) -> float:
    """§2.5 Retro adds ~19M encoder params (d'=896, 2 layers) + CCA weights per Retro-block.
    Overhead shrinks as base model grows: +30% for 132M model, +8% for 7B model."""
    return (retro_params - baseline_params) / baseline_params


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_split_sequence_produces_correct_number_of_chunks() -> None:
    """l = n/m chunks for n=2048, m=64 → 32 chunks (§2.2)."""
    tokens = np.arange(2048)
    chunks = split_sequence_into_chunks(tokens, chunk_size=64)
    assert len(chunks) == 32
    assert len(chunks[0]) == 64


def test_chunk_vs_token_index_reduction_equals_chunk_size() -> None:
    """Chunk-level index should be chunk_size× smaller than token-level (§4.1)."""
    result = chunk_vs_token_index_memory_ratio(
        n_tokens=4_000_000_000,
        chunk_size=64,
        embedding_dim=1024,
    )
    assert abs(result["reduction_factor"] - 64.0) < 1e-9
    assert result["chunk_level_gb"] < result["token_level_gb"]


def test_database_key_count_divides_by_chunk_size() -> None:
    """Database keys = tokens / chunk_size — verifies §2.2 chunk-level indexing."""
    n_tokens = 4_000_000_000
    keys = database_key_count(n_tokens, chunk_size=64)
    assert keys == n_tokens // 64


def test_l2_distance_zero_for_identical_embeddings() -> None:
    """L2 distance should be 0 for identical embeddings (§2.3)."""
    emb = np.array([1.0, 2.0, 3.0])
    assert abs(l2_distance(emb, emb)) < 1e-9


def test_l2_distance_positive_for_different_embeddings() -> None:
    """L2 distance must be positive for distinct embeddings."""
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    assert l2_distance(e1, e2) > 0.0


def test_retrieve_neighbours_returns_k_indices() -> None:
    """Retrieval should return exactly k nearest-neighbour indices (§2.3)."""
    rng = np.random.default_rng(0)
    d, n_docs, k = 8, 20, 3
    db_embs = rng.standard_normal((n_docs, d))
    query = rng.standard_normal(d)
    indices = retrieve_neighbours(query, db_embs, k=k)
    assert len(indices) == k


def test_retrieve_neighbours_finds_nearest() -> None:
    """Nearest neighbour should be the embedding identical to the query."""
    d, n_docs = 4, 10
    rng = np.random.default_rng(1)
    db_embs = rng.standard_normal((n_docs, d))
    # Make passage 3 identical to the query
    query = np.array([100.0, 0.0, 0.0, 0.0])
    db_embs[3] = query.copy()
    indices = retrieve_neighbours(query, db_embs, k=1)
    assert int(indices[0]) == 3


def test_filter_same_document_removes_source_doc() -> None:
    """Same-document neighbours must be excluded to preserve causality (§2.3)."""
    candidate_indices = np.array([0, 1, 2, 3, 4])
    candidate_doc_ids = np.array([7, 42, 5, 42, 9])  # docs 1 and 3 are from doc 42
    filtered = filter_same_document(candidate_indices, source_doc_id=42, candidate_doc_ids=candidate_doc_ids)
    assert 1 not in filtered
    assert 3 not in filtered
    assert len(filtered) == 3


def test_jaccard_similarity_identical_sets() -> None:
    """Jaccard similarity of identical sets should be 1.0 (§2.1)."""
    shingles = {"abc", "bcd", "cde"}
    sim = jaccard_similarity_minhash(shingles, shingles)
    assert abs(sim - 1.0) < 1e-9


def test_jaccard_similarity_disjoint_sets() -> None:
    """Jaccard similarity of disjoint sets should be 0.0."""
    s1 = {"abc", "bcd"}
    s2 = {"xyz", "uvw"}
    sim = jaccard_similarity_minhash(s1, s2)
    assert abs(sim) < 1e-9


def test_leakage_fraction_full_match() -> None:
    """r(C) = 1.0 when chunk is completely copied from training data (§2.6)."""
    chunk = [1, 2, 3, 4, 5]
    neighbour = [0, 1, 2, 3, 4, 5, 6]  # contains chunk as substring
    r = leakage_fraction(chunk, neighbour)
    assert abs(r - 1.0) < 1e-9


def test_leakage_fraction_no_match() -> None:
    """r(C) = 0.0 when chunk shares no tokens with any neighbour (§2.6)."""
    chunk = [1, 2, 3]
    neighbour = [4, 5, 6]
    r = leakage_fraction(chunk, neighbour)
    assert abs(r) < 1e-9


def test_filtered_bpb_excludes_high_leakage_chunks() -> None:
    """bpb(alpha) with low alpha should only count low-leakage chunks (§2.6)."""
    losses = [1.0, 2.0, 3.0]
    leakage = [0.05, 0.50, 0.02]    # middle chunk has high leakage
    byte_counts = [10, 10, 10]
    # alpha=0.1 excludes middle chunk (r=0.5)
    bpb_filtered = filtered_bits_per_byte(losses, leakage, byte_counts, alpha=0.1)
    bpb_full = filtered_bits_per_byte(losses, leakage, byte_counts, alpha=1.0)
    # Filtered bpb should differ from full bpb (excludes high-leakage chunk)
    assert abs(bpb_filtered - (1.0 + 3.0) / 20) < 1e-9
    assert abs(bpb_full - (1.0 + 2.0 + 3.0) / 30) < 1e-9


def test_chunked_cross_attention_output_shape() -> None:
    """CCA output should have same shape as decoder activations H (§2.4)."""
    rng = np.random.default_rng(2)
    n, d, chunk_size, k, r = 16, 4, 4, 2, 4
    H = rng.standard_normal((n, d))
    l = n // chunk_size
    E = rng.standard_normal((l, k, r, d))
    output = chunked_cross_attention(H, E, chunk_size)
    assert output.shape == (n, d)


def test_retro_parameter_overhead_decreases_with_scale() -> None:
    """Parameter overhead fraction should decrease as baseline model grows (§2.5)."""
    overheads = [
        retro_parameter_overhead(r.baseline_params, r.retro_params)
        for r in MODEL_SCALE_RESULTS
    ]
    # Each successive model should have smaller relative overhead
    for i in range(len(overheads) - 1):
        assert overheads[i] > overheads[i + 1], f"Overhead not decreasing at index {i}"


def test_database_scaling_curve_bpb_decreases_with_more_data() -> None:
    """More database tokens → lower bpb on Wikitext103 (§4.1 Fig.1 middle).
    Exception: MassiveText 1% shows higher bpb than Wikipedia due to domain mismatch.
    We only check that the 100% curve achieves lower bpb than Wikipedia."""
    wiki_result = next(r for r in DATABASE_SCALING_CURVE if r.database_tokens == 4_000_000_000)
    full_result = next(r for r in DATABASE_SCALING_CURVE if r.database_tokens == 1_792_000_000_000)
    assert full_result.bpb_wikitext103_test < wiki_result.bpb_wikitext103_test


def test_cca_attending_chunk_offset_is_m_minus_1() -> None:
    """Attending chunk starts at last token of C_u — one-token offset (§2.4)."""
    assert cca_attending_chunk_offset(64) == 63


def test_retrofit_parameter_fraction_is_small() -> None:
    """Retro-fitting should update less than 10% of weights for large models (§4.2).
    The 7B model adds 550M new params (7.532B - 6.982B) on top of 7.532B total → ~7%."""
    large_retro = MODEL_SCALE_RESULTS[-1]  # 7B model
    new_params = large_retro.retro_params - large_retro.baseline_params
    frac = retrofit_parameter_fraction(large_retro.retro_params, new_params)
    assert frac < 0.10


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SCaNN approximate nearest-neighbour search — O(log T) retrieval from 2T
#            token database; requires the SCaNN library and GPU/TPU infrastructure
# uncovered: bi-directional retrieval encoder — non-causal transformer conditioned on
#            decoder activations H_u via cross-attention (Algorithm 1, §2.4); requires
#            full transformer implementation
# uncovered: relative positional encodings in CCA — applied across neighbour and time
#            dimensions simultaneously (§B.1.2); architecture detail
# uncovered: Retro QA fine-tuning — format "question: {q}\nanswer: {a}", left-padded
#            so "answer:" aligns with first chunk boundary (§4.3); task-specific
# uncovered: kNN-LM baseline interpolation — λ * p_kNN + (1-λ) * p_LM with
#            λ=0.118, α=0.00785 (§4.1 / Table 4); requires full LM inference
# uncovered: MinHash 13-gram Jaccard deduplication — efficient large-scale shingle
#            comparison; requires datasketch or similar library
