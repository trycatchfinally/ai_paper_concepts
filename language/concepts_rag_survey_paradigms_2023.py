"""
Gao et al. (2023) — "Retrieval-Augmented Generation for Large Language Models: A Survey"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Sequence
import numpy as np

# ── Three RAG Paradigms (§II) ─────────────────────────────────────────────────
#
# The survey organizes RAG research into three progressively capable paradigms:
#
#   Naive RAG  (§II.A): index → retrieve → generate  ("Retrieve-Read")
#   Advanced RAG (§II.B): pre-retrieval + post-retrieval optimizations
#   Modular RAG (§II.C): pluggable modules, adaptive/iterative retrieval flows
#
# Each addresses shortcomings of the previous:
#   Naive RAG fails: precision/recall gaps; hallucination; redundant context
#   Advanced RAG adds: query rewriting; chunking strategies; reranking; compression
#   Modular RAG adds: search/memory/routing/predict modules; iterative flows; RL integration


class RAGParadigm(Enum):
    """Three-paradigm taxonomy of RAG research (§II, Figure 3)."""
    NAIVE = "naive"          # index → retrieve → generate; fixed chain
    ADVANCED = "advanced"    # pre/post-retrieval optimization; still chain-like
    MODULAR = "modular"      # pluggable modules; adaptive/iterative/recursive flows


class RetrievalProcess(Enum):
    """How retrieval is triggered within a generation pipeline (Table I)."""
    ONCE = "once"            # single retrieval before generation
    ITERATIVE = "iterative"  # alternate retrieval and generation steps
    RECURSIVE = "recursive"  # each retrieval informs the next query
    ADAPTIVE = "adaptive"    # model decides whether retrieval is needed (Self-RAG, FLARE)


class AugmentationStage(Enum):
    """When retrieval augmentation is applied in the model lifecycle (Table I, §V)."""
    PRE_TRAINING = "pre-training"   # RETRO, Atlas, RAVEN
    FINE_TUNING = "tuning"          # Self-RAG, RA-DIT, PROMPTAGATOR
    INFERENCE = "inference"         # most Naive/Advanced RAG systems; no weight updates


# ── Retrieval Granularity (§III.A.2) ─────────────────────────────────────────
#
# Granularity controls the trade-off between context richness and retrieval noise:
#
#   Fine-grained (token/phrase/sentence/proposition):
#     + precise; less noise
#     - may miss inter-sentence context; higher retrieval burden
#
#   Coarse-grained (chunk/document):
#     + richer context
#     - introduces irrelevant content that distracts LLM
#
# DenseX (Table I) uses propositions — atomic, self-contained factual statements —
# as retrieval units, improving precision over sentence-level retrieval.

class RetrievalGranularity(Enum):
    """Text retrieval granularity levels, fine-to-coarse (§III.A.2)."""
    TOKEN = "token"
    PHRASE = "phrase"
    SENTENCE = "sentence"
    PROPOSITION = "proposition"   # DenseX: atomic factual expressions
    CHUNK = "chunk"               # Atlas, Self-RAG; most common in practice
    DOCUMENT = "document"         # RePLUG, DSP; coarsest text unit


# ── Chunking Strategies (§III.B.1) ────────────────────────────────────────────

def fixed_size_chunks(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Split text into overlapping fixed-size windows (§III.B.1 baseline strategy).

    Larger chunks capture more context but add noise; smaller chunks add retrieval
    burden without ensuring semantic completeness.  Overlap is the sliding window
    extension: each chunk shares `overlap` characters with the next.
    """
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def small2big_chunks(
    text: str,
    sentence_delim: str = ". ",
) -> list[tuple[str, str]]:
    """Small2Big chunking: retrieve on sentence (small), return surrounding context (big).

    §III.B.1: "sentences (small) are used as the retrieval unit, and the preceding
    and following sentences are provided as (big) context to LLMs."

    Returns list of (small_unit, big_context) pairs.  The small unit is used for
    similarity search; the big context is what gets fed to the LLM.
    """
    sentences = [s.strip() for s in text.split(sentence_delim) if s.strip()]
    result: list[tuple[str, str]] = []
    for i, sentence in enumerate(sentences):
        prev_s = sentences[i - 1] if i > 0 else ""
        next_s = sentences[i + 1] if i < len(sentences) - 1 else ""
        big_context = " ".join(filter(None, [prev_s, sentence, next_s]))
        result.append((sentence, big_context))
    return result


# ── Sparse and Dense Retrieval (§III.D) ───────────────────────────────────────

def bm25_score(
    query_terms: list[str],
    doc_terms: list[str],
    doc_term_freqs: dict[str, int],
    doc_length: int,
    avg_doc_length: float,
    df: dict[str, int],
    n_docs: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """BM25 sparse retrieval score (§III.D — 'sparse encoder').

    BM25 is the canonical sparse retrieval baseline; it captures exact term overlap
    between query and document.  Dense retrievers (BERT-based) capture semantic
    similarity; hybrid retrieval (§III.D.1) combines both.

    BM25(d, q) = sum over terms t in q of:
      IDF(t) * TF(t, d) * (k1 + 1) / (TF(t, d) + k1 * (1 - b + b * |d| / avg_dl))

    where IDF(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
    """
    score = 0.0
    for term in query_terms:
        tf = doc_term_freqs.get(term, 0)
        if tf == 0:
            continue
        idf = math.log((n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5) + 1.0)
        tf_norm = tf * (k1 + 1) / (tf + k1 * (1.0 - b + b * doc_length / avg_doc_length))
        score += idf * tf_norm
    return score


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Dense retrieval similarity (§III.D — 'dense retriever').

    Dense retrievers (BERT-based, e.g. DPR, Contriever) encode queries and
    documents into continuous vectors; retrieval = nearest-neighbor by cosine or
    dot-product similarity.  Captures semantic overlap that BM25 misses.
    """
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion for hybrid (sparse + dense) retrieval (§III.D.1).

    Combines multiple ranked lists (e.g., BM25 + dense retriever) without requiring
    score normalization.  Each document's RRF score = sum over lists of 1 / (k + rank).
    RAGFusion (§II.C.1) applies this after expanding a query into multiple parallel
    sub-queries.

    Returns documents sorted by descending RRF score.
    """
    scores: dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ── Query Optimization (§III.C) ───────────────────────────────────────────────

def hyde_prompt(original_query: str) -> str:
    """Hypothetical Document Embeddings (HyDE) query transformation (§III.C.2).

    Instead of embedding the query directly, HyDE instructs an LLM to generate
    a hypothetical answer document, then retrieves based on that document's
    embedding.  This bridges the 'question-to-answer' embedding gap:

        retrieve(embed(hypothetical_doc)) instead of retrieve(embed(query))

    In practice this is an LLM call; here we return the prompt template.
    """
    return (
        f"Please write a factual document that answers the following question:\n"
        f"Question: {original_query}\n"
        f"Answer document:"
    )


def step_back_prompt(original_query: str) -> str:
    """Step-back prompting for query abstraction (§III.C.2, Zheng et al. 2023).

    Abstracts the specific query to a higher-level concept question.
    Both the step-back question and the original query are used for retrieval,
    and both retrieved sets are provided to the LLM for generation.
    """
    return (
        f"What is the general principle or concept behind the following question?\n"
        f"Question: {original_query}\n"
        f"General question:"
    )


def sub_query_decomposition(
    complex_query: str,
    n_subquestions: int,
) -> str:
    """Prompt for least-to-most sub-question planning (§III.C.1).

    Decomposes a complex query into simpler sub-questions that can each be
    answered independently, then synthesized for the final answer.
    Related to 'Demonstrate-Search-Predict' (DSP) and IRCoT (Table I).
    """
    return (
        f"Break the following complex question into {n_subquestions} simpler "
        f"sub-questions that build toward a complete answer:\n"
        f"Question: {complex_query}\n"
        f"Sub-questions:"
    )


# ── Context Curation: Reranking and Compression (§IV.A) ───────────────────────

def lost_in_the_middle_penalty(
    n_docs: int,
    relevance_scores: Sequence[float],
) -> float:
    """Quantify 'Lost in the Middle' degradation for center documents (§IV.A).

    Liu et al. (2023) found LLMs attend disproportionately to context at the
    beginning and end of long prompts, ignoring middle content.  A naive proxy:
    sum relevance weighted by a U-shaped attention profile (high at edges, low
    at center).

    Returns weighted relevance; higher = better utilization of provided context.
    """
    n = len(relevance_scores)
    if n == 0:
        return 0.0
    # U-shaped weight: position 0 and n-1 get weight 1.0; center gets weight 0.0
    weights = [1.0 - 2.0 * abs(i - (n - 1) / 2.0) / max(n - 1, 1) for i in range(n)]
    # Invert: high weight at edges, low at center
    u_weights = [1.0 - w for w in weights]
    return float(sum(r * w for r, w in zip(relevance_scores, u_weights)))


def mmr_rerank(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    doc_ids: list[str],
    lam: float = 0.5,
    k: int = 5,
) -> list[str]:
    """Maximal Marginal Relevance (MMR) reranking for diversity (§IV.A.1).

    MMR balances relevance to query against redundancy among selected documents.
    MMR(d_i) = lambda * sim(d_i, q) - (1 - lambda) * max_{d_j in S} sim(d_i, d_j)

    where S is the set of already-selected documents.
    lambda=1 → pure relevance; lambda=0 → pure diversity.
    """
    selected: list[str] = []
    remaining = list(range(len(doc_ids)))

    for _ in range(min(k, len(doc_ids))):
        if not remaining:
            break
        best_idx = -1
        best_score = -float("inf")
        for idx in remaining:
            relevance = cosine_similarity(query_vec, doc_vecs[idx])
            if selected:
                # Redundancy: max similarity to already-selected docs
                redundancy = max(
                    cosine_similarity(doc_vecs[idx], doc_vecs[doc_ids.index(s)])
                    for s in selected
                )
            else:
                redundancy = 0.0
            score = lam * relevance - (1.0 - lam) * redundancy
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            selected.append(doc_ids[best_idx])
            remaining.remove(best_idx)

    return selected


# ── Self-RAG: Adaptive Retrieval with Reflection Tokens (§II.C.2) ─────────────

class ReflectionToken(Enum):
    """Self-RAG special tokens for adaptive retrieval and self-evaluation (§II.C.2).

    Self-RAG (Asai et al. 2023) trains the LLM to generate special tokens that
    (a) decide whether retrieval is needed, (b) evaluate retrieved passages, and
    (c) critique its own generation.  This transcends the fixed-retrieval paradigm.
    """
    RETRIEVE = "[Retrieve]"           # model decides retrieval is needed
    IS_REL = "[IsREL]"               # passage is relevant to the query
    IS_SUPPORT = "[IsSUP]"           # generation is supported by the passage
    IS_USEFUL = "[IsUSE]"            # final output is useful to the user


def self_rag_retrieval_decision(
    generation_so_far: str,
    retrieval_threshold: float = 0.5,
    simulated_retrieval_score: float = 0.7,
) -> bool:
    """Simulate Self-RAG's adaptive retrieval decision (§II.C.2 / Table I: Adaptive).

    In Self-RAG, the LM generates a [Retrieve] token when the current generation
    context is insufficient.  Here we simulate this with a threshold on a simulated
    relevance score — the actual model uses a learned classifier via special tokens.
    """
    _ = generation_so_far   # consumed in the real model's internal state
    return simulated_retrieval_score >= retrieval_threshold


# ── FLARE: Forward-Looking Active Retrieval (§II.C.2) ─────────────────────────

def flare_retrieval_trigger(
    token_confidences: Sequence[float],
    low_prob_threshold: float = 0.5,
) -> bool:
    """FLARE triggers retrieval when generated tokens fall below a confidence threshold (§II.C.2).

    FLARE (Jiang et al. 2023) detects when the LM is uncertain (low token probability)
    and initiates a retrieval pass using the LM's own provisional generation as the query.
    Unlike Self-RAG's learned tokens, FLARE uses probability thresholding at inference time.

    Returns True if retrieval should be triggered.
    """
    return any(p < low_prob_threshold for p in token_confidences)


# ── RAG vs Fine-tuning Trade-off (§II.D) ──────────────────────────────────────

@dataclass
class KnowledgeUpdateStrategy:
    """Trade-offs between RAG, fine-tuning, and prompt engineering (§II.D, Figure 4).

    RAG:
      + Real-time knowledge updates (update index, not weights)
      + High interpretability (retrieved passages visible)
      - Higher inference latency (retrieval + LM)
      - Ethical risks from retrieved content

    Fine-tuning (FT):
      + Deep customization of behavior and style
      + Can reduce hallucinations on in-distribution queries
      - Requires expensive retraining for knowledge updates
      - May struggle on out-of-distribution / unseen data

    Prompt Engineering:
      + No model changes; minimal overhead
      - Limited by context window; no persistent knowledge update
    """
    method: str                  # "rag", "fine_tuning", "prompt_engineering"
    supports_realtime_update: bool
    requires_model_retraining: bool
    inference_latency_overhead: str   # "low", "medium", "high"
    interpretability: str             # "low", "medium", "high"
    external_knowledge_required: bool


RAG_STRATEGY = KnowledgeUpdateStrategy(
    method="rag",
    supports_realtime_update=True,
    requires_model_retraining=False,
    inference_latency_overhead="high",
    interpretability="high",
    external_knowledge_required=True,
)

FINE_TUNING_STRATEGY = KnowledgeUpdateStrategy(
    method="fine_tuning",
    supports_realtime_update=False,
    requires_model_retraining=True,
    inference_latency_overhead="low",
    interpretability="low",
    external_knowledge_required=False,
)


# ── RAG Evaluation Dimensions (§VI) ───────────────────────────────────────────

@dataclass
class RAGEvalDimensions:
    """Three dimensions for evaluating a RAG system (§VI).

    Retrieval quality:
      - context precision: fraction of retrieved chunks that are relevant
      - context recall: fraction of relevant knowledge that was retrieved

    Generation quality:
      - faithfulness: generation supported by retrieved context (vs hallucination)
      - answer relevance: response addresses the actual question

    End-to-end:
      - answer correctness: factual accuracy relative to ground truth
    """
    context_precision: float    # [0, 1] — retrieved chunks that are relevant
    context_recall: float       # [0, 1] — relevant chunks that were retrieved
    faithfulness: float         # [0, 1] — generation grounded in retrieved context
    answer_relevance: float     # [0, 1] — response relevance to query
    answer_correctness: float   # [0, 1] — factual correctness vs ground truth

    def f1_context(self) -> float:
        """Harmonic mean of context precision and recall."""
        p, r = self.context_precision, self.context_recall
        if p + r == 0.0:
            return 0.0
        return 2.0 * p * r / (p + r)


# ── Metadata-Enriched Chunking (§III.B.2) ─────────────────────────────────────

@dataclass
class EnrichedChunk:
    """A document chunk with attached metadata for filtered retrieval (§III.B.2).

    Metadata can include page number, filename, author, category, timestamp.
    Temporal metadata enables time-aware RAG: documents can be weighted by
    recency to prevent outdated knowledge from dominating retrieval.

    Reverse HyDE: LLM generates hypothetical questions answerable by the chunk;
    retrieval matches query to those hypothetical questions, bridging semantic gap.
    """
    text: str
    page: int
    filename: str
    timestamp_s: float                     # Unix timestamp; suffix _s = seconds
    hypothetical_questions: list[str] = field(default_factory=list)


def time_aware_score(
    base_score: float,
    doc_timestamp_s: float,
    query_timestamp_s: float,
    decay_halflife_s: float = 7 * 24 * 3600.0,  # 1 week default
) -> float:
    """Decay base retrieval score by document age (§III.B.2 time-aware RAG).

    Multiplies retrieval score by an exponential recency weight, ensuring fresher
    documents are preferred when knowledge changes over time.

    decay_halflife_s: time after which relevance weight halves (default: 1 week)
    """
    age_s = max(query_timestamp_s - doc_timestamp_s, 0.0)
    decay = math.exp(-math.log(2.0) * age_s / decay_halflife_s)
    return base_score * decay


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_fixed_size_chunks_no_overlap_covers_all() -> None:
    """Fixed chunking with no overlap should cover all characters."""
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = fixed_size_chunks(text, chunk_size=5, overlap=0)
    assert "".join(chunks) == text


def test_fixed_size_chunks_overlap_creates_extra_chunks() -> None:
    """Overlapping chunks should produce more chunks than non-overlapping."""
    text = "abcdefghijklmnop"
    chunks_no_overlap = fixed_size_chunks(text, chunk_size=4, overlap=0)
    chunks_overlap = fixed_size_chunks(text, chunk_size=4, overlap=2)
    assert len(chunks_overlap) > len(chunks_no_overlap)


def test_small2big_returns_sentence_and_context() -> None:
    """Small2Big should pair each sentence with surrounding context."""
    text = "Paris is beautiful. France is large. The Eiffel Tower is iconic"
    pairs = small2big_chunks(text)
    assert len(pairs) == 3
    small, big = pairs[1]
    assert "France is large" in small
    assert "Paris is beautiful" in big  # preceding sentence included


def test_bm25_score_zero_for_no_overlap() -> None:
    """BM25 should return 0 when query terms are absent from document."""
    score = bm25_score(
        query_terms=["zebra", "elephant"],
        doc_terms=["cat", "dog"],
        doc_term_freqs={"cat": 2, "dog": 1},
        doc_length=3,
        avg_doc_length=3.0,
        df={"cat": 10, "dog": 5},
        n_docs=100,
    )
    assert score == 0.0


def test_bm25_score_positive_for_matching_term() -> None:
    """BM25 should return positive score for matching terms."""
    score = bm25_score(
        query_terms=["python"],
        doc_terms=["python", "code"],
        doc_term_freqs={"python": 3, "code": 1},
        doc_length=4,
        avg_doc_length=4.0,
        df={"python": 10},
        n_docs=1000,
    )
    assert score > 0.0


def test_cosine_similarity_identical_vectors() -> None:
    """Cosine similarity of identical vectors must be 1.0."""
    v = np.array([1.0, 2.0, 3.0])
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-9


def test_cosine_similarity_orthogonal_vectors() -> None:
    """Cosine similarity of orthogonal vectors must be 0.0."""
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(cosine_similarity(a, b)) < 1e-9


def test_rrf_ranks_doc_appearing_in_multiple_lists_higher() -> None:
    """RRF should rank documents appearing in more lists higher."""
    list1 = ["doc_a", "doc_b", "doc_c"]
    list2 = ["doc_b", "doc_d", "doc_a"]
    results = reciprocal_rank_fusion([list1, list2])
    ranked_ids = [doc_id for doc_id, _ in results]
    # doc_b appears at rank 2 in list1 and rank 1 in list2 → highest RRF
    assert ranked_ids[0] in ("doc_a", "doc_b")   # both appear in both lists


def test_rrf_scores_nonnegative() -> None:
    """All RRF scores should be positive."""
    results = reciprocal_rank_fusion([["x", "y"], ["y", "z"]])
    assert all(score > 0.0 for _, score in results)


def test_mmr_returns_k_documents() -> None:
    """MMR reranker should return exactly k documents."""
    rng = np.random.default_rng(42)
    query_vec = rng.standard_normal(8)
    doc_vecs = rng.standard_normal((10, 8))
    doc_ids = [f"doc_{i}" for i in range(10)]
    result = mmr_rerank(query_vec, doc_vecs, doc_ids, k=4)
    assert len(result) == 4


def test_mmr_no_duplicate_docs() -> None:
    """MMR should never select the same document twice."""
    rng = np.random.default_rng(7)
    query_vec = rng.standard_normal(8)
    doc_vecs = rng.standard_normal((6, 8))
    doc_ids = [f"d{i}" for i in range(6)]
    result = mmr_rerank(query_vec, doc_vecs, doc_ids, k=6)
    assert len(result) == len(set(result))


def test_flare_triggers_on_low_confidence_token() -> None:
    """FLARE should trigger retrieval when any token is below threshold."""
    assert flare_retrieval_trigger([0.9, 0.8, 0.3], low_prob_threshold=0.5)


def test_flare_does_not_trigger_on_high_confidence() -> None:
    """FLARE should not trigger retrieval when all tokens are above threshold."""
    assert not flare_retrieval_trigger([0.9, 0.8, 0.7], low_prob_threshold=0.5)


def test_rag_eval_f1_context_harmonic_mean() -> None:
    """f1_context should be the harmonic mean of precision and recall."""
    dims = RAGEvalDimensions(
        context_precision=0.8,
        context_recall=0.6,
        faithfulness=1.0,
        answer_relevance=1.0,
        answer_correctness=1.0,
    )
    expected = 2 * 0.8 * 0.6 / (0.8 + 0.6)
    assert abs(dims.f1_context() - expected) < 1e-9


def test_time_aware_score_decays_with_age() -> None:
    """Older documents should receive lower time-aware scores than fresh ones."""
    base = 0.9
    query_ts = 1_700_000_000.0
    fresh_ts = query_ts - 3600.0             # 1 hour old
    stale_ts = query_ts - 14 * 24 * 3600.0  # 2 weeks old
    fresh_score = time_aware_score(base, fresh_ts, query_ts)
    stale_score = time_aware_score(base, stale_ts, query_ts)
    assert fresh_score > stale_score


def test_lost_in_the_middle_penalizes_center() -> None:
    """Relevant documents at edges contribute more than equally relevant docs at center.

    The U-shaped weight is highest at edge positions (LLM attends there) and lowest
    at the center.  So edge-biased relevance produces a higher weighted score than
    center-biased relevance: the 'lost in the middle' effect means central relevance
    is effectively wasted.
    """
    n = 5
    edge_biased = [1.0, 0.2, 0.2, 0.2, 1.0]    # high relevance at edges
    center_biased = [0.2, 0.2, 1.0, 0.2, 0.2]   # high relevance at center
    edge_score = lost_in_the_middle_penalty(n, edge_biased)
    center_score = lost_in_the_middle_penalty(n, center_biased)
    # Edge-biased > center-biased: high relevance at positions LLM attends to
    assert edge_score > center_score


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Knowledge Graph indexing and sub-graph retrieval (§III.A.1, SURGE, RoG)
# uncovered: RAPTOR hierarchical tree-summary indexing (§III.B.3, Table I)
# uncovered: LLMLingua token-level prompt compression — requires small LM (§IV.A.2)
# uncovered: RECOMP contrastive training for information condensers (§IV.A.2)
# uncovered: RAGAs / TruLens evaluation frameworks (§VI) — require external services
# uncovered: Self-RAG special-token training with learned [Retrieve]/[IsREL] tokens (§II.C.2)
# uncovered: ITER-RETGEN iterative retrieve-generate loop (§II.C.2, Table I)
# uncovered: DSP Demonstrate-Search-Predict framework (§II.C.2)
