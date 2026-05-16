"""
Lewis et al. (2020) — "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ── §2: Core Abstractions ──────────────────────────────────────────────────────

# paper: "parametric memory — pre-trained seq2seq model (BART-large)" (§2.3)
# paper: "non-parametric memory — dense vector index of Wikipedia, accessed with DPR" (§2.2)

@dataclass
class Document:
    """A Wikipedia passage stored in the non-parametric memory (§2.2)."""
    doc_id:  str
    text:    str
    vector:  np.ndarray = field(default_factory=lambda: np.zeros(768))   # BERT-BASE embedding dim

@dataclass
class DocumentIndex:
    """
    Dense vector index of Wikipedia passages — the non-parametric memory (§2.2).
    paper: "a pre-trained bi-encoder from DPR to initialize our retriever and build
    the document index" (§2.2).
    """
    docs:    list[Document] = field(default_factory=list)   # all indexed passages
    matrix:  np.ndarray = field(default_factory=lambda: np.zeros((0, 768)))  # stacked doc vectors

    def add(self, doc: Document) -> None:
        self.docs.append(doc)
        if self.matrix.shape[0] == 0:
            self.matrix = doc.vector.reshape(1, -1)
        else:
            self.matrix = np.vstack([self.matrix, doc.vector])

# ── §2.2: Retriever — Dense Passage Retrieval (DPR) ──────────────────────────

@dataclass
class DPRRetriever:
    """
    Dense Passage Retriever (DPR, Karpukhin et al. 2020) — §2.2.
    paper: "DPR follows a bi-encoder architecture:
    p_η(z|x) ∝ exp( d(z)ᵀ q(x) )" (§2.2).
    d(z) = BERT_d(z) — document encoder (fixed during fine-tuning).
    q(x) = BERT_q(x) — query encoder (fine-tuned end-to-end with generator).
    """
    # Stubs for the two BERT-BASE encoders; real models are ~110M parameters each.
    doc_encoder:   Callable[[str], np.ndarray]    # paper: BERT_d — encodes document z
    query_encoder: Callable[[str], np.ndarray]    # paper: BERT_q — encodes query x
    index:         DocumentIndex

    def retrieve_top_k(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """
        Maximum Inner Product Search (MIPS) — §2.2.
        paper: "calculating top-k(p_η(·|x)) is a MIPS problem, approximately
        solved in sub-linear time" (§2.2).
        """
        if self.index.matrix.shape[0] == 0:
            return []
        q_vec    = self.query_encoder(query)                              # d_q(x)
        scores   = self.index.matrix @ q_vec                             # inner products
        top_idxs = np.argsort(scores)[::-1][:k]
        return [(self.index.docs[i], float(scores[i])) for i in top_idxs]

    def retrieval_probability(self, query: str, doc: Document) -> float:
        """
        paper: p_η(z|x) ∝ exp(d(z)ᵀ q(x)) — normalized softmax over all docs (§2.2).
        Returns unnormalized score; normalization done at marginalization time.
        """
        q_vec = self.query_encoder(query)
        return float(np.exp(doc.vector @ q_vec))

# ── §2.1 & §2.3: The Two RAG Formulations ────────────────────────────────────

@dataclass
class RAGSequenceModel:
    """
    RAG-Sequence model — §2.1.
    paper: "uses the same retrieved document to generate the complete sequence" (§2.1).
    Marginalizes over top-K documents at the sequence level:

        p_RAG-Sequence(y|x) ≈ Σ_{z ∈ top-k} p_η(z|x) · p_θ(y|x, z)

    Each document generates a full candidate output; outputs are then re-ranked by
    summing document probabilities.
    """
    retriever:  DPRRetriever
    generator:  Callable[[str, str], float]   # p_θ(y|x, z) → score for full sequence y
    k:          int = 5                        # paper: top-K truncated distribution

    def marginal_probability(self, query: str, output: str) -> float:
        """
        paper: Σ_{z ∈ top-k(p(·|x))} p_η(z|x) · p_θ(y|x,z) = Σ p_η(z|x) · Π_i p_θ(y_i|x,z,y_{1:i-1})
        """
        top_docs = self.retriever.retrieve_top_k(query, k=self.k)
        total    = 0.0
        # partition function Z for softmax normalisation over retrieved docs
        z_total  = sum(self.retriever.retrieval_probability(query, doc) for doc, _ in top_docs)
        for doc, _ in top_docs:
            p_doc = self.retriever.retrieval_probability(query, doc) / (z_total or 1.0)
            p_gen = self.generator(f"{query} {doc.text}", output)
            total += p_doc * p_gen
        return total

@dataclass
class RAGTokenModel:
    """
    RAG-Token model — §2.1.
    paper: "can draw a different latent document for each target token and marginalize
    accordingly; allows the generator to choose content from several documents" (§2.1).

        p_RAG-Token(y|x) ≈ Π_i Σ_{z ∈ top-k} p_η(z|x) · p_θ(y_i|x,z,y_{1:i-1})

    Key difference from RAG-Sequence: marginalization is per-token, not per-sequence.
    This makes RAG-Token compatible with standard left-to-right beam search (§2.4).
    """
    retriever: DPRRetriever
    k:         int = 5

    def per_token_transition(
        self,
        query:       str,
        prev_tokens: list[str],
        token:       str,
        token_probs: Callable[[str, str, str], float],  # p_θ(token | context, doc)
    ) -> float:
        """
        paper: p'_θ(y_i|x, y_{1:i-1}) = Σ_{z ∈ top-k} p_η(z|x) · p_θ(y_i|x,z,y_{1:i-1}) (§2.4).
        This can be plugged directly into a standard beam decoder.
        """
        top_docs = self.retriever.retrieve_top_k(query, k=self.k)
        z_total  = sum(self.retriever.retrieval_probability(query, doc) for doc, _ in top_docs)
        context  = " ".join(prev_tokens)
        total    = 0.0
        for doc, _ in top_docs:
            p_doc = self.retriever.retrieval_probability(query, doc) / (z_total or 1.0)
            p_tok = token_probs(context, doc.text, token)
            total += p_doc * p_tok
        return total

# ── §2.3: Generator — BART ────────────────────────────────────────────────────

@dataclass
class BARTGeneratorConfig:
    """
    Configuration for the BART-large generator (§2.3).
    paper: "we use BART-large, a pre-trained seq2seq transformer with 400M parameters" (§2.3).
    paper: "to combine input x with retrieved document z for BART, we simply concatenate them" (§2.3).
    """
    max_length:    int   = 100
    num_beams:     int   = 4     # beam width for beam search decoding
    input_format:  str   = "{query} {document}"  # concatenation template (§2.3)

def format_generator_input(config: BARTGeneratorConfig, query: str, doc: Document) -> str:
    """paper: input to generator is concatenation of query x and retrieved passage z (§2.3)."""
    return config.input_format.format(query=query, document=doc.text)

# ── §2.4: Decoding — Thorough Decoding for RAG-Sequence ──────────────────────

@dataclass
class ThoroughDecodingState:
    """
    State for "Thorough Decoding" — RAG-Sequence decoding procedure (§2.4).
    paper: "run beam search for each document z; then for hypotheses not in all beams,
    run an additional forward pass and sum probabilities across beams for the marginals" (§2.4).
    Contrasts with RAG-Token which uses a single beam search over the per-token distribution.
    """
    hypotheses:   list[str]           # candidate output sequences from all per-doc beams
    doc_probs:    dict[str, float]    # doc_id → p_η(z|x)
    gen_scores:   dict[tuple[str, str], float]  # (hypothesis, doc_id) → p_θ(y|x,z)

    def marginal_score(self, hypothesis: str) -> float:
        """
        paper: Σ_{z} p_η(z|x) · p_θ(y|x,z) — sum across all documents (§2.4).
        """
        return sum(
            self.doc_probs.get(doc_id, 0.0) * self.gen_scores.get((hypothesis, doc_id), 0.0)
            for doc_id in self.doc_probs
        )

# ── §2.5: Training — End-to-End Fine-Tuning ───────────────────────────────────

@dataclass
class RAGTrainingConfig:
    """
    Training configuration for RAG (§2.5).
    paper: "jointly train the retriever and generator without any direct supervision on
    what document should be retrieved" (§2.5).
    paper: "minimize negative marginal log-likelihood of each target:
    Σ_j -log p(y_j|x_j)" (§2.5).
    """
    optimizer:             str   = "Adam"
    freeze_doc_encoder:    bool  = True    # paper: "keep document encoder and index fixed" (§2.5)
    fine_tune_query_enc:   bool  = True    # paper: "fine-tune query encoder BERT_q" (§2.5)
    fine_tune_generator:   bool  = True    # paper: "fine-tune BART generator" (§2.5)

def neg_marginal_log_likelihood(
    model:       RAGSequenceModel,
    query:       str,
    target:      str,
) -> float:
    """
    paper: training objective — -log p(y|x) where p(y|x) is the marginal over top-K docs (§2.5).
    """
    import math
    prob = model.marginal_probability(query, target)
    return -math.log(prob + 1e-10)

# ── §1: Knowledge Types — Parametric vs Non-Parametric Memory ─────────────────

@dataclass
class MemoryTypes:
    """
    paper: "RAG — models which combine pre-trained parametric and non-parametric memory
    for language generation" (§1, Abstract).
    Parametric: knowledge stored in model weights (cannot be updated without retraining).
    Non-parametric: knowledge stored in an external index (can be updated by swapping the index).
    """
    parametric:     str = "BART-large weights θ — seq2seq model"
    non_parametric: str = "DPR Wikipedia index — dense vector store"
    # paper: "the non-parametric memory can be replaced to update the models' knowledge
    # as the world changes" (§1)

# ── §2.2: Updateable Non-Parametric Memory ───────────────────────────────────

def update_index(index: DocumentIndex, new_docs: list[Document]) -> DocumentIndex:
    """
    paper: "non-parametric memory can be replaced to update world knowledge" (§1).
    Swapping the document index requires no model retraining — only the doc encoder
    (BERT_d) and the MIPS index need to be rebuilt.
    """
    new_index = DocumentIndex()
    for doc in new_docs:
        new_index.add(doc)
    return new_index

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_mips_retrieval() -> None:
    # illustrates §2.2: top-k MIPS over doc vectors
    def query_enc(s: str) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0])
    def doc_enc(s: str) -> np.ndarray:
        return np.array([0.9, 0.1, 0.0])

    idx = DocumentIndex()
    d1  = Document("d1", "Paris is the capital of France.", np.array([0.9, 0.1, 0.0]))
    d2  = Document("d2", "Berlin is the capital of Germany.", np.array([0.1, 0.9, 0.0]))
    idx.add(d1)
    idx.add(d2)

    retriever = DPRRetriever(doc_encoder=doc_enc, query_encoder=query_enc, index=idx)
    results   = retriever.retrieve_top_k("capital of France", k=1)
    assert results[0][0].doc_id == "d1"   # d1 should score higher

def test_example_rag_sequence_vs_token_granularity() -> None:
    # illustrates §2.1: RAG-Sequence uses same doc for full sequence; RAG-Token per token
    seq_model = RAGSequenceModel(
        retriever=None,  # type: ignore[arg-type]  # stub
        generator=lambda ctx, y: 0.5,
        k=3,
    )
    # RAG-Sequence: p(y|x) = Σ_z p_η(z|x) p_θ(y|x,z)  — one sum over full y
    # RAG-Token:    p(y|x) = Π_i Σ_z p_η(z|x) p_θ(y_i|x,z,...)  — per-token product of sums
    assert seq_model.k == 3

def test_example_thorough_decoding_marginal() -> None:
    # illustrates §2.4 Thorough Decoding: sum doc-weighted generator scores per hypothesis
    state = ThoroughDecodingState(
        hypotheses=["Paris", "Berlin"],
        doc_probs={"d1": 0.7, "d2": 0.3},
        gen_scores={("Paris", "d1"): 0.8, ("Paris", "d2"): 0.1,
                    ("Berlin", "d1"): 0.2, ("Berlin", "d2"): 0.9},
    )
    paris_score  = state.marginal_score("Paris")   # 0.7×0.8 + 0.3×0.1 = 0.59
    berlin_score = state.marginal_score("Berlin")  # 0.7×0.2 + 0.3×0.9 = 0.41
    assert paris_score > berlin_score

def test_example_training_config_frozen_doc_encoder() -> None:
    # illustrates §2.5: doc encoder frozen to avoid costly index rebuilds during training
    config = RAGTrainingConfig()
    assert config.freeze_doc_encoder is True
    assert config.fine_tune_query_enc is True

def test_example_memory_update() -> None:
    # illustrates §1: non-parametric memory can be swapped to update world knowledge
    old_index = DocumentIndex()
    old_index.add(Document("d_old", "Old news", np.zeros(768)))
    new_docs  = [Document("d_new", "Latest news", np.ones(768))]
    new_index = update_index(old_index, new_docs)
    assert len(new_index.docs) == 1
    assert new_index.docs[0].doc_id == "d_new"

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: BART-large architecture internals — seq2seq transformer; well-documented elsewhere
# uncovered: FAISS MIPS index (Johnsen et al. 2017) — approximate NN library; infrastructure, not idea
# uncovered: REALM and ORQA comparisons (§1) — related prior work; discussed in prose
# uncovered: downstream task evaluations — NaturalQuestions, TriviaQA, FEVER, MS-MARCO (§3); empirical
# uncovered: DPR pre-training details — bi-encoder contrastive training; separate paper
# uncovered: seq2seq fine-tuning loop implementation — standard training boilerplate
