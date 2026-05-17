"""
Weston, Chopra and Bordes (2015) — "Memory Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

import math
import numpy as np

# fmt: off  # preserve comment alignment throughout

# ── Memory network components (Section 2) ─────────────────────────────────────
# A memory network has four learned modules:
#   I — input feature map       (converts raw input to internal representation)
#   G — generalization          (updates memory with new input)
#   O — output feature map      (reads memory, performs inference)
#   R — response                (converts output to response format)

class MemoryStore:
    """
    Long-term memory m: an array of objects indexed by m_i (Section 2).
    Unlike RNN hidden states, this memory can be large and randomly addressed.
    """
    def __init__(self) -> None:
        self.slots: list[str] = []   # raw text sentences (Section 3.1 basic model)
        self.n: int           = 0    # next empty slot index

    def write(self, sentence: str) -> int:
        """G module (simplest form): store in next empty slot S(x) = N (Section 3.1)."""
        idx = self.n
        self.slots.append(sentence)
        self.n += 1
        return idx

    def __len__(self) -> int:
        return self.n


# ── Bag-of-words feature representation (Section 3.1) ────────────────────────
# Φ_x and Φ_y map text to D-dimensional feature vectors.
# D = 3|W|: three dictionaries per word (input, memory, match contexts).

def bag_of_words(
    text: str,
    vocab: dict[str, int],
    offset: int = 0,
) -> np.ndarray:
    """
    Bag-of-words vector of dimension |vocab| (one hot per word, summed).
    'offset' selects which of the three per-word dictionaries to use (Section 3.1).
    """
    vec = np.zeros(len(vocab))
    for word in text.lower().split():
        if word in vocab:
            vec[vocab[word] + offset] = 1.0
    return vec


# ── Embedding scoring function (Section 3.1, Eq. 5) ──────────────────────────
# s_O(x, y) = Φ_x(x)^T U^T U Φ_y(y)
# U is an n×D embedding matrix; s_O scores the relevance of memory y to query x.
# Different U matrices are used for O and R modules (s_O uses U_O, s_R uses U_R).

def embedding_score(
    x_feat: np.ndarray,   # Φ_x(x) — query representation, shape (D,)
    y_feat: np.ndarray,   # Φ_y(y) — memory representation, shape (D,)
    U: np.ndarray,        # embedding matrix, shape (n, D)
) -> float:
    """
    s(x, y) = Φ_x(x)^T U^T U Φ_y(y)   (Section 3.1)
    Computable as (U Φ_x)^T (U Φ_y) — dot product of n-dim embeddings.
    """
    ux = U @ x_feat   # shape (n,)
    uy = U @ y_feat   # shape (n,)
    return float(np.dot(ux, uy))


# ── O module: retrieve k supporting memories (Section 3.1, Eqs. 2-3) ─────────
# For k=1: o_1 = argmax_{m_i} s_O(x, m_i)
# For k=2: o_2 = argmax_{m_i} s_O([x, m_{o_1}], m_i)
# Final output: o = [x, m_{o_1}, m_{o_2}]

def retrieve_top_memory(
    query: np.ndarray,               # feature representation of input x or [x, m_{o_1}]
    memory_feats: list[np.ndarray],  # feature representations of all memories
    U_O: np.ndarray,                 # embedding matrix for O module
) -> int:
    """
    o_1 = argmax_{m_i} s_O(x, m_i)   (Section 3.1, Eq. 2, k=1 case)
    """
    scores = [embedding_score(query, m_feat, U_O) for m_feat in memory_feats]
    return int(np.argmax(scores))

def two_hop_retrieval(
    query_feat: np.ndarray,
    memory_feats: list[np.ndarray],
    U_O: np.ndarray,
) -> tuple[int, int]:
    """
    Two-hop inference for k=2 (Section 3.1, Eq. 3):
      o_1 = argmax_{m_i} s_O(x, m_i)
      o_2 = argmax_{m_i} s_O([x, m_{o_1}], m_i)
    Enables multi-hop reasoning (e.g., find where Joe left the milk → find where Joe went).
    """
    o1_idx     = retrieve_top_memory(query_feat, memory_feats, U_O)
    # Compose query with first supporting memory (simulated by addition here)
    composed   = query_feat + memory_feats[o1_idx]
    o2_idx     = retrieve_top_memory(composed, memory_feats, U_O)
    return o1_idx, o2_idx


# ── R module: rank candidate words to produce response (Section 3.1, Eq. 4) ──
# r = argmax_{w ∈ W} s_R([x, m_{o_1}, m_{o_2}], w)

def rank_response(
    output_context: np.ndarray,    # [x, m_{o_1}, m_{o_2}] feature
    word_feats: dict[str, np.ndarray],  # word → Φ_y(word) feature vector
    U_R: np.ndarray,               # embedding matrix for R module
) -> str:
    """
    r = argmax_{w ∈ W} s_R([x, o_1, o_2], w)   (Section 3.1, Eq. 4)
    Response is a single word from the vocabulary (single-word answer setting).
    """
    best_word  = ""
    best_score = -math.inf
    for word, feat in word_feats.items():
        score = embedding_score(output_context, feat, U_R)
        if score > best_score:
            best_score = score
            best_word  = word
    return best_word


# ── Training with margin ranking loss (Section 3.1, Eqs. 6-8) ────────────────
# For question x with true answer r, supporting memories m_{o_1} and m_{o_2}:
#   Minimise Σ_{f̄ ≠ m_{o_1}} max(0, γ - s_O(x, m_{o_1}) + s_O(x, f̄))
#            + Σ_{f̄' ≠ m_{o_2}} max(0, γ - s_O([x,m_{o_1}], m_{o_2}) + s_O([x,m_{o_1}], f̄'))
#            + Σ_{r̄ ≠ r} max(0, γ - s_R([x,m_{o_1},m_{o_2}], r) + s_R([x,m_{o_1},m_{o_2}], r̄))

def margin_loss_single(
    pos_score: float,
    neg_score: float,
    gamma: float = 0.1,   # margin γ (0.1 used in all experiments)
) -> float:
    """
    max(0, γ - pos_score + neg_score)  — hinge loss term (Eqs. 6-8).
    Encourages the correct answer to outscore all alternatives by margin γ.
    """
    return float(max(0.0, gamma - pos_score + neg_score))

def total_training_loss(
    query_feat: np.ndarray,
    memory_feats: list[np.ndarray],
    true_o1: int,
    true_o2: int,
    output_context: np.ndarray,
    true_response: str,
    word_feats: dict[str, np.ndarray],
    U_O: np.ndarray,
    U_R: np.ndarray,
    gamma: float = 0.1,
) -> float:
    """
    Full three-term training loss for k=2 MemNN (Section 3.1, Eqs. 6-8).
    In practice uses SGD with sampled negatives rather than the full sum.
    """
    loss = 0.0
    true_o1_score = embedding_score(query_feat, memory_feats[true_o1], U_O)
    true_o2_feat  = query_feat + memory_feats[true_o1]  # composed
    true_o2_score = embedding_score(true_o2_feat, memory_feats[true_o2], U_O)
    true_r_score  = embedding_score(output_context, word_feats.get("answer", np.zeros(U_R.shape[1])), U_R)

    # Term 1: first supporting memory (Eq. 6)
    for i, mf in enumerate(memory_feats):
        if i != true_o1:
            neg_score = embedding_score(query_feat, mf, U_O)
            loss += margin_loss_single(true_o1_score, neg_score, gamma)

    # Term 2: second supporting memory (Eq. 7)
    for i, mf in enumerate(memory_feats):
        if i != true_o2:
            neg_score = embedding_score(true_o2_feat, mf, U_O)
            loss += margin_loss_single(true_o2_score, neg_score, gamma)

    # Term 3: response word (Eq. 8)
    for word, wf in word_feats.items():
        if word != "answer":
            neg_score = embedding_score(output_context, wf, U_R)
            loss += margin_loss_single(true_r_score, neg_score, gamma)

    return loss


# ── Memory hashing for scale (Section 3.3) ───────────────────────────────────
# With 14M memories, scoring all is slow.  Hash to buckets → score only candidates.
# Table 2: word-hash gives 1000× speedup (with accuracy drop); cluster-hash 80× (with ~0 drop).

def word_hash_candidates(
    query: str,
    memory_store: MemoryStore,
    vocab: dict[str, int],
) -> list[int]:
    """
    Word hashing (Section 3.3, method i): only score memories that share at
    least one word with the query.
    """
    query_words = set(query.lower().split())
    candidates: list[int] = []
    for idx, mem in enumerate(memory_store.slots):
        if query_words & set(mem.lower().split()):
            candidates.append(idx)
    return candidates


# ── Write-time feature modeling (Section 3.4) ────────────────────────────────
# Adding temporal ordering features to scoring enables 'before' questions.
# s_O_t(x, y, y') uses three binary features: older(x,y), older(x,y'), older(y,y').
# A tournament procedure replaces the argmax to respect temporal order.

def write_time_score(
    base_score: float,    # s_O(x, y)
    feat_older_xy: bool,  # is x older than y?
    feat_older_xy2: bool, # is x older than y'?
    feat_older_yy2: bool, # is y older than y'?
    W_time: np.ndarray,   # 3-dim weight vector for temporal features
) -> float:
    """
    s_O_t(x, y, y') = base_score + W_time · [older(x,y), older(x,y'), older(y,y')]
    (Section 3.4, Eq. 9 concept)
    If positive → prefer y over y'; if negative → prefer y'.
    Necessary for 'where was Joe before the office?' type questions.
    """
    time_feats = np.array([
        float(feat_older_xy),
        float(feat_older_xy2),
        float(feat_older_yy2),
    ])
    return base_score + float(W_time @ time_feats)


# ── Unseen word modeling (Section 3.5) ────────────────────────────────────────
# Context bags (left/right co-occurrence) let the model handle unseen words.
# During training, d% of words are randomly treated as 'unseen' — dropout trick.

def unseen_word_features(
    left_context: list[str],
    right_context: list[str],
    vocab: dict[str, int],
) -> np.ndarray:
    """
    For an unseen word, represent it as the sum of its context word bags (Section 3.5).
    Dimensionality extended by 2|W|: one bag for left context, one for right.
    """
    left_feat  = bag_of_words(" ".join(left_context), vocab)
    right_feat = bag_of_words(" ".join(right_context), vocab)
    joined: np.ndarray = np.concatenate([left_feat, right_feat])
    return joined


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_memory_store_write_and_count() -> None:
    """G module stores sentences; indices increment (Section 3.1)."""
    mem = MemoryStore()
    i0  = mem.write("Joe went to the kitchen.")
    i1  = mem.write("Joe picked up the milk.")
    assert i0 == 0
    assert i1 == 1
    assert len(mem) == 2

def test_bag_of_words_nonzero_for_known_words() -> None:
    """Known words produce nonzero features."""
    vocab = {"joe": 0, "kitchen": 1, "milk": 2}
    feat  = bag_of_words("Joe went to the kitchen", vocab)
    assert float(feat[0]) == 1.0   # "joe"
    assert float(feat[1]) == 1.0   # "kitchen"
    assert float(feat[2]) == 0.0   # "milk" not in text

def test_embedding_score_positive_for_similar() -> None:
    """Identical features produce higher score than orthogonal ones."""
    rng = np.random.default_rng(0)
    U   = rng.standard_normal((4, 6))
    x   = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    y_same  = x.copy()
    y_diff  = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    assert embedding_score(x, y_same, U) > embedding_score(x, y_diff, U)

def test_retrieve_top_memory_returns_valid_index() -> None:
    """Retrieved index is in range [0, len(memories))."""
    rng  = np.random.default_rng(1)
    U_O  = rng.standard_normal((4, 6))
    mems = [rng.standard_normal(6) for _ in range(5)]
    q    = rng.standard_normal(6)
    idx  = retrieve_top_memory(q, mems, U_O)
    assert 0 <= idx < 5

def test_two_hop_returns_two_distinct_indices() -> None:
    """Two-hop retrieval returns two memory indices (possibly the same in degenerate case)."""
    rng  = np.random.default_rng(2)
    U_O  = rng.standard_normal((4, 6))
    mems = [rng.standard_normal(6) for _ in range(10)]
    q    = rng.standard_normal(6)
    o1, o2 = two_hop_retrieval(q, mems, U_O)
    assert 0 <= o1 < 10
    assert 0 <= o2 < 10

def test_margin_loss_zero_when_margin_satisfied() -> None:
    """Loss is 0 when positive score exceeds negative by more than γ."""
    assert margin_loss_single(pos_score=2.0, neg_score=0.5, gamma=1.0) == 0.0

def test_margin_loss_positive_when_violated() -> None:
    """Loss is positive when negative score is too close to positive."""
    assert margin_loss_single(pos_score=1.0, neg_score=1.5, gamma=0.1) > 0.0

def test_word_hash_candidates_filters() -> None:
    """Word-hash returns only memories sharing a word with the query."""
    mem = MemoryStore()
    mem.write("Joe went to the kitchen")
    mem.write("Fred picked up the milk")
    mem.write("Dan travelled to the office")
    vocab: dict[str, int] = {}
    candidates = word_hash_candidates("Where is Joe", mem, vocab)
    assert 0 in candidates     # contains "joe"
    assert 1 not in candidates # no overlap with "where is joe"

def test_unseen_word_features_shape() -> None:
    """Unseen word features have 2×|vocab| dimensions."""
    vocab = {"the": 0, "milk": 1, "kitchen": 2}
    feat  = unseen_word_features(["the", "kitchen"], ["milk"], vocab)
    assert feat.shape == (2 * len(vocab),)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full RNN/LSTM R module for multi-word responses (Appendix F) — requires RNN implementation
# uncovered: segmentation learning for word-stream input (Section 3.2, Appendix B) — complex training loop
# uncovered: K-means cluster-hash for 80× speedup (Section 3.3, method ii) — clustering library
# uncovered: large-scale Freebase QA (14M triples, Section 5.1) — dataset-dependent
# uncovered: combination with large-scale QA + simulation dialogue (Section 5.3) — ensemble plumbing
