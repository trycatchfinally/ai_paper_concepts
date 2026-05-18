"""
Clark, Khandelwal, Levy, Manning (2019) — "What Does BERT Look At? An Analysis of BERT's Attention"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np


# --- Core representation of BERT attention (Sec. 2) ---

@dataclass
class AttentionHead:
    """
    One of BERT's 144 attention heads (12 layers × 12 heads).
    Identified by layer and index within that layer, written as <layer>-<head>.
    """
    layer: int   # 1-indexed to match paper notation (e.g., layer 8)
    index: int   # head index within the layer (e.g., head 10 → head 8-10)


@dataclass
class AttentionMap:
    """
    Attention weights produced by one head on one input.
    Shape: (n_tokens, n_tokens).  Row i is the distribution over keys for query i.
    """
    weights: np.ndarray          # shape (n_tokens, n_tokens), rows sum to 1
    tokens: list[str]            # token strings, including [CLS] and [SEP]

    __test__: ClassVar[bool] = False

    def word_word_attention(self, from_idx: int) -> dict[str, float]:
        """Return attention distribution from token at from_idx over all other tokens."""
        return {tok: float(self.weights[from_idx, j]) for j, tok in enumerate(self.tokens)}

    def top_attended(self, from_idx: int) -> str:
        """
        The head's 'prediction': whichever other word receives the most attention weight.
        Used as a zero-parameter classifier for syntactic relations (Sec. 4.1).
        Ignores [SEP] and [CLS] in practice (footnote 3).
        """
        row = self.weights[from_idx].copy()
        # mask special tokens
        for j, tok in enumerate(self.tokens):
            if tok in ("[SEP]", "[CLS]"):
                row[j] = -1.0
        return self.tokens[int(np.argmax(row))]


# --- Surface-level attention patterns (Sec. 3) ---

def fraction_attending_to_sep(attn_map: AttentionMap) -> float:
    """
    Average fraction of attention mass directed to [SEP] tokens across all query positions.
    Paper finds >50% of attention in layers 6-10 goes to [SEP] (Sec. 3.2).
    """
    sep_indices = [j for j, tok in enumerate(attn_map.tokens) if tok == "[SEP]"]
    if not sep_indices:
        return 0.0
    total: float = 0.0
    n = len(attn_map.tokens)
    for i in range(n):
        total += float(np.sum(attn_map.weights[i, sep_indices]))
    return total / n


def attention_entropy(attn_map: AttentionMap, query_idx: int) -> float:
    """
    Shannon entropy of a head's attention distribution for one query token (Sec. 3.3, Fig. 4).
    High entropy → broad 'bag-of-vectors' attention.
    Low entropy  → focused on a few specific tokens.
    """
    row = attn_map.weights[query_idx]
    # avoid log(0) by clipping
    row = np.clip(row, 1e-12, 1.0)
    return float(-np.sum(row * np.log(row)))  # nats


def positional_bias(attn_maps: list[AttentionMap], offset: int) -> float:
    """
    Fraction of time a head's max-attention token falls at position (query + offset).
    Heads with >50% on offset=-1 are 'previous-token' heads (Sec. 3.1).
    """
    hits = 0
    total = 0
    for amap in attn_maps:
        n = len(amap.tokens)
        for i in range(n):
            target = i + offset
            if 0 <= target < n:
                total += 1
                if int(np.argmax(amap.weights[i])) == target:
                    hits += 1
    return hits / total if total > 0 else 0.0


# --- Dependency relation probing (Sec. 4.2) ---

def head_accuracy_on_relation(
    head: AttentionHead,
    attn_maps: list[AttentionMap],
    gold_pairs: list[tuple[int, int]],   # (dependent_idx, head_idx) in Penn Treebank
) -> float:
    """
    Treat an attention head as a zero-training-required classifier:
    for each dependent, predict that its syntactic head is the word receiving maximum attention.

    Paper (Table 1) finds specialized heads: e.g., head 8-10 achieves 86.8% on dobj (direct object).
    """
    correct = 0
    total = len(gold_pairs)
    for amap, (dep_idx, head_idx) in zip(attn_maps, gold_pairs):
        predicted = int(np.argmax(amap.weights[dep_idx]))
        if predicted == head_idx:
            correct += 1
    return correct / total if total > 0 else 0.0


# --- Token-to-word aggregation for BPE tokenization (Sec. 4.1) ---

def token_to_word_attention(
    token_attn: np.ndarray,       # (n_tokens, n_tokens)
    word_spans: list[tuple[int, int]],  # (start, end) token indices per word
) -> np.ndarray:
    """
    Convert token-level attention to word-level attention.
    - Attention TO a split word: sum attention weights over its tokens.
    - Attention FROM a split word: average attention weights over its tokens.
    Preserves the property that each row sums to 1 (Sec. 4.1).
    """
    n_words = len(word_spans)
    word_attn = np.zeros((n_words, n_words))

    for i, (si, ei) in enumerate(word_spans):
        # average FROM tokens of word i
        from_row = np.mean(token_attn[si:ei], axis=0)
        for j, (sj, ej) in enumerate(word_spans):
            # sum TO tokens of word j
            word_attn[i, j] = float(np.sum(from_row[sj:ej]))

    return word_attn


# --- Probing classifiers for syntax (Sec. 5) ---

@dataclass
class AttentionOnlyProbe:
    """
    Learns a linear combination of all attention heads' weights to predict dependency parse.

    p(i | j) = softmax over i of: w · α[:,j→i] + u · α[:,i→j]
    where α_k[j→i] is the attention from token j to token i in head k.

    Trained with standard supervision on Penn Treebank train set.
    Achieves 61 UAS without word features; 77 UAS with GloVe (Table 3).
    """
    n_heads: int
    # w: weight per head for candidate-head-to-dependent direction
    w: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # u: weight per head for dependent-to-candidate-head direction
    u: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __post_init__(self) -> None:
        if self.w.size == 0:
            self.w = np.zeros(self.n_heads)
        if self.u.size == 0:
            self.u = np.zeros(self.n_heads)

    def score(
        self,
        all_head_attns: np.ndarray,   # shape (n_heads, n_tokens, n_tokens)
        dep_idx: int,
        candidate_idx: int,
    ) -> float:
        """
        Unnormalized score for candidate_idx being the head of dep_idx.
        Combines both directions: candidate→dep and dep→candidate.
        """
        forward = float(np.dot(self.w, all_head_attns[:, candidate_idx, dep_idx]))
        backward = float(np.dot(self.u, all_head_attns[:, dep_idx, candidate_idx]))
        return forward + backward


# --- Head clustering via Jensen-Shannon divergence (Sec. 6) ---

def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Jensen-Shannon divergence between two attention distributions.
    Used to measure behavioral distance between pairs of attention heads (Sec. 6).
    """
    m = 0.5 * (p + q)
    p_clipped = np.clip(p, 1e-12, 1.0)
    q_clipped = np.clip(q, 1e-12, 1.0)
    m_clipped = np.clip(m, 1e-12, 1.0)
    kl_pm = float(np.sum(p_clipped * np.log(p_clipped / m_clipped)))
    kl_qm = float(np.sum(q_clipped * np.log(q_clipped / m_clipped)))
    return 0.5 * kl_pm + 0.5 * kl_qm


def pairwise_head_distances(
    head_avg_attns: list[np.ndarray],  # one per head, shape (n_tokens,) averaged over corpus
) -> np.ndarray:
    """
    Compute n_heads × n_heads matrix of JS divergences between attention distributions.
    Paper uses multidimensional scaling on this matrix to visualize head clusters (Fig. 6).
    Heads in the same layer tend to cluster together.
    """
    n = len(head_avg_attns)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = js_divergence(head_avg_attns[i], head_avg_attns[j])
            dist[i, j] = d
            dist[j, i] = d
    return dist


# --- Tests ---

def test_example_fraction_attending_to_sep() -> None:
    """Head that puts all attention on [SEP] returns 1.0."""
    tokens = ["[CLS]", "The", "cat", "[SEP]"]
    sep_idx = 3
    weights = np.zeros((4, 4))
    weights[:, sep_idx] = 1.0  # every query attends entirely to [SEP]
    amap = AttentionMap(weights=weights, tokens=tokens)
    assert abs(fraction_attending_to_sep(amap) - 1.0) < 1e-9


def test_example_attention_entropy_uniform() -> None:
    """Uniform attention over 4 tokens has entropy = log(4)."""
    tokens = ["[CLS]", "a", "b", "[SEP]"]
    weights = np.full((4, 4), 0.25)
    amap = AttentionMap(weights=weights, tokens=tokens)
    expected = float(np.log(4))
    assert abs(attention_entropy(amap, query_idx=1) - expected) < 1e-6


def test_example_token_to_word_attention_shape() -> None:
    """Word-level attention matrix has shape (n_words, n_words)."""
    token_attn = np.eye(5)  # 5 tokens, attending only to themselves
    word_spans = [(0, 1), (1, 3), (3, 5)]  # word 1 spans tokens 1-2, word 2 spans tokens 3-4
    word_attn = token_to_word_attention(token_attn, word_spans)
    assert word_attn.shape == (3, 3)


def test_example_js_divergence_identical() -> None:
    """JS divergence between identical distributions is 0."""
    p = np.array([0.2, 0.5, 0.3])
    assert abs(js_divergence(p, p)) < 1e-9


# uncovered: gradient-based feature importance (Fig. 3) — requires backprop through BERT's MLM loss; tool-level, not conceptual
# uncovered: coreference resolution baselines (Table 2) — empirical comparison, not new mechanism
# uncovered: multidimensional scaling visualization (Fig. 6) — sklearn/scipy implementation detail
