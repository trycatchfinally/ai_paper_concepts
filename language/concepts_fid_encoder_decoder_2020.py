"""
Izacard & Grave (2021) — "Leveraging Passage Retrieval with Generative Models
for Open Domain Question Answering"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from typing import NamedTuple

# ── Fusion-in-Decoder Architecture ───────────────────────────────────────────

class FiDConfig(NamedTuple):
    """§3 Method: key architectural decisions for Fusion-in-Decoder.
    Passages processed *independently* in encoder (linear scaling with N passages).
    Evidence fused *jointly* in decoder (cross-attention over all encoded passages).
    This differs from prepending all passages (quadratic encoder cost)."""
    n_passages: int    # number of retrieved passages (up to 100)
    max_passage_len: int   # maximum word-pieces per passage (250)
    model_size: str        # "base" (220M params) or "large" (770M params)


def format_passage_input(
    question: str,
    passage_title: str,
    passage_text: str,
) -> str:
    """§3 Each passage is prepended with question and title using special tokens.
    Format: 'question: {q} title: {title} context: {passage}'.
    All N passages independently formatted and encoded — encoder sees one at a time."""
    return f"question: {question} title: {passage_title} context: {passage_text}"


def encode_passages_independently(
    passage_inputs: list[str],
    encoder_fn: object,  # in practice: T5/BART encoder
) -> list[np.ndarray]:
    """§3 Reading: encode each (question, passage) pair independently.
    Key insight: independent encoding → encoder self-attention stays O(L) per passage,
    not O(N·L) if passages were concatenated. Enables scaling to N=100 passages."""
    # Placeholder: returns fixed-size encodings
    n = len(passage_inputs)
    return [np.zeros(512) for _ in range(n)]   # shape: (n, seq_len, d_model)


def fuse_in_decoder_attention(
    query: np.ndarray,
    encoded_passages: list[np.ndarray],
) -> np.ndarray:
    """§3 Decoder cross-attention over concatenation of all encoded passage representations.
    'Fusion-in-Decoder': decoder attends jointly to all N passage encodings at once.
    This is where multi-passage evidence aggregation happens — contrasts with FiE
    (Fusion-in-Encoder) which concatenates before encoding."""
    # Simplified: concatenate encoded passages and compute attention-weighted sum
    if not encoded_passages:
        return np.zeros_like(query)
    concat = np.stack(encoded_passages)          # N × d_model
    # Scaled dot-product attention (simplified single-head)
    d = query.shape[0]
    scale = float(d) ** 0.5
    scores = concat @ query / scale              # N scores
    scores -= scores.max()
    attn_weights: np.ndarray = np.exp(scores)
    attn_weights /= attn_weights.sum()
    return (attn_weights[:, None] * concat).sum(axis=0)  # type: ignore[no-any-return]


# ── Scaling with Number of Passages ───────────────────────────────────────────

class PassageScalingResult(NamedTuple):
    """§4 Figure 3: Performance improves with more retrieved passages.
    FiD (generative) scales better than extractive models as N increases.
    Extractive models peak at ~10-20 passages; FiD improves up to 100."""
    n_passages: int
    exact_match_nq: float     # Natural Questions exact match score
    exact_match_tqa: float    # TriviaQA exact match score


# Approximate values from paper Figure 3 (FiD base)
PASSAGE_SCALING_CURVE: list[PassageScalingResult] = [
    PassageScalingResult(5,   41.0, 58.0),
    PassageScalingResult(10,  43.0, 62.0),
    PassageScalingResult(25,  45.0, 63.5),
    PassageScalingResult(50,  45.7, 64.5),
    PassageScalingResult(100, 46.5, 65.0),
]


def compute_scaling_gain(curve: list[PassageScalingResult]) -> float:
    """Compute gain from 10→100 passages — §4 key observation.
    FiD improves +3.5 EM on NQ, +6 EM on TriviaQA (base model).
    Contrasts with extractive models that plateau or degrade past ~20 passages."""
    result_10 = next(r for r in curve if r.n_passages == 10)
    result_100 = next(r for r in curve if r.n_passages == 100)
    nq_gain = result_100.exact_match_nq - result_10.exact_match_nq
    tqa_gain = result_100.exact_match_tqa - result_10.exact_match_tqa
    return float((nq_gain + tqa_gain) / 2.0)


# ── Training with Fewer Passages ──────────────────────────────────────────────

def estimate_training_gpu_hours(
    n_training_passages: int,
    n_steps: int = 10000,
    batch_size: int = 64,
    n_gpus: int = 64,
) -> float:
    """§4 Table 2: reduce training passages to reduce compute, then fine-tune on 100.
    Training on 25 passages costs ~147 GPU-hours vs 425 GPU-hours for 100 passages.
    Fine-tuning for 1000 more steps on 100 passages recovers accuracy."""
    # Rough linear estimate; actual is non-linear due to model capacity
    base_hours = 425.0   # hours for n=100 passages
    fraction = n_training_passages / 100.0
    return base_hours * fraction


# ── Encoder Complexity Analysis ────────────────────────────────────────────────

def encoder_complexity(
    n_passages: int,
    passage_len: int,
) -> dict[str, int]:
    """§3 Why independent encoding scales linearly:
    FiD encoder: O(N * L^2) — each passage attends only to itself.
    Concatenated encoder: O((N*L)^2) — quadratic in total passage length.
    This gap grows dramatically as N increases from 10 to 100."""
    fid_ops = n_passages * (passage_len ** 2)
    concat_ops = (n_passages * passage_len) ** 2
    return {"fid": fid_ops, "concat": concat_ops, "ratio": concat_ops // max(fid_ops, 1)}


# ── Knowledge Comparison: Retrieval vs Parametric ─────────────────────────────

def closed_book_vs_retrieval_comparison() -> dict[str, float]:
    """§4 Table 1: retrieval dramatically outperforms closed-book despite smaller model.
    Closed-book T5-11B (11B params): 36.6 EM on NQ.
    FiD-large (770M params + Wikipedia): 51.4 EM on NQ.
    Explicit memory (Wikipedia) outperforms parametric memory at 14× smaller model."""
    return {
        "T5_11B_closed_book_NQ": 36.6,
        "FiD_large_open_book_NQ": 51.4,
        "parameter_ratio": 11000.0 / 770.0,  # T5-11B / FiD-large
    }


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_format_passage_input_contains_special_tokens() -> None:
    """Input format must include question:, title:, context: tokens (§3)."""
    result = format_passage_input("Who invented gravity?", "Newton", "Sir Isaac Newton...")
    assert "question:" in result
    assert "title:" in result
    assert "context:" in result


def test_encoder_complexity_fid_cheaper_than_concat() -> None:
    """FiD encoder should be cheaper than concatenated encoding (§3)."""
    complexity = encoder_complexity(n_passages=100, passage_len=250)
    assert complexity["fid"] < complexity["concat"]
    # At N=100, L=250: ratio should be enormous (N^2 * L^2 / (N * L^2) = N = 100)
    assert complexity["ratio"] >= 100


def test_passage_scaling_monotone_on_nq() -> None:
    """NQ exact match should monotonically increase with more passages (§4 Fig 3)."""
    scores = [r.exact_match_nq for r in PASSAGE_SCALING_CURVE]
    for i in range(len(scores) - 1):
        assert scores[i] <= scores[i + 1], f"Non-monotone at index {i}"


def test_scaling_gain_is_positive() -> None:
    """Gain from 10 to 100 passages should be positive for both NQ and TriviaQA."""
    gain = compute_scaling_gain(PASSAGE_SCALING_CURVE)
    assert gain > 0.0


def test_fuse_in_decoder_output_shape() -> None:
    """Fused decoder output should have same shape as query."""
    d = 8
    query = np.ones(d)
    passages = [np.random.default_rng(i).standard_normal(d) for i in range(5)]
    fused = fuse_in_decoder_attention(query, passages)
    assert fused.shape == (d,)


def test_fuse_in_decoder_empty_passages() -> None:
    """Fusion with no passages should return zero vector gracefully."""
    d = 6
    query = np.ones(d)
    result = fuse_in_decoder_attention(query, [])
    assert np.allclose(result, np.zeros(d))


def test_closed_book_vs_retrieval_shows_retrieval_wins() -> None:
    """Retrieval-augmented FiD should score higher than 11B closed-book T5 (§4)."""
    comp = closed_book_vs_retrieval_comparison()
    assert comp["FiD_large_open_book_NQ"] > comp["T5_11B_closed_book_NQ"]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: T5 seq2seq generation — greedy decoding, tokenizer, encoder-decoder
#            wiring; requires HuggingFace Transformers
# uncovered: DPR passage retrieval — FiD uses DPR for NQ/TriviaQA, BM25 for SQuAD;
#            retriever not trained jointly with FiD
# uncovered: exact match normalization — lowercase, remove articles/punctuation (§4);
#            string processing detail
# uncovered: Adam fine-tuning schedule — constant lr=1e-4, dropout=10%, 10k steps (§4);
#            training infrastructure
