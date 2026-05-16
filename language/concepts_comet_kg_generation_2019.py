"""
Bosselut et al. (2019) — "COMET: Commonsense Transformers for Automatic Knowledge Graph Construction"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
import math
from typing import Literal

# ── Knowledge tuple representation ────────────────────────────────────────────

@dataclass
class KnowledgeTuple:
    """One (s, r, o) tuple in a commonsense knowledge base.

    paper §"Task" (§2.1): "problem assumes COMET is given a training knowledge base
    of natural language tuples in {s, r, o} format"
    """
    subject:  str   # X^s — phrase subject, e.g. "take a nap" or "PersonX goes to the store"
    relation: str   # X^r — relation token, e.g. "Causes", "xIntent"
    obj:      str   # X^o — phrase object, e.g. "have energy" or "to get food"


# ── Input sequence construction ────────────────────────────────────────────────

def build_input_sequence(s: str, r: str, masking_tokens: list[str]) -> list[str]:
    """Concatenate subject, masking tokens, and relation as the model input.

    paper §"Input Encoder" (eq. 3): X = {X^s, X^r, X^o}
    Figure 3 shows masking tokens between subject and relation to handle variable-length
    ATOMIC subjects; ConceptNet uses masking tokens between both subject+relation and
    relation+object (§ConceptNet setup).
    """
    return list(s.split()) + masking_tokens + list(r.split())


# ── Transformer block components ───────────────────────────────────────────────

def scaled_dot_product_attention(
    Q: list[list[float]],
    K: list[list[float]],
    V: list[list[float]],
    d_k: int,
) -> list[list[float]]:
    """Scaled dot-product attention.

    paper §"Multi-headed Attention" (eq. 5):
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    """
    # pseudocode — not numerically correct; illustrates the computation shape
    scores: list[list[float]] = []
    for q_row in Q:
        row: list[float] = []
        for k_row in K:
            dot = sum(qi * ki for qi, ki in zip(q_row, k_row)) / math.sqrt(d_k)
            row.append(dot)
        scores.append(row)
    # softmax over scores then weight V — stubbed
    return V  # placeholder


@dataclass
class MultiHeadAttention:
    """Multi-headed self-attention as used in the GPT transformer block.

    paper §"Multi-headed Attention" (eq. 6–8):
        H_i = Attention(Q W^Q_i, K W^K_i, V W^V_i)
        MultiH(Q,K,V) = [H_1; ...; H_b] W^O
    """
    num_heads: int   = 12    # paper hyperparameter: 12 attention heads
    d_model:   int   = 768   # hidden state dimensionality
    d_k:       int   = 64    # d_model / num_heads


@dataclass
class TransformerBlock:
    """One GPT transformer block: multi-headed attention + FFN + LayerNorm + residuals.

    paper §"Transformer Block" (eq. 1–4):
        g~ = MultiAttn(h^{l-1})
        g  = LayerNorm(g~ + h^{l-1})
        h~ = FFN(g)
        h  = LayerNorm(h~ + g)
    Keys and values come from ALL preceding time steps (causal / autoregressive).
    """
    attention: MultiHeadAttention = field(default_factory=MultiHeadAttention)


# ── COMET model ────────────────────────────────────────────────────────────────

@dataclass
class COMETModel:
    """COMmonsEnse Transformer — fine-tuned GPT for knowledge tuple generation.

    paper §"Learning to Generate Commonsense" (§2):
    Takes a seed knowledge base, fine-tunes a pre-trained language model to generate
    phrase objects given (subject, relation) as input.
    """
    num_layers:  int   = 12    # GPT architecture (§"Hyperparameters")
    hidden_size: int   = 768
    num_heads:   int   = 12
    dropout:     float = 0.1
    activation:  str   = "GeLU"
    batch_size:  int   = 64

    # Initialization: GPT weights from Radford et al. (2018) (§"Initialization")
    # New relation tokens (e.g. "oReact", "IsA") sampled from N(0,1) at init


@dataclass
class InputEncoding:
    """Per-token input encoding: word embedding + absolute position embedding.

    paper §"Input Encoder" (eq. 4):
        h^0_t = e_t + p_t
    where e_t is the word embedding and p_t is the position embedding for position t.
    """
    word_embed_dim:     int = 768
    position_embed_dim: int = 768   # same dimensionality as word embedding


# ── Training objective ─────────────────────────────────────────────────────────

def conditional_log_likelihood_loss(
    log_probs: list[float],    # log P(x_t | x_{<t}) for each object token
    subject_len: int,
    relation_len: int,
) -> float:
    """Negative log-likelihood over object tokens only.

    paper §"Loss Function" (eq. 2):
        L = -sum_{t = |s| + |r|}^{|s|+|r|+|o|} log P(x_t | x_{<t})
    Subject and relation tokens are not included in the loss sum.
    """
    return -sum(log_probs[subject_len + relation_len:])


# ── Evaluation metrics ────────────────────────────────────────────────────────

@dataclass
class NoveltyCounts:
    """Metrics for measuring how much generated knowledge is truly new.

    paper §"Metrics" (§4.1):
    - N/T sro: % of all generated (s,r,o) triples not in training set
    - N/T o:   % of generated objects not in training set (new nodes)
    - N/U o:   % novel objects as fraction of unique objects generated
    """
    total_generated:    int
    novel_tuples:       int    # N/T sro
    novel_objects:      int    # N/T o
    novel_unique_objs:  int    # N/U o — diversity measure


# ── Two KB domains ────────────────────────────────────────────────────────────

KnowledgeBaseType = Literal["ATOMIC", "ConceptNet"]

# ATOMIC: 877K tuples, 9 relation dimensions (xIntent, xNeed, xAttr, xEffect, xReact,
#         xWant, oEffect, oReact, oWant); train 710K / dev 80K / test 87K (§4)
# ConceptNet: loosely structured open-text; variable-length relation tokens (§5)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_tuple_input_sequence() -> None:
    # ATOMIC tuple: subject tokens | masking | relation token | object tokens
    t = KnowledgeTuple(
        subject  = "PersonX goes to the store",
        relation = "xIntent",
        obj      = "to get food",
    )
    masked_input = build_input_sequence(t.subject, t.relation, masking_tokens=["<mask>"])
    # subject tokens come first, then masking separator, then relation token
    assert "PersonX" in masked_input
    assert "xIntent" in masked_input


def test_example_loss_only_on_object() -> None:
    # loss is computed only over the object token positions, not subject or relation
    fake_log_probs = [-0.5, -0.3, -0.4, -0.2, -0.6, -0.7]  # 6 tokens total
    s_len, r_len = 2, 1   # subject = 2 tokens, relation = 1 token
    loss = conditional_log_likelihood_loss(fake_log_probs, s_len, r_len)
    # only the last 3 token log-probs contribute
    expected = -((-0.2) + (-0.6) + (-0.7))
    assert abs(loss - expected) < 1e-9


def test_example_novelty_measurement() -> None:
    # COMET generates 51.20% novel objects among unique outputs for ATOMIC (Table 2)
    counts = NoveltyCounts(
        total_generated   = 100,
        novel_tuples      = 100,   # 100.00% N/T sro — all tuples have new objects
        novel_objects     = 97,    # 9.71 novel per unique object set → ~97%
        novel_unique_objs = 51,    # 51.20% N/U o
    )
    novelty_rate = counts.novel_unique_objs / counts.total_generated
    assert novelty_rate == 0.51


def test_example_pretrain_vs_no_pretrain() -> None:
    # Table 2: pre-trained initialization consistently outperforms random init
    bleu_scores: dict[str, float] = {
        "COMET_no_pretrain": 13.88,
        "COMET_pretrained":  15.10,
    }
    assert bleu_scores["COMET_pretrained"] > bleu_scores["COMET_no_pretrain"]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: ConceptNet-specific training setup — different masking token placement, variable relation length
# uncovered: beam search decoding — standard generation technique, not COMET's contribution
# uncovered: Holm-Bonferroni significance correction — statistical methodology
# uncovered: seed-set efficiency study — ablation on number of training tuples, curve not modelable in code
# uncovered: GPT weight initialization details — pre-training setup from Radford et al., not this paper
