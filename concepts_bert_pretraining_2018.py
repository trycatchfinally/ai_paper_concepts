"""
Devlin et al. (2018) — "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np

# ── Model architecture ─────────────────────────────────────────────────────────

@dataclass
class BERTConfig:
    """
    paper §3: BERT architecture is a multi-layer bidirectional Transformer encoder.
    Two reported sizes (§3 Model Architecture):
    - BERT_BASE:  L=12, H=768,  A=12, ~110M parameters
    - BERT_LARGE: L=24, H=1024, A=16, ~340M parameters
    Feed-forward size always 4H (§3 footnote).
    """
    num_layers:   int    # paper: L — number of Transformer blocks
    hidden_size:  int    # paper: H
    num_heads:    int    # paper: A — number of self-attention heads
    ff_size:      int    # always 4*H (§3 footnote)
    vocab_size:   int    = 30_000  # WordPiece vocabulary (§3)
    max_seq_len:  int    = 512     # maximum supported sequence length (§3)


BERT_BASE  = BERTConfig(num_layers=12, hidden_size=768,  num_heads=12, ff_size=3072)
BERT_LARGE = BERTConfig(num_layers=24, hidden_size=1024, num_heads=16, ff_size=4096)


# ── Input representation ───────────────────────────────────────────────────────

class SegmentID(Enum):
    """
    paper §3 Input/Output Representations:
    Segment embeddings distinguish sentence A from sentence B in a packed pair.
    """
    A = "A"   # first sentence or single input
    B = "B"   # second sentence (for sentence-pair tasks)


@dataclass
class BERTToken:
    """
    paper §3: input representation = sum of token embedding + segment embedding + position embedding.
    Special tokens: [CLS] at position 0, [SEP] separating sentences.
    """
    text:       str          # surface form (WordPiece subword or special token)
    token_id:   int          # index in 30k WordPiece vocabulary
    segment_id: SegmentID    # paper: sentence A or B embedding
    position:   int          # learned positional embedding index


@dataclass
class BERTInput:
    """
    paper §3: a single BERT input — one sentence or a packed sentence pair.
    Always starts with [CLS]; sentences separated by [SEP]; final [SEP] at end.
    """
    tokens: list[BERTToken]

    @property
    def cls_position(self) -> int:
        return 0   # [CLS] is always token 0


def pack_sentence_pair(sent_a: list[str], sent_b: list[str]) -> BERTInput:
    """
    paper §3: [CLS] sent_A [SEP] sent_B [SEP]
    Segment A assigned to all tokens through first [SEP]; Segment B for the rest.
    """
    tokens: list[BERTToken] = []
    pos = 0

    tokens.append(BERTToken("[CLS]", token_id=101, segment_id=SegmentID.A, position=pos)); pos += 1
    for word in sent_a:
        tokens.append(BERTToken(word, token_id=0, segment_id=SegmentID.A, position=pos)); pos += 1
    tokens.append(BERTToken("[SEP]", token_id=102, segment_id=SegmentID.A, position=pos)); pos += 1
    for word in sent_b:
        tokens.append(BERTToken(word, token_id=0, segment_id=SegmentID.B, position=pos)); pos += 1
    tokens.append(BERTToken("[SEP]", token_id=102, segment_id=SegmentID.B, position=pos))
    return BERTInput(tokens=tokens)


# ── Pre-training task 1: Masked Language Model (MLM) ──────────────────────────

class MaskDecision(Enum):
    """
    paper §3.1: for each selected position, apply one of three replacements (80/10/10 split).
    Mitigates [MASK] token mismatch between pre-training and fine-tuning.
    """
    MASK_TOKEN   = "mask"     # replace with [MASK]  — 80% of selected positions
    RANDOM_TOKEN = "random"   # replace with random vocab token — 10%
    UNCHANGED    = "unchanged" # keep original token — 10%


@dataclass
class MLMSample:
    """
    paper §3.1: 15% of WordPiece tokens are selected at random for masked prediction.
    Each selected token gets a MaskDecision; the label is always the original token id.
    """
    token:      BERTToken
    decision:   MaskDecision
    label_id:   int    # original token_id — target for cross-entropy loss


def create_mlm_sample(token: BERTToken, decision: MaskDecision) -> MLMSample:
    """
    paper §3.1: T_i (final hidden vector at position i) fed into softmax over vocab.
    Only masked positions contribute to the loss — not the full sequence.
    """
    return MLMSample(token=token, decision=decision, label_id=token.token_id)


# ── Pre-training task 2: Next Sentence Prediction (NSP) ───────────────────────

class NSPLabel(Enum):
    """
    paper §3.2: binary label for whether sentence B follows sentence A in the corpus.
    50% IsNext (actual next sentence), 50% NotNext (random sentence).
    """
    IS_NEXT  = "IsNext"   # B is the true continuation of A
    NOT_NEXT = "NotNext"  # B is a random sentence from the corpus


@dataclass
class NSPSample:
    """
    paper §3.2: NSP is trained via the [CLS] token's final hidden state C ∈ ℝ^H.
    C is not a meaningful sentence representation without fine-tuning (§3.2 footnote).
    """
    input:     BERTInput
    label:     NSPLabel
    cls_vector: Optional[np.ndarray] = None   # paper: C — set after forward pass


# ── Fine-tuning ────────────────────────────────────────────────────────────────

class DownstreamTaskType(Enum):
    """
    paper §3.3: BERT handles four task shapes by swapping inputs/outputs (§3.3 Fine-tuning BERT)
    """
    CLASSIFICATION          = "classification"           # single sentence or pair → [CLS] label
    SENTENCE_PAIR           = "sentence_pair"            # entailment, paraphrasing
    QUESTION_ANSWERING      = "question_answering"       # Q + passage → start/end token spans
    SEQUENCE_TAGGING        = "sequence_tagging"         # token-level: NER, POS


@dataclass
class FineTuningHead:
    """
    paper §3.3: single additional output layer added on top of pre-trained BERT.
    For classification: W ∈ ℝ^{K×H}, loss = log(softmax(C W^T)) (§3.3 GLUE)
    For token tasks: per-token linear layer using T_i representations.
    """
    task_type:    DownstreamTaskType
    num_labels:   int    # K
    hidden_size:  int    # H — matches BERT config


@dataclass
class BERTForDownstream:
    """
    paper §3.3: pre-trained BERT + fine-tuning head; all parameters fine-tuned end-to-end.
    Same pre-trained parameters initialize models for different tasks.
    """
    config:      BERTConfig
    head:        FineTuningHead
    is_finetuned: bool = False


# ── Bidirectional vs. unidirectional contrast ──────────────────────────────────

@dataclass
class UnidirectionalLM:
    """
    paper §1: GPT uses left-to-right self-attention; each token attends only to prior tokens.
    paper calls this 'constrained self-attention' — suboptimal for token-level tasks (§1).
    """
    direction:     str = "left_to_right"   # paper: 'left-to-right architecture'
    can_see_right: bool = False             # key limitation for QA


@dataclass
class BidirectionalEncoder:
    """
    paper §1: BERT uses unconstrained self-attention in all layers — sees both directions.
    MLM objective makes bidirectional training possible by masking targets (§1, §3.1).
    """
    direction:     str = "bidirectional"
    can_see_right: bool = True


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_input_packing() -> None:
    # illustrates: [CLS] sent_A [SEP] sent_B [SEP] with segment embeddings
    inp = pack_sentence_pair(["Hello", "world"], ["How", "are", "you"])
    assert inp.tokens[0].text == "[CLS]"
    assert inp.tokens[0].segment_id == SegmentID.A
    # first [SEP] still segment A
    sep_positions = [i for i, t in enumerate(inp.tokens) if t.text == "[SEP]"]
    assert inp.tokens[sep_positions[0]].segment_id == SegmentID.A
    # tokens after first [SEP] are segment B
    assert inp.tokens[sep_positions[0] + 1].segment_id == SegmentID.B


def test_example_mlm_mask_decisions() -> None:
    # illustrates: 80/10/10 split avoids [MASK] mismatch at fine-tuning time
    token = BERTToken("bank", token_id=2015, segment_id=SegmentID.A, position=3)
    s_mask    = create_mlm_sample(token, MaskDecision.MASK_TOKEN)
    s_random  = create_mlm_sample(token, MaskDecision.RANDOM_TOKEN)
    s_unchanged = create_mlm_sample(token, MaskDecision.UNCHANGED)
    # label is always original token regardless of what was substituted
    for s in (s_mask, s_random, s_unchanged):
        assert s.label_id == 2015


def test_example_nsp_labels() -> None:
    # illustrates: NSP trains [CLS] to predict sentence continuity
    inp_pos = pack_sentence_pair(["The cat sat."], ["It purred loudly."])
    inp_neg = pack_sentence_pair(["The cat sat."], ["Quantum mechanics is hard."])
    pos_sample = NSPSample(input=inp_pos, label=NSPLabel.IS_NEXT)
    neg_sample = NSPSample(input=inp_neg, label=NSPLabel.NOT_NEXT)
    assert pos_sample.label == NSPLabel.IS_NEXT
    assert neg_sample.label == NSPLabel.NOT_NEXT


def test_example_finetuning_head_shapes() -> None:
    # illustrates: minimal new parameters — just a linear head on top of frozen pretraining
    cfg  = BERT_BASE
    head = FineTuningHead(task_type=DownstreamTaskType.CLASSIFICATION, num_labels=2, hidden_size=cfg.hidden_size)
    # weight matrix shape: K × H  (paper §3.3 eq.)
    W = np.zeros((head.num_labels, head.hidden_size))
    assert W.shape == (2, 768)


def test_example_bert_large_vs_base() -> None:
    # illustrates: BERT_LARGE has more layers, wider hidden, more heads
    assert BERT_LARGE.num_layers == 2 * BERT_BASE.num_layers
    assert BERT_LARGE.hidden_size > BERT_BASE.hidden_size
    assert BERT_LARGE.ff_size == 4 * BERT_LARGE.hidden_size


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Transformer self-attention mechanism — covered in Vaswani et al. (2017), not BERT's contribution
# uncovered: WordPiece tokenization algorithm — implementation detail
# uncovered: pre-training corpus details (BooksCorpus + English Wikipedia, §3.1) — data pipeline
# uncovered: GLUE / SQuAD / NER fine-tuning specifics — task-specific eval setups (§4)
# uncovered: ablation study (no NSP, LTR, etc.) — empirical, no new structural concepts (§5)
