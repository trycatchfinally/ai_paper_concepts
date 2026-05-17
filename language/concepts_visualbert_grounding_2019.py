"""
Li et al. (2019) — "VisualBERT: A Simple and Performant Baseline for Vision and Language"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum


# ── Single-Stream Architecture ────────────────────────────────────────────────
# §2: VisualBERT uses a single self-attention transformer stack — unlike ViLBERT's
# two separate streams. Text and visual tokens are concatenated and jointly attended.

@dataclass
class VisualBERTInput:
    """
    §2.1: the full input sequence — text tokens followed by image region tokens.
    Self-attention lets any token attend to any other, enabling implicit alignment.
    """
    text_sequence:   list[str]          # paper: WordPiece tokens for the text input
    region_features: list[list[float]]  # paper: bounding-box visual features (CNN)
    # Input = [CLS] + text_tokens + [SEP] + region_features (+ optional [SEP])


# ── Token Embeddings ──────────────────────────────────────────────────────────
# §2.1: each position in the joint sequence has three additive embedding components.

@dataclass
class TextTokenEmbedding:
    """
    §2.1: standard BERT text token embedding.
    e = f_e(token) + f_s(segment) + f_p(position)
    """
    token_embed:    list[float]   # paper: f_e — from BERT vocabulary embedding matrix
    segment_embed:  list[float]   # paper: f_s — segment A (text) vs segment B (visual)
    position_embed: list[float]   # paper: f_p — absolute position in sequence


@dataclass
class VisualTokenEmbedding:
    """
    §2.1: visual region embedding for a single detected object region.
    e = f_o(region) + f_s(segment) + f_p(position)

    f_o: linear projection of CNN feature (e.g., Faster R-CNN pool5, dim=2048 → D).
    f_s: segment B embedding (differentiates visual from text).
    f_p: either a learned positional embedding or set to a fixed value.
    """
    visual_feature_proj: list[float]  # paper: f_o — projected CNN region feature
    segment_embed:       list[float]  # paper: f_s — segment B (all visual tokens share this)
    position_embed:      list[float]  # paper: f_p — fixed or learned; paper uses fixed


# ── Pretraining Tasks ─────────────────────────────────────────────────────────
# §2.2: two pretraining objectives; both use BERT-style masking.

class PretrainingTask(str, Enum):
    MASKED_LANGUAGE_MODELLING      = "masked_language_modelling"       # §2.2.1
    SENTENCE_IMAGE_PREDICTION      = "sentence_image_prediction"        # §2.2.2


@dataclass
class MaskedLanguageModelling:
    """
    §2.2.1: standard BERT MLM applied to text tokens only.
    15% of text tokens are replaced with [MASK]; model predicts original token.
    Visual tokens are never masked during this pretraining phase.
    Key insight: model must use visual context to predict visually grounded tokens
    (e.g., "A [MASK] is eating a banana" → "monkey" requires looking at the image).
    """
    mask_probability: float  # paper: 0.15
    # Cross-entropy loss on the masked token positions (text only).


@dataclass
class SentenceImagePrediction:
    """
    §2.2.2: detect mismatched (text, image) pairs — analogous to BERT's NSP.
    50% of training pairs are replaced with a random image from the dataset.
    Classifier: [CLS] token → linear → binary label (aligned / mismatched).
    Paper: this task encourages global alignment of the two modalities.
    """
    mismatch_rate: float  # paper: 0.5
    # Binary cross-entropy loss on [CLS] representation.


# ── Training Phases ───────────────────────────────────────────────────────────
# §2.2: three-phase training procedure (init from BERT-Large).

class TrainingPhase(str, Enum):
    PRETRAIN_NO_ALIGN  = "pretrain_no_align"   # §2.2: MLM + SIP, COCO captions, no bbox grounding
    PRETRAIN_WITH_ALIGN = "pretrain_with_align" # §2.2: MLM + SIP, COCO with alignment supervision
    TASK_SPECIFIC      = "task_specific"        # §2.2: fine-tune on downstream task


# ── Downstream Task Heads ─────────────────────────────────────────────────────
# §3: evaluated on VQA, VCR, NLVR2, and Flickr30K entities.

@dataclass
class VQAHead:
    """
    §3.1: VQA v2.0 — [CLS] representation → MLP → 3129-way softmax.
    Fine-tuned from pretrained VisualBERT. Achieves 70.8% on test-dev.
    """
    num_answers: int  # paper: 3129 — standard VQA 2.0 answer vocabulary


@dataclass
class VCRHead:
    """
    §3.2: Visual Commonsense Reasoning — question + answer choices + image.
    Input: question tokens + one answer candidate + image regions.
    Four-way multiple choice: run forward pass per answer, pick highest [CLS] score.
    """
    num_choices: int  # paper: 4 — Q→A phase; repeated for Q→AR (rationale) phase


@dataclass
class NLVR2Head:
    """
    §3.3: NLVR2 — natural language visual reasoning with two images.
    Input: sentence + image_1 regions + image_2 regions (concatenated).
    Binary classification: does the sentence describe the image pair?
    """
    num_classes: int  # 2 — True / False


# ── Implicit Grounding via Self-Attention ─────────────────────────────────────
# §4: attention analysis — paper examines what VisualBERT learns without
# explicit alignment supervision.

@dataclass
class AttentionGroundingAnalysis:
    """
    §4: qualitative finding — heads in the joint self-attention learn to
    attend from text tokens to semantically corresponding image regions.

    E.g., the word "beach" attends to sandy/ocean regions without any
    grounding label in training. This is the central claim: implicit alignment
    emerges from joint self-attention on concatenated token sequences.

    Method: visualize attention weight α_{text_token → visual_region}
    for heads that show high cross-modal attention.
    """
    text_token:      str          # e.g., "beach"
    attended_region: int          # index of the region with highest cross-modal α
    attention_weight: float       # α value for this (text_token, region) pair


def implicit_cross_modal_attention(
    attention_matrix: list[list[float]],  # shape: [seq_len, seq_len]
    num_text_tokens:  int,
    num_visual_tokens: int,
) -> list[list[float]]:
    """
    §4: extract the text→visual sub-block of the full attention matrix.
    Rows: text token positions. Columns: visual token positions.
    """
    # text tokens are first in the sequence; visual tokens follow
    text_visual_block: list[list[float]] = []
    for i in range(num_text_tokens):
        row = attention_matrix[i][num_text_tokens : num_text_tokens + num_visual_tokens]
        text_visual_block.append(row)
    return text_visual_block


# ── Initialization from BERT ──────────────────────────────────────────────────
# §2.1: VisualBERT is a minimal extension of BERT-Large.
# Text-side parameters are initialized from pretrained BERT-Large weights.
# Visual-side projection W_v is randomly initialized.
# No new transformer parameters — purely additive modality.

@dataclass
class BERTInitialization:
    """
    §2.1: design principle — add as little as possible to BERT.
    Only two new components: linear projection W_v and segment-B embedding for visual.
    All transformer weights start from BERT-Large.
    This makes VisualBERT a strong baseline requiring little architectural novelty.
    """
    bert_model:        str   # paper: BERT-Large (24L, 1024H, 16A)
    new_params:        list[str]  # ["visual_projection_W_v", "segment_B_embed"]
    # Rationale: BERT already encodes rich syntactic/semantic structure;
    # visual tokens slot into the existing attention mechanism for free.


# ── Examples ──────────────────────────────────────────────────────────────────

def test_example_joint_sequence_construction() -> None:
    # §2.1: construct the joint input sequence
    text_tokens   = ["[CLS]", "A", "dog", "is", "playing", "[SEP]"]
    num_regions   = 5   # 5 detected image regions
    visual_tokens = [f"<region_{i}>" for i in range(num_regions)]
    joint_sequence = text_tokens + visual_tokens
    assert len(joint_sequence) == len(text_tokens) + num_regions


def test_example_text_to_visual_attention_extraction() -> None:
    # §4: extract text→visual sub-block from full attention matrix
    # seq_len = 4 (2 text + 2 visual)
    attn = [
        [0.1, 0.2, 0.4, 0.3],  # token 0 (text) attending over all
        [0.3, 0.3, 0.2, 0.2],  # token 1 (text)
        [0.25, 0.25, 0.25, 0.25],  # token 2 (visual)
        [0.1, 0.1, 0.4, 0.4],  # token 3 (visual)
    ]
    cross_block = implicit_cross_modal_attention(attn, num_text_tokens=2, num_visual_tokens=2)
    assert len(cross_block) == 2        # 2 text rows
    assert len(cross_block[0]) == 2     # 2 visual columns


def test_example_masked_lm_visual_context() -> None:
    # §2.2.1: the model uses visual tokens to resolve the masked text token
    masked_sequence = ["[CLS]", "A", "[MASK]", "is", "eating", "a", "banana", "[SEP]"]
    # visual tokens for "monkey eating banana" image would be appended
    # [MASK] prediction: "monkey" requires cross-modal attention to visual tokens
    _ = masked_sequence


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Flickr30K Entities grounding task — phrase localization;
#            requires bounding-box recall metrics not suited to simple stubs
# uncovered: NLVR2 two-image input concatenation details — how regions from two
#            separate images are merged into one sequence with distinct segment IDs
# uncovered: syntactic grounding analysis (§4) — paper shows VisualBERT attends
#            from nouns to object regions, verbs to action regions; qualitative only
# uncovered: ablation study (§5) — pretraining data, phases, and initialization matter;
#            table of numbers, not a computational concept worth stubbing
