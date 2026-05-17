"""
Lu et al. (2019) — "ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations
for Vision-and-Language Tasks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum


# ── Two-Stream Architecture ───────────────────────────────────────────────────
# §3: ViLBERT extends BERT to process vision and language in separate streams
# that exchange information via co-attentional transformer layers (Co-TRM).

@dataclass
class LanguageStream:
    """
    §3.1: standard BERT-style transformer stack processing text tokens.
    Input: token embeddings (WordPiece + segment + position).
    Special [CLS] and [SEP] tokens mark sequence boundaries.
    Hidden dim: 1024. Attention heads: 8.
    """
    vocab_size:   int  # paper: ~30,500 WordPiece tokens
    hidden_dim:   int  # paper: 1024
    num_heads:    int  # paper: 8
    num_layers:   int  # paper: varies; default BERT-Large depth


@dataclass
class VisualStream:
    """
    §3.1: transformer stack processing image region features.
    Input: Faster R-CNN region features + 5-d spatial encoding.
    Special [IMG] token represents the whole image (prepended).
    Hidden dim: 1024. Attention heads: 8.
    """
    region_dim:    int  # paper: 2048-d Faster R-CNN fc7 features
    spatial_dim:   int  # paper: 5 = (x1/W, y1/H, x2/W, y2/H, area/(W·H))
    hidden_dim:    int  # = 1024, matches language stream
    num_heads:     int  # = 8
    min_regions:   int  # paper: 10 boxes per image
    max_regions:   int  # paper: 36 boxes per image


# ── Region Representation ─────────────────────────────────────────────────────
# §3.1: each image region is a learned projection of visual + spatial features.

@dataclass
class RegionFeature:
    """
    §3.1: one detected region from Faster R-CNN, bottom-up features.
    v_i = W_v · [f_i; b_i]  where f_i is pool5 feature and b_i is spatial encoding.
    The linear projection W_v maps to the visual stream hidden dimension.
    """
    region_index:   int
    visual_feature: list[float]   # paper: f_i — Faster R-CNN fc7, dim=2048
    spatial_bbox:   list[float]   # paper: b_i — (x1/W, y1/H, x2/W, y2/H, frac_area)
    projected:      list[float]   # paper: v_i — projected to hidden_dim=1024


# ── Co-Attentional Transformer (Co-TRM) ──────────────────────────────────────
# §3.2: the key architectural contribution — cross-stream attention.
# Instead of self-attention within one stream, Co-TRM exchanges K and V pairs
# between streams while each stream's Q comes from its own hidden states.

@dataclass
class CoAttentionLayer:
    """
    §3.2: Co-TRM — one layer of co-attentional transformer.

    For each stream, Q comes from that stream's hidden states,
    but K and V are projected from the *other* stream's hidden states:

        Text → Visual cross-attention:
            Q_t = h_t · W_Q,t
            K_v = h_v · W_K,v   (from visual stream)
            V_v = h_v · W_V,v   (from visual stream)
            out_t = softmax(Q_t K_v^T / √d_k) · V_v

        Visual → Text cross-attention (symmetric):
            Q_v = h_v · W_Q,v
            K_t = h_t · W_K,t   (from language stream)
            V_t = h_t · W_V,t   (from language stream)
            out_v = softmax(Q_v K_t^T / √d_k) · V_t

    Both streams then proceed through FFN and layer-norm independently.
    """
    num_heads: int   # paper: 8 co-attention heads
    d_k:       int   # paper: head dimension = hidden_dim / num_heads = 128


def co_attention(
    h_lang: list[list[float]],    # [L, D] — language hidden states
    h_vis:  list[list[float]],    # [R, D] — visual hidden states (R regions)
    num_heads: int,
    d_k: int,
) -> tuple[list[list[float]], list[list[float]]]:
    """
    §3.2: co-attention forward pass — returns updated (h_lang', h_vis').
    Actual implementation requires batched matrix multiply and softmax.
    """
    raise NotImplementedError  # updated language and visual hidden states; requires batched matmul


# ── Pretraining Objectives ────────────────────────────────────────────────────
# §3.3: two pretraining tasks jointly trained on Conceptual Captions (3.1M pairs).

class PretrainingTask(str, Enum):
    MASKED_MULTIMODAL_MODELLING = "masked_multimodal_modelling"  # §3.3.1
    MULTIMODAL_ALIGNMENT        = "multimodal_alignment"          # §3.3.2


@dataclass
class MaskedMultimodalModelling:
    """
    §3.3.1: extend BERT's MLM to both modalities simultaneously.

    Language: mask 15% of tokens; predict masked tokens from context (cross-entropy).
    Vision: mask 15% of regions; predict masked region class distribution (KL divergence).
        - Masked visual tokens replaced with zeros (not a learned [MASK] embedding).
        - Target: soft distribution over 1601 object classes from Faster R-CNN detector.
        - Loss: KL(p_detector || p_model) rather than cross-entropy on one-hot.
          Rationale: region features are continuous; soft targets are more appropriate.
    """
    mask_prob_text:   float  # paper: 0.15 — probability of masking a token
    mask_prob_visual: float  # paper: 0.15 — probability of masking a region
    visual_classes:   int    # paper: 1601 — Visual Genome object category vocabulary
    masked_visual_fill: float = 0.0  # paper: zeros, unlike text which uses [MASK] token


@dataclass
class MultimodalAlignmentPrediction:
    """
    §3.3.2: predict whether image and caption are aligned (paired from dataset)
    or mismatched (negative sampled at 50% rate).

    Classification head: element-wise product of [CLS] (language) and [IMG] (visual)
    pooled representations → linear → binary cross-entropy.
    Paper: [CLS]_lang ⊙ [IMG]_vis → W → sigmoid(is_aligned).
    """
    negative_sampling_rate: float  # paper: 0.5 — half of pairs are mismatched
    # Fusion: element-wise product (Hadamard) of two global tokens


# ── Conceptual Captions Pretraining Dataset ───────────────────────────────────
# §4: ViLBERT pretrained on Conceptual Captions — 3.1M (image, alt-text) pairs
# scraped from the web and filtered/hypernymized by Google.

@dataclass
class ConceptualCaptionsDataset:
    """
    §4: Conceptual Captions — Sharma et al. (2018).
    Automatic harvesting from web pages; alt-text cleaned and anonymized.
    3.1M pairs; held-out 14K validation set.
    """
    num_pairs:  int   # paper: 3.1M training pairs
    val_pairs:  int   # paper: 14,000 validation pairs
    # Unlike MSCOCO (5 captions/image by humans), CC is noisier but much larger.


# ── Downstream Task Heads ─────────────────────────────────────────────────────
# §5: task-specific heads are small linear classifiers on top of frozen/fine-tuned ViLBERT.

class DownstreamTask(str, Enum):
    VQA                  = "vqa"                   # visual question answering
    VCR                  = "vcr"                   # visual commonsense reasoning
    GROUNDING            = "grounding"              # RefCOCO+ referring expression
    CAPTION_RETRIEVAL    = "caption_retrieval"      # Flickr30K entities
    IMAGE_TEXT_RETRIEVAL = "image_text_retrieval"   # Flickr30K IR/TR


@dataclass
class VQAHead:
    """
    §5.1: VQA v2.0 task head.
    Input: [CLS] and [IMG] element-wise product → two-layer MLP → 3129-way softmax.
    Fine-tuned from pretrained ViLBERT. +7.8% vs single-stream baseline.
    """
    num_classes: int  # paper: 3129 answer classes (soft binary cross-entropy target)
    fusion:      str  # paper: element-wise product of [CLS] and [IMG] tokens


@dataclass
class GroundingHead:
    """
    §5.3: referring expression comprehension — select region matching description.
    For each region r_i, score = sigmoid(h_vis_i · W · h_lang_[CLS]).
    Pick argmax over regions. Evaluated on RefCOCO+.
    """
    scoring: str  # paper: dot product of region repr and [CLS] repr after projection


# ── Examples ──────────────────────────────────────────────────────────────────

def test_example_co_attention_kv_swap() -> None:
    # §3.2: demonstrate the key idea — K,V come from opposite stream
    lang_hidden = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]  # L=3 tokens
    vis_hidden  = [[0.7, 0.8], [0.9, 1.0]]               # R=2 regions
    # Language Q attends over visual K,V → produces updated language states
    # Visual Q attends over language K,V → produces updated visual states
    # Both updates happen in parallel within one Co-TRM layer.
    _ = lang_hidden, vis_hidden


def test_example_kl_loss_masked_region() -> None:
    # §3.3.1: masked region prediction uses KL divergence, not cross-entropy
    import math
    detector_dist = [0.6, 0.3, 0.1]   # Faster R-CNN softmax over 3 classes (toy)
    model_logits  = [1.2, 0.5, -0.3]  # model output for the masked region
    # softmax
    max_l = max(model_logits)
    exps = [math.exp(x - max_l) for x in model_logits]
    total = sum(exps)
    model_dist = [e / total for e in exps]
    kl = sum(p * math.log(p / q) for p, q in zip(detector_dist, model_dist) if p > 0)
    assert kl >= 0.0


def test_example_alignment_element_wise_product() -> None:
    # §3.3.2: image-text alignment fusion — Hadamard product of [CLS] and [IMG]
    cls_repr = [0.5, -0.3, 0.8]   # [CLS] language token
    img_repr = [0.4,  0.7, 0.2]   # [IMG] visual token
    fused = [a * b for a, b in zip(cls_repr, img_repr)]
    # fused fed to a binary linear classifier
    _ = fused


def test_example_spatial_bbox_encoding() -> None:
    # §3.1: 5-d spatial encoding for a region bounding box
    image_w, image_h = 640.0, 480.0
    x1, y1, x2, y2 = 100.0, 80.0, 300.0, 240.0
    area = (x2 - x1) * (y2 - y1)
    spatial = [x1/image_w, y1/image_h, x2/image_w, y2/image_h, area/(image_w * image_h)]
    assert len(spatial) == 5
    assert all(0.0 <= v <= 1.0 for v in spatial)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Faster R-CNN bottom-up feature extraction — standard detector pipeline;
#            correctness requires anchor generation and RoI pooling details not suited to stubs
# uncovered: VCR (Visual Commonsense Reasoning) task head — four-way multiple choice
#            over rationale + answer; structurally similar to VQA head, adds Q→A→R chaining
# uncovered: WordPiece tokenization — standard BERT preprocessing; not ViLBERT-specific
# uncovered: BERT-Large initialization — ViLBERT language stream initializes from
#            pretrained BERT-Large weights; visual stream is randomly initialized
# uncovered: attention visualization analysis — paper shows co-attention heads learn
#            cross-modal alignments (e.g., word "dog" attends to dog region); qualitative only
