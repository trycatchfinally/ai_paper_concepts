"""
Raffel et al. (2019) — "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

# ── Text-to-Text Framework ──────────────────────────────────────────────────────

# paper §1, Fig 1: every NLP task is cast as feeding text input and producing text output.
# The same model, loss, and decoding process apply to all tasks.

TaskPrefix = Literal[
    "translate English to German:",
    "translate English to French:",
    "translate English to Romanian:",
    "summarize:",
    "sst2 sentence:",
    "mnli premise:",
    "cola sentence:",
    "stsb sentence1:",
    "squad context:",
]

@dataclass
class TextToTextExample:
    """One training/inference example in the T5 text-to-text format (§2.4)."""
    prefix:  str  # task-specific text prefix; e.g. "translate English to German:"
    input:   str  # remainder of the input text
    target:  str  # the text the model is trained to produce

    @property
    def full_input(self) -> str:
        return f"{self.prefix} {self.input}"


# ── T5 Model Architecture ───────────────────────────────────────────────────────

@dataclass
class T5Config:
    """Hyperparameters for a T5 model variant (§2.1, Table 1 in JMLR version)."""
    d_model:       int    # residual stream dimension
    d_ff:          int    # feed-forward inner dimension
    num_heads:     int    # number of attention heads
    num_layers:    int    # number of encoder (and decoder) blocks
    d_kv:          int    # key/value dimension per head
    vocab_size:    int    = 32_000
    dropout_rate:  float  = 0.1

T5_BASE  = T5Config(d_model=512,  d_ff=2048,  num_heads=8,  num_layers=6,  d_kv=64)
T5_SMALL = T5Config(d_model=512,  d_ff=2048,  num_heads=8,  num_layers=6,  d_kv=64)
T5_LARGE = T5Config(d_model=1024, d_ff=4096,  num_heads=16, num_layers=24, d_kv=64)
T5_XL    = T5Config(d_model=2048, d_ff=5120,  num_heads=32, num_layers=24, d_kv=64)
T5_XXL   = T5Config(d_model=4096, d_ff=10240, num_heads=64, num_layers=24, d_kv=64)
# paper §3.7: T5-11B has 11 billion parameters and achieves best results


# ── Relative Position Embeddings ────────────────────────────────────────────────

@dataclass
class RelativePositionBias:
    """Simplified relative position embedding scheme (§2.1).

    Rather than a fixed sinusoidal or learned absolute embedding, T5 uses a scalar
    bias added to the attention logit based on the key–query offset.
    - num_buckets: 32 buckets covering offsets up to 128 (logarithmic spacing)
    - Shared across all layers, but per-head within a layer
    """
    num_buckets:   int   = 32   # paper: 32 embeddings; ranges increase logarithmically
    max_distance:  int   = 128  # beyond 128 tokens, all positions map to the same bucket
    bidirectional: bool  = True  # encoder: bidirectional; decoder: causal (past only)

    def bucket_for_offset(self, offset: int) -> int:
        """Map a key–query offset to a position-bias bucket (§2.1)."""
        # pseudocode: logarithmic bucketing for |offset| > small threshold
        if offset <= 0:
            return 0
        half = self.num_buckets // 2
        if offset < half:
            return offset
        # log-scale for larger offsets
        import math
        log_val = math.log(min(offset, self.max_distance) / half)
        log_max = math.log(self.max_distance / half)
        return half + int(half * log_val / log_max)


# ── C4 Dataset Cleaning Heuristics ─────────────────────────────────────────────

@dataclass
class C4FilterConfig:
    """Heuristics for cleaning Common Crawl into C4 (§2.2).

    C4 = "Colossal Clean Crawled Corpus"; ~750 GB of English text from April 2019
    Common Crawl dump, filtered with the rules below.
    """
    min_sentences:       int   = 3     # discard pages with < 3 sentences
    min_words_per_line:  int   = 5     # only keep lines with >= 5 words
    require_terminal:    bool  = True  # lines must end with . ! ? or "
    lang_prob_threshold: float = 0.99  # langdetect English probability (§2.2)
    deduplicate_spans:   bool  = True  # discard repeated 3-sentence spans


# ── Pre-training Objectives ─────────────────────────────────────────────────────

# paper §3.3: three families of pre-training objectives studied

PretrainingObjective = Literal[
    "language_modeling",       # standard LM: predict next token (GPT-style)
    "bert_style_mlm",          # BERT: replace 15% tokens with [MASK], predict them
    "span_corruption",         # T5 default: replace contiguous spans with sentinel tokens
    "prefix_language_modeling", # mix of denoising + LM on suffix
]

@dataclass
class SpanCorruptionConfig:
    """T5's default pre-training objective: span corruption (§3.3.2).

    15% of tokens are selected; consecutive selected tokens form spans.
    Each span is replaced by a single sentinel token (e.g., <extra_id_0>).
    The model is trained to predict the original tokens for each sentinel.
    Average span length 3 means ~5% of tokens are sentinel tokens.
    """
    noise_density:      float = 0.15   # fraction of input tokens to mask
    mean_span_length:   float = 3.0    # average length of masked span


# ── Transfer Strategies ─────────────────────────────────────────────────────────

TransferStrategy = Literal[
    "fine_tuning",          # update all weights on downstream task (§3.4)
    "adapter_layers",       # insert small trainable layers; freeze rest (Houlsby 2019)
    "gradual_unfreezing",   # unfreeze from top layer progressively (Howard & Ruder)
]

@dataclass
class MultiTaskMixture:
    """Multi-task training by mixing multiple tasks' data (§3.5.2).

    Tasks are mixed by sampling with specified proportions. The paper studies
    equal mixing, proportional-to-dataset-size mixing, and temperature-scaled mixing.
    """
    task_names:   list[str]
    proportions:  list[float]  # must sum to 1.0 after normalization

    def sample_task(self, rng: np.random.Generator) -> str:
        arr = np.array(self.proportions)
        arr = arr / arr.sum()
        idx = int(rng.choice(len(self.task_names), p=arr))
        return self.task_names[idx]


# ── Downstream Task Evaluation ───────────────────────────────────────────────────

# paper §2.3: evaluation across GLUE, SuperGLUE, CNN/DM, SQuAD, WMT

@dataclass
class BenchmarkResult:
    """One row in T5's systematic comparison table."""
    task:          str
    metric:        str    # e.g. "accuracy", "F1", "BLEU", "ROUGE-2"
    t5_score:      float
    prior_sota:    float
    is_sota:       bool   # whether T5 achieves state-of-the-art on this task

# ── Examples ────────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_text_to_text_format() -> None:
    # illustrates how each task is cast as a text-to-text problem (§2.4)
    translation = TextToTextExample(
        prefix="translate English to German:",
        input="That is good.",
        target="Das ist gut.",
    )
    classification = TextToTextExample(
        prefix="mnli premise:",
        input="I hate pigeons. hypothesis: My feelings towards pigeons are filled with animosity.",
        target="entailment",
    )
    assert translation.full_input.startswith("translate English to German:")
    assert classification.target == "entailment"


def test_example_t5_configs() -> None:
    # T5 model family scales from ~60M to ~11B parameters (§3.7)
    assert T5_BASE.d_model < T5_LARGE.d_model < T5_XL.d_model < T5_XXL.d_model
    assert T5_XXL.num_layers == 24


def test_example_span_corruption() -> None:
    # span corruption replaces ~3-token spans with sentinel tokens (§3.3.2)
    cfg = SpanCorruptionConfig()
    # 15% noise density on 512 tokens → ~77 tokens corrupted into ~26 spans
    total_tokens = 512
    corrupted = int(cfg.noise_density * total_tokens)
    num_spans = int(corrupted / cfg.mean_span_length)
    assert 20 < num_spans < 35


def test_example_relative_position_bias() -> None:
    # offsets <= half go to direct buckets; larger offsets are log-scaled (§2.1)
    rpe = RelativePositionBias()
    assert rpe.bucket_for_offset(1) == 1
    # offsets beyond max_distance all map to the same bucket
    b1 = rpe.bucket_for_offset(200)
    b2 = rpe.bucket_for_offset(500)
    assert b1 == b2


def test_example_multitask_mixture() -> None:
    # proportional mixing samples tasks weighted by dataset size (§3.5.2)
    rng = np.random.default_rng(42)
    mix = MultiTaskMixture(
        task_names=["glue", "squad", "wmt_ende"],
        proportions=[0.5, 0.3, 0.2],
    )
    samples = [mix.sample_task(rng) for _ in range(1000)]
    assert samples.count("glue") > samples.count("wmt_ende")


# ── Uncovered ───────────────────────────────────────────────────────────────────
# uncovered: encoder-decoder attention implementation — standard Transformer cross-attention; not the paper's contribution
# uncovered: teacher forcing training loop — standard seq2seq training; well-covered elsewhere
# uncovered: GLUE/SuperGLUE scoring details — benchmark infrastructure, not the paper's contribution
# uncovered: WMT beam search decoding — standard MT decoding, not the paper's contribution
# uncovered: ablation tables (§3) — quantitative comparison results; code doesn't add insight beyond the config dataclasses above
# uncovered: TPU/Mesh TensorFlow parallelism — systems engineering detail; no insight from pseudocode
