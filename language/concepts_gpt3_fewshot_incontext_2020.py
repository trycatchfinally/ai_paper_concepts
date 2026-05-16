"""
Brown et al. (2020) — "Language Models are Few-Shot Learners"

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

# ── In-Context Learning Taxonomy ─────────────────────────────────────────────────

# paper §2, Figure 1: the four evaluation settings, ordered by how much task data they use

EvalSetting = Literal["fine_tuning", "few_shot", "one_shot", "zero_shot"]
# fine_tuning:  update model weights on thousands of labeled examples
# few_shot:     K in-context demonstrations (typically 10–100), no gradient update
# one_shot:     exactly 1 demonstration + natural-language task description
# zero_shot:    natural-language instruction only, no demonstrations


@dataclass
class InContextPrompt:
    """A prompt constructed for in-context learning (§2, §3).

    The model receives a context window containing K (context, completion) pairs
    followed by a new context; it must produce the completion without weight updates.
    """
    task_description: str         # optional natural-language instruction
    demonstrations:   list[tuple[str, str]]  # list of (context, completion) pairs; K ≤ context_window
    test_context:     str         # the new example the model must complete

    @property
    def k(self) -> int:
        return len(self.demonstrations)  # paper uses K for the number of demonstrations

    def render(self) -> str:
        """Assemble the full prompt string fed into the model's context window."""
        parts: list[str] = []
        if self.task_description:
            parts.append(self.task_description)
        for ctx, completion in self.demonstrations:
            parts.append(f"{ctx}\n{completion}")
        parts.append(self.test_context)
        return "\n\n".join(parts)


# ── GPT-3 Model Family ───────────────────────────────────────────────────────────

@dataclass
class GPT3Config:
    """Architecture and training hyperparameters for one GPT-3 model (§2.1, Table 2.1).

    All models use n_ctx = 2048 token context window.
    d_ff = 4 * d_model (feedforward layer is 4× the bottleneck).
    """
    name:          str
    n_params:      int    # total trainable parameters (non-embedding)
    n_layers:      int    # number of transformer decoder layers
    d_model:       int    # residual stream dimension
    n_heads:       int    # number of attention heads
    d_head:        int    # dimension per attention head (d_model // n_heads)
    batch_size:    int    # batch size in tokens
    learning_rate: float

    @property
    def d_ff(self) -> int:
        return 4 * self.d_model  # feedforward dimension; paper: d_ff = 4 * d_model


# Model family from Table 2.1 (paper §2.1)
GPT3_SMALL    = GPT3Config("GPT-3 Small",    125_000_000,  12, 768,   12, 64,    500_000,  6.0e-4)
GPT3_MEDIUM   = GPT3Config("GPT-3 Medium",   350_000_000,  24, 1024,  16, 64,    500_000,  3.0e-4)
GPT3_LARGE    = GPT3Config("GPT-3 Large",    760_000_000,  24, 1536,  16, 96,    500_000,  2.5e-4)
GPT3_XL       = GPT3Config("GPT-3 XL",       1_300_000_000, 24, 2048, 24, 128,  1_000_000, 2.0e-4)
GPT3_2_7B     = GPT3Config("GPT-3 2.7B",    2_700_000_000, 32, 2560, 32, 80,   1_000_000, 1.6e-4)
GPT3_6_7B     = GPT3Config("GPT-3 6.7B",    6_700_000_000, 32, 4096, 32, 128,  2_000_000, 1.2e-4)
GPT3_13B      = GPT3Config("GPT-3 13B",    13_000_000_000, 40, 5140, 40, 128,  2_000_000, 1.0e-4)
GPT3_175B     = GPT3Config("GPT-3",       175_000_000_000, 96, 12288, 96, 128, 3_200_000, 0.6e-4)


# ── Training Data Mix ─────────────────────────────────────────────────────────────

@dataclass
class TrainingDataset:
    """One component of GPT-3's training data mixture (§2.2, Table 2.2)."""
    name:              str
    token_count:       int    # approximate token count
    weight:            float  # fraction of samples drawn from this dataset during training
    # paper: datasets are NOT sampled proportionally to size;
    # higher-quality sources are over-sampled relative to their raw token count

COMMON_CRAWL  = TrainingDataset("Common Crawl (filtered)", 410_000_000_000, 0.60)
WEBTEXT2      = TrainingDataset("WebText2",                  19_000_000_000, 0.22)
BOOKS1        = TrainingDataset("Books1",                    12_000_000_000, 0.08)
BOOKS2        = TrainingDataset("Books2",                    55_000_000_000, 0.08)
WIKIPEDIA     = TrainingDataset("Wikipedia",                  3_000_000_000, 0.03)
# total training: 300 billion tokens; some high-quality datasets seen 2–3× during training


# ── Sparse Attention Pattern ──────────────────────────────────────────────────────

@dataclass
class AttentionPattern:
    """Alternating dense and locally-banded sparse attention (§2.1).

    GPT-3 uses alternating layers of dense full attention and sparse attention
    (similar to the Sparse Transformer, Child et al. 2019) to reduce memory/compute
    at 175B scale.
    """
    layer_index:   int
    context_size:  int = 2048  # n_ctx; all models use 2048-token context

    @property
    def is_sparse(self) -> bool:
        # alternate dense and sparse attention every other layer
        return self.layer_index % 2 == 1


# ── Data Contamination Analysis ──────────────────────────────────────────────────

@dataclass
class ContaminationResult:
    """Results of train–test overlap analysis (§4).

    GPT-3 was trained on web data that may contain benchmark test sets.
    The paper flags datasets where contamination may inflate results.
    """
    benchmark:             str
    overlap_fraction:      float   # fraction of test examples that appear in training data
    performance_delta:     float   # change in accuracy when contaminated examples are removed
    should_exclude:        bool    # True if contamination is severe enough to exclude results


# ── Few-Shot Scaling Observation ─────────────────────────────────────────────────

def few_shot_performance_vs_scale(
    model_params: list[int],
    k_shot: int,
) -> list[float]:
    """Stub: larger models show steeper in-context learning curves (§3, Figure 1.2).

    The paper observes that the gap between zero-shot and few-shot performance
    grows with model size — i.e., larger models are more efficient meta-learners.
    """
    # pseudocode: actual performance from paper experiments
    # return [benchmark_score(model, k_shot) for model in model_params]
    return [float(i) for i in range(len(model_params))]  # placeholder


# ── Examples ─────────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_in_context_prompt_construction() -> None:
    # illustrates few-shot prompting with K=2 demonstrations (§2)
    prompt = InContextPrompt(
        task_description="Translate English to French.",
        demonstrations=[
            ("sea otter", "loutre de mer"),
            ("cheese",    "fromage"),
        ],
        test_context="peanut butter",
    )
    assert prompt.k == 2
    rendered = prompt.render()
    assert "loutre de mer" in rendered
    assert "peanut butter" in rendered


def test_example_gpt3_model_sizes() -> None:
    # GPT-3 spans 3 orders of magnitude; 175B is 10× previous non-sparse SOTA (§1)
    all_models = [GPT3_SMALL, GPT3_MEDIUM, GPT3_LARGE, GPT3_XL,
                  GPT3_2_7B, GPT3_6_7B, GPT3_13B, GPT3_175B]
    params = [m.n_params for m in all_models]
    assert params == sorted(params)
    assert GPT3_175B.n_params // GPT3_SMALL.n_params > 1000


def test_example_training_data_weights() -> None:
    # training mix weights sum to ~1 and over-weight high-quality sources (§2.2)
    datasets = [COMMON_CRAWL, WEBTEXT2, BOOKS1, BOOKS2, WIKIPEDIA]
    total = sum(d.weight for d in datasets)
    assert abs(total - 1.0) < 0.02  # paper Table 2.2 weights round to 101%; allow small rounding
    # Wikipedia (3B tokens) is sampled 3× more than its size fraction would suggest
    wiki_size_fraction = WIKIPEDIA.token_count / sum(d.token_count for d in datasets)
    assert WIKIPEDIA.weight > wiki_size_fraction


def test_example_sparse_attention_pattern() -> None:
    # even-indexed layers are dense, odd-indexed are sparse (§2.1)
    assert not AttentionPattern(layer_index=0).is_sparse
    assert AttentionPattern(layer_index=1).is_sparse
    assert AttentionPattern(layer_index=94).is_sparse is False   # 94 is even


def test_example_zero_vs_few_shot_k_parameter() -> None:
    # zero-shot has K=0 demonstrations; few-shot fills the 2048-token context (§2)
    zero_shot = InContextPrompt(
        task_description="Is this movie review positive or negative?",
        demonstrations=[],
        test_context="The acting was terrible.",
    )
    few_shot = InContextPrompt(
        task_description="Is this movie review positive or negative?",
        demonstrations=[
            ("The film was fantastic!", "positive"),
            ("I fell asleep halfway through.", "negative"),
        ],
        test_context="The acting was terrible.",
    )
    assert zero_shot.k == 0
    assert few_shot.k == 2


# ── Uncovered ─────────────────────────────────────────────────────────────────────
# uncovered: autoregressive decoding / sampling — standard LM inference; not the paper's contribution
# uncovered: BPE tokenization — reuses GPT-2 tokenizer; no new contribution
# uncovered: bias and fairness analysis (§6) — qualitative analysis, not representable in code
# uncovered: news article generation human evaluation — survey methodology, not code
# uncovered: full benchmark result tables (§3) — quantitative results; the config dataclasses capture the structure
