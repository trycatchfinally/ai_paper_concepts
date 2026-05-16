"""
Chowdhery et al. (2022) — "PaLM: Scaling Language Modeling with Pathways"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from enum import Enum, auto
from typing import NamedTuple


# ── Model scale variants ───────────────────────────────────────────────────────

class PaLMVariant(NamedTuple):
    """
    §2.1 Table 1: three model sizes trained identically except batch size.
    FLOPs per token ≈ parameter count for dense Transformers.
    """
    name:          str
    layers:        int
    num_heads:     int
    d_model:       int         # paper: d_model; embedding / hidden dimension
    params_b:      float       # parameters in billions
    batch_size:    int         # tokens; increased in stages during training


PALM_8B   = PaLMVariant("PaLM 8B",   layers=32,  num_heads=16, d_model=4096,  params_b=8.63,   batch_size=256)
PALM_62B  = PaLMVariant("PaLM 62B",  layers=64,  num_heads=32, d_model=8192,  params_b=62.50,  batch_size=512)
PALM_540B = PaLMVariant("PaLM 540B", layers=118, num_heads=48, d_model=18432, params_b=540.35, batch_size=512)
# §2.1: d_ff = 4 * d_model; attention head size always 256


# ── Architecture modifications ────────────────────────────────────────────────

class ActivationFn(Enum):
    RELU    = auto()
    GELU    = auto()
    SWIGLU  = auto()   # §2: SwiGLU = Swish(xW) * xV; requires 3 matmuls vs 2 for ReLU
                       # paper: significantly improves quality vs ReLU/GeLU/Swish


class TransformerFormulation(Enum):
    SERIALIZED = auto()   # standard: y = x + MLP(LayerNorm(x + Attn(LayerNorm(x))))
    PARALLEL   = auto()   # §2: y = x + MLP(LayerNorm(x)) + Attn(LayerNorm(x))
                          # 15% faster training at large scale; MLP and Attn matmuls can be fused
                          # ablation: small quality drop at 8B, neutral at 62B+


class AttentionVariant(Enum):
    MULTI_HEAD  = auto()   # standard: k heads, each with independent K and V
    MULTI_QUERY = auto()   # §2: K and V shared across heads (projected to [1, h]);
                           # Q still per-head; quality-neutral, but large inference speedup
                           # because KV cache size is reduced at decoding time


class PositionEncoding(Enum):
    ABSOLUTE   = auto()
    RELATIVE   = auto()
    ROPE       = auto()   # §2: Rotary Position Embeddings (Su et al. 2021)
                          # outperforms absolute/relative on long sequences


@dataclass
class TransformerBlock:
    """
    One PaLM Transformer decoder block. §2.
    Decoder-only: each timestep attends only to itself and past timesteps.
    """
    formulation:     TransformerFormulation = TransformerFormulation.PARALLEL
    attention:       AttentionVariant       = AttentionVariant.MULTI_QUERY
    activation:      ActivationFn          = ActivationFn.SWIGLU
    position_enc:    PositionEncoding       = PositionEncoding.ROPE
    shared_io_embed: bool = True            # §2: input and output embedding matrices shared
    use_biases:      bool = False           # §2: no biases in dense kernels or LayerNorms;
                                            # improves training stability at large scale


# ── Tokenizer ─────────────────────────────────────────────────────────────────

@dataclass
class SentencePieceVocab:
    """
    §2 vocabulary: SentencePiece with 256k tokens.
    Chosen for multilingual coverage; generated from training data.
    Key properties:
    - Lossless and reversible (whitespace preserved; important for code)
    - OOV Unicode → UTF-8 bytes (one token per byte)
    - Numbers always split to individual digits ("123.5" → "1", "2", "3", ".", "5")
    """
    size:            int = 256_000
    lossless:        bool = True
    digit_splitting: bool = True   # each digit gets its own token


# ── Training infrastructure ───────────────────────────────────────────────────

@dataclass
class PathwaysSetup:
    """
    §3: Pathways ML system (Isard et al. 2022) enables training across multiple
    TPU v4 Pods without pipeline parallelism.
    PaLM 540B: 6144 TPU v4 chips across two Pods.
    Prior art required pipeline parallelism (GPipe) or was limited to one Pod.
    """
    chips:                int   = 6144       # TPU v4 chips
    pods:                 int   = 2          # TPU v4 Pods
    model_flops_util:     float = 0.462      # 46.2% MFU; observed / theoretical max
    hardware_flops_util:  float = 0.578      # 57.8% HFU
    uses_pipeline_parallel: bool = False     # paper: pipeline-free; key efficiency claim


# ── Training dataset ──────────────────────────────────────────────────────────

@dataclass
class DataMixComponent:
    """One source in the 780B-token pretraining corpus. §4."""
    source:      str
    fraction:    float   # proportion of training tokens sampled from this source


PALM_DATA_MIX: list[DataMixComponent] = [
    DataMixComponent("filtered webpages",           fraction=0.27),
    DataMixComponent("books",                       fraction=0.13),
    DataMixComponent("Wikipedia",                   fraction=0.04),
    DataMixComponent("news articles",               fraction=0.01),
    DataMixComponent("source code (GitHub)",        fraction=0.05),
    DataMixComponent("social media conversations",  fraction=0.50),
    # §4: ~22% non-English; based on LaMDA + GLaM datasets
]
# paper: code filtered to 24 programming languages, deduplicated by Levenshtein distance


# ── Key capabilities ──────────────────────────────────────────────────────────

class Capability(Enum):
    FEW_SHOT_NLP          = auto()   # §5: state-of-art on 28/29 English benchmarks
    CHAIN_OF_THOUGHT      = auto()   # §5: multi-step reasoning via CoT prompting
    DISCONTINUOUS_SCALING = auto()   # §5: ~25% of BIG-bench tasks show phase-transition behavior
    CODE_GENERATION       = auto()   # §5: PaLM-Coder variant
    MULTILINGUAL          = auto()   # §5: ~22% non-English data; bridges SOTA on translation


@dataclass
class ScalingResult:
    """
    One task × model-size result showing scaling behavior. §5.
    "Discontinuous improvement": 62B→540B jump >> 8B→62B jump for ~25% of BIG-bench.
    """
    task:          str
    model:         PaLMVariant
    accuracy:      float
    is_few_shot:   bool = True


# ── Chain-of-thought prompting ────────────────────────────────────────────────

@dataclass
class ChainOfThoughtExample:
    """
    §5.2: CoT prompting (Wei et al. 2022) — include reasoning steps in the prompt.
    PaLM 540B outperforms fine-tuned SOTA on multi-step reasoning with CoT.
    """
    problem:          str
    reasoning_chain:  list[str]   # intermediate steps produced by model
    final_answer:     str


# ── Model FLOPs utilization ───────────────────────────────────────────────────

def compute_mfu(
    observed_tokens_per_second: float,
    theoretical_peak_flops_per_second: float,
    param_count: float,
    seq_len: int = 2048,
) -> float:
    """
    §3: Model FLOPs Utilization (MFU) = observed throughput / theoretical max.
    PaLM achieved 46.2% MFU, the highest reported for a model of this scale.
    """
    # FLOPs per token ≈ 6 * N for dense Transformer (2 forward + 4 backward)
    flops_per_token = 6.0 * param_count
    observed_flops = observed_tokens_per_second * flops_per_token
    return observed_flops / theoretical_peak_flops_per_second


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_parallel_vs_serial_block() -> None:
    # PaLM uses PARALLEL formulation for 15% training speedup
    block = TransformerBlock()
    assert block.formulation == TransformerFormulation.PARALLEL
    assert block.use_biases is False   # no biases → more stable training at scale


def test_example_model_scale_hyperparams() -> None:
    # 540B has 118 layers and d_model=18432; d_ff = 4 * d_model
    assert PALM_540B.layers == 118
    assert PALM_540B.d_model == 18432
    d_ff = 4 * PALM_540B.d_model
    assert d_ff == 73728


def test_example_multi_query_attention() -> None:
    # multi-query attention: quality-neutral, large inference win
    block = TransformerBlock(attention=AttentionVariant.MULTI_QUERY)
    assert block.attention == AttentionVariant.MULTI_QUERY


def test_example_digit_tokenization() -> None:
    # "123.5" → ["1", "2", "3", ".", "5"] — 5 tokens
    vocab = SentencePieceVocab()
    assert vocab.digit_splitting is True
    # conceptual: each digit token is independent, enabling arithmetic


def test_example_pathways_efficiency() -> None:
    # 6144 chips, no pipeline parallelism, 46.2% MFU
    setup = PathwaysSetup()
    assert setup.chips == 6144
    assert setup.uses_pipeline_parallel is False
    assert setup.model_flops_util > 0.4


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: data contamination overlap analysis — empirical check, not architectural
# uncovered: full benchmark tables (hundreds of results) — empirical catalog
# uncovered: bias and toxicity measurement methodology — important but methodologically separate
# uncovered: memorization analysis vs. model scale — supplementary result
# uncovered: PaLM-Coder fine-tuning details — downstream use, not the scaling contribution
