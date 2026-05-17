"""
Du et al. (2021) — "GLaM: Efficient Scaling of Language Models with Mixture-of-Experts"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

# ── §4 Model Architecture — GLaM (Generalist Language Model) ──────────────────

@dataclass
class GLaMConfig:
    """Hyperparameters for one GLaM variant (Table 4, §5.1)."""
    n_layers:    int    # paper: L — total Transformer blocks
    d_model:     int    # paper: M — token embedding dimension
    d_ff:        int    # paper: H — FFN hidden dimension
    n_heads:     int    # paper: n_heads — multi-head attention heads
    d_head:      int    # paper: d_head — per-head dimension
    n_experts:   int    # paper: E — experts per MoE layer (0 = dense)
    top_k:       int = 2  # §4: "subset size is two" — tokens routed to k experts
    vocab_size:  int = 256_000  # §5.2: SentencePiece vocabulary of 256K subwords
    seq_len:     int = 1024     # §5.2: maximum sequence length

    @property
    def is_sparse(self) -> bool:
        """MoE layers are interleaved every other layer (§4); pure dense has 0 experts."""
        return self.n_experts > 0

    @property
    def n_moe_layers(self) -> int:
        """Every other layer is replaced with an MoE layer (§4, Figure 2)."""
        return self.n_layers // 2 if self.is_sparse else 0

    @property
    def n_params_total(self) -> int:
        """Rough parameter count including all expert weights.

        Dense FFN params per layer  ≈ 2 * d_model * d_ff
        MoE layer has E independent FFNs instead of one.
        Attention params per layer  ≈ 4 * d_model * d_model
        """
        attn_params   = 4 * self.d_model * self.d_model * self.n_layers
        dense_layers  = self.n_layers - self.n_moe_layers
        ffn_dense     = 2 * self.d_model * self.d_ff * dense_layers
        ffn_moe       = 2 * self.d_model * self.d_ff * self.n_experts * self.n_moe_layers
        embed         = self.vocab_size * self.d_model
        return attn_params + ffn_dense + ffn_moe + embed

    @property
    def n_params_active(self) -> int:
        """Activated parameters per token — determines actual FLOPs per step.

        Each token passes through attention + dense FFN layers in full, but in
        MoE layers only top_k out of E experts run (§4: 'sparsely activated').
        """
        attn_params    = 4 * self.d_model * self.d_model * self.n_layers
        dense_layers   = self.n_layers - self.n_moe_layers
        ffn_dense      = 2 * self.d_model * self.d_ff * dense_layers
        ffn_moe_active = 2 * self.d_model * self.d_ff * self.top_k * self.n_moe_layers
        embed          = self.d_model  # embedding lookup (one row)
        return attn_params + ffn_dense + ffn_moe_active + embed


# Known GLaM variants from Table 4
GLAM_64B_64E = GLaMConfig(
    n_layers=64, d_model=8192, d_ff=32_768, n_heads=128,
    d_head=128, n_experts=64,
)
# paper: 64B/64E — 1.2T total parameters, ~96.6B activated per token
GLAM_137B_DENSE = GLaMConfig(
    n_layers=64, d_model=8192, d_ff=65_536, n_heads=128,
    d_head=128, n_experts=0,
)
# dense comparison model trained on same data (§5.1, Table 4)

# ── §4 Gating — Top-K Sparse Routing ─────────────────────────────────────────

class GatingOutput(NamedTuple):
    expert_indices: npt.NDArray[np.intp]   # shape (seq_len, top_k) — chosen expert IDs
    expert_weights: npt.NDArray[np.float32]  # shape (seq_len, top_k) — softmax weights

def topk_gating(
    hidden: npt.NDArray[np.float32],   # (seq_len, d_model) — token representations
    gate_weights: npt.NDArray[np.float32],  # (d_model, n_experts) — learned gating matrix
    top_k: int = 2,
) -> GatingOutput:
    """Learned gating function that selects top-k experts per token (§4).

    Paper: "A gating function then uses a softmax activation function to model
    a probability distribution over these experts." The top-k subset for a given
    token provides O(E^2) combinations of FFN pairs rather than one dense FFN.
    """
    logits = hidden @ gate_weights                     # (seq_len, n_experts)
    probs  = np.exp(logits - logits.max(-1, keepdims=True))  # numerically stable softmax
    probs /= probs.sum(-1, keepdims=True)              # softmax over experts

    # argsort descending → take first top_k columns
    sorted_idx = np.argsort(-probs, axis=-1)           # (seq_len, n_experts)
    indices    = sorted_idx[:, :top_k].astype(np.intp) # (seq_len, top_k)
    weights    = np.take_along_axis(probs, indices, axis=1).astype(np.float32)
    # renormalize selected weights so they sum to 1 per token
    weights   /= weights.sum(-1, keepdims=True)
    return GatingOutput(expert_indices=indices, expert_weights=weights)

# ── §4 MoE Layer — Sparse Expert Dispatch ────────────────────────────────────

@dataclass
class ExpertFFN:
    """One feed-forward expert network (§4); structurally identical to a dense FFN."""
    W1: npt.NDArray[np.float32]   # (d_model, d_ff)  — up-projection
    W2: npt.NDArray[np.float32]   # (d_ff,   d_model) — down-projection

    def __call__(self, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Standard FFN: x -> GELU(x W1) W2  (simplified; actual uses GLU variant)."""
        h = np.maximum(0.0, x @ self.W1)  # approximate GELU with ReLU for illustration
        return h @ self.W2  # type: ignore[no-any-return]

def moe_forward(
    hidden: npt.NDArray[np.float32],          # (seq_len, d_model)
    experts: list[ExpertFFN],
    gate_weights: npt.NDArray[np.float32],    # (d_model, n_experts)
    top_k: int = 2,
) -> npt.NDArray[np.float32]:
    """Dispatch tokens to their top-k experts and combine weighted outputs (§4).

    Paper: "The final learned representation of a token will be the weighted
    combination of the outputs from the selected experts."
    """
    routing = topk_gating(hidden, gate_weights, top_k)
    output  = np.zeros_like(hidden)
    seq_len = hidden.shape[0]
    for t in range(seq_len):
        for rank in range(top_k):
            e_idx = int(routing.expert_indices[t, rank])
            w     = float(routing.expert_weights[t, rank])
            output[t] += w * experts[e_idx](hidden[t : t + 1])[0]
    return output

# ── §4 Gated Linear Unit Variant ─────────────────────────────────────────────

def glu_ffn(
    x: npt.NDArray[np.float32],   # (seq_len, d_model)
    W_gate: npt.NDArray[np.float32],  # (d_model, d_ff)
    W_up:   npt.NDArray[np.float32],  # (d_model, d_ff)
    W_down: npt.NDArray[np.float32],  # (d_ff,   d_model)
) -> npt.NDArray[np.float32]:
    """Gated Linear Unit (GLU) used in non-MoE dense layers (§4).

    Paper replaces "the first linear projection and the activation function
    with the Gated Linear Unit (Dauphin et al., 2017; Shazeer, 2020),
    which computes the component-wise product of two linear transformations
    of the input, followed by a GELU activation."

    GLU(x) = (x W_gate * GELU(x W_up)) W_down
    """
    gate  = x @ W_gate                     # linear gate branch
    up    = x @ W_up                        # linear up-projection branch
    gelu  = up * (1 + np.tanh(math.sqrt(2 / math.pi) * (up + 0.044715 * up ** 3))) / 2
    return (gate * gelu) @ W_down           # type: ignore[no-any-return]

# ── §5.2 Auxiliary Load-Balancing Loss ────────────────────────────────────────

def auxiliary_load_balance_loss(
    gate_probs: npt.NDArray[np.float32],  # (seq_len, n_experts) full softmax distribution
    n_experts: int,
    coeff: float = 0.01,                  # §5.2: "0.01 coefficient" from GShard recipe
) -> float:
    """Auxiliary loss term encouraging even token distribution across experts (§5.2).

    Paper: "we add the MoE auxiliary loss as described in GShard (Lepikhin et al., 2021)
    with a 0.01 coefficient to encourage expert load balancing."

    Loss = coeff * n_experts * sum_e( f_e * P_e )
    where:
      f_e = fraction of tokens routed to expert e (hard routing counts)
      P_e = mean gate probability for expert e (soft routing signal)
    """
    seq_len = gate_probs.shape[0]
    # f_e: fraction of tokens dispatched to expert e (argmax routing)
    expert_assignments = gate_probs.argmax(axis=-1)  # (seq_len,)
    f = np.bincount(expert_assignments, minlength=n_experts).astype(np.float32) / seq_len
    # P_e: mean softmax probability assigned to expert e
    P = gate_probs.mean(axis=0)                      # (n_experts,)
    return float(coeff * n_experts * float(np.dot(f, P)))

# ── §3 Data Quality Filtering — Pareto Sampling ──────────────────────────────

def pareto_sample_quality(
    scores: npt.NDArray[np.float32],  # classifier score in [0, 1] for each web page
    alpha: float = 1.0,               # Pareto shape; lower alpha = more permissive
    rng: np.random.Generator | None = None,
) -> npt.NDArray[np.bool_]:
    """Probabilistic inclusion of web pages by quality score (§3).

    Paper: "We use this classifier to estimate the content quality of a webpage.
    We then apply this classifier by using a Pareto distribution to sample webpages
    according to their score. This allows some lower-quality webpages to be included
    to prevent systematic biases in the classifier."

    Higher-scoring pages have a higher probability of inclusion; the Pareto tail
    ensures lower-quality pages still have a non-zero chance.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    # inclusion probability proportional to score raised to alpha
    inclusion_prob = scores ** alpha
    draws = rng.uniform(0.0, 1.0, size=scores.shape).astype(np.float32)
    return draws < inclusion_prob

# ── §6.4 Compute Efficiency — FLOP Comparison with GPT-3 ─────────────────────

@dataclass
class EfficiencyReport:
    """Energy and FLOP summary (Table 1, §6.4)."""
    model_name:       str
    total_params_b:   float     # total trainable parameters in billions
    active_params_b:  float     # activated parameters per token in billions
    flops_per_token_g: float    # giga-FLOPs per token (inference)
    train_energy_mwh:  float    # megawatt-hours consumed during training

    @property
    def sparsity_ratio(self) -> float:
        """Fraction of parameters activated per token; 1.0 = fully dense."""
        return self.active_params_b / self.total_params_b

GPT3_REPORT = EfficiencyReport(
    model_name="GPT-3",
    total_params_b=175.0, active_params_b=175.0,
    flops_per_token_g=350.0, train_energy_mwh=1287.0,
)
GLAM_64B64E_REPORT = EfficiencyReport(
    model_name="GLaM(64B/64E)",
    total_params_b=1200.0, active_params_b=96.6,
    flops_per_token_g=180.0, train_energy_mwh=456.0,
    # §6.4: ~1/3 GPT-3 training energy; ~1/2 GPT-3 inference FLOPs
)

def flop_savings(dense: EfficiencyReport, sparse: EfficiencyReport) -> dict[str, float]:
    """Percentage reductions in inference FLOPs and training energy (Table 1)."""
    return {
        "flop_reduction_pct":   100 * (1 - sparse.flops_per_token_g / dense.flops_per_token_g),
        "energy_reduction_pct": 100 * (1 - sparse.train_energy_mwh  / dense.train_energy_mwh),
    }

# ── §6.3 Scaling: MoE vs. Dense at Matched FLOPs ─────────────────────────────

def moe_expert_combinations(n_experts: int, top_k: int) -> int:
    """Number of distinct expert-pair combinations available to each token (§4).

    Paper: "For an MoE layer with E experts, this essentially provides a collection
    of O(E^2) different combinations of feed-forward networks instead of one
    in the classic Transformer architecture."
    """
    # top_k=2 gives C(E, 2) ordered combinations
    return math.comb(n_experts, top_k)

# ── §5.2 Training Stability Tricks ────────────────────────────────────────────

def should_skip_update(
    grad_norm: float,
    inf_detected: bool,
    nan_detected: bool,
) -> bool:
    """Skip gradient update step when NaN/Inf are present (§5.2).

    Paper: "We skip weight updates for a batch if there are any NaNs or Infs
    in the gradients." Note: NaN/Inf may still arise during apply-step even
    when the gradient itself is clean, requiring a checkpoint restart.
    """
    return inf_detected or nan_detected or not math.isfinite(grad_norm)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sparse_vs_dense_param_counts() -> None:
    # GLaM 64B/64E activates only ~8% of its 1.2T parameters per token
    active = GLAM_64B64E_REPORT.active_params_b
    total  = GLAM_64B64E_REPORT.total_params_b
    assert active / total < 0.10   # <10% activation ratio (§4: "8% of 1.2T")
    # Dense GPT-3 activates 100% of its parameters
    assert GPT3_REPORT.sparsity_ratio == 1.0

def test_example_flop_savings() -> None:
    # GLaM reduces inference FLOPs by ~48% and training energy by ~64% vs GPT-3 (Table 1)
    savings = flop_savings(GPT3_REPORT, GLAM_64B64E_REPORT)
    assert savings["flop_reduction_pct"] > 40.0
    assert savings["energy_reduction_pct"] > 60.0

def test_example_topk_gating_shapes() -> None:
    # gating selects exactly top_k=2 experts per token and weights sum to 1
    rng     = np.random.default_rng(42)
    seq_len = 8
    d_model = 16
    n_experts = 4
    hidden      = rng.standard_normal((seq_len, d_model)).astype(np.float32)
    gate_w      = rng.standard_normal((d_model, n_experts)).astype(np.float32)
    result      = topk_gating(hidden, gate_w, top_k=2)
    assert result.expert_indices.shape == (seq_len, 2)
    assert result.expert_weights.shape == (seq_len, 2)
    # weights renormalized to sum to 1 per token
    row_sums = result.expert_weights.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-5)

def test_example_auxiliary_loss_range() -> None:
    # auxiliary load-balancing loss should be small (well-balanced) or large (unbalanced)
    rng = np.random.default_rng(0)
    n_experts = 8
    seq_len   = 64
    # perfectly uniform gate probs → loss approaches coeff * 1/E (near zero)
    uniform = np.full((seq_len, n_experts), 1.0 / n_experts, dtype=np.float32)
    loss_balanced = auxiliary_load_balance_loss(uniform, n_experts)
    # all tokens to expert 0 → heavily imbalanced → larger loss
    skewed = np.zeros((seq_len, n_experts), dtype=np.float32)
    skewed[:, 0] = 1.0
    loss_skewed = auxiliary_load_balance_loss(skewed, n_experts)
    assert loss_balanced < loss_skewed

def test_example_pareto_quality_filter() -> None:
    # high-quality pages are almost always included; low-quality pages occasionally are
    scores = np.array([0.9, 0.5, 0.1, 0.0], dtype=np.float32)
    rng    = np.random.default_rng(7)
    n_trials = 1000
    include_counts = np.zeros(len(scores), dtype=np.int32)
    for _ in range(n_trials):
        mask = pareto_sample_quality(scores, rng=rng)
        include_counts += mask.astype(np.int32)
    rates = include_counts / n_trials
    # high-score pages included more often than low-score pages
    assert rates[0] > rates[1] > rates[2]

def test_example_expert_combinations() -> None:
    # 64 experts and top_k=2 → 2016 distinct FFN pair combinations per token (§4)
    combos = moe_expert_combinations(n_experts=64, top_k=2)
    assert combos == 2016   # C(64, 2) = 2016

def test_example_moe_config_properties() -> None:
    # GLaM 64B/64E: 64 layers, 32 of which are MoE layers
    cfg = GLAM_64B_64E
    assert cfg.is_sparse
    assert cfg.n_moe_layers == 32   # every other layer
    # active params << total params
    assert cfg.n_params_active < cfg.n_params_total

def test_example_training_stability_skip() -> None:
    # NaN/Inf in gradients → skip the update step
    assert should_skip_update(grad_norm=float("nan"), inf_detected=False, nan_detected=True)
    assert should_skip_update(grad_norm=1e10,         inf_detected=True,  nan_detected=False)
    assert not should_skip_update(grad_norm=1.0,      inf_detected=False, nan_detected=False)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: 2D weight sharding (GSPMD, §C appendix) — distributed systems detail; no insight from pure Python model
# uncovered: relative positional bias (Transformer-XL, §4) — standard implementation; not the paper's contribution
# uncovered: Adafactor optimizer with factored second-moment (§5.2) — optimizer implementation detail; not the MoE contribution
# uncovered: SentencePiece tokenization (§5.2) — uses external library; not a GLaM contribution
# uncovered: few-shot evaluation harness (§5.3) — benchmark scaffolding; log-likelihood ranking is straightforward
# uncovered: co-occurrence and WinoGender bias analysis (§7) — statistical post-hoc evaluation; not an architectural concept
# uncovered: toxicity degeneration measurement via Perspective API (§7.3) — requires live API; not modelable in numpy
# uncovered: data contamination overlap analysis (§D appendix) — N-gram string matching; not the paper's contribution
