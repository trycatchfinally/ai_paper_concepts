"""
Jiang et al. (2024) — "Mixtral of Experts"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np

# ── Architecture parameters (§2, Table 1) ─────────────────────────────────────

@dataclass(frozen=True)
class MixtralConfig:
    """Hyperparameters for Mixtral 8x7B as reported in Table 1."""
    dim:            int = 4096    # hidden dimension (d_model)
    n_layers:       int = 32      # transformer depth
    head_dim:       int = 128     # per-attention-head dimension
    hidden_dim:     int = 14336   # FFN intermediate dimension inside each expert
    n_heads:        int = 32      # query heads
    n_kv_heads:     int = 8       # key/value heads; enables grouped-query attention
    context_len:    int = 32768   # maximum sequence length (32k tokens)
    vocab_size:     int = 32000   # BPE vocabulary size
    num_experts:    int = 8       # n: total experts per MoE layer  (paper: "8 distinct groups")
    top_k_experts:  int = 2       # K: active experts per token per layer (paper: "selects two experts")

# ── Sparse Mixture-of-Experts layer (§2.1) ────────────────────────────────────

# Parameter counts follow directly from the config:
#   sparse parameter count  = n_layers * num_experts * expert_params  (≈47B)
#   active parameter count  = n_layers * top_k_experts * expert_params (≈13B)
# The gap gives ~3.6× inference compute savings vs. a dense 47B model.

def active_param_fraction(cfg: MixtralConfig) -> float:
    """Ratio of active to total parameters; equals K/n for uniform expert sizing."""
    return cfg.top_k_experts / cfg.num_experts  # §2.1: "fraction of the total set of parameters"

# ── Gating / routing (§2.1, Eq. 1–2) ─────────────────────────────────────────

class RouterOutput(NamedTuple):
    expert_indices: np.ndarray   # shape (K,)  — which K experts are selected
    expert_weights: np.ndarray   # shape (K,)  — softmax weights over selected logits

def top_k_gating(
    x: np.ndarray,               # token hidden state, shape (dim,)
    W_gate: np.ndarray,          # linear router weights, shape (num_experts, dim)
    K: int,                      # number of experts to select
) -> RouterOutput:
    """
    Sparse top-K gating from §2.1.

    G(x) = Softmax(TopK(x · W_gate^T))

    Logits not in the top-K are set to -inf before softmax, producing exactly K
    non-zero gate values.  This is the 'simple and performant' variant from [28]
    (Shazeer et al. 2017).
    """
    logits: np.ndarray = W_gate @ x                      # shape (num_experts,)
    top_k_idx = np.argsort(logits)[-K:][::-1]            # indices of top-K logits
    masked: np.ndarray = np.full_like(logits, -np.inf)
    masked[top_k_idx] = logits[top_k_idx]
    # softmax over masked logits; only K entries are finite, so only K are non-zero
    shifted = masked - np.max(masked[top_k_idx])          # numerical stability
    exp_vals = np.exp(shifted[top_k_idx])
    weights: np.ndarray = exp_vals / exp_vals.sum()
    return RouterOutput(expert_indices=top_k_idx, expert_weights=weights)

# ── Expert network (§2.1) ─────────────────────────────────────────────────────

# Each expert E_i is a standard SwiGLU FFN — the same sub-block used in Mistral 7B.
# "In Mixtral we use the same SwiGLU architecture as the expert function E_i(x)" (§2.1)

def swiglu(x: np.ndarray, W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray) -> np.ndarray:
    """
    SwiGLU activation:  E_i(x) = (SiLU(x·W_gate^T) ⊙ (x·W_up^T)) · W_down^T

    SiLU(z) = z * sigmoid(z)  — used throughout Mistral/Mixtral FFN blocks.
    """
    gate: np.ndarray = x @ W_gate.T
    up:   np.ndarray = x @ W_up.T
    silu_gate: np.ndarray = gate / (1.0 + np.exp(-gate))  # SiLU = z * σ(z)
    return (silu_gate * up) @ W_down.T  # type: ignore[no-any-return]

@dataclass
class Expert:
    """One FFN expert.  All 8 experts share the same shape; weights differ."""
    W_gate: np.ndarray  # shape (hidden_dim, dim)
    W_up:   np.ndarray  # shape (hidden_dim, dim)
    W_down: np.ndarray  # shape (dim, hidden_dim)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return swiglu(x, self.W_gate, self.W_up, self.W_down)

# ── MoE layer forward pass (§2.1, Eq. 1) ─────────────────────────────────────

@dataclass
class MoELayer:
    """
    One Mixture-of-Experts layer.

    y = Σ_{i ∈ TopK} G(x)_i · E_i(x)

    Applied independently per token; replaces the single FFN sub-block
    used in a standard transformer.
    """
    experts: list[Expert]         # length num_experts (8 for Mixtral 8x7B)
    W_router: np.ndarray          # linear router, shape (num_experts, dim)
    K: int = 2                    # top_k_experts; fixed at 2 for Mixtral

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x: token hidden state, shape (dim,)
        Returns weighted sum of K expert outputs; same shape.
        """
        routing = top_k_gating(x, self.W_router, self.K)
        out: np.ndarray = np.zeros_like(x)
        for weight, idx in zip(routing.expert_weights, routing.expert_indices):
            out += weight * self.experts[int(idx)](x)
        return out

# ── Active vs. sparse parameter counts (§2.1) ─────────────────────────────────

@dataclass(frozen=True)
class ParameterBudget:
    """
    Separation between 'sparse parameter count' (memory) and
    'active parameter count' (inference compute).  §2.1 emphasises this
    distinction: "motivates a distinction between the model's total parameter
    count … and the number of parameters used for processing an individual token".
    """
    total_params_B:  float   # sparse count in billions (≈47B for Mixtral 8x7B)
    active_params_B: float   # active count in billions (≈13B for Mixtral 8x7B)

    @property
    def compute_savings(self) -> float:
        """Factor by which active compute is lower than sparse count."""
        return self.total_params_B / self.active_params_B

MIXTRAL_BUDGET = ParameterBudget(total_params_B=47.0, active_params_B=13.0)
# compute_savings ≈ 3.6×; vs. Llama 2 70B (70B active) → ~5× lower active compute

# ── Expert parallelism (§2.1) ─────────────────────────────────────────────────

@dataclass(frozen=True)
class ExpertParallelismConfig:
    """
    Distribution strategy where each GPU hosts a subset of experts.
    Tokens are routed across GPUs during the MoE layer.
    Trade-off: communication overhead vs. memory/compute scaling.
    """
    num_gpus:    int   # GPUs across which experts are distributed
    num_experts: int   # total experts in the layer

    @property
    def experts_per_gpu(self) -> int:
        assert self.num_experts % self.num_gpus == 0
        return self.num_experts // self.num_gpus

    def load_balance_risk(self) -> str:
        """
        §2.1: "it is essential to distribute the workload evenly across the GPUs
        to prevent overloading individual GPUs or hitting computational bottlenecks."
        High temporal locality (§5) makes this non-trivial.
        """
        return "high" if self.experts_per_gpu == 1 else "moderate"

# ── Temporal locality in routing (§5) ─────────────────────────────────────────

@dataclass(frozen=True)
class LocalityObservation:
    """
    §5 finding: consecutive tokens are assigned the same expert far more often
    than chance.  Table 5 reports per-domain, per-layer statistics.

    Expected under uniform random assignment:
      first choice repeated:   1/n  = 12.5%  (n=8 experts)
      either choice repeated:  1 - C(6,2)/C(8,2)  ≈ 46%
    """
    layer:         int
    domain:        str
    first_choice_repeat_pct:  float   # observed; vs. 12.5% random baseline
    either_choice_repeat_pct: float   # observed; vs. ~46% random baseline

    def above_random(self) -> bool:
        return self.first_choice_repeat_pct > (1.0 / 8) * 100  # 12.5%

# Sample from Table 5 — layer 15 shows the highest locality
ARXIV_LAYER15 = LocalityObservation(
    layer=15, domain="ArXiv",
    first_choice_repeat_pct=27.9,   # vs. 12.5% random
    either_choice_repeat_pct=62.3,  # vs. 46% random
)

# ── Routing is syntax-sensitive, not domain-sensitive (§5) ────────────────────

@dataclass(frozen=True)
class RoutingAnalysisFinding:
    """
    §5: "we do not observe obvious patterns in the assignment of experts based
    on the topic."  Expert specialisation tracks syntactic structure
    (indentation tokens, keywords like 'self', 'Question') rather than
    semantic domain (biology, maths, philosophy).
    """
    syntactic_tokens: list[str]   # tokens consistently routed to the same expert
    domains_similar:  list[str]   # domains with nearly identical expert distributions

ROUTING_FINDING = RoutingAnalysisFinding(
    syntactic_tokens=["self", "Question", "\\n    "],   # indentation, common keywords
    domains_similar=["ArXiv", "PubMedAbstracts", "PhilPapers"],  # Fig. 7
)

# ── Instruction fine-tuning (§4) ──────────────────────────────────────────────

@dataclass(frozen=True)
class InstructPipeline:
    """
    Two-stage fine-tuning used to produce Mixtral 8x7B – Instruct.
    §4: "supervised fine-tuning (SFT) … followed by Direct Preference
    Optimization (DPO) [25] on a paired feedback dataset."
    """
    stage1: str = "supervised_fine_tuning"    # SFT on instruction dataset
    stage2: str = "direct_preference_optimization"  # DPO on paired feedback

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_top_k_gating_selects_k_experts() -> None:
    # Verifies that the router produces exactly K non-zero weights summing to 1.
    cfg = MixtralConfig()
    rng = np.random.default_rng(0)
    x = rng.standard_normal(cfg.dim)
    W_gate = rng.standard_normal((cfg.num_experts, cfg.dim)) * 0.02
    result = top_k_gating(x, W_gate, cfg.top_k_experts)
    assert result.expert_indices.shape == (cfg.top_k_experts,)
    assert result.expert_weights.shape == (cfg.top_k_experts,)
    assert abs(result.expert_weights.sum() - 1.0) < 1e-6
    # all selected indices are distinct
    assert len(set(result.expert_indices.tolist())) == cfg.top_k_experts

def test_example_active_param_fraction() -> None:
    # With 8 experts and K=2, exactly 25% of parameters are active per token.
    cfg = MixtralConfig()
    frac = active_param_fraction(cfg)
    assert abs(frac - 0.25) < 1e-9

def test_example_compute_savings_vs_dense() -> None:
    # Mixtral 8x7B uses ~5x fewer active params than Llama 2 70B.
    budget = MIXTRAL_BUDGET
    llama2_70b_active = 70.0
    ratio = llama2_70b_active / budget.active_params_B
    # paper claims "5x fewer active parameters" (§1, §3 Size and Efficiency)
    assert 4.5 < ratio < 5.5

def test_example_temporal_locality_above_random() -> None:
    # Layer 15 ArXiv repeated assignments (27.9%) exceed the 12.5% random baseline.
    assert ARXIV_LAYER15.above_random()
    # Either-choice repetition (62.3%) also exceeds ~46% random baseline.
    assert ARXIV_LAYER15.either_choice_repeat_pct > 46.0

def test_example_expert_parallelism_load_balance() -> None:
    # With 8 experts on 8 GPUs (1 expert/GPU) load-balance risk is flagged "high".
    ep = ExpertParallelismConfig(num_gpus=8, num_experts=8)
    assert ep.experts_per_gpu == 1
    assert ep.load_balance_risk() == "high"
    # With 2 experts/GPU the risk is only moderate.
    ep2 = ExpertParallelismConfig(num_gpus=4, num_experts=8)
    assert ep2.load_balance_risk() == "moderate"

def test_example_moe_layer_output_shape() -> None:
    # MoE layer output should have same shape as input token hidden state.
    cfg = MixtralConfig()
    dim, hidden = cfg.dim, cfg.hidden_dim
    rng = np.random.default_rng(42)
    scale = 0.01

    def make_expert() -> Expert:
        return Expert(
            W_gate=rng.standard_normal((hidden, dim)) * scale,
            W_up=rng.standard_normal((hidden, dim)) * scale,
            W_down=rng.standard_normal((dim, hidden)) * scale,
        )

    layer = MoELayer(
        experts=[make_expert() for _ in range(cfg.num_experts)],
        W_router=rng.standard_normal((cfg.num_experts, dim)) * scale,
        K=cfg.top_k_experts,
    )
    x = rng.standard_normal(dim)
    y = layer.forward(x)
    assert y.shape == (dim,)

def test_example_parameter_budget_savings() -> None:
    # compute_savings property reflects sparse / active ratio.
    assert abs(MIXTRAL_BUDGET.compute_savings - 47.0 / 13.0) < 1e-9

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Megablocks sparse matrix multiplication — CUDA kernel implementation detail; no insight gained from Python stub
# uncovered: GShard gating comparison — requires second-expert auxiliary loss formulation not detailed in paper
# uncovered: SkyPilot / vLLM deployment — infrastructure tooling outside paper's technical contribution
# uncovered: BBQ / BOLD bias benchmarking — evaluation datasets; methodology is standard classification/scoring, not an algorithmic contribution
# uncovered: passkey retrieval evaluation — synthetic task result summary; no novel algorithm to model
# uncovered: DPO training objective — referenced as [25] Rafailov et al.; out of scope for this paper's contributions
# uncovered: multilingual data upsampling — training data curation heuristic; no public formulation given in paper
