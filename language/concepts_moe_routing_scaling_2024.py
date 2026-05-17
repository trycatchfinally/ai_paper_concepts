"""
Cai et al. (2024) — "A Survey on Mixture of Experts in Large Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

import numpy as np

# ── §2 Background: MoE Layer ──────────────────────────────────────────────────

# paper: "expert networks" {f_1, ..., f_N} — each is a linear-ReLU-linear FFN
# parameterized by W_i; all experts share identical architecture
@dataclass
class ExpertFFN:
    hidden_dim: int                    # d_expert in Table 2
    intermediate_dim: int              # d_ffn (may be < full FFN for fine-grained experts, §4.2.2)
    expert_idx: int

# paper: "gating network" G, parameterized by Θ; typically linear + softmax (§2)
@dataclass
class GatingNetwork:
    n_experts: int                     # N; commonly ≤ 64 in recent models (§4.2.2)
    top_k: int                         # k; k=1 (Switch) or k=2 (GShard, Mixtral) most common

# ── §2.1 Dense vs. §2.2 Sparse MoE ──────────────────────────────────────────

class ActivationMode(Enum):
    DENSE  = auto()   # activates all N experts; output = weighted sum of all f_i(x)
    SPARSE = auto()   # activates only top-k experts; others zeroed by TopK(·, k) → -∞ → softmax≈0

# paper: dense MoE output (Eq. 1): y = Σ_i softmax(g(x;Θ))_i · f_i(x; W_i)
def dense_moe_output(
    gate_logits: np.ndarray,   # shape (N,)  — g(x; Θ)
    expert_outputs: np.ndarray # shape (N, d) — f_i(x; W_i) stacked
) -> np.ndarray:
    weights = np.exp(gate_logits) / np.exp(gate_logits).sum()  # softmax over all N
    return (weights[:, None] * expert_outputs).sum(axis=0)     # type: ignore[no-any-return]

# paper: sparse MoE (Eq. 3–5): TopK retains top-k logits, sets rest to -∞;
# optional noise R_noise for exploration during training (§2.2)
def sparse_moe_output(
    gate_logits: np.ndarray,    # shape (N,)
    expert_outputs: np.ndarray, # shape (N, d)
    top_k: int,
    noise_std: float = 0.0,     # paper: R_noise ~ Normal(0, 1/N²) * softplus(W_noise · x)
) -> np.ndarray:
    if noise_std > 0.0:
        gate_logits = gate_logits + np.random.normal(0, noise_std, gate_logits.shape)
    # TopK(·, k): mask all-but-top-k to -inf before softmax
    topk_mask = np.full_like(gate_logits, -np.inf)
    topk_idx  = np.argpartition(gate_logits, -top_k)[-top_k:]
    topk_mask[topk_idx] = gate_logits[topk_idx]
    weights = np.exp(topk_mask) / np.exp(topk_mask[np.isfinite(topk_mask)]).sum()
    weights = np.where(np.isfinite(topk_mask), weights, 0.0)
    return (weights[:, None] * expert_outputs).sum(axis=0)  # type: ignore[no-any-return]

# ── §2.2 Load Balancing Loss ──────────────────────────────────────────────────

# paper: auxiliary loss L_aux (GShard / Switch formulation, Eq. 6–8)
# D_i = fraction of tokens dispatched to expert i (hard dispatch)
# P_i = fraction of gating probability assigned to expert i (differentiable)
# L_aux = N · Σ_i D_i · P_i   (minimized when each expert gets equal share = 1/N)
def load_balancing_loss(
    dispatch_fractions: np.ndarray,   # D_i shape (N,) — non-differentiable token counts
    gate_prob_fractions: np.ndarray,  # P_i shape (N,) — differentiable softmax means
) -> float:
    n = len(dispatch_fractions)
    return float(n * np.dot(dispatch_fractions, gate_prob_fractions))
    # optimal value = 1.0 when D_i = P_i = 1/N for all i

# paper: z-loss L_z (ST-MoE, §4.1.1) — penalizes large logits entering gate,
# reduces roundoff errors in softmax, improves training stability at scale
def z_loss(gate_logits: np.ndarray) -> float:
    # L_z = (1/B) Σ_x (log Σ_i exp(g_i(x)))²   per paper; here simplified for a single input
    return float(np.log(np.exp(gate_logits).sum()) ** 2)

# ── §3 Taxonomy ───────────────────────────────────────────────────────────────

# paper: three-way taxonomy introduced by this survey (§3, Fig. 3)
class MoETaxonomyDimension(Enum):
    ALGORITHM   = auto()   # gating function, expert design, MoPE, training/inference schemes
    SYSTEM      = auto()   # computation, communication, storage for distributed MoE
    APPLICATION = auto()   # NLP, CV, recommender systems, multimodal

# ── §4.1 Gating Function Taxonomy ─────────────────────────────────────────────

class GatingType(Enum):
    TOKEN_CHOICE = auto()  # each token picks top-k experts (most common; §4.1.1)
    EXPERT_CHOICE = auto() # each expert picks top-k tokens; no aux loss needed (§4.1.1)
    SOFT_TOKEN_MERGE  = auto() # Soft MoE: weighted avg of tokens per expert slot (§4.1.3)
    SOFT_EXPERT_MERGE = auto() # SMEAR: merge expert *parameters*, single forward pass (§4.1.3)
    NON_TRAINABLE = auto()     # hash / random / domain-based; no gate parameters (§4.1.1)

# paper: expert-choice gating (Zhou et al. §4.1.1) — inverts standard token→expert direction;
# each expert selects top-s tokens from the batch; guarantees load balance without aux loss
# but may leave some tokens unprocessed or processed by multiple experts
def expert_choice_routing(
    gate_scores: np.ndarray,  # shape (N_experts, T_tokens) — affinity matrix
    tokens_per_expert: int,   # s; typically s = T * k / N
) -> np.ndarray:              # returns shape (N_experts, tokens_per_expert) — token indices per expert
    return np.argsort(-gate_scores, axis=1)[:, :tokens_per_expert]  # top-s tokens per expert

# paper: Balanced Assignment of Sparse Experts (BASE layer, Lewis et al. §4.1.1)
# casts token→expert allocation as a linear assignment problem to maximize affinity
# under equal-count constraint; relaxed via optimal transport in S-BASE (Clark et al.)
@dataclass
class BASELayerSpec:
    n_experts: int
    n_tokens: int
    tokens_per_expert: int   # = n_tokens / n_experts for perfect balance

# ── §4.2.2 Hyperparameter Configurations (Table 2 representative entries) ─────

class MoEConfig(NamedTuple):
    model_name: str
    n_total_experts: int       # per MoE layer
    n_active_experts: int      # k (activated per token)
    d_model: int               # hidden size
    d_expert: int              # intermediate size of each expert FFN
    n_layers: int
    moe_placement_freq: str    # e.g. "1/2", "1", "1/4"
    n_shared_experts: int      # fixed experts always activated (§4.2.4)

CONFIGS = [
    MoEConfig("Switch-T-395B",   64,   1, 4096, 10240, 24, "1/2",  0),  # top-1 gating; §4.1.1
    MoEConfig("Mixtral-8x7B",     8,   2, 4096, 14336, 32, "1",    0),  # every layer MoE
    MoEConfig("DeepSeekMoE-16B", 66,   8, 2048,  1408, 28, "1",    2),  # fine-grained + shared
    MoEConfig("DeepSeek-V3",    257,   9, 7168,  2048, 61, "1",    1),  # 256 routed + 1 shared
    MoEConfig("Qwen1.5-MoE",     64,   8, 2048,  1408, 24, "1",    4),  # fine-grained experts
    MoEConfig("GLaM-1.2T",       64,   2, 8192, 32768, 64, "1/2",  0),  # 64 experts standard
]

# paper: fine-grained expert segmentation (DeepSeekMoE §4.2.2): subdivide d_ffn by factor m,
# multiply expert count by m, activate m× more experts; decomposes knowledge more precisely
def fine_grained_expert_params(
    d_model: int,
    d_ffn: int,         # original dense FFN intermediate dim
    m: int,             # segmentation factor; DeepSeekMoE uses m=8 (145B variant)
) -> tuple[int, int]:   # (n_experts_factor, new_d_expert)
    new_d_expert = d_ffn // m   # each expert is 1/m the original width
    # total params kept constant: N * d_expert = m * (d_ffn / m) = d_ffn  ✓
    return m, new_d_expert

# ── §4.2.4 Shared Expert (ResidualMoE / DeepSpeedMoE / DeepSeekMoE) ─────────

# paper: shared expert = fixed expert always activated for every token,
# gating-selected experts act as "error-correcting" add-ons (§4.2.4, Fig. 5b)
@dataclass
class SharedExpertLayer:
    n_shared: int    # DeepSeekMoE-16B: 2 shared; DeepSeek-V3: 1 shared
    n_routed: int    # dynamically selected via gating
    top_k: int       # of the n_routed experts

# ── §4.3 Mixture of Parameter-Efficient Experts (MoPE) ───────────────────────

# paper: MoPE combines MoE gating with PEFT experts (LoRA, Adapter, (IA)³);
# enables multi-task fine-tuning without full parameter updates (§4.3, Fig. 6)
class MoPEPlacement(Enum):
    FFN           = auto()  # LoRAMoE, MixLoRA — experts replace/augment FFN (§4.3.1)
    ATTENTION     = auto()  # MoELoRA, SiRA — experts on Q/K/V/O projections (§4.3.2)
    TRANSFORMER_BLOCK = auto()  # MoV, MoLORA — separate gating for attn and FFN (§4.3.3)
    EVERY_LAYER   = auto()  # MoLE — entire Transformer layer as one entity (§4.3.4)

@dataclass
class LoRAExpert:
    rank: int             # r in LoRA; much smaller than full d_model
    target_module: str    # e.g. "query", "value", "ffn_up"
    expert_idx: int

# paper: LoRAMoE separates experts into task-group and knowledge-group with
# localized balancing constraint loss to prevent catastrophic forgetting (§4.3.1)
@dataclass
class LoRAMoEConfig:
    n_task_experts: int       # experts for downstream task diversity
    n_knowledge_experts: int  # experts for world-knowledge alignment
    lora_rank: int

# ── §4.4 Training & Inference Schemes ────────────────────────────────────────

class TrainingInferenceScheme(Enum):
    SCRATCH        = auto()  # train sparse MoE from random init (original approach)
    DENSE_TO_SPARSE = auto() # start dense, transition to sparse (sparse upcycling, EvoMoE)
    SPARSE_TO_DENSE = auto() # distill sparse → dense student for efficient inference
    EXPERT_MERGING  = auto() # merge independently trained expert LMs → MoE (BTX, FoE)

# paper: sparse upcycling (Komatsuzaki et al. §4.4.1) — initialize MoE from pretrained dense
# checkpoint; all FFNs copied identically to each expert slot; gating weights random-init
@dataclass
class SparseUpcyclingSpec:
    source_checkpoint: str        # pretrained dense model
    n_experts_per_layer: int      # new experts initialized as copies of source FFN
    copy_optimizer_states: bool   # optional; retains momentum / Adam state
    normalize_gate_scores: bool   # mitigates initial performance regression for vision (§4.4.1)

# paper: Branch-Train-MiX (BTX §4.4.3) — train expert LLMs independently on disjoint domains,
# then fuse FFNs into a single MoE layer; attention layers merged by weight averaging
@dataclass
class BTXMergeSpec:
    n_expert_lms: int          # independently trained domain experts
    ffn_merge_strategy: str    # "concatenate_as_moe_experts"
    attn_merge_strategy: str   # "weight_average"

# ── §4.4.1 Dense-to-Sparse: DTS-Gate (EvoMoE) ────────────────────────────────

# paper: Dense-to-Sparse Gate starts at dense (all experts) and progressively
# constricts routing to fewer active experts as training progresses (§4.4.1)
@dataclass
class DTSGateSchedule:
    init_active_fraction: float  # 1.0 = dense (all experts active at start)
    final_active_fraction: float # target sparsity = k/N at end of training
    n_warmup_steps: int

def dts_gate_active_fraction(step: int, schedule: DTSGateSchedule) -> float:
    # linear interpolation from dense → sparse over warmup
    if step >= schedule.n_warmup_steps:
        return schedule.final_active_fraction
    t = step / schedule.n_warmup_steps
    return schedule.init_active_fraction * (1 - t) + schedule.final_active_fraction * t

# ── §5 System Design ─────────────────────────────────────────────────────────

# paper: expert parallelism (§5, Fig. 8a) — each expert on distinct device;
# forward pass flow: gate_routing → input_encode → All-to-All dispatch →
# expert_compute → All-to-All combine → output_decode
class ExpertParallelismStep(Enum):
    GATE_ROUTING    = auto()  # determine token→expert assignment
    INPUT_ENCODE    = auto()  # aggregate tokens for same expert into contiguous memory
    ALL_TO_ALL_DISPATCH = auto()  # send tokens to expert's device
    EXPERT_COMPUTE  = auto()  # FFN computation on each device
    ALL_TO_ALL_COMBINE = auto()  # gather outputs back
    OUTPUT_DECODE   = auto()  # restore original token order

# paper: communication overhead: 4× All-to-All per MoE layer (fwd + bwd, dispatch + combine)
# is often the primary bottleneck in distributed training (§5.2)
@dataclass
class CommunicationProfile:
    all_to_all_count_per_layer: int  # = 4 (2 fwd × 2 for dispatch+combine)
    intra_node_bandwidth: str        # high: NVLink / PCIe
    inter_node_bandwidth: str        # low: Ethernet / InfiniBand
    # mitigation strategies:
    hierarchical_all_to_all: bool    # DeepSpeed-MoE, HetuMoE: maximize intra-node use
    topology_aware_routing: bool     # FasterMoE, TA-MoE: route tokens to nearby experts
    compute_comm_overlap: bool       # Tutel, Lancet, ScMoE: pipeline expert compute with comm

# paper: storage challenge (§5.3) — inactive expert parameters offloaded to CPU/SSD;
# SE-MoE, Pre-gated MoE, EdgeMoE prefetch active expert weights to GPU HBM
@dataclass
class ExpertOffloadSpec:
    gpu_resident: str   # "non-expert layers + active expert params"
    cpu_resident: str   # "inactive expert params"
    prefetch_strategy: str  # predict next-layer expert selection to hide transfer latency

# ── §6 Applications ───────────────────────────────────────────────────────────

# paper: MMOE (Ma et al. §6, RecSys) — multi-gate MoE for multi-task recommendation;
# one gating network per task, shared expert submodels across tasks
@dataclass
class MMOESpec:
    n_shared_experts: int    # shared submodels consulted by all tasks
    n_tasks: int             # one gating network per task
    task_names: list[str]    # e.g. ["click_rate", "watch_time"]

# paper: Mixture-of-Depths (MoD §4.5) — binary gate decides whether to *skip* a layer
# entirely per token; allocates FLOPs to positions dynamically, not just expert subsets
@dataclass
class MixtureOfDepthsConfig:
    n_layers: int
    compute_fraction: float  # fraction of tokens processed at each layer (e.g. 0.5)
    # contrast with standard MoE: MoD routes over *layers*, MoE routes over *experts*

# ── §4.1.3 Soft MoE: Token Merging vs. Expert Merging ────────────────────────

# paper: Soft MoE (Puigcerver et al.) — compute weighted avg of all T tokens per expert slot,
# feed each aggregate to its expert; fully differentiable, avoids discrete routing (§4.1.3)
def soft_moe_slot_inputs(
    tokens: np.ndarray,        # shape (T, d) — all input tokens
    slot_weights: np.ndarray,  # shape (N_slots, T) — dispatch weights; rows sum to 1
) -> np.ndarray:               # shape (N_slots, d) — one merged input per expert slot
    return slot_weights @ tokens  # type: ignore[no-any-return]

# paper: SMEAR (Muqeeth et al. §4.1.3) — merge expert *parameters* by weighted average
# based on input; single merged expert processes token; avoids non-differentiable routing
def smear_merged_expert_weights(
    expert_weight_matrices: list[np.ndarray],  # list of N weight matrices, each shape (d_in, d_out)
    merge_weights: np.ndarray,                 # shape (N,) — router output, sums to 1
) -> np.ndarray:                               # shape (d_in, d_out) — merged expert weights
    stacked = np.stack(expert_weight_matrices, axis=0)  # (N, d_in, d_out)
    return np.einsum("n,nij->ij", merge_weights, stacked)  # type: ignore[no-any-return]

# ── §7 Challenges ─────────────────────────────────────────────────────────────

class OpenChallenge(NamedTuple):
    name: str
    description: str

OPEN_CHALLENGES = [
    OpenChallenge(
        "load_balancing",
        "Discrete topk assignment causes uneven expert utilization; aux losses improve but "
        "cause instability at scale (ST-MoE §4.1.1); expert-choice inverts the problem"
    ),
    OpenChallenge(
        "communication_overhead",
        "4× All-to-All per MoE layer dominates distributed training time; "
        "hierarchical + topology-aware strategies partially mitigate (§5.2)"
    ),
    OpenChallenge(
        "expert_specialization",
        "Shared experts capture common knowledge; routed experts should specialize; "
        "OpenMoE finds 'context-independent specialization' and 'early routing learning' (§4.2.2)"
    ),
    OpenChallenge(
        "generalization_under_domain_shift",
        "Sparse MoE overfits specific routing patterns; degrades on OOD data and "
        "fine-tuning on diverse task distributions (§7)"
    ),
    OpenChallenge(
        "hardware_sparse_inefficiency",
        "Sparse irregular operations (scatter/gather) underutilize GPU tensor cores; "
        "MegaBlocks (block-sparse), ScatterMoE (ParallelLinear) address this (§5.1)"
    ),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sparse_vs_dense_gating() -> None:
    # illustrates the core sparse/dense output difference: sparse zeroes non-topk weights
    rng = np.random.default_rng(0)
    n_experts, d = 8, 16
    gate_logits    = rng.standard_normal(n_experts)
    expert_outputs = rng.standard_normal((n_experts, d))

    dense_out  = dense_moe_output(gate_logits, expert_outputs)
    sparse_out = sparse_moe_output(gate_logits, expert_outputs, top_k=2)

    assert dense_out.shape == (d,)
    assert sparse_out.shape == (d,)
    # sparse output differs from dense because non-top-2 experts are suppressed
    assert not np.allclose(dense_out, sparse_out)

def test_example_load_balance_loss_at_optimum() -> None:
    # verifies L_aux = 1.0 when all experts receive equal tokens and equal gate probability
    n = 8
    D = np.full(n, 1.0 / n)  # perfect dispatch balance
    P = np.full(n, 1.0 / n)  # perfect gate-prob balance
    loss = load_balancing_loss(D, P)
    assert abs(loss - 1.0) < 1e-9  # optimal value per §2.2 analysis

def test_example_load_balance_loss_imbalanced() -> None:
    # verifies L_aux > 1.0 when one expert captures all tokens *and* all gate probability
    # D concentrated, P concentrated → loss = n * (1 * 1) = n >> 1.0
    n = 8
    D = np.zeros(n); D[0] = 1.0  # all tokens go to expert 0
    P = np.zeros(n); P[0] = 1.0  # all gate probability on expert 0
    loss = load_balancing_loss(D, P)
    assert loss > 1.0  # = n = 8; much worse than the uniform optimum of 1.0

def test_example_fine_grained_expert_segmentation() -> None:
    # demonstrates DeepSeekMoE parameter-preserving segmentation (§4.2.2)
    d_model, d_ffn, m = 2048, 10944, 8
    expert_count_factor, new_d_expert = fine_grained_expert_params(d_model, d_ffn, m)
    assert expert_count_factor == 8                # 8× more experts
    assert new_d_expert == d_ffn // 8             # each expert is 1/8 width
    # total params preserved: N_orig * d_ffn = N_new * new_d_expert
    # (assuming counts are scaled proportionally)

def test_example_dts_gate_schedule() -> None:
    # Dense-to-Sparse gate: starts fully dense, converges to target sparsity (§4.4.1)
    schedule = DTSGateSchedule(
        init_active_fraction=1.0,
        final_active_fraction=0.25,  # top-2 of 8 experts
        n_warmup_steps=1000,
    )
    assert abs(dts_gate_active_fraction(0, schedule) - 1.0) < 1e-9    # dense at step 0
    assert abs(dts_gate_active_fraction(1000, schedule) - 0.25) < 1e-9  # sparse at end
    mid = dts_gate_active_fraction(500, schedule)
    assert 0.25 < mid < 1.0  # linear interpolation in between

def test_example_expert_choice_routing_shape() -> None:
    # expert-choice: each expert selects its top-s tokens; shape check (§4.1.1)
    rng = np.random.default_rng(1)
    n_experts, t_tokens, s = 4, 32, 8
    scores = rng.standard_normal((n_experts, t_tokens))
    selected = expert_choice_routing(scores, tokens_per_expert=s)
    assert selected.shape == (n_experts, s)
    # each expert's selected indices should be within valid range
    assert int(selected.min()) >= 0
    assert int(selected.max()) < t_tokens

def test_example_smear_expert_merge() -> None:
    # SMEAR: merged expert weights are convex combination of individual expert weights (§4.1.3)
    rng = np.random.default_rng(2)
    n, d_in, d_out = 4, 32, 64
    experts = [rng.standard_normal((d_in, d_out)) for _ in range(n)]
    weights = np.array([0.4, 0.3, 0.2, 0.1])  # router output, sums to 1
    merged = smear_merged_expert_weights(experts, weights)
    assert merged.shape == (d_in, d_out)
    # merged should match manual weighted sum
    expected = sum(w * e for w, e in zip(weights, experts))
    assert np.allclose(merged, expected)

def test_example_soft_moe_slot_inputs() -> None:
    # Soft MoE: each expert slot receives a weighted average of all tokens (§4.1.3)
    rng = np.random.default_rng(3)
    t_tokens, d, n_slots = 16, 8, 4
    tokens       = rng.standard_normal((t_tokens, d))
    slot_weights = np.abs(rng.standard_normal((n_slots, t_tokens)))
    slot_weights /= slot_weights.sum(axis=1, keepdims=True)  # normalize rows
    slot_inputs  = soft_moe_slot_inputs(tokens, slot_weights)
    assert slot_inputs.shape == (n_slots, d)

def test_example_moe_configs_table() -> None:
    # verifies key invariants from Table 2 hyperparameter survey
    for cfg in CONFIGS:
        assert cfg.n_active_experts <= cfg.n_total_experts
        assert cfg.n_shared_experts < cfg.n_total_experts
        assert cfg.d_model > 0
        assert cfg.d_expert > 0

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: hash layer / non-trainable routing (§4.1.1) — algorithmic but no significant data structure to model
# uncovered: z-loss training dynamics at scale — requires training loop simulation; proof structure not illuminated by code
# uncovered: sparse upcycling gate-score normalization subtlety (TopK(softmax) vs softmax(TopK)) — depends on training loop
# uncovered: All-to-All communication implementation details (§5.2) — hardware/NCCL internals; code doesn't add insight
# uncovered: hierarchical All-to-All intra/inter node strategies — system-level; depends on network topology configuration
# uncovered: CPU/SSD expert offloading with prefetching (§5.3) — runtime memory management, not algorithmic structure
# uncovered: MMOE multi-task recommendation loss — application-specific; paper coverage is survey-level only
# uncovered: MoD (Mixture-of-Depths) layer-skip gate — derivative technique; well-captured by the config dataclass
# uncovered: representation collapse mitigation via L2-normalized hypersphere routing (Chi et al. §4.1.1) — geometric trick without new structure
# uncovered: full reference list (§8 References) — 220+ entries; cataloguing them adds no conceptual value
