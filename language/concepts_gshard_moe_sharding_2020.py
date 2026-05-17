"""
Lepikhin et al. (2020) — "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import random
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

# ── §2.1  MoE Transformer architecture ────────────────────────────────────────

@dataclass
class TransformerLayerSpec:
    """Describes one encoder or decoder layer in the MoE Transformer.

    Every other feed-forward layer is replaced with a MoE layer (§2.1).
    Non-MoE layers are replicated across all devices; MoE layers are sharded.
    """
    layer_index: int
    d_model:     int           # paper: M — token embedding dimension
    d_ff:        int           # paper: H — inner feed-forward dimension
    is_moe:      bool          # True when layer_index % 2 == 1 (every other FFN)
    num_experts: int = 1       # paper: E — relevant only when is_moe=True


def make_moe_transformer(num_layers: int, d_model: int, d_ff: int, num_experts: int) -> list[TransformerLayerSpec]:
    """Build the alternating dense/MoE layer schedule (§2.1, Figure 3).

    'We sparsely scale Transformer with conditional computation by replacing every
    other feed-forward layer with a Position-wise Mixture of Experts (MoE) layer.'
    """
    layers = []
    for i in range(num_layers):
        is_moe = (i % 2 == 1)   # paper: every other FFN layer becomes MoE
        layers.append(TransformerLayerSpec(
            layer_index=i,
            d_model=d_model,
            d_ff=d_ff,
            is_moe=is_moe,
            num_experts=num_experts if is_moe else 1,
        ))
    return layers


# ── §2.2  Expert capacity and token routing ───────────────────────────────────

@dataclass
class GatingConfig:
    """Parameters for the top-2 gating function (§2.2, Algorithm 1).

    Expert capacity enforces a hard ceiling on tokens per expert to prevent
    load imbalance — the known failure mode of naive top-k selection.
    """
    num_experts:    int    # paper: E
    num_groups:     int    # paper: G — tokens are partitioned into G groups
    tokens_per_group: int  # paper: S = N/G
    top_k:          int = 2          # paper dispatches each token to at most 2 experts
    aux_loss_coeff: float = 1e-2     # paper: k — multiplier for ℓ_aux in L = ℓ_nll + k·ℓ_aux

    @property
    def expert_capacity(self) -> int:
        """Per-group capacity allocated to each expert (§2.2).

        'Assuming that the total number of tokens in a training batch is N,
        and each token is dispatched to at most two experts, then the expert
        capacity is set to be O(N/E).'
        C = top_k * S / E  (the per-group fractional capacity)
        """
        return max(1, int(self.top_k * self.tokens_per_group / self.num_experts))


class GatingOutput(NamedTuple):
    """Result of Algorithm 1 for a single group of S tokens.

    combine_weights:  float32 [S, E, C] — non-zero entries give expert weight for token s
    dispatch_mask:    bool    [S, E, C] — binary version of combine_weights
    aux_loss:         float   — group-level load-balance loss (summed across groups)
    """
    combine_weights: np.ndarray   # shape [S, E, C]
    dispatch_mask:   np.ndarray   # shape [S, E, C]  (dtype bool)
    aux_loss:        float


def top2_gating(gates: np.ndarray, config: GatingConfig) -> GatingOutput:
    """Group-level top-2 gating with expert capacity and auxiliary loss (§2.2, Algorithm 1).

    Args:
        gates: softmax scores, shape [S, E] — paper calls these g_{s,E}
        config: capacity and routing parameters

    The algorithm runs in two passes over the S tokens:
      Pass 1 (lines 4-12): route to best expert (e1); record decisions in G_{s,e1}
      Pass 2 (lines 14-23): route to second-best expert (e2) with random routing

    Random routing (§2.2): 'dispatch to 2nd-best expert with probability ∝ 2·g2'
    This conserves capacity when the 2nd expert weight is very small.
    """
    S, E = gates.shape
    C = config.expert_capacity

    combine_weights = np.zeros((S, E, C), dtype=np.float32)
    expert_counts   = np.zeros(E, dtype=np.int32)   # paper: c_e

    m_e = gates.mean(axis=0)   # paper: m_E = (1/S) Σ_s g_{s,E}  (mean gates per expert, §2.2 line 3)

    # Pass 1: route each token to its best expert e1
    for s in range(S):
        top2_idx = np.argsort(gates[s])[-2:][::-1]   # paper: top_2(g_{s,E})
        e1, e2   = int(top2_idx[0]), int(top2_idx[1])
        g1, g2   = gates[s, e1], gates[s, e2]
        g1_norm  = g1 / (g1 + g2)    # paper line 6: normalized g1

        c = expert_counts[e1]         # paper: c ← c_{e1}  (current buffer position)
        if c < C:                     # paper line 8: if c_{e1} < C
            combine_weights[s, e1, c] = g1_norm   # paper line 9: G_{s,e1} ← g1
        expert_counts[e1] += 1        # paper line 11: c_{e1} ← c + 1

    # Pass 2: route to second-best expert e2 with random routing
    for s in range(S):
        top2_idx = np.argsort(gates[s])[-2:][::-1]
        e1, e2   = int(top2_idx[0]), int(top2_idx[1])
        g1, g2   = gates[s, e1], gates[s, e2]
        g2_norm  = g2 / (g1 + g2)    # paper line 16: normalized g2

        rnd = random.random()         # paper line 17: rnd ← uniform(0, 1)
        c   = expert_counts[e2]
        # paper line 19: if c < C ∧ 2·g2 > rnd  (probabilistic dispatch to 2nd expert)
        if c < C and 2.0 * g2_norm > rnd:
            combine_weights[s, e2, c] = g2_norm   # paper line 20
        expert_counts[e2] += 1

    dispatch_mask = (combine_weights != 0)

    # Auxiliary loss (§2.2, Algorithm 1 line 13):
    # ℓ_aux = (1/E) Σ_e (c_e/S) · m_e
    # c_e/S = fraction of tokens routed to expert e (not differentiable via top-2)
    # m_e   = mean softmax gate for expert e (differentiable proxy)
    # Minimizing ℓ_aux encourages uniform expert utilization.
    fractions = expert_counts / S           # paper: c_e / S
    aux_loss  = float(np.mean(fractions * m_e))   # paper line 13

    return GatingOutput(combine_weights, dispatch_mask, aux_loss)


# ── §3.1  MoE forward pass as tensor algebra ──────────────────────────────────

class MoELayerDims(NamedTuple):
    """Named tensor dimensions for Algorithm 2 einsums.

    The paper uses single-letter shorthands throughout:
      G = num_groups, S = tokens_per_group, E = num_experts,
      C = expert_capacity, M = d_model, H = d_ff
    Underscored letters in Algorithm 2 mark the dimension sharded across devices.
    """
    G: int   # groups (paper: sharded across devices for attention layers)
    S: int   # tokens per group
    E: int   # experts (paper: sharded across devices for MoE layers)
    C: int   # expert capacity (tokens per expert per group)
    M: int   # model dimension
    H: int   # hidden / inner FFN dimension


def moe_forward_algebra(
    inputs:          np.ndarray,   # [G, S, M]
    wg:              np.ndarray,   # [M, E]   gating projection weights
    wi:              np.ndarray,   # [E, M, H] expert input projections
    wo:              np.ndarray,   # [E, H, M] expert output projections
    config:          GatingConfig,
) -> tuple[np.ndarray, float]:
    """Forward pass of the MoE layer expressed as tensor algebra (§3.1, Algorithm 2).

    The paper's key insight: the entire MoE forward pass — dispatch, expert FFN,
    and combine — can be written as a handful of einsums, enabling SPMD compilation.

    Algorithm 2 line-by-line mapping:
      line 1: gates = softmax(einsum("GSM,ME->GSE", inputs, wg))
      line 2: combine_weights, dispatch_mask = Top2Gating(gates)
      line 3-4: dispatched = einsum("GSEC,GSM->EGCM", dispatch_mask, inputs)
      line 5: h = einsum("EGCM,EMH->EGCH", dispatched, wi)
      line 6: h = relu(h)
      line 7: expert_outputs = einsum("EGCH,EHM->GECM", h, wo)
      line 8-9: outputs = einsum("GSEC,GECM->GSM", combine_weights, expert_outputs)
    """
    G, S, M = inputs.shape
    E       = config.num_experts
    C       = config.expert_capacity

    # line 1 — gating logits then softmax
    logits = np.einsum("gsm,me->gse", inputs, wg)         # [G, S, E]
    gates  = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)  # softmax

    # line 2 — group-level top-2 gating (run per group, concatenate)
    all_cw   = np.zeros((G, S, E, C), dtype=np.float32)
    all_dm   = np.zeros((G, S, E, C), dtype=bool)
    total_aux = 0.0
    for g in range(G):
        out = top2_gating(gates[g], config)   # gates[g]: [S, E]
        all_cw[g]   = out.combine_weights
        all_dm[g]   = out.dispatch_mask
        total_aux  += out.aux_loss

    combine_weights = all_cw    # [G, S, E, C]  — paper calls this combine_weights[g,s,e,c]
    dispatch_mask   = all_dm    # [G, S, E, C]  — binary; at most 2 non-zeros per token

    # line 3-4 — dispatch tokens to expert input buffers
    dispatched = np.einsum("gsec,gsm->egcm", dispatch_mask.astype(np.float32), inputs)  # [E, G, C, M]

    # line 5-6 — per-expert FFN: two-layer with ReLU
    h              = np.einsum("egcm,emh->egch", dispatched, wi)  # [E, G, C, H]
    h              = np.maximum(h, 0)                              # ReLU

    # line 7 — project back to model dimension
    expert_outputs = np.einsum("egch,ehm->gecm", h, wo)   # [G, E, C, M]  (note dim reorder)

    # line 8-9 — combine expert outputs weighted by gating scores
    outputs = np.einsum("gsec,gecm->gsm", combine_weights, expert_outputs)  # [G, S, M]

    avg_aux_loss = total_aux / G
    return outputs, avg_aux_loss


# ── §3.2  GShard annotation API ───────────────────────────────────────────────

class ShardingAnnotation:
    """Symbolic representation of a GShard tensor annotation (§3.2).

    The actual API runs inside the XLA compiler; this class models its semantics.
    Three primitive annotations:
      replicate(t)                — broadcast full tensor to every device
      split(t, dim, D)            — shard tensor along `dim` into D partitions
      shard(t, device_assignment) — generalized multi-dim partitioning (Appendix A.3)
    """

    def __init__(self, tensor_shape: tuple[int, ...], label: str = "") -> None:
        self.shape  = tensor_shape
        self.label  = label              # e.g. "inputs", "wg", "expert_weights"
        self.policy : str  = "unset"
        self.split_dim: int | None = None
        self.num_partitions: int | None = None

    def replicate(self) -> ShardingAnnotation:
        """Tensor is replicated to every device — used for non-MoE weights."""
        self.policy = "replicate"
        return self

    def split(self, dim: int, num_partitions: int) -> ShardingAnnotation:
        """Tensor is partitioned along `dim` into num_partitions slices.

        In Algorithm 2 annotations:
          inputs = split(inputs, 0, D)              # partition along G
          dispatched = split(dispatched, 0, D)      # reshard from G to E dimension
        Logical shape is unchanged — device sees shape[dim] // D elements.
        """
        self.policy          = "split"
        self.split_dim       = dim
        self.num_partitions  = num_partitions
        return self

    def __repr__(self) -> str:
        if self.policy == "replicate":
            return f"Annotated[{self.label}, replicate]"
        if self.policy == "split":
            return f"Annotated[{self.label}, split(dim={self.split_dim}, D={self.num_partitions})]"
        return f"Annotated[{self.label}, unset]"


def annotate_moe_layer(
    inputs_shape:  tuple[int, ...],    # [G, S, M]
    wg_shape:      tuple[int, ...],    # [M, E]
    wi_shape:      tuple[int, ...],    # [E, M, H]
    num_devices:   int,
) -> dict[str, ShardingAnnotation]:
    """Apply §3.2 sharding annotations to MoE layer tensors.

    Mirrors the annotated pseudocode in §3.2:
      + inputs = split(inputs, 0, D)          # split along G dimension
      + wg = replicate(wg)                    # gating weights replicated
      + dispatched = split(dispatched, 0, D)  # reshard from G to E after dispatch einsum

    The compiler propagates unannotated tensors using data-flow analysis.
    """
    return {
        "inputs":     ShardingAnnotation(inputs_shape, "inputs").split(0, num_devices),
        "wg":         ShardingAnnotation(wg_shape, "wg").replicate(),
        "wi":         ShardingAnnotation(wi_shape, "wi").split(0, num_devices),   # sharded along E
        "dispatched": ShardingAnnotation(inputs_shape, "dispatched").split(0, num_devices),
    }


# ── §3.3  SPMD partitioner concepts ──────────────────────────────────────────

class CollectiveOp:
    """Symbolic collective communication operator inserted by the SPMD partitioner (§3.3.1).

    The partitioner chooses which collective to insert based on how each einsum
    dimension is sharded:
      AllReduce    — contracting dim sharded → partial sums must be summed globally
      AllToAll     — reshard from one partitioned dim to another (used for G→E transition)
      AllGather    — sharded→replicated (turns a partition back into full tensor)
      CollectivePermute — point-to-point data rotation; used for halo exchange (§3.3.3)
    """

    def __init__(self, kind: str, cost_class: str, note: str = "") -> None:
        self.kind       = kind         # "AllReduce" | "AllToAll" | "AllGather" | "CollectivePermute"
        self.cost_class = cost_class   # "O(1)" | "O(sqrt_D)" | "O(D)"
        self.note       = note

    def __repr__(self) -> str:
        return f"CollectiveOp({self.kind}, cost={self.cost_class})"


# Scalability of key collectives on 2D TPU mesh (§5.3, Figure 9, Table 4):
COLLECTIVE_COSTS: dict[str, CollectiveOp] = {
    "AllReduce": CollectiveOp(
        "AllReduce", "O(1)",
        "Constant cost on TPU torus — used for accumulating partial matmul results",
    ),
    "AllToAll": CollectiveOp(
        "AllToAll", "O(sqrt_D)",
        "Used for G→E reshard (dispatch); cost grows sublinearly on 2D mesh because "
        "each piece travels O(sqrt_D) hops across O(D) links",
    ),
    "AllGather": CollectiveOp(
        "AllGather", "O(D)",
        "Concatenates partitions — output is D× larger than input per partition",
    ),
    "CollectivePermute": CollectiveOp(
        "CollectivePermute", "O(1)",
        "Point-to-point send to neighbour; used for halo exchange and data reordering",
    ),
}


def choose_einsum_collective(
    lhs_shard_dim: str,   # which logical dim is sharded on LHS: "batch"|"contract"|"noncontract"
    rhs_shard_dim: str,   # same for RHS
) -> CollectiveOp:
    """Select the communication primitive for a partitioned einsum (§3.3.2).

    Three cases from the Einsum Case Study (§3.3.2):
      1. Batch dim sharded on both → no communication needed (embarrassingly parallel)
      2. Contracting dim sharded → local result is partial → AllReduce to sum
      3. Non-contracting dims differ → reshard output → AllToAll (or loop with CollectivePermute)
    """
    if lhs_shard_dim == "batch" and rhs_shard_dim == "batch":
        # Case 1: same batch dim — compute locally, reshard after if needed
        return COLLECTIVE_COSTS["AllToAll"]          # reshard G→E as in Figure 4a
    if lhs_shard_dim == "contract" or rhs_shard_dim == "contract":
        # Case 2: partial dot product — reduce across devices (Figure 4b)
        return COLLECTIVE_COSTS["AllReduce"]
    # Case 3: non-contracting dims — loop with CollectivePermute (Figure 4c)
    return COLLECTIVE_COSTS["CollectivePermute"]


# ── §3.3.3  Uneven partitioning and halo exchange ────────────────────────────

@dataclass
class HaloExchange:
    """Models the halo exchange pattern inserted by the partitioner (§3.3.3, Figure 5).

    Halo exchange arises when a window-based operator (e.g. Convolution) requires
    data from neighbouring partitions.  The partitioner:
      1. Uses CollectivePermute to send/receive halo slices between adjacent devices.
      2. Handles padding, slicing, and masking for uneven partition sizes.

    For data-formatting ops that change tensor shape (Slice, Pad, Reshape),
    partition boundaries shift and halo exchange realigns data (Figure 5b, 5c).
    """
    partition_id:    int
    partition_count: int
    halo_size:       int   # elements that must be borrowed from neighbour

    @property
    def left_neighbour(self) -> int:
        return (self.partition_id - 1) % self.partition_count

    @property
    def right_neighbour(self) -> int:
        return (self.partition_id + 1) % self.partition_count


def pad_for_uneven_partition(
    tensor_size:     int,
    partition_count: int,
) -> tuple[int, int]:
    """Compute padded partition size for tensors not evenly divisible (§3.3.3).

    'When a computation is partitioned, it's not always the case that all partitions
    have the same input/output shapes, because dimensions may not be evenly divisible
    by the number of partitions. In those cases, the size of the shape is rounded up
    to the next multiple of partition count.'

    Returns (padded_total, per_partition_size).
    """
    remainder      = tensor_size % partition_count
    padded_total   = tensor_size if remainder == 0 else tensor_size + (partition_count - remainder)
    per_partition  = padded_total // partition_count
    return padded_total, per_partition


# ── §4  M4 model family ───────────────────────────────────────────────────────

@dataclass
class MoEModelConfig:
    """Configuration for one row of the M4 model family (§4.3, Table 1).

    GShard experiments vary two axes: depth (L) and experts per MoE layer (E).
    The number of TPU cores is tied to E for simplicity (though not required).
    """
    num_layers:       int    # paper: L — total encoder + decoder layers
    experts_per_layer: int   # paper: E
    total_weights_B:  float  # billions of parameters


# Table 1 model family (paper §4.3):
M4_MODELS: list[MoEModelConfig] = [
    MoEModelConfig(num_layers=36, experts_per_layer=2048, total_weights_B=600),   # id (1)
    MoEModelConfig(num_layers=12, experts_per_layer=2048, total_weights_B=200),   # id (2)
    MoEModelConfig(num_layers=36, experts_per_layer=512,  total_weights_B=150),   # id (3)
    MoEModelConfig(num_layers=12, experts_per_layer=512,  total_weights_B=50),    # id (4)
    MoEModelConfig(num_layers=36, experts_per_layer=128,  total_weights_B=37),    # id (5)
    MoEModelConfig(num_layers=12, experts_per_layer=128,  total_weights_B=12.5),  # id (6)
]


def compute_moe_total_experts(cfg: MoEModelConfig) -> int:
    """Count total expert instances across all MoE layers.

    Every other layer is MoE, so total MoE layers = num_layers / 2.
    Each MoE layer has experts_per_layer experts.
    """
    moe_layer_count = cfg.num_layers // 2
    return moe_layer_count * cfg.experts_per_layer


# ── §5  Sublinear scaling analysis ────────────────────────────────────────────

def per_device_flop_scaling(
    N_D: int,    # tokens per device (paper assumes O(1) constant)
    D:   int,    # number of devices
    M:   int,    # model dimension
    H:   int,    # hidden dimension
) -> dict[str, str]:
    """Qualitative FLOP breakdown showing sublinear scaling (§3.1).

    With D devices, E = O(D), G = O(D), S = O(1), C = O(1/D):
      softmax   FLOPS/D = O(D)   — linear in D but dominated in practice since D << H
      dispatch  FLOPS/D = O(1)   — O(GC) = O(D · 1/D) = O(1)
      FFN       FLOPS/D = O(1)   — expert computation stays constant per device
      combine   FLOPS/D = O(1)   — same as dispatch

    Net: FLOPS/D ≈ O(1), satisfying sublinear scaling goal (§1.2).
    Cross-device communication grows as O(sqrt_D) via AllToAll (§5.3).
    """
    return {
        "softmax_gate":    "O(D)  [small constant factor in practice]",
        "dispatch_einsum": "O(1)  [GC = D * (1/D)]",
        "ffn_compute":     "O(1)  [constant per-device expert size]",
        "combine_einsum":  "O(1)  [symmetric to dispatch]",
        "alltoall_comm":   "O(sqrt_D)  [2D TPU mesh topology]",
        "allreduce_comm":  "O(1)  [constant on TPU torus]",
    }


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_moe_layer_structure() -> None:
    # Verify the alternating dense/MoE layer schedule (§2.1, Figure 3)
    layers = make_moe_transformer(num_layers=12, d_model=512, d_ff=2048, num_experts=128)
    assert len(layers) == 12
    moe_indices = [l.layer_index for l in layers if l.is_moe]
    dense_indices = [l.layer_index for l in layers if not l.is_moe]
    assert moe_indices == [1, 3, 5, 7, 9, 11]
    assert dense_indices == [0, 2, 4, 6, 8, 10]
    for l in layers:
        if l.is_moe:
            assert l.num_experts == 128
        else:
            assert l.num_experts == 1


def test_example_expert_capacity() -> None:
    # Expert capacity formula (§2.2): C = 2S/E
    cfg = GatingConfig(num_experts=8, num_groups=4, tokens_per_group=16, top_k=2)
    # C = 2 * 16 / 8 = 4
    assert cfg.expert_capacity == 4

    # Capacity bottleneck: with too few experts, many tokens overflow
    cfg_tight = GatingConfig(num_experts=128, num_groups=4, tokens_per_group=16, top_k=2)
    assert cfg_tight.expert_capacity >= 1   # must be at least 1


def test_example_top2_gating() -> None:
    # End-to-end gating produces valid combine_weights (§2.2, Algorithm 1)
    np.random.seed(42)
    S, E = 8, 4
    cfg  = GatingConfig(num_experts=E, num_groups=1, tokens_per_group=S)
    gates = np.random.dirichlet(np.ones(E), size=S)   # [S, E], rows sum to 1

    out = top2_gating(gates, cfg)
    assert out.combine_weights.shape == (S, E, cfg.expert_capacity)
    assert out.dispatch_mask.shape   == (S, E, cfg.expert_capacity)
    # Each token dispatched to at most 2 experts
    nonzeros_per_token = out.dispatch_mask.sum(axis=(1, 2))
    assert (nonzeros_per_token <= 2).all()
    # Auxiliary loss is non-negative
    assert out.aux_loss >= 0.0


def test_example_moe_forward_algebra() -> None:
    # MoE forward pass produces output of same shape as input (§3.1, Algorithm 2)
    np.random.seed(0)
    G, S, E, C, M, H = 2, 4, 4, 2, 8, 16
    cfg     = GatingConfig(num_experts=E, num_groups=G, tokens_per_group=S)
    inputs  = np.random.randn(G, S, M).astype(np.float32)
    wg      = np.random.randn(M, E).astype(np.float32)   # gating projection
    wi      = np.random.randn(E, M, H).astype(np.float32)
    wo      = np.random.randn(E, H, M).astype(np.float32)

    outputs, aux_loss = moe_forward_algebra(inputs, wg, wi, wo, cfg)
    assert outputs.shape == (G, S, M)
    assert aux_loss >= 0.0


def test_example_sharding_annotations() -> None:
    # GShard annotation API mirrors §3.2 pseudocode
    D           = 8     # number of devices / partitions
    G, S, M, E, H = 8, 16, 512, 8, 2048
    annotations = annotate_moe_layer(
        inputs_shape=(G, S, M),
        wg_shape=(M, E),
        wi_shape=(E, M, H),
        num_devices=D,
    )
    assert annotations["inputs"].policy      == "split"
    assert annotations["inputs"].split_dim   == 0     # G dimension
    assert annotations["wg"].policy          == "replicate"
    assert annotations["wi"].policy          == "split"
    assert annotations["wi"].split_dim       == 0     # E dimension


def test_example_collective_selection() -> None:
    # Compiler chooses AllToAll for G→E reshard, AllReduce for contracting-dim shard (§3.3.2)
    reshard_op     = choose_einsum_collective("batch", "batch")
    reduction_op   = choose_einsum_collective("contract", "noncontract")
    loop_op        = choose_einsum_collective("noncontract", "noncontract")

    assert reshard_op.kind   == "AllToAll"
    assert reduction_op.kind == "AllReduce"
    assert loop_op.kind      == "CollectivePermute"


def test_example_uneven_partition_padding() -> None:
    # Uneven partition requires rounding up (§3.3.3)
    padded, per_part = pad_for_uneven_partition(tensor_size=15, partition_count=2)
    assert padded    == 16
    assert per_part  == 8

    # Even case — no padding needed
    padded2, per_part2 = pad_for_uneven_partition(tensor_size=16, partition_count=4)
    assert padded2   == 16
    assert per_part2 == 4


def test_example_m4_model_family() -> None:
    # Verify model family covers the reported Table 1 sizes (§4.3)
    weights = [m.total_weights_B for m in M4_MODELS]
    assert 600 in weights   # MoE(2048E, 36L) — best quality in paper
    assert 12.5 in weights  # MoE(128E, 12L)  — smallest MoE model

    # Total experts for MoE(2048E, 36L): 18 MoE layers × 2048 experts = 36864
    biggest = M4_MODELS[0]
    assert compute_moe_total_experts(biggest) == 18 * 2048


def test_example_sublinear_scaling_profile() -> None:
    # The scaling analysis shows per-device cost stays O(1) except softmax (§3.1, §5)
    profile = per_device_flop_scaling(N_D=1, D=2048, M=1024, H=8192)
    assert "O(1)" in profile["dispatch_einsum"]
    assert "O(1)" in profile["ffn_compute"]
    assert "O(sqrt_D)" in profile["alltoall_comm"]
    assert "O(1)" in profile["allreduce_comm"]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: XLA HLO graph representation — compiler IR details; code would not add insight over text
# uncovered: SPMD vs MPMD compilation time comparison — empirical benchmark; not a code concept
# uncovered: rematerialization / activation checkpointing — referenced in §5.1 but not GShard's contribution
# uncovered: spatial partitioning for image models — mentioned in §3.2 Appendix A.4; out of scope
# uncovered: auto_to_manual_spmd_partition / manual_to_auto_spmd_partition — API stubs for XLA internals
# uncovered: multilingual MT dataset and BLEU evaluation (§4.2, §4.4) — empirical results; no code insight
# uncovered: bfloat16 numerical stability issues for 1T parameter model — training artifact, not algorithm
# uncovered: language transfer (positive / negative) analysis (§4.4) — qualitative discussion, no structure to model
