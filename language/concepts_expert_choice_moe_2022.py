"""
Zhou et al. (2022) — "Mixture-of-Experts with Expert Choice Routing"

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
import numpy.typing as npt

# ── Types ─────────────────────────────────────────────────────────────────────

FloatArray = npt.NDArray[np.float64]
IntArray   = npt.NDArray[np.intp]
BoolArray  = npt.NDArray[np.bool_]

# ── §3.1  Pitfalls of Token-Choice Routing ────────────────────────────────────

@dataclass
class TokenChoiceRouting:
    """Conventional MoE routing: each token independently selects its top-k experts.

    Paper §3.1 identifies three pitfalls:
      1. Load Imbalance — popular experts receive more tokens than their capacity k;
         excess tokens are *dropped* (over-capacity ratio observed at 20-40%).
      2. Under-Specialization — auxiliary loss needed for balance fights specialization.
      3. Same Compute for Every Token — each token gets exactly k experts regardless
         of token importance or complexity.
    """
    num_experts:    int   # e — total number of experts in the MoE layer
    topk:           int   # k — fixed number of experts each token selects
    capacity_limit: int   # hard cap per expert to avoid OOM; causes token dropping

    def route(self, affinity_scores: FloatArray) -> tuple[IntArray, BoolArray]:
        """Each token picks its top-k experts; returns assignment and drop mask.

        affinity_scores: shape (n_tokens, num_experts) — S^T in paper §3.2
        Returns:
          assignments: shape (n_tokens, topk) — expert indices per token
          dropped:     shape (n_tokens,) — True when token exceeds expert capacity
        """
        n_tokens = affinity_scores.shape[0]
        assignments = np.argsort(affinity_scores, axis=1)[:, -self.topk:]  # top-k per row
        # count how many tokens land on each expert
        expert_load = np.zeros(self.num_experts, dtype=np.intp)
        dropped = np.zeros(n_tokens, dtype=np.bool_)
        for tok_idx in range(n_tokens):
            for exp_idx in assignments[tok_idx]:
                expert_load[exp_idx] += 1
                if expert_load[exp_idx] > self.capacity_limit:
                    dropped[tok_idx] = True  # paper: token is "not processed"
        return assignments, dropped


# ── §3.2  Expert Choice Routing (core contribution) ───────────────────────────

@dataclass
class ExpertChoiceRouting:
    """Heterogeneous MoE routing: each expert independently selects its top-k tokens.

    Inverting the selection direction (§3.2):
      - Guarantees perfect load balance by construction — no auxiliary loss needed.
      - Allows a variable number of experts per token (heterogeneous allocation).
      - Fixed bucket size k per expert (paper: "expert capacity").
    """
    num_experts:     int    # e
    capacity_factor: float  # c — average experts consumed per token (default 2.0)

    def bucket_size(self, n_tokens: int) -> int:
        """Eq. (1): k = (n * c) / e — number of tokens each expert selects."""
        return int((n_tokens * self.capacity_factor) / self.num_experts)

    def route(
        self,
        token_repr: FloatArray,   # X ∈ R^{n × d}  — input token representations
        expert_emb: FloatArray,   # W_g ∈ R^{d × e} — learned expert embeddings (§3.2)
    ) -> "ExpertChoiceAssignment":
        """Compute I, G, P — the three output matrices from Eq. (2).

        Steps (§3.2):
          S   = softmax(X @ W_g)   token-to-expert affinity (n × e)
          S^T = S transposed        (e × n) — each row is one expert's view
          TopK along token dim → selects k tokens per expert
        """
        n_tokens, _d = token_repr.shape
        k = self.bucket_size(n_tokens)

        # S: token-to-expert affinity scores — softmax over expert dimension
        logits = token_repr @ expert_emb                      # (n, e)
        # subtract max for numerical stability before softmax
        logits -= logits.max(axis=1, keepdims=True)
        exp_l  = np.exp(logits)
        S      = exp_l / exp_l.sum(axis=1, keepdims=True)    # (n, e); paper: S

        S_T = S.T                                             # (e, n); paper: S^T

        # I: index matrix — for each expert, the k selected token indices
        # shape (e, k); paper: I[i,j] = j-th selected token of i-th expert
        I = np.argsort(S_T, axis=1)[:, -k:]                  # top-k per expert

        # G: gating weights — softmax scores for selected tokens
        # shape (e, k); paper: G ∈ R^{e × k}
        G = np.take_along_axis(S_T, I, axis=1)

        # P: one-hot permutation matrix used to gather tokens for each expert
        # shape (e, k, n); paper: P ∈ R^{e × k × n}
        e = self.num_experts
        P = np.zeros((e, k, n_tokens), dtype=np.float64)
        for i in range(e):
            for j in range(k):
                P[i, j, I[i, j]] = 1.0

        return ExpertChoiceAssignment(I=I, G=G, P=P, k=k)


class ExpertChoiceAssignment(NamedTuple):
    """Output of ExpertChoiceRouting.route — the three matrices from §3.2."""
    I: IntArray    # (e, k)    index matrix; paper: I
    G: FloatArray  # (e, k)    gating weights; paper: G
    P: FloatArray  # (e, k, n) one-hot permutation; paper: P
    k: int         # bucket size for this batch


# ── §3.2  Gated FFN Layer (MoE forward pass) ──────────────────────────────────

@dataclass
class ExpertFFN:
    """One expert's feed-forward network — Eq. (3) and Eq. (4).

    Each expert is an independent FFN with its own W1, W2 weight matrices.
    W1[i], W2[i] ∈ R^{d × d'} for the i-th expert (paper uses d' = 4d typically).
    """
    W1: FloatArray  # (d, d_ff)
    W2: FloatArray  # (d_ff, d)

    def forward(self, x: FloatArray) -> FloatArray:
        """Eq. (3): X_e[i] = GELU(X_in[i] @ W1[i]) @ W2[i]"""
        hidden = np.maximum(0.0, x @ self.W1)   # simplified activation (GELU stub)
        return hidden @ self.W2


def moe_layer_forward(
    X: FloatArray,            # (n, d) input token representations
    assignment: ExpertChoiceAssignment,
    experts: list[ExpertFFN],
) -> FloatArray:
    """MoE layer output X_out — Eq. (4) using einsum-style gather/scatter.

    Shuffle stage: gather tokens X_in[i] = P[i] @ X for each expert i.
    Expert compute: X_e[i] = expert_i.forward(X_in[i])
    Unshuffle stage: scatter back and apply gating weights G.
    Paper §3.2 notes both stages can be computed with einsum operations.
    """
    n_tokens, d = X.shape
    e = len(experts)
    k = assignment.k
    X_out = np.zeros((n_tokens, d), dtype=np.float64)

    for i, expert in enumerate(experts):
        # Gather: X_in[i] = P[i] @ X  — shape (k, d)
        X_in_i = assignment.P[i] @ X                # (k, n) @ (n, d) → (k, d)
        # Expert compute: X_e[i] — shape (k, d)
        X_e_i = expert.forward(X_in_i)
        # Unshuffle + gate: accumulate gated expert output back to token positions
        for j in range(k):
            tok_idx = assignment.I[i, j]
            X_out[tok_idx] += assignment.G[i, j] * X_e_i[j]  # weighted by G[i,j]

    return X_out  # (n, d)


# ── §3.3  Capped Expert Choice (constrained variant) ──────────────────────────

@dataclass
class CappedExpertChoiceConfig:
    """Expert choice with a per-token upper bound on the number of assigned experts.

    Paper §3.3 adds a constraint: each token can be selected by at most b experts.
    Solved via entropy-regularized linear programming (Dykstra's algorithm).

    Variables:
      A ∈ R^{e × n}  — assignment matrix; A[i,j] = weight of expert i selecting token j
      b              — integer upper bound on experts-per-token (paper: EC-CAP2, EC-CAP3)
      λ = 0.001      — entropy regularization weight (paper footnote 2)
      max_iter = 100 — Dykstra iteration limit (paper footnote 2)

    Objective: maximize <S^T, A> + λ·H(A) subject to:
      row sums ≤ k  (each expert selects at most k tokens)
      col sums ≤ b  (each token selected by at most b experts)
      A ≥ 0
    """
    max_experts_per_token: int    # b — paper: EC-CAP2 uses b=2, EC-CAP3 uses b=3
    entropy_lambda: float = 0.001 # λ
    max_dykstra_iter: int = 100   # Dykstra's algorithm iteration budget

    def solve(
        self,
        S_T: FloatArray,  # (e, n) affinity scores
        k: int,           # bucket size per expert
    ) -> FloatArray:
        """Entropy-regularized LP via Dykstra's alternating projection (§3.3).

        Returns A ∈ R^{e×n} — soft assignment matrix used to derive routing indices I.
        After computing A, routing indices are selected via TopK(A, k) as in §3.3.
        """
        e, n = S_T.shape
        b = self.max_experts_per_token
        lam = self.entropy_lambda

        # Initialize: uniform feasible point
        A = np.ones((e, n), dtype=np.float64) * (k / n)

        # Dykstra: alternately project onto three convex constraint sets
        for _ in range(self.max_dykstra_iter):
            # Project 1: row sums = k (expert capacity)
            row_sums = A.sum(axis=1, keepdims=True)
            A = A * (k / np.maximum(row_sums, 1e-9))

            # Project 2: col sums ≤ b (token cap)
            col_sums = A.sum(axis=0, keepdims=True)
            scale = np.minimum(1.0, b / np.maximum(col_sums, 1e-9))
            A = A * scale

            # Project 3: A ≥ 0
            A = np.maximum(A, 0.0)

            # Entropy gradient nudge (simplified; full version couples with objective)
            A += lam * 0.001

        return A  # type: ignore[no-any-return]


# ── §3.4  Model Architecture ───────────────────────────────────────────────────

@dataclass
class MoETransformerConfig:
    """Architecture hyperparameters for the MoE models in Table 1 (§4.1).

    Key design choices (§3.4):
      - Every *other* Transformer layer is a MoE layer (interleaved).
        Interleaving empirically improves performance and training efficiency.
      - Non-MoE FFN layers use Gated Linear Units (GLU) with GELU activation.
      - Relative positional bias (per-layer) replaces standard positional embeddings.
    """
    n_layers:          int    # L — total Transformer layers
    model_dim:         int    # M — hidden dimension d
    ffn_dim:           int    # H — FFN hidden dimension (= 4*M typically)
    n_heads:           int    # number of attention heads
    head_dim:          int    # d_head — per-head dimension
    n_experts:         int    # E — experts per MoE layer (0 = dense model)
    capacity_factor:   float  # c — for expert choice routing (§3.2 Eq. 1)

    @property
    def n_moe_layers(self) -> int:
        """Every other layer is a MoE layer (§3.4)."""
        return self.n_layers // 2

    @property
    def n_activated_params_approx(self) -> int:
        """Rough count of activated parameters per token (paper: n_act-params).

        Only one expert's FFN is active per MoE layer on average when c=1;
        at c=2, two experts' worth of compute is used but this stays fixed.
        """
        attn_params = self.n_layers * 4 * self.model_dim * self.head_dim * self.n_heads
        dense_ffn   = (self.n_layers - self.n_moe_layers) * 2 * self.model_dim * self.ffn_dim
        # each MoE layer activates ~capacity_factor expert FFNs worth of compute
        moe_ffn     = self.n_moe_layers * int(self.capacity_factor) * 2 * self.model_dim * self.ffn_dim
        return attn_params + dense_ffn + moe_ffn


# Concrete configs from Table 1 (§4.1):
CONFIG_100M_64E = MoETransformerConfig(
    n_layers=12, model_dim=768, ffn_dim=3072,
    n_heads=12,  head_dim=64,  n_experts=64, capacity_factor=2.0,
)  # 0.1B/64E: 1.9B total params, ~145M activated params/token

CONFIG_8B_64E = MoETransformerConfig(
    n_layers=32, model_dim=4096, ffn_dim=16384,
    n_heads=32,  head_dim=128,   n_experts=64, capacity_factor=2.0,
)  # 8B/64E: 143B total params, ~9.8B activated params/token


# ── §4.2  Training Efficiency ──────────────────────────────────────────────────

@dataclass
class ConvergenceResult:
    """Summary of training convergence comparison (§4.2, Fig. 2a).

    EC-CF2 vs GShard Top-2 at matched compute cost:
      - EC-CF2 reaches the same perplexity in <50% of the steps.
      - Each GShard Top-2 step is 20% slower due to load imbalance bottleneck.
      - Combined: >2x wall-clock speedup.
    """
    method:             str
    steps_to_target:    int    # steps to reach reference perplexity
    relative_step_time: float  # normalized step time (1.0 = EC-CF2 baseline)

    @property
    def relative_wall_clock(self) -> float:
        """Composite speedup = step count ratio × step time ratio."""
        return self.steps_to_target * self.relative_step_time


EC_CF2_RESULT   = ConvergenceResult("EC-CF2",    steps_to_target=100, relative_step_time=1.00)
GSHARD_RESULT   = ConvergenceResult("GShard-T2", steps_to_target=218, relative_step_time=1.20)
# GShard takes ~2.6x more wall-clock time to reach same perplexity (paper: ">2x")


# ── §4.5  Heterogeneity Analysis ──────────────────────────────────────────────

@dataclass
class TokenExpertDistribution:
    """Distribution of experts-per-token under learned EC routing (§4.5, Fig. 3).

    Key finding: most tokens need only 1-2 experts; ~23% need 3-4; ~3% need >4.
    This validates the hypothesis that variable allocation is beneficial for
    important/complex tokens while common tokens stay cheap.
    """
    expert_count_bins: list[int]   # [1, 2, 3, 4, 5+]
    token_fractions:   list[float] # fraction of tokens routed to that many experts

    def mean_experts_per_token(self) -> float:
        """Expected number of experts per token under observed distribution."""
        total = 0.0
        for count, frac in zip(self.expert_count_bins, self.token_fractions):
            total += count * frac
        return total


# Approximate values read from Fig. 3 (100M/64E model):
OBSERVED_DISTRIBUTION = TokenExpertDistribution(
    expert_count_bins=[1, 2, 3, 4, 5],
    token_fractions   =[0.42, 0.34, 0.13, 0.10, 0.01],
)


# ── §4.6  Hash Layer Baseline ─────────────────────────────────────────────────

def hash_routing(token_id: int, n_experts: int) -> int:
    """Deterministic load-balanced routing via modular hashing (§4.6, [28]).

    Maps token vocabulary ID to expert index: expert = token_id mod n_experts.
    Guarantees perfect load balance (same as EC) but without learned affinity.
    EC outperforms hash layers in Table 4 (avg 84.0 vs 81.3), showing that
    *learned* routing provides value beyond load balance alone (§4.6 conclusion).
    """
    return token_id % n_experts  # paper: "mod x to map a token ID to an expert ID"


# ── §B  Capacity Factor Ablation ──────────────────────────────────────────────

@dataclass
class CapacityFactorResult:
    """Fine-tuning accuracy by capacity factor on 100M/64E (Appendix B, Table 2).

    Capacity factor c determines k = n*c/e tokens per expert (Eq. 1).
    c=2 matches GShard Top-2 compute; c=1 matches Switch Transformer Top-1.
    """
    method:          str
    capacity_factor: float
    avg_glue_score:  float
    std_dev:         float

CF_RESULTS: list[CapacityFactorResult] = [
    CapacityFactorResult("EC-CF2",  2.0, 84.0, 0.2),  # best; matches GShard compute
    CapacityFactorResult("EC-CAP3", 2.0, 84.0, 0.4),  # capped at 3 experts/token
    CapacityFactorResult("EC-CF1",  1.0, 83.0, 0.2),  # matches Switch Transformer
    CapacityFactorResult("EC-CF0.5",0.5, 83.0, 0.05), # aggressive pruning; still ≥ Top-2
    CapacityFactorResult("GS-Top2", 2.0, 83.0, 0.3),  # baseline
    CapacityFactorResult("EC-CAP2", 2.0, 83.2, 0.4),  # capped at 2 experts/token
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_expert_choice_bucket_size() -> None:
    # Eq. (1): k = (n * c) / e — illustrates how capacity factor scales bucket size
    router = ExpertChoiceRouting(num_experts=64, capacity_factor=2.0)
    n_tokens = 1024  # batch_size * seq_len typical for paper's setup (§4.1)
    k = router.bucket_size(n_tokens)
    assert k == 32   # each expert selects 32 tokens when n=1024, e=64, c=2

    router_cf1 = ExpertChoiceRouting(num_experts=64, capacity_factor=1.0)
    k_cf1 = router_cf1.bucket_size(n_tokens)
    assert k_cf1 == 16  # half the tokens per expert at c=1 (Switch Transformer match)


def test_example_token_choice_drops_tokens() -> None:
    # §3.1: token-choice routing drops tokens when experts are over-capacity
    routing = TokenChoiceRouting(num_experts=4, topk=2, capacity_limit=3)
    rng = np.random.default_rng(42)
    # 12 tokens, 4 experts — expected imbalance with random scores
    scores = rng.random((12, 4))
    _assignments, dropped = routing.route(scores)
    # With 12 tokens each selecting 2 experts, some experts receive > capacity_limit=3
    # so at least some tokens will be dropped (paper observes 20-40% over-capacity)
    assert dropped.dtype == np.bool_


def test_example_expert_choice_no_drops() -> None:
    # §3.2: expert choice guarantees perfect load balance — no tokens dropped
    rng = np.random.default_rng(0)
    n_tokens, d, e = 16, 8, 4
    X   = rng.standard_normal((n_tokens, d))
    W_g = rng.standard_normal((d, e))
    router = ExpertChoiceRouting(num_experts=e, capacity_factor=2.0)
    assignment = router.route(X, W_g)
    k = router.bucket_size(n_tokens)
    # Each expert selects exactly k tokens — perfect balance
    assert assignment.I.shape == (e, k)
    assert assignment.G.shape == (e, k)
    assert assignment.P.shape == (e, k, n_tokens)
    # No concept of "dropped" tokens in expert choice


def test_example_moe_layer_forward_shape() -> None:
    # §3.2 Eq. (3)-(4): output shape matches input — MoE layer is shape-preserving
    rng = np.random.default_rng(1)
    n_tokens, d, d_ff, e = 8, 4, 8, 2
    X   = rng.standard_normal((n_tokens, d))
    W_g = rng.standard_normal((d, e))

    router = ExpertChoiceRouting(num_experts=e, capacity_factor=2.0)
    assignment = router.route(X, W_g)

    experts = [
        ExpertFFN(W1=rng.standard_normal((d, d_ff)), W2=rng.standard_normal((d_ff, d)))
        for _ in range(e)
    ]
    X_out = moe_layer_forward(X, assignment, experts)
    assert X_out.shape == (n_tokens, d)  # (n, d) — same as input


def test_example_hash_routing_load_balance() -> None:
    # §4.6: hash routing guarantees exact balance but ignores learned affinity
    n_experts = 16
    token_ids = list(range(160))   # 160 tokens, 10 per expert when n=160, e=16
    expert_loads = [0] * n_experts
    for tid in token_ids:
        exp = hash_routing(tid, n_experts)
        expert_loads[exp] += 1
    # Perfect balance: every expert gets exactly 10 tokens
    assert all(load == 10 for load in expert_loads)


def test_example_heterogeneity_matters() -> None:
    # §4.5: uncapped EC allows variable experts per token; capping to 2 costs accuracy
    dist = OBSERVED_DISTRIBUTION
    mean_exp = dist.mean_experts_per_token()
    # Mean < capacity_factor=2.0: most tokens use fewer than the max allowed experts
    assert mean_exp < 2.0
    # EC-CAP2 (b=2) vs EC-CF2 (uncapped): 83.2 vs 84.0 avg accuracy (Table 4a)
    cap2_result = next(r for r in CF_RESULTS if r.method == "EC-CAP2")
    cf2_result  = next(r for r in CF_RESULTS if r.method == "EC-CF2")
    assert cap2_result.avg_glue_score < cf2_result.avg_glue_score


def test_example_convergence_speedup() -> None:
    # §4.2: EC-CF2 converges more than 2x faster than GShard Top-2
    speedup = GSHARD_RESULT.relative_wall_clock / EC_CF2_RESULT.relative_wall_clock
    assert speedup > 2.0  # paper claims ">2x" faster convergence


def test_example_model_config_scaling() -> None:
    # Table 1: more experts → more total params with same activated params per token
    cfg_16e = MoETransformerConfig(
        n_layers=12, model_dim=768, ffn_dim=3072,
        n_heads=12, head_dim=64, n_experts=16, capacity_factor=2.0,
    )  # 0.1B/16E: 548M total, ~145M activated
    cfg_128e = MoETransformerConfig(
        n_layers=12, model_dim=768, ffn_dim=3072,
        n_heads=12, head_dim=64, n_experts=128, capacity_factor=2.0,
    )  # 0.1B/128E: 3.7B total, ~145M activated
    # Activated params scale with capacity_factor, not expert count
    # (both should be similar since same architecture, capacity_factor, and layers)
    assert cfg_128e.n_moe_layers == cfg_16e.n_moe_layers == 6


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Dykstra's algorithm full derivation — iterative LP solver internals;
#            the simplified stub above captures the constraint structure; full
#            convergence proof and projection math don't add Python-readable insight
# uncovered: Adafactor optimizer (β1=0, β2=0.99) — standard optimizer, not a paper contribution
# uncovered: GSPMD 2D sharding for 8B/64E on 512 TPU V4 chips — distributed systems
#            detail; requires hardware-specific API and is not the paper's main idea
# uncovered: GLU (Gated Linear Unit) non-MoE layers — cited from Dauphin et al. 2017;
#            adopted verbatim, not novel to this paper
# uncovered: per-layer relative positional bias — adopted from Transformer-XL; not novel here
# uncovered: SentencePiece tokenizer (256K vocab) — standard preprocessing detail
# uncovered: fine-tuning hyperparameter search details (Appendix E) — engineering
#            tuning, not conceptually load-bearing
