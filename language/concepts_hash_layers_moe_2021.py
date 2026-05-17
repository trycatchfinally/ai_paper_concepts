"""
Roller et al. (2021) — "Hash Layers For Large Sparse Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

import numpy as np

# ── Core MoE Setup (§2) ──────────────────────────────────────────────────────
# A Transformer feedforward network (FFN) at layer l is replaced by K expert FFNs.
# Each token t is routed to one expert; the routing is determined by gating g(·).
# Hash Layers use a fixed pre-computed routing — no routing parameters are learned.

class TokenID(NamedTuple):
    idx: int      # integer token index in vocabulary

@dataclass
class ExpertFFN:
    """One expert feed-forward network (FFN_i in eq. 3)."""
    expert_id: int
    d_model:   int   # embedding dimension d
    d_ffn:     int   # FFN hidden dimension D; paper uses D=4096 in base config (Appendix B.1)
    # weights A: R^d → R^D and B: R^D → R^d
    W_A:       np.ndarray = field(default_factory=lambda: np.array([]))
    W_B:       np.ndarray = field(default_factory=lambda: np.array([]))

    def __post_init__(self) -> None:
        if self.W_A.size == 0:
            self.W_A = np.random.randn(self.d_ffn, self.d_model).astype(np.float32)
        if self.W_B.size == 0:
            self.W_B = np.random.randn(self.d_model, self.d_ffn).astype(np.float32)

    def forward(self, h: np.ndarray) -> np.ndarray:
        # standard two-layer FFN: B(relu(A(h)))
        return self.W_B @ np.maximum(0.0, self.W_A @ h)  # type: ignore[no-any-return]

@dataclass
class HashLayer:
    """MoE FFN layer that routes tokens via a fixed hash (§3, eq. 4).

    Unlike Switch Transformers or BASE Layers, routing requires no learned parameters
    and no load-balancing term in the objective.
    """
    experts:      list[ExpertFFN]
    routing_table: dict[int, int]  # token_id → expert_id; pre-computed, never updated

    @property
    def K(self) -> int:
        return len(self.experts)  # number of expert modules

    def route(self, token_id: int) -> int:
        """Return the expert index for this token (eq. 4: FFN_{hash(x_t)}(h̄_t))."""
        return self.routing_table[token_id]

    def forward(self, token_id: int, hidden: np.ndarray) -> np.ndarray:
        """Route token to its fixed expert and compute FFN output."""
        expert_idx = self.route(token_id)
        return self.experts[expert_idx].forward(hidden)


# ── Hash Functions (§3.1) ────────────────────────────────────────────────────
# Several pre-computed hash schemes are evaluated. All produce a lookup table
# from token_id → expert_id, fixed before training begins.

HashFn = Callable[[int, int], int]  # (token_id, n_experts) → expert_id

def random_hash(token_id: int, n_experts: int) -> int:
    """Assign every token to a fixed random expert (§3.1, Random Hash).

    Natural imbalance due to Zipfian token frequency — some experts get many
    more tokens. Performs nearly as well as Balanced (Table 3, row 3 vs row 2).
    """
    rng = np.random.default_rng(seed=token_id)   # deterministic per token
    return int(rng.integers(0, n_experts))

def build_balanced_routing_table(
    token_freqs: dict[int, int],
    n_experts:   int,
) -> dict[int, int]:
    """Greedy balanced assignment (§3.1, Balanced Hash).

    Sort tokens by frequency descending; assign each to the emptiest bucket.
    Produces more uniform load than random hash (Figure 4) without being perfect,
    since some tokens appear more frequently than 1/K of the corpus.

    Best overall hash variant in experiments (Table 3, row 2: 23.16 valid PPL).
    """
    # bucket_load tracks total frequency assigned to each expert
    bucket_load: list[int] = [0] * n_experts
    routing: dict[int, int] = {}
    sorted_tokens = sorted(token_freqs.items(), key=lambda kv: kv[1], reverse=True)
    for token_id, freq in sorted_tokens:
        emptiest = int(np.argmin(bucket_load))
        routing[token_id] = emptiest
        bucket_load[emptiest] += freq
    return routing

def bigram_hash(prev_token: int, curr_token: int, n_experts: int, vocab_size: int) -> int:
    """Hash on current and previous token (§3.1, Bigram Hash).

    Performs worse than current-token-only (24.19 vs 23.16 valid PPL, Table 3, row 7).
    Hypothesis: the previous token adds noise; bigrams also increase effective hash
    space, diluting signal.
    """
    bigram_id = prev_token * vocab_size + curr_token
    return bigram_id % n_experts

def position_hash(position: int, n_experts: int) -> int:
    """Hash on sequence position only (§3.1, Position Hash — sanity check).

    Performs no better than the dense baseline (25.07 PPL, Table 3, row 5).
    Absolute position carries little information for routing.
    """
    return position % n_experts

def oracle_future_hash(next_token: int, n_experts: int) -> int:
    """Hash on the oracle next token (§3.1, Oracle Future Hash — upper bound).

    Achieves ~1.97 perplexity (Table 3, row 9) — routing on output essentially
    solves the task. Shows routing decisions are theoretically very powerful.
    """
    return next_token % n_experts


# ── Clustered and Dispersed Hashes (§3.1) ───────────────────────────────────

@dataclass
class ClusteredHash:
    """Token-cluster-based routing (§3.1, Clustered Hash).

    Tokens are embedded, k-means clustered; tokens in the same cluster go to
    the same expert. Hypothesis: similar tokens benefit from shared expert capacity.

    Performs *worse* than random (23.90 vs 23.22 valid PPL, Table 3, row 4).
    Authors conclude: fine distinctions happen *within* clusters, so routing
    similar tokens together wastes expert specialization.
    """
    centroids:    np.ndarray  # shape (n_experts, d_embed)
    token_embeds: np.ndarray  # shape (vocab_size, d_embed)

    def build_routing_table(self) -> dict[int, int]:
        # assign each token to its nearest centroid
        routing: dict[int, int] = {}
        for token_id in range(len(self.token_embeds)):
            dists = np.linalg.norm(self.centroids - self.token_embeds[token_id], axis=1)
            routing[token_id] = int(np.argmin(dists))
        return routing

@dataclass
class DispersedHash:
    """Opposite of clustered: tokens within a cluster are spread across all experts (§3.1).

    Hypothesis: fine-grained distinctions require more capacity; distribute within-cluster
    tokens to different experts so each gets specialization budget.

    Restores performance to near-random (23.17 vs 23.22, Table 3, row 5).
    """
    cluster_assignment: dict[int, int]   # token_id → cluster_id
    n_experts:          int

    def build_routing_table(self) -> dict[int, int]:
        # for each cluster, round-robin tokens across all experts
        cluster_counters: dict[int, int] = {}
        routing: dict[int, int] = {}
        for token_id, cluster_id in self.cluster_assignment.items():
            count = cluster_counters.get(cluster_id, 0)
            routing[token_id] = (cluster_id + count) % self.n_experts
            cluster_counters[cluster_id] = count + 1
        return routing


# ── MultiHash Layer (§3.2) ──────────────────────────────────────────────────
# Split the FFN weight matrices into N segments; index each segment with a
# different hash. Analogous to multi-head attention.
#
# Given FFN weights A: R^d → R^D and B: R^D → R^d, split into N pairs:
#   A_m: R^d → R^{D/N},  B_m: R^{D/N} → R^{d/N}
#
# For a token x with hashes k_1,...,k_N:
#   v = relu([A_{k1}(h), ..., A_{kN}(h)])
#   FFNMH(h) = [B_{k1}(v), ..., B_{kN}(v)]
#
# Multiple hashes reduce reliance on any single hash quality.
# Steadily improves over single-hash as N increases (Table 5: 23.58 → 23.28 PPL).

@dataclass
class MultiHashLayer:
    """MoE FFN with N independent hash functions, each selecting a weight segment (§3.2)."""
    K:          int             # number of expert modules per hash
    N:          int             # number of independent hashes (paper tests 2, 4, 8)
    d_model:    int
    d_ffn:      int             # total FFN hidden dim; each segment gets d_ffn // N
    hash_fns:   list[Callable[[int], int]]   # one routing fn per hash (token_id → expert_id)
    # weight segments: A_segments[hash_idx][expert_id], B_segments[hash_idx][expert_id]
    A_segments: list[list[np.ndarray]]
    B_segments: list[list[np.ndarray]]

    @property
    def segment_dim(self) -> int:
        return self.d_ffn // self.N   # D/N — intermediate dimension per hash segment

    def forward(self, token_id: int, h: np.ndarray) -> np.ndarray:
        """Compute MultiHash forward pass by concatenating N expert segments."""
        # collect N intermediate activations
        intermediate_parts: list[np.ndarray] = []
        for m in range(self.N):
            k_m = self.hash_fns[m](token_id)           # k_m = hash_m(x)
            A_km = self.A_segments[m][k_m]             # A_{k_m}: R^d → R^{D/N}
            intermediate_parts.append(A_km @ h)
        # concatenate and apply relu: v = relu([A_{k1}(h), ..., A_{kN}(h)])
        v = np.maximum(0.0, np.concatenate(intermediate_parts))   # shape (D,)
        # output: [B_{k1}(v_{:D/N}), ..., B_{kN}(v_{D-D/N:D})]
        output_parts: list[np.ndarray] = []
        seg = self.segment_dim
        for m in range(self.N):
            k_m = self.hash_fns[m](token_id)
            B_km = self.B_segments[m][k_m]             # B_{k_m}: R^{D/N} → R^{d/N}
            output_parts.append(B_km @ v[m * seg : (m + 1) * seg])
        return np.concatenate(output_parts)             # shape (d,)


# ── Load Balance Measurement (§3.1, §5.3.2) ─────────────────────────────────
# Zipfian token distribution makes perfect balance impossible; Balanced Hash
# improves load evenness. Paper notes balance matters for distributed training
# efficiency even when perplexity is similar (Table 3, rows 2–3).

def load_imbalance(routing_table: dict[int, int], token_freqs: dict[int, int], n_experts: int) -> float:
    """Measure load imbalance as coefficient of variation across expert buckets.

    Lower is better. A perfectly balanced assignment returns 0.0.
    """
    bucket_load = np.zeros(n_experts, dtype=np.float64)
    for token_id, freq in token_freqs.items():
        expert_id = routing_table.get(token_id, token_id % n_experts)
        bucket_load[expert_id] += freq
    mean_load = float(np.mean(bucket_load))
    if mean_load == 0:
        return 0.0
    return float(np.std(bucket_load) / mean_load)   # coefficient of variation


# ── Key Empirical Findings (§5.3) ────────────────────────────────────────────
# Structured as typed constants — these encode the paper's main experimental claims.

@dataclass(frozen=True)
class ExperimentResult:
    model:       str
    config:      str
    valid_ppl:   float   # validation perplexity (lower is better)

# Table 1 key rows: Hash Layer consistently beats Switch at same parameter count
PUSHSHIFT_64_MODULE_RESULTS: list[ExperimentResult] = [
    ExperimentResult("Baseline Transformer", "layers=11, d=1024, D=4096",   24.90),
    ExperimentResult("Switch Transformer",   "1x64, load_bal=0.1",          23.65),
    ExperimentResult("Hash Layer",           "1x64, balanced",              23.16),   # best at this size
]

# Table 3: hash function comparison — current token (balanced) beats all others
HASH_FUNCTION_COMPARISON: list[ExperimentResult] = [
    ExperimentResult("Hash Layer 1x64", "Balanced assignment",              23.16),
    ExperimentResult("Hash Layer 1x64", "Fixed random",                    23.22),
    ExperimentResult("Hash Layer 1x64", "Token clustering",                23.90),   # worse than random
    ExperimentResult("Hash Layer 1x64", "Dispersed Hash",                  23.17),   # ~= random
    ExperimentResult("Hash Layer 1x64", "Position only",                   25.07),   # no better than dense
    ExperimentResult("Hash Layer 1x64", "Bigrams",                         24.19),   # worse than unigram
    ExperimentResult("Hash Layer 1x64", "Previous token",                  24.16),   # similar to bigram
    ExperimentResult("Hash Layer 1x64", "Future token (Oracle)",            1.97),   # upper bound
]

# Table 5: MultiHash steadily improves over single-hash
MULTIHASH_RESULTS: list[ExperimentResult] = [
    ExperimentResult("Hash Layer",      "1x32, hashes=1",   23.58),
    ExperimentResult("MultiHash Layer", "1x32, hashes=2",   23.48),
    ExperimentResult("MultiHash Layer", "1x32, hashes=4",   23.38),
    ExperimentResult("MultiHash Layer", "1x32, hashes=8",   23.28),
]


# ── Switch Transformer Contrast (§4, §5.3.1) ─────────────────────────────────
# Switch Transformer (Fedus et al., 2021) routes using learned softmax over hidden states.
# It requires a load-balancing auxiliary loss term; the choice of coefficient matters
# (Table 9 shows a ~1 PPL range across different values).
# Hash Layers avoid all of this: no routing parameters, no auxiliary loss.

@dataclass
class SwitchRouterConceptual:
    """Conceptual model of Switch routing for contrast with Hash Layer (§2, §5.3.3).

    Switch uses the hidden state h̄ to compute a softmax score over K experts,
    then routes each token to the top-1 expert. Requires gradient through router
    and a load-balancing coefficient tuned on the validation set.
    """
    n_experts:    int
    d_model:      int
    load_balance: float   # auxiliary loss coefficient α; paper searches over {0, 0.01, 0.05, 0.1, 0.5}
    # learned router weights W_r: R^d → R^K
    W_r:          np.ndarray = field(default_factory=lambda: np.array([]))

    def __post_init__(self) -> None:
        if self.W_r.size == 0:
            self.W_r = np.random.randn(self.n_experts, self.d_model).astype(np.float32)

    def route(self, hidden: np.ndarray) -> int:
        """Select top-1 expert using learned router (no fixed table — learned each step)."""
        logits = self.W_r @ hidden
        return int(np.argmax(logits))   # top-1 selection (§2)


# ── BASE Layer Contrast (§5.3.4) ────────────────────────────────────────────
# BASE Layers (Lewis et al., 2021) use a linear assignment algorithm to balance load.
# They require two all-to-all communications per layer; Hash Layers skip the
# de-correlation step and achieve ~11% higher updates-per-second (§5.3.4).
# At 4.5B parameters, Hash outperforms BASE throughout training (Figure 2 right).

EFFICIENCY_GAIN_OVER_BASE: float = 0.11   # 11% more updates/second; §5.3.4


# ── Layer Position Effect (§5.3.1) ──────────────────────────────────────────
# Hash Layer on later decoder layers consistently outperforms earlier placement.
# Hypothesis: conditional compute (specialist routing) is most valuable after
# generic features are extracted in early layers.
# Figure 3 (right): placing on layer 9 (of 11) beats layer 1.

def expected_layer_benefit(layer_idx: int, n_layers: int) -> str:
    """Qualitative benefit of placing Hash Layer at a given decoder layer (§5.3.1, Figure 3)."""
    relative = layer_idx / n_layers
    if relative < 0.3:
        return "low — early layers extract generic features; routing distinctions are premature"
    elif relative < 0.7:
        return "moderate"
    else:
        return "high — later layers benefit most from token-specific specialization"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_balanced_hash_more_uniform() -> None:
    # Balanced hash produces lower load imbalance than random hash (Figure 4)
    vocab_size = 1000
    n_experts  = 16
    rng = np.random.default_rng(42)
    # Zipfian-ish frequencies: token 0 is most frequent
    freqs = {i: max(1, int(vocab_size / (i + 1))) for i in range(vocab_size)}

    balanced_table = build_balanced_routing_table(freqs, n_experts)
    # random table: just token_id mod n_experts
    random_table = {i: i % n_experts for i in range(vocab_size)}

    balanced_imbalance = load_imbalance(balanced_table, freqs, n_experts)
    random_imbalance   = load_imbalance(random_table,   freqs, n_experts)
    assert balanced_imbalance < random_imbalance, (
        f"balanced={balanced_imbalance:.3f} should be < random={random_imbalance:.3f}"
    )

def test_example_hash_layer_routing() -> None:
    # Each token always routes to the same expert (fixed routing table)
    d_model, d_ffn, n_experts = 8, 16, 4
    experts = [ExpertFFN(i, d_model, d_ffn) for i in range(n_experts)]
    routing_table = {tok: tok % n_experts for tok in range(100)}
    layer = HashLayer(experts=experts, routing_table=routing_table)

    token_a, token_b = 3, 5   # 3 % 4 == 3, 5 % 4 == 1 — distinct experts
    h = np.ones(d_model, dtype=np.float32)

    # same token always routes the same
    assert layer.route(token_a) == layer.route(token_a)
    # different tokens (that differ mod n_experts) route differently
    assert layer.route(token_a) != layer.route(token_b)
    # output shape matches d_model
    out = layer.forward(token_a, h)
    assert out.shape == (d_model,)

def test_example_multihash_forward_shape() -> None:
    # MultiHash forward produces output of shape (d_model,)
    d_model, d_ffn, K, N = 8, 16, 4, 2
    seg = d_ffn // N
    # build trivial weight segments
    A_segs = [[np.eye(seg, d_model, dtype=np.float32) for _ in range(K)] for _ in range(N)]
    B_segs = [[np.eye(d_model // N, seg, dtype=np.float32) for _ in range(K)] for _ in range(N)]
    def _hash0(tok: int, k: int = K) -> int:
        return tok % k
    def _hash1(tok: int, k: int = K) -> int:
        return (tok + 1) % k
    hash_fns: list[Callable[[int], int]] = [_hash0, _hash1]
    ml = MultiHashLayer(
        K=K, N=N, d_model=d_model, d_ffn=d_ffn,
        hash_fns=hash_fns,
        A_segments=A_segs,
        B_segments=B_segs,
    )
    h = np.ones(d_model, dtype=np.float32)
    out = ml.forward(token_id=5, h=h)
    assert out.shape == (d_model,)

def test_example_empirical_ordering() -> None:
    # Hash Layer consistently beats Switch at same parameter count (Table 1)
    switch_ppl = next(r.valid_ppl for r in PUSHSHIFT_64_MODULE_RESULTS if "Switch" in r.model)
    hash_ppl   = next(r.valid_ppl for r in PUSHSHIFT_64_MODULE_RESULTS if "Hash"   in r.model)
    assert hash_ppl < switch_ppl

def test_example_multihash_improves_with_n() -> None:
    # More hashes → lower perplexity (Table 5): values decrease as N increases
    ppls = [r.valid_ppl for r in MULTIHASH_RESULTS]
    assert ppls == sorted(ppls, reverse=True), "MultiHash PPL should decrease as N increases"

def test_example_layer_position_benefit() -> None:
    # Later layers classified as higher benefit
    assert "high" in expected_layer_benefit(9, 11)
    assert "low"  in expected_layer_benefit(1, 11)

def test_example_dispersed_hash_builds() -> None:
    # DispersedHash routing table assigns tokens within clusters to different experts
    cluster_assignment = {i: i % 3 for i in range(12)}
    dh = DispersedHash(cluster_assignment=cluster_assignment, n_experts=4)
    table = dh.build_routing_table()
    # all tokens get an assignment
    assert set(table.keys()) == set(range(12))
    # assignments are valid expert indices
    assert all(0 <= v < 4 for v in table.values())


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Transformer self-attention sublayer — standard architecture, not the paper's contribution
# uncovered: encoder-decoder seq2seq setup (ParlAI) — experiment infrastructure, not core contribution
# uncovered: Switch load-balancing loss formulation — auxiliary objective detail; Switch is a baseline
# uncovered: fine-tuning frozen-layer experiments (Appendix A) — secondary finding, not core contribution
# uncovered: Token Switch variant (§5.3.3) — hybrid of Switch + token routing; minor variant
# uncovered: BASE linear assignment algorithm — separate paper (Lewis et al. 2021), used only for comparison
# uncovered: Wikitext-103 dictionary-size experiments (Table 4) — vocabulary-size sensitivity study
# uncovered: distributed training all-to-all communication model — system-level detail, not algorithmic
# uncovered: mathematical proof that random hash interactions are negligible — existence argument (§4, ref [22])
