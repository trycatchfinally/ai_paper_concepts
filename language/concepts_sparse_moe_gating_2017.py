"""
Shazeer et al. (2017) — "Outrageously Large Neural Networks: The Sparsely-Gated
Mixture-of-Experts Layer"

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
from numpy.typing import NDArray

# ── Core types ────────────────────────────────────────────────────────────────

FloatArray = NDArray[np.float64]

@dataclass
class Expert:
    """
    A single feed-forward sub-network inside the MoE layer (§2).
    In the paper's experiments each expert has one ReLU hidden layer;
    input_dim == output_dim == 512, hidden_dim == 1024 (Appendix C).
    """
    w1: FloatArray   # shape (input_dim, hidden_dim)  — first weight matrix
    w2: FloatArray   # shape (hidden_dim, output_dim) — second weight matrix

    def forward(self, x: FloatArray) -> FloatArray:
        # E_i(x) = W2 * ReLU(W1 * x)  — paper calls this E_i (§2)
        h = np.maximum(0.0, x @ self.w1)   # ReLU activation
        return h @ self.w2


@dataclass
class GatingWeights:
    """
    Trainable parameters of the gating network (§2.1).
    Wg produces the routing logits; Wnoise scales per-component additive noise.
    """
    w_gate:  FloatArray   # shape (input_dim, n_experts) — paper: W_g
    w_noise: FloatArray   # shape (input_dim, n_experts) — paper: W_noise (noisy top-k only)


class MoEOutput(NamedTuple):
    y:             FloatArray   # weighted sum of selected expert outputs — paper eq. (1)
    gate_weights:  FloatArray   # sparse gate vector G(x) — shape (n_experts,)
    active_experts: list[int]   # indices where G(x)_i > 0


# ── Gating functions (§2.1) ───────────────────────────────────────────────────

def softmax(v: FloatArray) -> FloatArray:
    """Standard softmax; numerically stable via max subtraction."""
    e = np.exp(v - v.max())
    return e / e.sum()  # type: ignore[no-any-return]


def softplus(v: FloatArray) -> FloatArray:
    """Softplus(x) = log(1 + e^x); paper uses it to scale noise std (eq. 4)."""
    return np.log1p(np.exp(v))


def keep_top_k(v: FloatArray, k: int) -> FloatArray:
    """
    KeepTopK(v, k) — paper eq. (5).
    Zeroes out all but the k largest components by setting them to -inf
    before the downstream softmax, which maps -inf → 0 gate weight.
    """
    out = np.full_like(v, -np.inf)
    top_k_idx = np.argpartition(v, -k)[-k:]
    out[top_k_idx] = v[top_k_idx]
    return out


def softmax_gating(x: FloatArray, wg: GatingWeights) -> FloatArray:
    """
    Non-sparse baseline: G_sigma(x) = Softmax(x · W_g)  — paper eq. (2).
    Jordan & Jacobs (1994) originally proposed this form.
    Not used in the final MoE — included as a reference point.
    """
    return softmax(x @ wg.w_gate)


def noisy_top_k_gating(
    x: FloatArray,
    wg: GatingWeights,
    k: int,
    rng: np.random.Generator,
) -> FloatArray:
    """
    Sparsely-Gated MoE gating — paper eqs. (3)–(5).

    G(x) = Softmax(KeepTopK(H(x), k))
    H(x)_i = (x · W_g)_i + N(0,1) · Softplus((x · W_noise)_i)

    The Gaussian noise (sampled fresh each forward pass) serves two purposes:
      1. Load balancing: jitter prevents the same experts always winning.
      2. Smooth gradient signal for the load-balancing loss (Appendix A).
    Setting the result to -inf for non-top-k entries means softmax maps them
    to exactly 0, so those experts are never called — this is where the
    computational saving comes from.
    """
    logits  = x @ wg.w_gate                                    # (n_experts,)
    noise_scale = softplus(x @ wg.w_noise)                     # (n_experts,) — paper: Softplus term
    noise   = rng.standard_normal(logits.shape) * noise_scale  # H(x) additive noise
    h       = logits + noise                                    # H(x)
    sparse  = keep_top_k(h, k)                                 # zeroes all but top-k
    return softmax(sparse)                                      # G(x) — sparse, sums to 1


# ── MoE layer forward pass (§2, eq. 1) ───────────────────────────────────────

def moe_forward(
    x:       FloatArray,
    experts: list[Expert],
    wg:      GatingWeights,
    k:       int,
    rng:     np.random.Generator,
) -> MoEOutput:
    """
    Single-example MoE forward pass.

    y = sum_i  G(x)_i * E_i(x)                               — paper eq. (1)

    Key efficiency insight: wherever G(x)_i == 0 we skip computing E_i(x).
    With k=4 and n=4096 experts that means evaluating 0.1% of all experts
    per token — this is the "conditional computation" the paper delivers.
    """
    g = noisy_top_k_gating(x, wg, k, rng)                     # sparse gate weights
    active = [i for i, gi in enumerate(g) if gi > 0.0]        # paper: non-zero gate indices
    y = np.zeros(experts[0].w2.shape[1])
    for i in active:
        y += g[i] * experts[i].forward(x)                      # weighted expert sum
    return MoEOutput(y=y, gate_weights=g, active_experts=active)


# ── Load-balancing losses (§4 and Appendix A) ────────────────────────────────

def coefficient_of_variation(v: FloatArray) -> float:
    """CV(v) = std(v) / mean(v); measures imbalance across experts (§4)."""
    mean = v.mean()
    if mean == 0.0:
        return 0.0
    return float(v.std() / mean)


def importance(gate_batch: FloatArray) -> FloatArray:
    """
    Importance(X) = sum_{x in X} G(x)  — paper eq. (6).

    Batchwise sum of gate weights per expert.
    'Importance' tracks which experts get the largest total weight,
    not necessarily the most examples.
    gate_batch: shape (batch, n_experts)
    """
    return gate_batch.sum(axis=0)    # type: ignore[no-any-return]


def importance_loss(gate_batch: FloatArray, w_importance: float) -> float:
    """
    L_importance(X) = w_importance * CV(Importance(X))^2  — paper eq. (7).

    Penalises unequal importance; encourages all experts to matter equally
    by weight, but does not prevent one expert from seeing many tiny examples.
    """
    imp = importance(gate_batch)
    return w_importance * coefficient_of_variation(imp) ** 2


# ── Load-balancing: smooth Load estimator (Appendix A) ───────────────────────

def load_probability(
    x: FloatArray,
    wg: GatingWeights,
    k: int,
    h: FloatArray,           # pre-computed H(x) with noise already sampled
    i: int,                  # expert index we are estimating load for
) -> float:
    """
    P(x, i) — paper eq. (9).

    Probability that expert i would be in the top-k if we resampled only
    the noise on component i (all other noise samples fixed).  This gives
    a differentiable estimate of how many examples reach expert i.

    P(x, i) = Phi( ((x · W_g)_i - kth_excluding(H(x), k, i))
                   / Softplus((x · W_noise)_i) )

    where Phi is the standard normal CDF and kth_excluding(H, k, i) is the
    k-th highest value of H excluding component i.
    """
    noise_std = float(softplus(x @ wg.w_noise)[i])
    if noise_std == 0.0:
        return 0.0
    h_excl = np.delete(h, i)                         # drop component i
    kth_val = float(-np.partition(-h_excl, k - 1)[k - 1])  # k-th highest remaining
    logit_i = float((x @ wg.w_gate)[i])
    z = (logit_i - kth_val) / noise_std
    return float(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))  # standard normal CDF


def load_loss(
    load_estimates: FloatArray,  # shape (n_experts,) — Load(X) from eq. (10)
    w_load: float,
) -> float:
    """
    L_load(X) = w_load * CV(Load(X))^2  — paper eq. (11).

    Complements L_importance: where importance can be satisfied by a few heavy
    examples, load_loss penalises unequal *counts* of examples per expert.
    Both losses together drive expert utilisation toward uniform balance
    (see Table 6: CV collapses from ~3 to ~0.05 once either loss is applied).
    """
    return w_load * coefficient_of_variation(load_estimates) ** 2


# ── Hierarchical MoE (Appendix B) ────────────────────────────────────────────

@dataclass
class HierarchicalMoE:
    """
    Two-level MoE for very large expert counts (Appendix B).

    Architecture: a groups of b experts each.
    primary gating network: G_primary (chooses among a groups)
    secondary gating networks: G_1 … G_a  (choose among b experts within group)

    y_H = sum_{i,j}  G_primary(x)_i * G_i(x)_j * E_{i,j}(x)   — eq. (12)

    In practice the paper used branching factor 16 at level 1 (one group per GPU)
    so that each group's experts live on a single device (Appendix C).
    """
    n_groups:  int     # a — number of primary expert groups
    group_size: int    # b — experts per group
    k_primary: int     # top-k for primary gating
    k_secondary: int   # top-k for each secondary gating

    def n_experts(self) -> int:
        return self.n_groups * self.group_size


# ── Strictly balanced gating (Appendix F) ────────────────────────────────────

def batchwise_mask(
    gate_probs: FloatArray,   # shape (batch, n_experts) — G_sigma(x) for whole batch
    k: int,
) -> NDArray[np.bool_]:
    """
    M_batchwise(X, m) — paper eq. (18), alternate gating used in MT experiments.

    Instead of per-example top-k, keep the top m = k*|X|/n examples *per expert*
    across the batch, giving exactly equal load m on every expert.

    Used when hardware requires equal-sized batches per expert (Appendix F).
    Requires a learned threshold T at inference time (eq. 19) to approximate
    the batchwise decision without access to the full batch.
    """
    batch_size, n_experts = gate_probs.shape
    m = (k * batch_size) // n_experts          # examples allocated per expert
    mask = np.zeros_like(gate_probs, dtype=bool)
    for expert_idx in range(n_experts):
        col = gate_probs[:, expert_idx]
        top_m = np.argpartition(col, -m)[-m:]
        mask[top_m, expert_idx] = True
    return mask


# ── Shrinking batch problem and distributed solution (§3.1) ──────────────────

@dataclass
class DistributedMoEConfig:
    """
    Parameters that govern the shrinking-batch mitigation strategy (§3.1).

    With n experts, k active per example, and batch size b, each expert
    receives only kb/n examples — far below GPU-efficient batch sizes.

    Solution: combine batches across d data-parallel devices so each expert
    sees kbd/n examples.  Add convolutional batching (T timesteps at once)
    to multiply further by T.

    Paper target: "trillion-parameter model on a trillion-word corpus"
    achieved by scaling d proportionally to n (§3.1).
    """
    n_experts:    int    # total expert count
    k_active:     int    # experts active per example (paper: k=4 in LM experiments)
    batch_per_gpu: int   # examples per device before combining
    n_devices:    int    # d — data-parallel replicas (also model-parallel expert shards)
    n_timesteps:  int    # T — unrolled time steps batched convolutionally

    def effective_expert_batch(self) -> float:
        """kbd/n after combining across devices; multiply by T for convolutional trick."""
        return (self.k_active * self.batch_per_gpu * self.n_devices) / self.n_experts

    def expert_batch_with_conv(self) -> float:
        return self.effective_expert_batch() * self.n_timesteps


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_noisy_top_k_sparsity() -> None:
    # Demonstrate that exactly k experts receive non-zero weight from the gating function.
    rng = np.random.default_rng(0)
    n_experts = 16
    d = 32
    wg = GatingWeights(
        w_gate=rng.standard_normal((d, n_experts)),
        w_noise=rng.standard_normal((d, n_experts)),
    )
    x = rng.standard_normal(d)
    k = 4
    g = noisy_top_k_gating(x, wg, k, rng)
    active = int((g > 0).sum())
    assert active == k, f"expected {k} active experts, got {active}"
    assert abs(g.sum() - 1.0) < 1e-9, "gate weights must sum to 1"


def test_example_moe_forward_skips_inactive() -> None:
    # Verify that only the k active experts contribute to the output.
    rng = np.random.default_rng(1)
    n_experts = 8
    d_in, d_hid, d_out = 16, 32, 16
    experts = [
        Expert(
            w1=rng.standard_normal((d_in, d_hid)),
            w2=rng.standard_normal((d_hid, d_out)),
        )
        for _ in range(n_experts)
    ]
    wg = GatingWeights(
        w_gate=rng.standard_normal((d_in, n_experts)),
        w_noise=rng.standard_normal((d_in, n_experts)),
    )
    x = rng.standard_normal(d_in)
    k = 2
    result = moe_forward(x, experts, wg, k, rng)
    assert len(result.active_experts) == k
    assert result.y.shape == (d_out,)


def test_example_importance_loss_uniform() -> None:
    # When all gate weights are equal, importance CV == 0 and L_importance == 0.
    n_experts, batch = 8, 32
    uniform_gates = np.full((batch, n_experts), 1.0 / n_experts)
    loss = importance_loss(uniform_gates, w_importance=0.1)
    assert abs(loss) < 1e-9, f"expected 0, got {loss}"


def test_example_importance_loss_skewed() -> None:
    # Concentrated gating (one expert gets all weight) produces large L_importance.
    rng = np.random.default_rng(2)
    n_experts, batch = 8, 32
    skewed = np.zeros((batch, n_experts))
    skewed[:, 0] = 1.0          # expert 0 gets all weight
    loss = importance_loss(skewed, w_importance=0.1)
    assert loss > 0.0, "skewed gating should produce positive loss"


def test_example_effective_expert_batch() -> None:
    # Reproduce the paper's scaling claim: adding devices multiplies expert batch size.
    # With n=4096 experts, k=4, batch=300k words across d=16 GPUs:
    cfg = DistributedMoEConfig(
        n_experts=4096, k_active=4, batch_per_gpu=18750,  # ~300k/16
        n_devices=16, n_timesteps=20,
    )
    eb = cfg.effective_expert_batch()
    # Each expert should see O(kb*d/n) = 4*18750*16/4096 ≈ 293 examples
    assert eb > 200, f"expert batch too small: {eb:.1f}"
    # With convolutional trick (20 timesteps), multiply further
    assert cfg.expert_batch_with_conv() > eb


def test_example_batchwise_mask_balanced() -> None:
    # Every expert receives exactly m examples under the batchwise mask.
    rng = np.random.default_rng(3)
    batch, n_experts, k = 64, 8, 2
    probs = rng.dirichlet(np.ones(n_experts), size=batch)   # shape (64, 8)
    mask = batchwise_mask(probs, k)
    m = (k * batch) // n_experts      # expected examples per expert
    expert_counts = mask.sum(axis=0)
    assert all(c == m for c in expert_counts), f"unequal expert counts: {expert_counts}"


def test_example_hierarchical_moe_expert_count() -> None:
    # Paper: branching factor 16 groups × 256 experts/group = 4096 total.
    h = HierarchicalMoE(n_groups=16, group_size=256, k_primary=2, k_secondary=2)
    assert h.n_experts() == 4096


def test_example_coefficient_of_variation() -> None:
    # CV of uniform vector is 0; CV of concentrated vector is large.
    uniform = np.ones(8)
    assert abs(coefficient_of_variation(uniform)) < 1e-9
    skewed = np.array([8.0] + [0.0] * 7)
    # std/mean is undefined when mean is 0 (div-by-zero guard returns 0)
    assert coefficient_of_variation(np.zeros(8)) == 0.0
    assert coefficient_of_variation(skewed) > 0.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: back-propagation through gating — derivation of gradients w.r.t.
#     W_g and W_noise is described but not novel enough to model beyond the
#     forward-pass already shown; standard autograd handles it.
# uncovered: LSTM layers wrapping the MoE — LSTM internals are not the paper's
#     contribution; the MoE layer is.
# uncovered: importance-sampling softmax training — used to make the vocabulary
#     softmax tractable on large LM benchmarks; peripheral to the MoE mechanism.
# uncovered: factored Adam optimizer (Appendix D) — memory optimization that
#     replaces full second-moment matrix with row/column outer-product; related
#     to later Adafactor work but not core to the MoE idea.
# uncovered: attention function variant (Appendix G) — multiplicative vs. additive
#     attention; minor infrastructure change, not related to the MoE contribution.
# uncovered: expert specialisation analysis (Appendix E, Table 9) — qualitative
#     observation; not representable as a generalisable code structure.
# uncovered: mathematical proofs for load estimator differentiability (Appendix A
#     derivation of P(x,i)) — proof is notation-heavy; the CDF formula is captured
#     in load_probability() above.
