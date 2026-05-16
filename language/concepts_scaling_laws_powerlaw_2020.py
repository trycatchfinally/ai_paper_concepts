"""
Kaplan et al. (2020) — "Scaling Laws for Neural Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

# ── Core Scaling Variables ───────────────────────────────────────────────────────

# paper §1.2 (Notation): the three primary axes of scale

# N  = number of non-embedding model parameters
# D  = dataset size in tokens
# C  = total non-embedding training compute ≈ 6 * N * B * S
#        where B = batch size, S = training steps (parameter updates)
# L  = cross-entropy loss (in nats)


class ScalingAxes(NamedTuple):
    """The three independently scalable factors (§1, §2)."""
    N: int    # model parameters, excluding embedding matrices
    D: int    # dataset size in tokens
    C: float  # compute in PF-days  (1 PF-day = 8.64e19 FLOPs)


# ── Power-Law Loss Equations ─────────────────────────────────────────────────────

# paper §1.2: the three fundamental single-variable scaling laws

# Empirical exponents (Table 1 in paper §1.2, §2):
ALPHA_N:    float = 0.076   # loss exponent for model size
ALPHA_D:    float = 0.095   # loss exponent for dataset size
ALPHA_C:    float = 0.050   # loss exponent for compute (C_min)

# Critical scale constants (calibrated on WebText2, BPE vocab 50257):
N_C:        float = 8.8e13  # critical parameter count (non-embedding)
D_C:        float = 5.4e13  # critical dataset size in tokens
C_C_MIN:    float = 3.1e8   # critical compute in PF-days


def loss_from_params(N: int) -> float:
    """L(N) = (N_c / N)^alpha_N  — Eq. (1.1), model-limited regime."""
    return float((N_C / N) ** ALPHA_N)


def loss_from_data(D: int) -> float:
    """L(D) = (D_c / D)^alpha_D  — Eq. (1.2), data-limited regime."""
    return float((D_C / D) ** ALPHA_D)


def loss_from_compute(C_min: float) -> float:
    """L(C_min) = (C_c_min / C_min)^alpha_C  — Eq. (1.3), compute-limited regime."""
    return float((C_C_MIN / C_min) ** ALPHA_C)


# ── Joint Model + Data Scaling ───────────────────────────────────────────────────

def loss_nd(N: int, D: int) -> float:
    """L(N, D) — joint early-stopped loss (§1.2, Eq. after Eq. 1.2).

    Combines the model-size and data-size power laws:
      L(N, D) = [(N_c/N)^(alpha_N/alpha_D) + D_c/D]^alpha_D

    Predicts the loss when a model of size N is trained to early stopping on D tokens.
    """
    inner = (N_C / N) ** (ALPHA_N / ALPHA_D) + (D_C / D)
    return float(float(inner) ** ALPHA_D)


# ── Training Curve Fit ───────────────────────────────────────────────────────────

# paper §1.2, §3.3: learning curves follow a power law after an initial transient

S_C:    float = 2.1e3   # critical steps constant
ALPHA_S: float = 0.76   # loss exponent for training steps


def loss_ns(N: int, S_min: int) -> float:
    """L(N, S) = (N_c/N)^alpha_N + (S_c/S_min)^alpha_S  — §3.3, Eq. (1.4).

    S_min is the number of steps when training at large-batch (gradient-noise) limit.
    Allows extrapolating a training run's final loss from early steps.
    """
    return float((N_C / N) ** ALPHA_N) + float((S_C / S_min) ** ALPHA_S)


# ── Optimal Compute Allocation ───────────────────────────────────────────────────

@dataclass
class OptimalAllocation:
    """Optimal model size, batch size, and steps given a fixed compute budget (§1.2, §4).

    Key finding: most added compute should go to larger models, not more data.
    Empirically: N ∝ C^0.73, B ∝ C^0.24, S ∝ C^0.03.
    """
    C_min:   float  # compute budget in PF-days

    @property
    def optimal_N(self) -> float:
        """Optimal model size (non-embedding params) — §4, N ∝ C_min^(alpha_C/alpha_N)."""
        return float(C_C_MIN * float((self.C_min / C_C_MIN) ** (ALPHA_C / ALPHA_N)))

    @property
    def optimal_B(self) -> float:
        """Optimal batch size in tokens — §4, B ∝ C_min^(alpha_C/alpha_B)."""
        ALPHA_B: float = 0.21  # batch exponent (§4)
        return float(2e8 * float((self.C_min / C_C_MIN) ** (ALPHA_C / ALPHA_B)))

    @property
    def optimal_S(self) -> float:
        """Optimal number of parameter update steps — §4, S ∝ C_min^(alpha_C/alpha_S)."""
        return float((self.C_min / C_C_MIN) ** (ALPHA_C / ALPHA_S))


# ── Critical Batch Size ──────────────────────────────────────────────────────────

B_STAR:  float = 2e8   # tokens; gradient noise scale constant (§5.1)
ALPHA_B: float = 0.21  # batch exponent


def critical_batch_size(L: float) -> float:
    """B_crit(L) = B_* / L^(1/alpha_B)  — §1.2, §5.1.

    The critical batch size is the batch size at which the speed–efficiency tradeoff
    is roughly optimal. Below B_crit, more parallelism is free; above it, marginal
    returns fall.
    """
    return float(B_STAR / float(L ** (1.0 / ALPHA_B)))


# ── Transformer Parameter Count ──────────────────────────────────────────────────

def transformer_param_count(
    n_layer:  int,
    d_model:  int,
    d_attn:   int | None = None,
    d_ff:     int | None = None,
) -> int:
    """Approximate non-embedding parameter count N (§2.1, Table 1).

    N ≈ 2 * d_model * n_layer * (2*d_attn + d_ff)
      = 12 * n_layer * d_model^2    (with standard d_attn = d_ff/4 = d_model)
    """
    da = d_attn if d_attn is not None else d_model
    df = d_ff   if d_ff   is not None else 4 * d_model
    return 2 * d_model * n_layer * (2 * da + df)


def compute_per_token(N: int) -> float:
    """C_forward ≈ 2N FLOPs per token (forward pass, non-embedding) (§2.1).

    Full training compute: C ≈ 6 * N * B * S  (forward + backward).
    """
    return 2.0 * N


# ── Examples ─────────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_power_law_loss_functions() -> None:
    # larger N gives lower loss; loss is a decreasing power law (§2)
    assert loss_from_params(1_000_000) > loss_from_params(1_000_000_000)
    assert loss_from_data(1_000_000) > loss_from_data(1_000_000_000)
    assert loss_from_compute(1.0) > loss_from_compute(1000.0)


def test_example_joint_nd_loss() -> None:
    # holding N fixed while increasing D improves loss, but with diminishing returns (§3.2)
    N = 10**9
    loss_small_data = loss_nd(N, D=10**10)
    loss_large_data = loss_nd(N, D=10**12)
    assert loss_small_data > loss_large_data


def test_example_optimal_allocation_prefers_larger_model() -> None:
    # paper §4 key finding: as compute increases, optimal strategy is to scale N more than S
    small_budget = OptimalAllocation(C_min=1.0)
    large_budget = OptimalAllocation(C_min=1000.0)
    # N scales as ~C^0.73 while S scales as ~C^0.03
    n_ratio = large_budget.optimal_N / small_budget.optimal_N
    s_ratio = large_budget.optimal_S / small_budget.optimal_S
    assert n_ratio > s_ratio  # model size grows much faster than training steps


def test_example_critical_batch_size_decreases_with_loss() -> None:
    # B_crit grows as loss falls (better-trained model tolerates larger batches) (§5.1)
    b_early = critical_batch_size(L=3.0)   # early training, high loss
    b_late  = critical_batch_size(L=1.5)   # later training, lower loss
    assert b_late > b_early


def test_example_transformer_param_count() -> None:
    # GPT-3 175B: 96 layers, d_model=12288 → ~175B non-embedding params (§2.1)
    N = transformer_param_count(n_layer=96, d_model=12288)
    assert abs(N - 175_000_000_000) / 175_000_000_000 < 0.05


def test_example_doubling_params_reduces_loss() -> None:
    # doubling N reduces loss by factor 2^(-alpha_N) ≈ 0.95 (§1.2)
    N = 10**9
    loss_base   = loss_from_params(N)
    loss_double = loss_from_params(2 * N)
    ratio = loss_double / loss_base
    expected = 2 ** (-ALPHA_N)
    assert abs(ratio - expected) < 0.001


# ── Uncovered ─────────────────────────────────────────────────────────────────────
# uncovered: LSTM and recurrent Transformer comparisons — follow similar laws but with different constants; architectural detail
# uncovered: per-token loss breakdown — distributional analysis, not algorithmically interesting
# uncovered: gradient noise scale measurement procedure — experimental methodology from McCandlish et al. 2018
# uncovered: transfer loss offset (§3.4) — qualitative observation; the constant penalty isn't modeled here
# uncovered: theoretical derivation of power-law functional form (§5.4) — mathematical argument; code doesn't add insight
