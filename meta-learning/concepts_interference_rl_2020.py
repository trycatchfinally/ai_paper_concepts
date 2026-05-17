"""
Liu, White, Yao, White (2020) — "Towards a practical measure of interference for reinforcement learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
import numpy as np


# ── Motivation ────────────────────────────────────────────────────────────────
# §1: RL agents suffer from catastrophic interference because:
# (a) temporally correlated observations — sequential data, not i.i.d.
# (b) non-stationary observation sequence — policy changes during learning
# (c) non-stationary targets — TD learning uses own estimates as targets
# Without a clear measure, claims like "replay/target-networks mitigate interference"
# could not be empirically tested. This paper provides that measure.

@dataclass
class InterferenceProblemSetup:
    """
    §1: RL interference differs from supervised-learning forgetting.
    Supervised: fixed label distribution, so test-set loss is an unambiguous measure.
    Control: the performance measure (value of the policy) changes as the policy changes.
    Need a policy-independent performance anchor to define interference.
    """
    state_dim:   int
    action_dim:  int
    gamma:       float = 0.99   # discount factor


# ── Optimality Residual (OR) ──────────────────────────────────────────────────
# §4: the key insight — measure distance from Q^*(s,a) rather than from Q^π(s,a).
# Q^*(s,a) does not change as the policy changes → provides a stable anchor.
# OR(θ, (s,a)) = Q*(s,a) - Q^{π_θ}(s,a)  (always non-negative because π* is optimal)
# Distribution d(s,a) weights the importance of each state-action pair.

def optimality_residual(
    q_star:  np.ndarray,   # Q*(s,a) — optimal action-values (shape: [S, A])
    q_pi:    np.ndarray,   # Q^{π_θ}(s,a) — current policy's action-values (shape: [S, A])
    weights: np.ndarray,   # d(s,a) — state-action importance distribution (shape: [S, A])
) -> float:
    """
    §4: Optimality Residual = weighted distance of current policy from optimal.
    OR(θ) = E_{(s,a) ~ d}[Q*(s,a) - Q^{π_θ}(s,a)]
    Always non-negative; OR → 0 iff Q^{π_θ} → Q*.
    """
    per_state_or = q_star - q_pi   # component-wise: non-negative because π* is optimal
    weights_norm = weights / (weights.sum() + 1e-12)
    return float(np.sum(weights_norm * per_state_or))


# ── Expected Interference (EI) ────────────────────────────────────────────────
# §4: interference = change in OR after a mini-batch update.
# EI_t = E_{(s,a) ~ d}[OR(θ_{t+1}, (s,a)) - OR(θ_t, (s,a))]
#       = E_{(s,a) ~ d}[Q^{π_{θ_t}}(s,a) - Q^{π_{θ_{t+1}}}(s,a)]
# Positive EI → the update degraded performance; negative EI → improvement.
# EI is signed: averaging over time can cancel out catastrophic steps.

def expected_interference(
    or_before: float,   # OR(θ_t)   — before the mini-batch update
    or_after:  float,   # OR(θ_{t+1}) — after the mini-batch update
) -> float:
    """
    §4: EI = OR after − OR before. Positive → interference (performance worsened).
    Negative → positive generalization (performance improved).
    """
    return or_after - or_before


# ── Expected Tail Interference (ETI) ──────────────────────────────────────────
# §4: summary statistic — average of the top 10% largest EI values over a window.
# Captures catastrophic episodes even when they are rare:
# if 90% of steps have zero interference and 10% are catastrophic, the mean is
# 10× smaller than the damage actually done in those worst steps.
# ETI = CVaR at α=0.10 — Conditional Value at Risk at the 90th percentile.

def expected_tail_interference(
    ei_history: np.ndarray,   # EI values over a time window
    alpha:      float = 0.10, # tail fraction (paper uses 0.10 → top 10%)
) -> float:
    """
    §4: ETI = average of the top-α fraction of EI values over the evaluation window.
    High ETI → catastrophic interference occurred in at least α of all steps.
    """
    threshold = np.percentile(ei_history, (1.0 - alpha) * 100.0)
    tail      = ei_history[ei_history >= threshold]
    return float(np.mean(tail)) if len(tail) > 0 else 0.0


# ── Interference Dispersion (IQR) ─────────────────────────────────────────────
# §4: second summary statistic — interquartile range of EI distribution.
# ETI measures peak severity; IQR measures variability.
# High IQR → updates alternate between large positive and large negative values
#            (unstable optimization landscape).

def interference_dispersion(
    ei_history: np.ndarray,   # EI values over the evaluation window
) -> float:
    """§4: Interference Dispersion = 75th percentile − 25th percentile of EI."""
    p75 = float(np.percentile(ei_history, 75))
    p25 = float(np.percentile(ei_history, 25))
    return p75 - p25


# ── Two-Rooms environment structure ───────────────────────────────────────────
# §3: controlled environment designed to induce room-crossing interference.
# Room 1: agent should navigate up/right.  Room 2: agent should navigate down/left.
# Tile-coding: separate features per room → zero interference across rooms.
# DQN: shared neural network → generalizes across rooms → catastrophic interference.
# Key finding: DQN with RMSProp never recovers room-1 policy after extended room-2 training.

@dataclass
class TwoRoomsDesign:
    """§3: two-room environment — interference is induced by reversed optimal directions."""
    room1_optimal:  str = "up/right"    # direction of optimal policy in room 1
    room2_optimal:  str = "down/left"   # direction of optimal policy in room 2
    shared_input:   str = "(x, y, room_id)"  # DQN sees same input form both rooms
    note: str = (
        "overlap in inputs for two rooms forces shared network to generalize cross-room; "
        "tile-coding encodes rooms independently — near-zero interference in room 1 "
        "while learning room 2, because features don't overlap"
    )


# ── Target network frequency as dominating factor ─────────────────────────────
# §5: systematic sweep across hyperparameters.
# Batch size, buffer size, and network size had small impact on interference.
# Target network update frequency dominated: lower frequency → more interference in
# Cart-pole; in Two-Rooms, target networks improved stable performance at cost of
# reduced sample efficiency.
# Implication: target networks affect interference differently depending on environment.

@dataclass
class HyperparamImpactFindings:
    """§5: summary of which hyperparameters dominate interference."""
    batch_size_impact:        str = "small"
    buffer_size_impact:       str = "small"
    network_size_impact:      str = "small"
    target_network_impact:    str = "dominating factor"
    target_network_caveat:    str = (
        "effect direction depends on environment: "
        "increases interference in Cart-pole, reduces it in Two-Rooms"
    )


# ── Layer-wise interference: VLN vs RLN ───────────────────────────────────────
# §5 (Appendix): interference measured separately in different network layers.
# Method: stochastic block coordinate descent (SBCD) — freeze all layers except one,
# update only that block, measure EI from that update alone.
#
# Findings:
# VLN (value last-layer network): very high interference — updating the final layer
#   (linear mapping from representation to Q-values) is the main source of interference.
# RLN (representation network): much lower interference — internal layers are robust.
# Implication: mitigation strategies should focus on the output layer, not the representation.

@dataclass
class LayerWiseInterferenceFindings:
    """§5 Appendix: layer-specific interference measured via stochastic block coordinate descent."""
    vln_interference: str = "significantly higher — value last-layer network (output weights)"
    rln_interference: str = "much lower — representation network (internal layers)"
    method:           str = "stochastic block coordinate descent (SBCD) — freeze all but one block"
    implication:      str = (
        "future mitigation should target (1) the last layer specifically, "
        "and (2) representation learning that makes the last-layer update robust"
    )


# ── Approximate Expected Interference (AEI) via TD errors ─────────────────────
# §6: EI is expensive to compute — requires Monte Carlo rollouts for Q^π(s,a).
# Practical proxy: change in |TD error| as a surrogate for change in Bellman error.
# Upper bound (Lemma 1 / Theorem 1): OR is bounded by the Bellman error weighted by
# concentration coefficients.
# AEI ≈ E_{(s,a) ~ μ̂}[|δ(θ_{t}; s,a,r,s')| - |δ(θ_{t-1}; s,a,r,s')|]
#
# Bias-variance decomposition shows: Bellman error = TD error − noise_variance.
# In deterministic environments, noise_variance = 0; in stochastic ones, the
# difference in noise_variance across two consecutive steps is approximately zero.

def td_error(
    r:        float,        # observed reward
    q_next:   float,        # max_{a'} Q_θ(s', a') — next-state value
    q_curr:   float,        # Q_θ(s, a) — current Q estimate
    gamma:    float = 0.99,
) -> float:
    """δ(θ; s,a,r,s') = r + γ max_{a'} Q_θ(s', a') - Q_θ(s, a) — semi-gradient TD error."""
    return r + gamma * q_next - q_curr


def approximate_expected_interference(
    td_errors_before: np.ndarray,   # |δ(θ_t)|     for each transition in buffer
    td_errors_after:  np.ndarray,   # |δ(θ_{t+1})| for same transitions after update
) -> float:
    """
    §6: AEI = mean change in |TD error| over sampled buffer transitions.
    Positive → update worsened Bellman errors (interference).
    Negative → update improved them (positive generalization).
    """
    return float(np.mean(np.abs(td_errors_after) - np.abs(td_errors_before)))


# ── Three sampling strategies for AEI ─────────────────────────────────────────
# §6.1: quality of AEI depends on sampling distribution μ̂ approximating d.
# Three practical strategies differ in how they build and sample the buffer.

class SamplingStrategy:
    RECENT_BUFFER     = "recent_buffer"
    # Sample from the most recent K transitions only.
    # Simple; biased toward the current distribution; may miss interference to old states.

    RESERVOIR_BUFFER  = "reservoir_buffer"
    # Maintain reservoir of past transitions for approximately uniform coverage of history.
    # Better coverage; empirically most effective at approximating EI (§6.2).

    REWEIGHTED_RESERVOIR = "reweighted_reservoir"
    # Reservoir transitions reweighted by (1-γ) * γ^t to approximate discounted future
    # state distribution.  Reduces variance of the approximation.


@dataclass
class AEIConfig:
    """§6: configuration for approximate expected interference computation."""
    n_transitions:      int              # number of transitions sampled for AEI
    strategy:           str = SamplingStrategy.RESERVOIR_BUFFER
    gamma:              float = 0.99     # discount factor for reweighted reservoir


# ── Performance measures and their correlations ───────────────────────────────
# §5: four performance measures evaluated against ETI and Interference Dispersion.
# All correlations expected negative: high interference ↔ low performance.

@dataclass
class PerformanceMeasures:
    """§5: performance measures used to validate interference measures via Kendall rank correlation."""
    # AER = Average of offline expected return across second half of training steps
    aer_online:  float   # exponential moving average of episode returns (online)
    aer_offline: float   # Monte Carlo rollouts with frozen policy (offline)
    stability:   float   # fraction of consecutive steps above a performance threshold
    sample_eff:  float   # 1 − sample complexity (steps to first reach threshold for k=500 steps)
    stable_aer:  float   # β * AER + (1-β) * expected return below 10th percentile


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_optimality_residual() -> None:
    # §4: OR is zero when the policy is optimal; increases as it degrades
    q_star = np.array([[2.0, 1.0], [1.5, 0.5]])   # 2 states, 2 actions
    q_pi   = np.array([[2.0, 1.0], [1.5, 0.5]])   # optimal policy
    weights = np.ones((2, 2)) / 4.0
    or_val = optimality_residual(q_star, q_pi, weights)
    assert abs(or_val) < 1e-9   # zero when optimal

    q_pi_subopt = np.array([[1.5, 1.0], [1.0, 0.5]])   # suboptimal
    or_sub = optimality_residual(q_star, q_pi_subopt, weights)
    assert or_sub > 0.0


def test_example_expected_tail_interference() -> None:
    # §4: ETI captures catastrophic steps even when average EI is near zero
    rng = np.random.default_rng(42)
    ei = np.concatenate([
        rng.normal(0.0, 0.01, 900),    # 90% near-zero interference
        rng.normal(1.0, 0.1,  100),    # 10% catastrophic interference
    ])
    eti = expected_tail_interference(ei, alpha=0.10)
    mean_ei = float(np.mean(ei))
    assert eti > mean_ei   # ETI >> mean when catastrophic tail exists


def test_example_interference_dispersion() -> None:
    # §4: IQR captures oscillating updates
    stable_ei = np.zeros(100)   # no variability
    variable_ei = np.concatenate([np.full(50, -1.0), np.full(50, 1.0)])
    assert interference_dispersion(stable_ei) < interference_dispersion(variable_ei)


def test_example_aei_sign() -> None:
    # §6: AEI should have same sign as EI — positive means interference, negative improvement
    before = np.array([1.0, 0.5, 0.8])   # TD errors before update
    after_worse  = np.array([1.5, 0.9, 1.1])   # errors increased → interference
    after_better = np.array([0.5, 0.2, 0.3])   # errors decreased → positive generalization
    assert approximate_expected_interference(before, after_worse)  > 0.0
    assert approximate_expected_interference(before, after_better) < 0.0


def test_example_two_rooms_tile_vs_dqn() -> None:
    # §3: tile-coding EI in room 1 is zero while learning room 2;
    # DQN EI in room 1 is positive while learning room 2 (interference)
    tile_ei_in_room1 = np.zeros(10)    # no shared features → no interference
    dqn_ei_in_room1  = np.array([0.3, 0.5, 0.8, 0.6, 0.4, 0.7, 0.9, 0.5, 0.3, 0.6])
    assert expected_tail_interference(tile_ei_in_room1) < expected_tail_interference(dqn_ei_in_room1)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Lemma 1 / Theorem 1 proofs — bound on OR via Bellman error using
#            concentration coefficients; extended from Lemma 4.3 and Theorem 5.3
#            of prior work into the action-value setting; algebra-heavy, no new structure
# uncovered: Kendall's Rank-Correlation Coefficient formula (Appendix) — used to
#            compare interference and performance rankings across agents; standard stat
# uncovered: full hyperparameter sweep details (Appendix) — batch sizes, buffer sizes,
#            target network frequencies, network sizes for Two-Rooms and Cart-pole
# uncovered: sensitivity of direct-estimation approaches (Appendix) — shows that
#            estimating ΔQ^π directly with sampled rollouts fails due to accuracy requirements
# uncovered: Cart-pole environment details — used because deep RL agents are known to
#            fail or learn unstable policies; validates interference measures in a setting
#            where instability is prominent
