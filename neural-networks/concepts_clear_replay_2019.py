"""
Rolnick, Ahuja et al. (2019) — "Experience Replay for Continual Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
import numpy as np


# ── Core Argument ─────────────────────────────────────────────────────────────
# §Introduction: EWC and Progressive Networks are the dominant continual learning
# methods, but both rely on task identity. CLEAR is:
#   (1) simpler — replay buffer only; no Fisher computation, no column growth
#   (2) more general — does NOT require task boundaries or task IDs
#   (3) more effective — outperforms EWC and Progress & Compress
# Key insight: experience replay buffers (common in DRL for data efficiency)
# also happen to be powerful forgetting prevention tools when used for ALL past tasks.


# ── Catastrophic Forgetting vs Interference ───────────────────────────────────
# §Results §3.1: two distinct phenomena, often conflated.
# Catastrophic forgetting: network overwrites old skill with new one.
# Interference: tasks are mutually incompatible or helpful (constructive / destructive).
# CLEAR experiment: DMLab tasks show minimal interference but large forgetting.
# Implication: address forgetting first; interference is secondary.

@dataclass(frozen=True)
class ForgettingVsInterference:
    """§3.1: conceptual distinction between forgetting and interference."""
    forgetting:           str = "new training overwrites old task parameters"
    constructive_interf:  str = "tasks share useful features; simultaneous > separate"
    destructive_interf:   str = "tasks conflict; one hurts the other"
    observation:          str = "DMLab tasks: minimal interference, large forgetting"
    implication:          str = "forgetting is primary problem to address"


# ── Plasticity-Stability Dilemma ─────────────────────────────────────────────
# §Introduction: any continual learning system must balance:
# Plasticity: acquiring new knowledge quickly.
# Stability: preserving old knowledge.
# Naive replay (full off-policy): high stability but loses plasticity if ratio off.
# Naive on-policy (no replay): high plasticity but catastrophic forgetting.
# CLEAR: mix on-policy (new experience) + off-policy (replay) to balance both.

class LearningMode(str):
    ON_POLICY  = "on_policy"    # learn from fresh environment interactions → plasticity
    OFF_POLICY = "off_policy"   # learn from replay buffer → stability


# ── CLEAR Architecture ────────────────────────────────────────────────────────
# §3 CLEAR method: distributed actor-critic (IMPALA/V-trace) with replay.
# Two components:
#   (a) on-policy learning from new experiences (plasticity)
#   (b) off-policy learning from replay (stability)
# Plus: behavioral cloning from past self (additional stability via KL constraint).
# Implemented on top of IMPALA: multiple actors feed a single learner.

@dataclass
class CLEARSystem:
    """CLEAR: Continual Learning with Experience And Replay (§3)."""
    replay_buffer_size:   int     # M; stores all past experiences
    replay_fraction:      float   # fraction of minibatch from replay (paper: 0.5)
    # Architecture: IMPALA-style (multiple actors, single learner)
    # Actors asynchronously update weights from learner; feed fresh + replay experience


# ── Replay Buffer ─────────────────────────────────────────────────────────────
# §3: buffer stores ALL past experiences, not just one task's.
# Sampled randomly (uniform); no prioritization in base CLEAR.
# Size M may be constrained; paper tests CLEAR with limited buffer.
# Key finding (§Results): constrained buffer (random discard) performs almost
# as well as unbounded buffer — forgetting prevention is robust to capacity.

@dataclass
class ExperienceReplayBuffer:
    """§3: buffer for all past experience from all tasks."""
    capacity:    int      # M; number of transitions
    # each entry: (observation, action, reward, done, hidden_state, task_info)
    buffer:      list[tuple[np.ndarray, np.ndarray, float, bool, np.ndarray]] = \
                 field(default_factory=list)

    def add(
        self,
        obs:    np.ndarray,
        action: np.ndarray,
        reward: float,
        done:   bool,
        hidden: np.ndarray,
    ) -> None:
        """Add transition; randomly discard when buffer full (§3)."""
        if len(self.buffer) >= self.capacity:
            # Random discard policy (§Results: works as well as unbounded)
            discard_idx = int(np.random.randint(0, self.capacity))
            self.buffer[discard_idx] = (obs, action, reward, done, hidden)
        else:
            self.buffer.append((obs, action, reward, done, hidden))

    def sample(self, batch_size: int) -> list[tuple[np.ndarray, np.ndarray, float, bool, np.ndarray]]:
        """Sample uniformly from all stored experience."""
        idxs = np.random.randint(0, len(self.buffer), size=batch_size)
        return [self.buffer[i] for i in idxs]


# ── V-Trace Off-Policy Correction ────────────────────────────────────────────
# §3: CLEAR uses V-Trace (from IMPALA) to correct for distribution mismatch
# between replay policy μ and current policy π_θ.
# V-Trace target: v_s = V(h_s) + Σ_{t=s}^{s+n-1} γ^{t-s} (∏_{i=s}^{t-1} c_i) δ_t V
# where δ_t V = ρ_t (r_t + γ V(h_{t+1}) - V(h_t)) : TD error
#       c_i = min(c̄, π_θ(a_i|h_i) / μ(a_i|h_i)) : clipped IS weight
#       ρ_t = min(ρ̄, π_θ(a_t|h_t) / μ(a_t|h_t)) : clipped IS weight for TD
#
# V-Trace was designed for actor-learner lag; CLEAR reuses it for task-policy lag in replay.

@dataclass
class VTraceTarget:
    """§3: V-trace off-policy correction (paper eq 1)."""
    c_bar:  float = 1.0    # clipping constant for product IS weights
    rho_bar: float = 1.0   # clipping constant for per-step IS weight
    gamma:  float = 0.99
    n:      int   = 5      # n-step lookahead

    def importance_weight_c(
        self, pi_theta: float, mu: float
    ) -> float:
        """c_i = min(c̄, π_θ(a|h) / μ(a|h)); clips product of IS weights."""
        return min(self.c_bar, pi_theta / (mu + 1e-8))

    def importance_weight_rho(
        self, pi_theta: float, mu: float
    ) -> float:
        """ρ_t = min(ρ̄, π_θ(a|h) / μ(a|h)); clips per-step TD weight."""
        return min(self.rho_bar, pi_theta / (mu + 1e-8))


# ── Loss Functions ────────────────────────────────────────────────────────────
# §3: CLEAR combines four loss terms; last two apply ONLY to replay experience.
#
# For all (new + replay) experience:
#   L_policy_gradient: standard policy gradient loss with V-trace advantage
#   L_value:           L2 loss between value estimate and V-trace target
#   L_entropy:         entropy regularization to prevent policy collapse
#
# For replay experience only (behavioral cloning):
#   L_policy_cloning:  KL(μ || π_θ) — current policy stays close to historical
#   L_value_cloning:   ||V_θ(h) - V_replay(h)||² — value function stability
#
# KL direction: KL[μ||π_θ] ensures π_θ nonzero wherever μ is (forward KL).

@dataclass
class CLEARLosses:
    """§3: loss breakdown for CLEAR training."""

    @staticmethod
    def policy_gradient(
        rho:      float,         # ρ_s; importance weight
        log_pi:   float,         # log π_θ(a_s | h_s)
        advantage: float,        # r_s + γ v_{s+1} - V_θ(h_s)
    ) -> float:
        """§3 eq 2: policy gradient loss (applied to all experience)."""
        return -rho * log_pi * advantage

    @staticmethod
    def value_loss(v_target: float, v_estimate: float) -> float:
        """§3 eq 3: L2 value function loss (applied to all experience)."""
        return (v_target - v_estimate) ** 2

    @staticmethod
    def entropy_loss(policy_probs: np.ndarray) -> float:
        """§3 eq 3: entropy regularization (all experience)."""
        return float(np.sum(policy_probs * np.log(policy_probs + 1e-8)))

    @staticmethod
    def policy_cloning(
        mu_probs:     np.ndarray,   # historical policy probabilities
        pi_theta:     np.ndarray,   # current policy probabilities
    ) -> float:
        """
        §3 eq 4: behavioral cloning via KL(μ || π_θ) for replay experience.
        Prevents current policy from drifting away from historical self on replayed tasks.
        KL[μ||π_θ] = Σ_a μ(a) log(μ(a) / π_θ(a))
        """
        return float(np.sum(mu_probs * np.log((mu_probs + 1e-8) / (pi_theta + 1e-8))))

    @staticmethod
    def value_cloning(v_current: float, v_replay: float) -> float:
        """§3 eq 4: value function cloning for replay experience."""
        return (v_current - v_replay) ** 2


# ── Task-Agnostic Operation ───────────────────────────────────────────────────
# §Introduction: CLEAR does NOT require task identity or boundary information.
# Prior methods (EWC, Progressive Nets, P&C) all require knowing when tasks switch.
# CLEAR: tasks may be unknown or may deform continuously without clear boundaries.
# Replay buffer naturally mixes experience from all tasks without labeling.

@dataclass(frozen=True)
class TaskAgnosticProperty:
    """§Introduction: CLEAR operates without task identity."""
    requires_task_id:       bool = False   # no task labels needed
    requires_task_boundary: bool = False   # no boundary detection needed
    comparison_EWC:         str  = "EWC needs task boundary to compute Fisher"
    comparison_ProgNets:    str  = "ProgNets need boundary to add new column"
    advantage:              str  = "applicable to continuous task deformation or unknown boundaries"


# ── Buffer Size Robustness ────────────────────────────────────────────────────
# §Results: when buffer capacity is constrained, random discard of old experience
# allows a limited buffer to perform almost as well as an unbounded one.
# This is surprising: a tiny replay buffer is nearly as effective as full history.

@dataclass(frozen=True)
class BufferRobustness:
    """§Results: CLEAR is robust to memory constraints."""
    finding:     str = "constrained buffer + random discard ≈ unbounded buffer"
    mechanism:   str = "random discard preserves a representative sample"
    contrast:    str = "prioritized replay (e.g., PER) not needed for forgetting prevention"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_replay_buffer_random_discard() -> None:
    # §3: buffer with capacity 3; random discard when full
    buf = ExperienceReplayBuffer(capacity=3)
    for i in range(5):
        obs    = np.zeros(8)
        action = np.zeros(2)
        hidden = np.zeros(4)
        buf.add(obs, action, float(i), False, hidden)
    assert len(buf.buffer) == 3   # never exceeds capacity

def test_example_policy_cloning_loss() -> None:
    # §3 eq 4: KL divergence as behavioral cloning objective
    mu        = np.array([0.7, 0.2, 0.1])   # historical policy
    pi_theta  = np.array([0.6, 0.3, 0.1])   # current policy (slightly different)
    kl        = CLEARLosses.policy_cloning(mu, pi_theta)
    assert kl >= 0.0   # KL divergence is non-negative

def test_example_vtrace_importance_weight() -> None:
    # §3 eq 1: V-trace clipping prevents large importance weight instability
    vtrace  = VTraceTarget(c_bar=1.0, rho_bar=1.0)
    # Ratio > 1 (policy drift from replay): clipped to c_bar
    c_clipped = vtrace.importance_weight_c(pi_theta=2.0, mu=1.0)
    assert c_clipped == 1.0   # clipped at c̄
    # Ratio < 1: used as-is
    c_small = vtrace.importance_weight_c(pi_theta=0.5, mu=1.0)
    assert abs(c_small - 0.5) < 1e-6

def test_example_mixed_batch() -> None:
    # §3: 50-50 mix of new and replay experience in each minibatch
    batch_size    = 32
    replay_frac   = 0.5
    n_replay      = int(batch_size * replay_frac)
    n_new         = batch_size - n_replay
    # Policy gradient + value + entropy applied to both halves
    # Policy cloning + value cloning applied to replay half only
    system = CLEARSystem(replay_buffer_size=100_000, replay_fraction=replay_frac)
    assert n_replay == 16
    assert n_new    == 16


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: IMPALA distributed training setup — multiple asynchronous actors;
#            engineering infrastructure for the experiments; not the paper's concept
# uncovered: DMLab and Atari task sequences — environment-specific details;
#            results tables in paper appendix
# uncovered: Progress & Compress baseline — prior work (Schwarz et al. 2018);
#            referenced as comparison but not the paper's contribution
# uncovered: exact V-Trace derivation — from IMPALA paper (Espeholt et al. 2018);
#            CLEAR uses it as a black-box correction for off-policy bias
