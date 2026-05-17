"""
Zenke, Poole & Ganguli (2017) — "Continual Learning Through Synaptic Intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
import numpy as np


# ── Biological Motivation ──────────────────────────────────────────────────────
# §1 Introduction: individual biological synapses use complex molecular machinery
# operating at different spatial and temporal scales (not a simple scalar weight).
# This biological complexity is hypothesized to enable memory consolidation
# via "synaptic intelligence" — each synapse tracks its own importance.
# Contrast: ANN synapses are single-scalar weights with no memory of past use.


# ── Per-Synapse Importance: Path Integral ─────────────────────────────────────
# §3 Synaptic framework: importance ω_k^μ for synapse (parameter) k on task μ.
# Key formula (eq 3 in paper):
#   ω_k^μ = -∫_{t^{μ-1}}^{t^μ} g_k(θ(t)) · θ'_k(t) dt
#          ≈ -Σ_t g_k(t) · δ_k(t)    (discrete time; online approximation)
#
# g_k(t) = ∂L/∂θ_k : gradient of loss w.r.t. synapse k
# θ'_k(t) = dθ_k/dt : parameter velocity (update direction)
# Product g_k · δ_k : contribution of synapse k to change in total loss.
# Negative sign: we track loss-DECREASING steps as positive importance.
#
# Intuition: a synapse that consistently moves in the direction of the gradient
# (contributing to loss reduction) is deemed important.
# Unlike EWC (point estimate at task end), SI accumulates importance ONLINE
# along the ENTIRE training trajectory.

@dataclass
class SynapseState:
    """Per-parameter (synapse) state tracked during training (§3)."""
    # Current parameter value
    theta:       float
    # Running approximation of path integral: ω_k^μ (eq 3)
    # Updated online at each training step.
    omega_accum: float = 0.0    # running Σ g_k * δ_k (note: paper uses negative sign)
    # Reference value at start of current task: θ̃_k = θ_k(t^{μ-1})
    theta_ref:   float = 0.0    # set at task boundary


def update_omega_online(
    state:     SynapseState,
    grad:      float,    # g_k(t) = ∂L/∂θ_k at current step
    delta:     float,    # δ_k(t) = θ_k(t+1) - θ_k(t); parameter update
) -> None:
    """
    §3: online accumulation of per-synapse importance during task μ.
    ω_k^μ += g_k(t) * δ_k(t)   (before negation; see eq 3)
    Executed at every gradient step; no batch recomputation needed.
    """
    state.omega_accum += grad * delta   # running path integral approximation


# ── Cumulative Importance: Ω_k^μ ─────────────────────────────────────────────
# §3 eq 5: aggregate importance across ALL previous tasks ν < μ.
#   Ω_k^μ = Σ_{ν < μ}  ω_k^ν / ((Δ_k^ν)² + ξ)
#
# Δ_k^ν = θ_k(t^ν) - θ_k(t^{ν-1}) : total displacement of synapse k in task ν
# ξ: damping constant to avoid division by zero when synapse barely moved
# Division by Δ² ensures regularization term has same units as the loss.
#
# Interpretation: ω_k^ν / Δ_k^ν² ≈ surrogate curvature — high when parameter
# moved a lot (Δ large) but contributed a lot to loss decrease (ω large).

def compute_cumulative_importance(
    omega_history:  list[float],  # [ω_k^1, ω_k^2, ..., ω_k^{μ-1}]
    delta_history:  list[float],  # [Δ_k^1, Δ_k^2, ..., Δ_k^{μ-1}]
    xi:             float = 0.1,  # damping parameter (paper: ξ)
) -> float:
    """§3 eq 5: Ω_k^μ; cumulative per-parameter importance."""
    total = 0.0
    for omega, delta in zip(omega_history, delta_history):
        total += omega / (delta ** 2 + xi)
    return total


# ── Surrogate Loss ────────────────────────────────────────────────────────────
# §3 eq 4: modified objective for task μ.
# L̃_μ = L_μ + c · Σ_k Ω_k^μ (θ_k - θ̃_k)²
#
# L_μ: actual loss for task μ (cross-entropy, etc.)
# c: strength parameter balancing old vs new memories
# Ω_k^μ: cumulative importance (acts as spring stiffness, like EWC's Fisher)
# θ̃_k = θ_k(t^{μ-1}): reference weight at end of previous task
#
# Key difference from EWC:
#   EWC uses Fisher diagonal F_i computed at task END (one batch, point estimate)
#   SI uses ω_k^μ accumulated ONLINE throughout ENTIRE training trajectory

@dataclass
class SurrogateTaskLoss:
    """§3 eq 4: task loss with SI regularization."""
    cumulative_importance: np.ndarray   # Ω_k^μ per parameter
    theta_ref:             np.ndarray   # θ̃; parameters at end of last task
    c:                     float        # strength: trades off old vs new memories
    xi:                    float = 0.1  # damping (used during Ω computation)

    def regularization_penalty(self, theta_current: np.ndarray) -> float:
        """
        §3 eq 4: quadratic surrogate penalty.
        c · Σ_k Ω_k^μ (θ_k - θ̃_k)²
        """
        diff = theta_current - self.theta_ref
        return float(self.c * np.sum(self.cumulative_importance * diff ** 2))

    def total_loss(self, task_loss: float, theta_current: np.ndarray) -> float:
        """L̃_μ = L_μ + regularization_penalty(θ)."""
        return task_loss + self.regularization_penalty(theta_current)


# ── Task Boundary Processing ──────────────────────────────────────────────────
# §3: at the end of each task, SI updates cumulative importance and resets accumulators.
# Steps:
#   1. Compute Δ_k^μ = θ_k(t^μ) - θ_k(t^{μ-1})  (how far each synapse moved)
#   2. Update Ω_k^{μ+1} += ω_k^μ / (Δ_k^μ)² + ξ
#   3. Reset ω_k accumulator to zero
#   4. Set θ̃_k = θ_k(t^μ)  (new reference for next task)

@dataclass
class ContinualSIAgent:
    """Online SI state for a network being trained on task sequences (§3)."""
    theta:               np.ndarray   # current parameters θ
    omega_accum:         np.ndarray   # running ω_k (per-step accumulation)
    cumulative_omega:    np.ndarray   # Ω_k^μ (sum over past tasks)
    theta_ref:           np.ndarray   # θ̃_k at start of current task
    c:                   float        # strength parameter
    xi:                  float = 0.1

    def step(self, grad: np.ndarray, delta: np.ndarray) -> None:
        """Update ω_k accumulators online during training (§3)."""
        self.omega_accum += grad * delta   # per-synapse path integral

    def end_task(self) -> None:
        """At task boundary: update Ω, reset accumulators, set new θ̃ (§3)."""
        displacement = self.theta - self.theta_ref   # Δ_k^μ
        # Update cumulative importance
        self.cumulative_omega += self.omega_accum / (displacement ** 2 + self.xi)
        # Reset per-task accumulator
        self.omega_accum = np.zeros_like(self.omega_accum)
        # New reference weight
        self.theta_ref = self.theta.copy()

    def surrogate_penalty(self) -> float:
        """§3 eq 4: current regularization penalty."""
        diff = self.theta - self.theta_ref
        return float(self.c * np.sum(self.cumulative_omega * diff ** 2))


# ── Comparison with EWC ───────────────────────────────────────────────────────
# §3 (last paragraph): SI ≈ EWC in spirit; key algorithmic difference:
# EWC importance = diagonal Fisher at task endpoint (post-hoc, separate pass)
# SI  importance = path integral along entire trajectory (online, no extra pass)
#
# In quadratic loss case (§4 theoretical analysis): SI Ω_k recovers the Hessian
# diagonal averaged over the training trajectory — a time-integrated curvature.
# EWC Fisher also approximates Hessian curvature but only at the minimum.
# SI captures early trajectory information that EWC misses.

@dataclass(frozen=True)
class EWCvsSI:
    """§3: algorithmic comparison."""
    ewc_importance: str = "diagonal Fisher at task endpoint; separate computation phase"
    si_importance:  str = "path integral during training; computed online at each step"
    ewc_complexity: str = "O(N) overhead at task end"
    si_complexity:  str = "O(N) overhead per gradient step (constant; negligible)"
    si_advantage:   str = "captures importance along full trajectory, not just minimum"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_online_omega_accumulation() -> None:
    # §3: path integral accumulates synapse importance during training
    state = SynapseState(theta=0.5)
    steps = 10
    for _ in range(steps):
        g  = np.random.randn()   # gradient at this step
        d  = -0.01 * g           # SGD update (δ = -lr * g)
        update_omega_online(state, g, d)
    # After training: omega_accum ≈ -lr * Σ g_k² ≤ 0 (loss-decreasing steps)
    _ = state.omega_accum

def test_example_cumulative_importance() -> None:
    # §3 eq 5: importance grows with per-task contributions
    omegas = [0.5, 0.3, 0.8]   # ω_k^ν for tasks 1, 2, 3
    deltas = [0.2, 0.4, 0.1]   # Δ_k^ν displacement per task
    Omega  = compute_cumulative_importance(omegas, deltas, xi=0.1)
    assert Omega > 0   # importance is positive (contributions are positive)

def test_example_surrogate_loss() -> None:
    # §3 eq 4: penalty grows with movement away from θ̃
    n = 20
    cumulative = np.ones(n) * 2.0    # Ω_k = 2 for all params
    theta_ref  = np.zeros(n)
    loss_fn    = SurrogateTaskLoss(cumulative, theta_ref, c=1.0)
    theta_near = np.zeros(n)
    theta_far  = np.ones(n) * 0.5
    assert loss_fn.regularization_penalty(theta_near) < loss_fn.regularization_penalty(theta_far)

def test_example_end_task_boundary() -> None:
    # §3: agent updates importance and resets accumulators at task boundary
    n = 10
    agent = ContinualSIAgent(
        theta=np.ones(n) * 0.3,
        omega_accum=np.ones(n) * 0.5,
        cumulative_omega=np.zeros(n),
        theta_ref=np.zeros(n),
        c=1.0,
    )
    prev_cumulative = agent.cumulative_omega.copy()
    agent.end_task()
    assert np.all(agent.omega_accum == 0)    # accumulators reset
    assert np.all(agent.theta_ref == 0.3)    # new reference = current θ
    assert np.any(agent.cumulative_omega != prev_cumulative)  # Ω updated


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: theoretical analysis for quadratic loss (§4) — shows SI recovers
#            Hessian diagonal on average; mathematical derivation (eqs 6-12)
# uncovered: split-MNIST and permuted-MNIST experiment details (§5) — dataset
#            construction; accuracy comparison tables; engineering details
# uncovered: multi-output-head vs single-head setup — affects how task identity
#            is used at test time; mentioned but not central to SI algorithm
# uncovered: noisy gradient correction (§3 note) — ω_k typically overestimates
#            true value due to SGD noise; c < 1 compensates empirically
