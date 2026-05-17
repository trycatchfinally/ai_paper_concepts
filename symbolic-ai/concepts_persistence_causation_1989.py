"""
Dean and Kanazawa (1989) — "A Model for Reasoning About Persistence and Causation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable
import numpy as np


# ── Fluents and events ────────────────────────────────────────────────────────
# §2: the paper distinguishes two kinds of propositions:
#   fluents — if they become true, they tend to persist without additional effort
#   events  — if true at a point, they tend to precipitate change in the world
# paper: ⟨P, t⟩ means fluent P is true at time t; ⟨E, t⟩ means event E occurs at t.

Fluent = str    # paper: P, Q — propositions that persist
Event  = str    # paper: E — occurrences that trigger change

# Special event types (§2 notation):
#   E_P  — event corresponding to fluent P becoming true (paper: E_P)
#   E_¬P — event corresponding to fluent P becoming false (paper: E_¬P)

def make_event_name(fluent: Fluent, positive: bool) -> Event:
    """Construct the event name for P becoming true/false (§2 notation)."""
    return f"E_{fluent}" if positive else f"E_neg_{fluent}"


# ── Survivor function ─────────────────────────────────────────────────────────
# §2: "Survivor functions encode the changing expectation of a fluent remaining
# true over the course of time."
# paper: σ(t) captures the tendency of P to remain true given no specific evidence of
# contravening events. Similar to the survivor function in classical queuing theory.
#
# Example from §2: exponential decay — p(⟨P,t⟩ | ⟨P,t−Δ⟩) = e^{-λΔ}
# This says: the longer since P was observed, the less likely it still holds.

SurvivorFunction = Callable[[float], float]   # paper: σ(Δ) → probability P persists after Δ time


def exponential_decay_survivor(lam: float) -> SurvivorFunction:
    """
    §2: exponential survivor function σ(Δ) = e^{-λΔ}.
    λ is a measure of the fluent's instability (e.g., patience for waiting).
    lam > 0; lam near 0 = very stable; large lam = decays quickly.
    """
    def sigma(delta: float) -> float:
        return math.exp(-lam * delta)
    return sigma


def persistence_probability(
    sigma: SurvivorFunction,
    t_now: float,
    t_last_observed: float,
) -> float:
    """
    §2 Equation [2 simplified]: probability that fluent P persists from t_last_observed to t_now.
    paper: p(⟨P,t⟩) = σ(t − t_last) · p(⟨P, t_last⟩)
    Here we assume p(⟨P, t_last⟩) = 1 (P was definitely true at t_last).
    """
    delta = t_now - t_last_observed
    if delta < 0:
        raise ValueError("t_now must be ≥ t_last_observed")
    return sigma(delta)


# ── Convolution for causal accretion ──────────────────────────────────────────
# §2 Equation [2]: if we know the event E_P occurs at some time z with probability f(z),
# and after the event P persists with survivor function σ, then:
#   p(⟨P, t⟩) = ∫_{-∞}^{t} f(z) · σ(t − z) dz
# This is a convolution of the event occurrence density with the survivor function.

def causal_accretion(
    f_event: Callable[[float], float],   # paper: f(t) = p(⟨E_P, t⟩); event occurrence density
    sigma: SurvivorFunction,
    t: float,
    t_min: float = 0.0,
    n_steps: int = 1000,
) -> float:
    """
    §2 Equation [2]: probability P is true at t given causal event density f and survivor σ.
    Discrete approximation of the integral p(⟨P,t⟩) = ∫ f(z) σ(t-z) dz.
    """
    dt = (t - t_min) / n_steps
    total = 0.0
    for i in range(n_steps):
        z = t_min + i * dt
        total += f_event(z) * sigma(t - z) * dt
    return min(total, 1.0)   # probability ≤ 1


# ── Six-term probability model (N1 through N6) ────────────────────────────────
# §2 Equation [4]: the complete formula distinguishing six cases for how P evolves:
#   N1 — natural attrition: P persists, no direct evidence of relevant events
#   N2 — causal accretion (P true before, E_P occurs): P remains true
#   N3 — P true before, E_¬P occurs: generally 0 (P very likely false)
#   N4 — spontaneous causation: P was false, no evidence of E_P or E_¬P, P becomes true
#   N5 — P false before, E_P occurs: P becomes true (causal accretion from false)
#   N6 — P false before, E_¬P occurs: generally 0 (P remains false)
#
# In the law of inertia special case (§2): N1=N2=N5=1, N3=N4=N6=0.

@dataclass
class SixTermModel:
    """
    §2 Equation [4]: parameters for the six-term persistence/causation model.
    Each Ni is a conditional probability value (0.0 to 1.0).
    Default values correspond to the law of inertia (§2).
    """
    N1: float = 1.0   # paper: natural attrition (P persists, no events)
    N2: float = 1.0   # paper: causal accretion — E_P reinforces P
    N3: float = 0.0   # paper: E_¬P occurs while P was true → P stays true? Usually 0.
    N4: float = 0.0   # paper: spontaneous causation — P becomes true from nothing
    N5: float = 1.0   # paper: E_P causes P to become true from false state
    N6: float = 0.0   # paper: E_¬P while P was false → P stays false? Usually 0.


def estimate_persistence(
    model: SixTermModel,
    p_prev: float,        # paper: p(⟨P, t−Δ⟩)
    p_ep: float,          # paper: p(⟨E_P, t⟩) — probability of "make-true" event
    p_enp: float,         # paper: p(⟨E_¬P, t⟩) — probability of "make-false" event
) -> float:
    """
    §2 Equation [4]: estimate p(⟨P,t⟩) by combining the six terms.
    Simplified: treats N-values as fixed probabilities, not conditional on event knowledge.
    """
    # compute joint probabilities (simplified; full formula uses conditional probabilities)
    p_true_no_events  = p_prev * (1 - p_ep) * (1 - p_enp)
    p_true_ep         = p_prev * p_ep
    p_true_enp        = p_prev * p_enp
    p_false_no_events = (1 - p_prev) * (1 - p_ep) * (1 - p_enp)
    p_false_ep        = (1 - p_prev) * p_ep
    p_false_enp       = (1 - p_prev) * p_enp

    result = (
        model.N1 * p_true_no_events    # paper: N1 term
      + model.N2 * p_true_ep           # paper: N2 term
      + model.N3 * p_true_enp          # paper: N3 term
      + model.N4 * p_false_no_events   # paper: N4 term
      + model.N5 * p_false_ep          # paper: N5 term
      + model.N6 * p_false_enp         # paper: N6 term
    )
    return min(max(result, 0.0), 1.0)


# ── Causal rules ──────────────────────────────────────────────────────────────
# §3: "one event causing another event."
# paper: (⟨P₁ ∧ … ∧ Pₙ, t⟩ ∧ ⟨E₁, t⟩) ⊃ ⟨E₂, t + δ⟩
# A causal rule says: if conditions P₁…Pₙ hold at t and event E₁ occurs at t,
# then event E₂ will occur at t + δ.

@dataclass(frozen=True)
class CausalRule:
    """
    §3: a deterministic causal rule.
    paper: (conditions ∧ trigger_event) → caused_event after delay δ
    """
    conditions:    frozenset[Fluent]   # paper: P₁ ∧ … ∧ Pₙ
    trigger_event: Event               # paper: E₁
    caused_event:  Event               # paper: E₂
    delay:         float               # paper: δ — time until effect materializes


# ── Belief network (probabilistic graphical model) ────────────────────────────
# §4: "our model has a natural encoding in the form of a network representation
# for probabilistic models."
# The fluents and events form nodes in a directed graphical model (belief network /
# Bayesian network). Edges represent causal dependencies.
# paper: discrete-time approximation allows the network to be constructed explicitly.

@dataclass
class BeliefNode:
    """
    §4: a node in the belief network representing p(⟨X, t⟩) for fluent/event X at time t.
    paper: each time slice t has nodes for all fluents and events.
    """
    name: str                     # fluent or event name
    time: float
    parents: list[BeliefNode]     = field(default_factory=list)   # causal predecessors
    probability: float            = 0.5                           # current belief


@dataclass
class BeliefNetwork:
    """
    §4: the full temporal belief network.
    paper: "a network representation for probabilistic models" encoding the
    causal and persistence relationships between fluents and events.
    """
    nodes:  list[BeliefNode]     = field(default_factory=list)
    rules:  list[CausalRule]     = field(default_factory=list)


def add_time_slice(
    net: BeliefNetwork,
    fluents: list[str],
    events: list[str],
    t: float,
    prev_nodes: dict[str, BeliefNode],
    sigma_map: dict[str, SurvivorFunction],
) -> dict[str, BeliefNode]:
    """
    §4: add nodes for time slice t to the belief network.
    Fluent nodes at t depend on fluent nodes at t−Δ (persistence) and event nodes at t.
    Returns mapping from name to new BeliefNode.
    """
    new_nodes: dict[str, BeliefNode] = {}
    for f in fluents:
        parents = []
        if f in prev_nodes:
            parents.append(prev_nodes[f])   # paper: ⟨P, t−Δ⟩ → ⟨P, t⟩ persistence edge
        node = BeliefNode(name=f, time=t, parents=parents)
        new_nodes[f] = node
        net.nodes.append(node)
    for e in events:
        node = BeliefNode(name=e, time=t)
        new_nodes[e] = node
        net.nodes.append(node)
    return new_nodes


# ── Frame problem connection ──────────────────────────────────────────────────
# §5: the paper addresses the classical frame problem (McCarthy 1969):
# "How do we know that things which were not affected by an action remain unchanged?"
# paper: survivor functions provide a principled probabilistic answer — fluents
# remain true by default (high σ) and become false only as evidence accumulates
# (either through known events or through natural attrition as σ decays over time).
# The law of inertia is the limiting case where σ(Δ) = 1 for all Δ (§2).

def law_of_inertia_model() -> SixTermModel:
    """
    §2 / §5: the classical law of inertia as a degenerate six-term model.
    P persists forever unless a known contravening event occurs.
    """
    return SixTermModel(N1=1.0, N2=1.0, N3=0.0, N4=0.0, N5=1.0, N6=0.0)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_cat_on_couch() -> None:
    # §1 (motivating example): cat sleeping on couch — will it still be there in 6 hours?
    # Model cat-on-couch fluent with exponential decay (λ = 0.5 per hour).
    sigma = exponential_decay_survivor(lam=0.5)   # cat moderately likely to move
    p_1_hour = persistence_probability(sigma, t_now=1.0, t_last_observed=0.0)
    p_6_hours = persistence_probability(sigma, t_now=6.0, t_last_observed=0.0)
    assert p_1_hour > p_6_hours   # probability declines over time
    assert 0 < p_6_hours < p_1_hour < 1.0


def test_example_umbrella_on_train() -> None:
    # §1: umbrella left on 8:15 commuter train — will it be there next morning?
    # Fast decay (left behind items tend to disappear quickly).
    sigma = exponential_decay_survivor(lam=2.0)
    p_next_morning = persistence_probability(sigma, t_now=24.0, t_last_observed=0.0)
    assert p_next_morning < 0.01   # essentially gone by next morning


def test_example_law_of_inertia() -> None:
    # §2 / §5: with law-of-inertia model, P persists at probability 1 if no events known.
    model = law_of_inertia_model()
    p = estimate_persistence(model, p_prev=1.0, p_ep=0.0, p_enp=0.0)
    assert abs(p - 1.0) < 1e-9   # no attrition, no events: P remains true


def test_example_causal_rule() -> None:
    # §3: if pressure (P) and valve_open (Q) hold, and pump_activated (E1) occurs,
    # then fluid_flows (E2) occurs after δ=0.1 seconds.
    rule = CausalRule(
        conditions=frozenset(["pressure", "valve_open"]),
        trigger_event="pump_activated",
        caused_event="fluid_flows",
        delay=0.1,
    )
    _ = rule   # would feed into forward chaining over the causal graph


def test_example_six_term_with_contravening_event() -> None:
    # §2 N3/N6: if a contravening event E_¬P occurs (p_enp > 0), P is likely false.
    model = SixTermModel(N1=0.9, N2=1.0, N3=0.05, N4=0.01, N5=1.0, N6=0.0)
    # with high p_enp, P should be much less likely
    p_high_enp = estimate_persistence(model, p_prev=0.9, p_ep=0.0, p_enp=0.8)
    p_no_enp   = estimate_persistence(model, p_prev=0.9, p_ep=0.0, p_enp=0.0)
    assert p_high_enp < p_no_enp   # contravening event reduces persistence


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: efficient belief network inference (§4) — the paper reviews Lauritzen-
#            Spiegelhalter and related algorithms for computing network marginals;
#            implementing these is a substantial algorithm project independent of the
#            persistence model
# uncovered: qualification problem (§5) — the paper discusses how survival functions
#            address "unexpected exceptions" to causal rules; this connects to
#            non-monotonic logic and is better grasped from the prose
# uncovered: continuous-time limit (§2) — the paper uses discrete Δ but discusses
#            the continuous-time analog; differential equations and hazard functions
#            would be needed to model this properly
# uncovered: parameter acquisition (§2 footnote / §4) — how to estimate λ and the
#            N1–N6 values from data; the paper acknowledges this as an open problem
