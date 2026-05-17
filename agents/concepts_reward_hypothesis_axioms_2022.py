"""
Bowling, Martin, Abel, Dabney (2022) — "Settling the Reward Hypothesis"
ICML 2023 (arXiv:2212.10420)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Core question: Under what precise conditions does Sutton's reward hypothesis hold?
Answer: When an agent's preferences satisfy the four vNM rationality axioms PLUS a
new Temporal γ-Indifference axiom (Axiom 5), a Markov reward function exists that
is consistent with those preferences (Theorem 4.1).
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, NamedTuple, Sequence
import numpy as np


# ── §2: Domain primitives ──────────────────────────────────────────────────────

Obs    = str   # paper: o ∈ O — observation from environment (finite set)
Action = str   # paper: a ∈ A — action taken by agent (finite set)

# A history is a sequence of (obs, action) pairs; paper: h ∈ H = (O × A)^n (§2.1)
Transition = tuple[Obs, Action]  # paper: t ∈ T = O × A

History = tuple[Transition, ...]  # paper: h ∈ H_n, empty history ε = ()

EMPTY_HISTORY: History = ()    # paper: ε, the history of length 0 (§2.1)


def prepend(t: Transition, h: History) -> History:
    """paper: t · h — prepend transition t to history h (§2.1)"""
    return (t,) + h


# ── §2.1: Distributions over histories ────────────────────────────────────────

# paper: Δ(H) — set of distributions with finite support over countable H
# Represented as a mapping from History → probability weight

HistoryDist = dict[History, float]   # paper: A, B, C, D ∈ Δ(H)


def mix(p: float, A: HistoryDist, B: HistoryDist) -> HistoryDist:
    """paper: pA + (1-p)B ∈ Δ(H) — mixture distribution (§2.1)"""
    result: HistoryDist = {}
    for h, w in A.items():
        result[h] = result.get(h, 0.0) + p * w
    for h, w in B.items():
        result[h] = result.get(h, 0.0) + (1.0 - p) * w
    return result


def prepend_dist(t: Transition, A: HistoryDist) -> HistoryDist:
    """paper: t · A ∈ Δ(H) — prepend transition t to every sampled history (§2.1)"""
    return {prepend(t, h): w for h, w in A.items()}


# ── §2.1: Goals as preference relations ───────────────────────────────────────

# paper: Assumption 1 — goals are binary preference relations ≿ on Δ(H)
# A ≿ B means "distribution A is weakly preferred to B"
# paper: A ~ B means indifference; A ≻ B means strict preference

PreferenceRelation = Callable[[HistoryDist, HistoryDist], bool]
# Returns True if first arg is weakly preferred (≿) to second arg


# ── §2.2: Policy preferences (Assumption 2) ───────────────────────────────────

# paper: Assumption 2 — π1 ≿_g π2 iff ∃N s.t. D^n_{π1} ≿ D^n_{π2} for all n ≥ N
# "Eventually" preferring one outcome distribution to another covers:
#   - finite-horizon (episode ends at fixed N)
#   - discounted infinite horizon (eventually dominated by discounted sum)
#   - average reward (long-run average eventually dominates)
# Key insight: avoids needing to compare infinite sequences directly

Policy = Callable[[History, Obs], Action]   # paper: π : H × O → Δ(A)

Environment = Callable[[History, Action], tuple[Obs, float]]
# paper: e : H → Δ(O); simplified here as deterministic for illustration


# ── §2.2: Cumulative reward objective (Assumption 3) ──────────────────────────

@dataclass
class RewardSpec:
    """
    paper: Assumption 3 — reward function r and transition-dependent discount γ
    The reward hypothesis says "maximizing expected cumulative sum of a scalar signal"
    means there exist r : T → R and γ : T → [0,1] (White 2017 generalization) s.t.:
      π1 ≿_r π2  iff  ∃N s.t. V^{π1}_n ≥ V^{π2}_n for all n ≥ N    (Eq. 1)
    """
    r:     Callable[[Transition], float]        # paper: r : O × A → R
    gamma: Callable[[Transition], float]        # paper: γ : O × A → [0,1] — transition-dependent discount


def cumulative_value(
    history: Sequence[Transition],
    spec: RewardSpec,
) -> float:
    """
    paper: V^π_n = E[Σ_{i=1}^n (Π_{j=1}^{i-1} γ(t_j)) r(t_i) | π, e]  (Eq. 1)
    Covers discounted (γ < 1 constant), episodic (γ = 0 eventually),
    and average reward (γ = 1 constant) settings simultaneously.
    """
    total   = 0.0
    discount = 1.0
    for t in history:
        total   += discount * spec.r(t)
        discount *= spec.gamma(t)
    return total


# ── §3: vNM Rationality Axioms ────────────────────────────────────────────────

# The four axioms are necessary AND sufficient for a preference relation to be
# representable as the expectation of a utility function u : Δ(H) → R.
# They are NOT sufficient for Markov reward — that requires Axiom 5 as well.

class VNMAxiom:
    """Namespace for the four von Neumann-Morgenstern axioms (§3)."""

    @staticmethod
    def completeness(
        prefer: PreferenceRelation,
        A: HistoryDist,
        B: HistoryDist,
    ) -> bool:
        """
        Axiom 1 — Completeness: for all A,B ∈ Δ(H), A ≿ B or B ≿ A (or both)
        Every pair of distributions must be comparable; no incomparability allowed.
        Contrast: Aumann (1962) studied preferences WITHOUT completeness.
        """
        return prefer(A, B) or prefer(B, A)

    @staticmethod
    def transitivity(
        prefer: PreferenceRelation,
        A: HistoryDist,
        B: HistoryDist,
        C: HistoryDist,
    ) -> bool:
        """
        Axiom 2 — Transitivity: if A ≿ B ≿ C then A ≿ C
        No rational goal can involve cyclical preferences.
        """
        if prefer(A, B) and prefer(B, C):
            return prefer(A, C)
        return True   # vacuously satisfied when antecedent is false

    @staticmethod
    def independence(
        prefer: PreferenceRelation,
        A: HistoryDist,
        B: HistoryDist,
        C: HistoryDist,
        p: float,
    ) -> bool:
        """
        Axiom 3 — Independence: A ≿ B  iff  pA+(1-p)C ≿ pB+(1-p)C  for p ∈ (0,1)
        Mixing with a common third option C should not reverse the preference.
        Paper's Apple/Banana/Chocolate intuition: if you prefer Apple over Banana,
        a coin flip between (Apple or Chocolate) should still beat (Banana or Chocolate)
        regardless of coin weight.
        Violations: risk-aversion, multi-objective RL, Constrained MDPs (§7).
        """
        AB = prefer(A, B)
        pApC = mix(p, A, C)
        pBpC = mix(p, B, C)
        return AB == prefer(pApC, pBpC)

    @staticmethod
    def continuity(
        prefer: PreferenceRelation,
        A: HistoryDist,
        B: HistoryDist,
        C: HistoryDist,
    ) -> bool:
        """
        Axiom 4 — Continuity: if A ≿ B ≿ C, ∃p ∈ [0,1] s.t. pA+(1-p)C ~ B
        There is always a break-even probability making B indifferent to a mixture.
        Hausner (1953) drops continuity to get multi-dimensional utility (§7.2).
        """
        ...   # existence proof; not checkable algorithmically in general
        return True


# ── §3: vNM Utility Theorem (Theorem 3.1) ─────────────────────────────────────

# Theorem 3.1: Axioms 1–4 hold  iff  ∃ utility u : Δ(H) → R s.t.:
#   (1) A ≿ B  ⟺  u(A) ≥ u(B)
#   (2) u(Σ p_i h_i) = Σ p_i u(h_i)   [u is linear / expectation-compatible]
# u is unique up to positive affine transformations.
#
# IMPORTANT: vNM alone is NOT enough. With only Axioms 1–4, one can define
# r(t; h) = u(h · t) − u(h), which is history-dependent, not Markov.
# Axiom 5 is needed to force Markovian structure.

UtilityFn = Callable[[HistoryDist], float]


def utility_of_dist(u_history: Callable[[History], float], dist: HistoryDist) -> float:
    """
    paper: condition (2) — u(Σ p_i h_i) = Σ p_i u(h_i)
    The utility of a distribution is the expectation of the per-history utilities.
    """
    return sum(w * u_history(h) for h, w in dist.items())


# ── §4: Axiom 5 — Temporal γ-Indifference (new axiom) ────────────────────────

# This is the paper's core contribution. It is the additional constraint that
# forces the utility function to decompose as:
#   u(t · h) = r(t) + γ(t) u(h)     ← Markov Reward Theorem (Theorem 4.1)
#
# Intuition: prepending transition t to distributions A vs. B should preserve
# preferences, scaled by a discount factor γ(t) ∈ [0,1].
#
# Formally, Axiom 5 says for all A,B ∈ Δ(H) and t ∈ T:
#   1/(γ(t)+1) · (t·A) + γ(t)/(γ(t)+1) · B  ~  1/(γ(t)+1) · (t·B) + γ(t)/(γ(t)+1) · A
#
# The weights come from expressing "t·A is preferred to t·B by γ(t) times as much
# as A is preferred to B" in pure preference-relation language (no utility numbers).


def temporal_gamma_indifference_mixture(
    t:     Transition,
    A:     HistoryDist,
    B:     HistoryDist,
    gamma: float,          # paper: γ(t) ∈ [0,1]
) -> tuple[HistoryDist, HistoryDist]:
    """
    Returns the two sides of Axiom 5.  They should be ~ (indifferent) under a
    rational preference that satisfies Axioms 1–5.

    Left:  1/(γ+1) · (t·A) + γ/(γ+1) · B
    Right: 1/(γ+1) · (t·B) + γ/(γ+1) · A
    """
    weight_ta = 1.0 / (gamma + 1.0)
    weight_b  = gamma / (gamma + 1.0)
    lhs = mix(weight_ta, prepend_dist(t, A), B)          # note: mix(p, X, Y) = pX + (1-p)Y
    # For lhs: p = weight_ta applied to t·A, remainder to B:
    # mix is defined as p*first + (1-p)*second, so we need weight_ta as p:
    lhs = {h: w * weight_ta for h, w in prepend_dist(t, A).items()}
    for h, w in B.items():
        lhs[h] = lhs.get(h, 0.0) + weight_b * w

    rhs = {h: w * weight_ta for h, w in prepend_dist(t, B).items()}
    for h, w in A.items():
        rhs[h] = rhs.get(h, 0.0) + weight_b * w

    return lhs, rhs


# ── §4: Markov Reward Theorem (Theorem 4.1) ───────────────────────────────────

@dataclass
class MarkovRewardModel:
    """
    paper: Theorem 4.1 — if Axioms 1–5 hold, there exist r : T → R and γ : T → [0,1]
    s.t. the utility function satisfies the recurrence:

        u(ε) = 0
        u(t · h) = r(t) + γ(t) · u(h)      ← Markov Reward Theorem

    This means expected cumulative sum under transition-dependent discounting is
    fully consistent with the preference relation.  r is unique up to a positive
    scale factor; γ is determined by how Axiom 5 is satisfied.
    """
    r:     Callable[[Transition], float]   # paper: r : T → R, Markov reward
    gamma: Callable[[Transition], float]   # paper: γ : T → [0,1], transition discount


def markov_utility(
    h:     History,
    model: MarkovRewardModel,
) -> float:
    """
    paper: u(t · h) = r(t) + γ(t) u(h)  unrolled from the right.
    u(ε) = 0 by convention (Theorem 4.1).

    For γ(t) constant < 1: discounted reward.
    For γ(t) = 1 always:  total/average reward.
    For γ(t) = 0 at absorbing states: episodic total reward.
    """
    if not h:
        return 0.0   # paper: u(ε) = 0
    t, *rest = h
    return model.r(t) + model.gamma(t) * markov_utility(tuple(rest), model)


# ── §4: Relation to Shakerinava & Ravanbakhsh (2022) axioms ───────────────────

# paper: Axiom 6 (Memoryless; S&R 2022): A ≿ B ⟺ t·A ≿ t·B  for all t,A,B  (§6)
# Theorem 6.1: Axioms 1–5 with γ relaxed to R≥0  ⟺  Axioms 1–4 + Memoryless
# The Memoryless axiom is a special case: it says γ(t) is irrelevant (effectively 1
# in normalized form). Temporal γ-Indifference strictly generalizes it.

# paper: Axiom 7 (Additivity; S&R 2022): preferences over history-prefixed mixtures
# commute with the choice of prefix history h1 vs h2.
# Theorem 6.2: Axioms 1–5 with γ(t)=1 always  ⟺  Axioms 1–4 + Additivity
# So Additivity ⊂ Temporal γ-Indifference (the γ=1 special case).


# ── §5: Objective Goals ────────────────────────────────────────────────────────

# Subjective goals (§2): agent's own preferences over observations it receives.
# Objective goals (§5): a designer holds preferences over a richer observation
# stream ō ∈ Ō (e.g. Ō ⊃ O; designer observes more than the agent).
# The designer provides pre-discounted rewards r̃_i = (Π_{j<i} γ(ō_j)) r(ō_i)
# to the agent, maintaining the standard agent-environment interface.

DesignerObs = str   # paper: ō ∈ Ō, designer observation (potentially richer than O)

@dataclass
class ObjectiveGoalSpec:
    """
    paper: Assumptions 5–6 and Theorem 4.1 applied to designer's observation stream.
    Assumption 5: goals are preferences on Δ(H̄) where H̄ = (Ō)^*.
    Assumption 6: reward r : Ō → R and γ : Ō → [0,1] s.t. designer prefers π1 over π2
                  iff ∃N with V^{π1}_n ≥ V^{π2}_n under pre-discounted rewards r̃_i.
    """
    designer_obs_set: set[DesignerObs]          # paper: Ō
    r:    Callable[[DesignerObs], float]         # paper: r : Ō → R
    gamma: Callable[[DesignerObs], float]        # paper: γ : Ō → [0,1]


def pre_discounted_reward(
    designer_history: Sequence[DesignerObs],
    spec: ObjectiveGoalSpec,
) -> float:
    """
    paper: r̃_i = (Π_{j=1}^{i-1} γ(ō_j)) r(ō_i)  summed over i (Eq. 2, §5)
    The agent receives already-discounted rewards so the standard RL interface
    (single scalar per step) is preserved even in the objective goals setting.
    """
    total    = 0.0
    discount = 1.0
    for obs in designer_history:
        total    += discount * spec.r(obs)
        discount *= spec.gamma(obs)
    return total


# ── §6: Abel et al. counterexample types ──────────────────────────────────────

# Abel et al. (2021) showed two cases where Markov reward is inexpressive.
# This paper's formalism pinpoints which assumption each violates.

class SteadyStateFailure:
    """
    paper: §6.2 "steady state" counterexample — preferences over unreachable outcomes.
    In a 2-state MDP, policy π1 is preferred over π2 even though they induce
    *identical* outcome distributions D^n_{π1} = D^n_{π2} (state s1 is never reached).
    Diagnosis: violates Assumption 2 (Policy Preferences) — we cannot prefer π1 over π2
    when they induce the same distribution of observable histories.
    Resolution: our formalism requires preferences be grounded in reachable outcomes.
    """
    ...


class EntailmentFailure:
    """
    paper: §6.2 "entailment" counterexample — action value in one state entails another.
    Acceptable policies are those taking *different* actions across two states.
    Diagnosis: violates Axiom 5 (Temporal γ-Indifference).
    Proof sketch (§6.2): for transition t = (s1, a1), distributions A = {(s2,a2)} and
    B = {(s2,a1)}, we need A ≿ B but t·A = (s1,a1,s2,a2) ~ t·B = (s1,a1,s2,a1)
    cannot both hold for any γ(t).
    Resolution: the preference structure itself is irrational under Axiom 5.
    """
    ...


# ── §7: Challenges to the reward hypothesis ───────────────────────────────────

class ConstrainedMDPChallenge:
    """
    paper: §7.2 — Constrained MDPs can violate Independence (Axiom 3) and
    Continuity (Axiom 4).

    Example (Figure 2): two actions {L, R} produce four histories LL, LR, RL, RR
    with cumulative rewards r1 (base) and r2 (constraint).
    Objective: maximize E[r1] s.t. E[r2] ≥ 0.

    Independence violation:
      A = ½RL + ½RR  ≿  B = LL   (A feasible, B infeasible)
      but  ½A + ½C  ≾  ½B + ½C  for C = RR   (preference reverses!)
    Because mixing with C = RR makes B+C feasible while A+C loses expected r1.

    Continuity violation:
      A ≿ B ≿ C but no p ∈ (0,1) makes pB+(1-p)C ~ A,
      because pB+(1-p)C is always infeasible for p < 1.

    Conclusion: constrained objectives embed non-rational preferences under vNM axioms.
    """
    r1: dict[str, float] = field(default_factory=lambda: {"LL": 1, "LR": 0, "RL": 1, "RR": 0})
    r2: dict[str, float] = field(default_factory=lambda: {"LL": -1, "LR": -1, "RL": -1, "RR": 1})


class RiskSensitiveChallenge:
    """
    paper: §7.2 — Risk-sensitive objectives (variance penalization) can force
    non-Markov optimal policies (Bellemare et al., 2023).
    Example: agent sees random reward (0 or 1), then chooses action. Under
    variance penalty, optimal policy is "choose opposite reward" — but this
    depends on history, not current state.
    Diagnosis: violates Axiom 5 (and thus no Markov reward can be equivalent).
    Resolution (objective goals §5): augment state with first reward; then the
    history-dependent information becomes part of the designer's observation stream.
    """
    ...


# ── §7.1: Human irrationality ─────────────────────────────────────────────────

# Kahneman & Tversky showed humans violate vNM axioms (especially Independence).
# Paper's position (§7.1): goals and purposes are what we *mean* to express —
# the normative target — not the behaviors that emerge in their pursuit.
# So human irrationality is irrelevant to the formal correctness of the theorem;
# it just means the reward hypothesis describes what rational agents *should* do.


# ── §4 Algorithm 1: Constructing reward from preferences ──────────────────────

# The paper shows (Algorithm 1, Appendix) there is an *efficient* procedure to
# construct r and γ from a preference relation satisfying Axioms 1–5.
# Sketch: the vNM utility function is recovered from preferences by binary search
# over mixture weights; then r(t) = u(t · ε) and γ(t) is recovered from the
# ratio u(t · h) - r(t) / u(h) for any non-trivially preferred h.


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_discounted_reward_is_markov_utility() -> None:
    # Illustrate that standard γ-discounted reward is a special case of Theorem 4.1
    gamma_val = 0.9
    model = MarkovRewardModel(
        r     = lambda t: 1.0 if t[1] == "good" else 0.0,
        gamma = lambda t: gamma_val,
    )
    h: History = ((("s0", "good"), ("s1", "bad"), ("s2", "good")))
    # u = r0 + γ*(r1 + γ*r2) = 1 + 0.9*(0 + 0.9*1)
    expected = 1.0 + 0.9 * (0.0 + 0.9 * 1.0)
    computed = markov_utility(h, model)
    assert abs(computed - expected) < 1e-9


def test_example_episodic_reward_gamma_zero_at_terminal() -> None:
    # Episodic: γ = 0 at a terminal transition, so no reward propagates past it
    def gamma_episodic(t: Transition) -> float:
        return 0.0 if t[0] == "terminal" else 1.0

    model = MarkovRewardModel(
        r     = lambda t: 10.0 if t[0] == "terminal" else 1.0,
        gamma = gamma_episodic,
    )
    # History: [non-terminal step, terminal step, post-episode step]
    h: History = (("s0", "a"), ("terminal", "a"), ("s1", "a"))
    # u = r(s0,a) + γ(s0,a)*[r(terminal,a) + γ(terminal,a)*u(s1,a)]
    #   = 1 + 1*(10 + 0*1) = 11
    expected = 1.0 + 1.0 * (10.0 + 0.0 * 1.0)
    computed = markov_utility(h, model)
    assert abs(computed - expected) < 1e-9


def test_example_mix_distribution() -> None:
    # Verify mix() produces a valid distribution and that weights sum to 1
    A: HistoryDist = {(("s0", "a"),): 1.0}
    B: HistoryDist = {(("s1", "b"),): 1.0}
    mixed = mix(0.3, A, B)
    total_weight = sum(mixed.values())
    assert abs(total_weight - 1.0) < 1e-9


def test_example_prepend_shifts_history() -> None:
    # t · A prepends transition t to each history sampled from A
    t: Transition = ("s0", "a")
    h: History    = (("s1", "b"),)
    A: HistoryDist = {h: 1.0}
    shifted = prepend_dist(t, A)
    expected_key: History = (("s0", "a"), ("s1", "b"))
    assert expected_key in shifted
    assert abs(shifted[expected_key] - 1.0) < 1e-9


def test_example_temporal_indifference_weights_sum_to_one() -> None:
    # Both sides of Axiom 5 should be valid distributions (weights sum to 1)
    t: Transition  = ("s0", "a")
    A: HistoryDist = {(("s1", "b"),): 1.0}
    B: HistoryDist = {(("s2", "c"),): 1.0}
    gamma          = 0.9
    lhs, rhs       = temporal_gamma_indifference_mixture(t, A, B, gamma)
    assert abs(sum(lhs.values()) - 1.0) < 1e-9
    assert abs(sum(rhs.values()) - 1.0) < 1e-9


def test_example_pre_discounted_reward_objective_goals() -> None:
    # Designer's pre-discounted reward (Eq. 2) matches manual computation
    spec = ObjectiveGoalSpec(
        designer_obs_set = {"good", "neutral", "bad"},
        r     = lambda o: {"good": 1.0, "neutral": 0.0, "bad": -1.0}[o],
        gamma = lambda o: 0.9,
    )
    designer_hist = ["good", "neutral", "bad"]
    # r̃ = 1*(1) + 0.9*(0) + 0.81*(-1) = 1 - 0.81 = 0.19
    result   = pre_discounted_reward(designer_hist, spec)
    expected = 1.0 * 1.0 + 0.9 * 0.0 + 0.81 * (-1.0)
    assert abs(result - expected) < 1e-9


def test_example_vnm_transitivity() -> None:
    # Simple sanity check: a lexicographic preference satisfies transitivity
    def prefer(A: HistoryDist, B: HistoryDist) -> bool:
        # prefer the distribution whose most probable history comes first lexicographically
        top_a = min(A.keys()) if A else ()
        top_b = min(B.keys()) if B else ()
        return top_a <= top_b

    A: HistoryDist = {(("s0", "a"),): 1.0}
    B: HistoryDist = {(("s1", "b"),): 1.0}
    C: HistoryDist = {(("s2", "c"),): 1.0}
    assert VNMAxiom.transitivity(prefer, A, B, C)


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: Algorithm 1 (Appendix) — efficient construction of r and γ from preferences;
#            the binary-search / linear-system procedure requires preference oracle calls
#            not representable without a concrete Oracle class, and is not the theorem's core idea
# uncovered: Theorem 6.1 and 6.2 proofs — formal equivalences between Temporal γ-Indifference
#            and S&R axioms (Memoryless, Additivity); proofs are algebraic manipulations of
#            the axiom definitions; code adds no insight over the theorem statements above
# uncovered: average reward optimality (Appendix) — how the "eventually larger" notion in
#            Assumption 2 captures average reward; requires limits and measure theory,
#            not illuminated by finite Python examples
# uncovered: connection to economics literature (Appendix) — subjective expected utility,
#            Anscombe-Aumann framework, Savage axioms; adjacent theory, not the paper's result
# uncovered: multi-objective Pareto front and Hausner multidimensional utility — touched in §7.2
#            but the paper does not prove results about these, only cites them as challenges
