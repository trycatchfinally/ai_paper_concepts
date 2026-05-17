"""
Oudeyer & Kaplan (2007) — "What is Intrinsic Motivation? A Typology of Computational Approaches"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ── Sensorimotor Flow ─────────────────────────────────────────────────────────
# Paper §3: the robot is characterized by continuously flowing sensory (s_i) and
# motor (m_i) channel values. SM(t) = vector of all sensorimotor values at time t.
# The typology is defined entirely over properties of this flow.

SensorimotorVector = list[float]   # SM(t): values of all sensor + motor channels at t


# ── Motivation Taxonomy Dimensions ────────────────────────────────────────────
# Paper Fig. 7: each model is classified along three orthogonal axes.

class Adaptivity(str, Enum):
    ADAPTIVE = "adaptive"   # reward depends on history; same state → different reward over time
    FIXED    = "fixed"      # reward is always the same for the same SM situation

class HomeostaticType(str, Enum):
    HOMEOSTATIC  = "homeostatic"   # drives organism toward equilibrium / comfort zone
    HETEROSTATIC = "heterostatic"  # drives organism away from its habitual state (unsatiable)

class ModelKind(str, Enum):
    KNOWLEDGE_BASED   = "knowledge-based"   # uses predictors or probability distributions
    COMPETENCE_BASED  = "competence-based"  # uses self-set goal achievement measures
    MORPHOLOGICAL     = "morphological"     # uses raw statistical properties of SM flow


# ── Information-Theoretic Reward Models ──────────────────────────────────────
# Paper §3.1: "Knowledge-based" models using probability distributions P(e_k).
# Entropy H(E) = -∑ P(e_k) log P(e_k) over events e_k.

@dataclass
class EventDistribution:
    """Estimated distribution over sensorimotor events; built incrementally."""
    counts: dict[str, int]  = field(default_factory=dict)  # event → observed count
    total:  int             = 0

    def update(self, event: str) -> None:
        self.counts[event] = self.counts.get(event, 0) + 1
        self.total        += 1

    def probability(self, event: str) -> float:
        if self.total == 0:
            return 0.0
        return self.counts.get(event, 0) / self.total  # P(e_k)


def uncertainty_motivation(dist: EventDistribution, event: str, C: float = 1.0) -> float:
    """
    UM (paper §3.1): reward ∝ 1/P(e_k) — novel (rare) events are most rewarding.
    Drives agent toward infrequently visited states.
    """
    p = dist.probability(event)
    if p == 0.0:
        return float("inf")   # unseen event is maximally novel
    return C / p


def information_gain_motivation(
    dist_before: EventDistribution,
    dist_after:  EventDistribution,
    event: str,
) -> float:
    """
    IGM (paper §3.1): reward = decrease in entropy after observing e_k.
    Models the 'pleasure of learning' / knowledge assimilation.
    """
    def entropy(d: EventDistribution) -> float:
        import math
        result = 0.0
        for cnt in d.counts.values():
            if cnt > 0 and d.total > 0:
                p      = cnt / d.total
                result -= p * math.log2(p)  # H = -∑ p log p
        return result

    _ = event   # entropy is over the full distribution, not a single event
    return entropy(dist_before) - entropy(dist_after)  # positive = entropy decreased


def distributional_surprise_motivation(dist: EventDistribution, event: str, C: float = 1.0) -> float:
    """
    DSM (paper §3.1): non-linear reward for events that strongly violated expectation.
    Different from UM: a uniform distribution produces high UM but low DSM.
    Stub — full form requires tracking expected probability vs. observed.
    """
    p = dist.probability(event)
    if p <= 0.0:
        return C  # maximally surprising
    return C * (1.0 - p) ** 2   # quadratic penalty for expected events


# ── Predictive Reward Models ──────────────────────────────────────────────────
# Paper §3.1: "Knowledge-based" models using explicit predictors Π.
# Π(SM(→t)) → ê_{k}(t+1); prediction error E_r(t) = ||ê_{k} - e_k||.

class Predictor:
    """Stub for a learned predictor (neural net, SVM, …) over SM events."""

    def predict(self, context: SensorimotorVector) -> SensorimotorVector:
        """ê_k(t+1): predicted next SM state given current context SM(→t)."""
        raise NotImplementedError

    def update(self, context: SensorimotorVector, actual: SensorimotorVector) -> None:
        """Improve predictor given a new (context, observation) pair."""
        raise NotImplementedError


def prediction_error(
    predicted: SensorimotorVector,
    actual:    SensorimotorVector,
) -> float:
    """E_r(t) = distance between predicted and actual SM state (paper §3.1)."""
    sq_sum: float = sum((p - a) ** 2 for p, a in zip(predicted, actual))
    return float(sq_sum ** 0.5)


def novelty_motivation(error: float, C: float = 1.0) -> float:
    """
    NM (paper §3.1): reward ∝ prediction error — high error means novel region.
    Simplest predictive model; identical to raw prediction error as reward.
    """
    return C * error


@dataclass
class SensorimotorRegion:
    """
    A contiguous region R_n in SM space; used for local error averaging in LPM.
    Paper §3.1: regions are adaptively built, e.g. by iterative splitting.
    """
    center: SensorimotorVector
    radius: float
    recent_errors: list[float] = field(default_factory=list)  # E_r values in this region

    def mean_error(self) -> float:
        if not self.recent_errors:
            return 0.0
        return sum(self.recent_errors) / len(self.recent_errors)


def learning_progress_motivation(
    region:     SensorimotorRegion,
    tau:        int   = 5,    # window length for smoothing
    theta:      int   = 10,   # lag: compare current window to window θ steps ago
) -> float:
    """
    LPM (paper §3.1): reward = decrease in mean prediction error in region R_n.
    Avoids naive comparison across different SM regions; computes derivative of
    prediction progress within each region separately.
    Implemented as first differences of windowed means.
    """
    errors = region.recent_errors
    if len(errors) < theta + tau:
        return 0.0
    recent_mean = sum(errors[-tau:]) / tau
    older_mean  = sum(errors[-(tau + theta): -theta]) / tau
    return older_mean - recent_mean   # positive = error is decreasing = learning is progressing


# ── Competence-Based Models ───────────────────────────────────────────────────
# Paper §3.2: agent sets self-determined goals g_k; reward is based on
# how well it achieves them. Two time scales: physical t and episodic t_g.

@dataclass
class GoalReachingEpisode:
    """
    One goal-reaching episode (paper §3.2).
    goal_set   = g_k(t_g): SM configuration the agent aims for
    goal_reached = g_k'(t_g): SM configuration actually reached at episode end
    """
    goal_set:     SensorimotorVector
    goal_reached: SensorimotorVector

    def misachievement(self) -> float:
        """l_a(g_k, t_g): distance between goal and outcome (0 = perfect)."""
        return prediction_error(self.goal_set, self.goal_reached)


def maximizing_incompetence_motivation(episode: GoalReachingEpisode) -> float:
    """
    IM (paper §3.2): reward ∝ misachievement — push agent toward hardest goals.
    Opposite of FM; high reward for goals the agent fails at.
    """
    return episode.misachievement()


def competence_progress_motivation(
    prev_mean_achievement: float,
    curr_mean_achievement: float,
) -> float:
    """
    CPM / Flow motivation (paper §3.2, citing Csikszentmihalyi 1991):
    reward = improvement in goal-reaching performance.
    Models 'flow': neither too easy (boring) nor too hard (frustrating).
    achievement values are [0..1] where 1 = perfect achievement.
    """
    return curr_mean_achievement - prev_mean_achievement   # positive = getting better


# ── Morphological Models ──────────────────────────────────────────────────────
# Paper §3.3: rewards based purely on mathematical properties of the SM flow,
# independent of what any internal predictor knows or can do.

def synchronicity_motivation(
    channel_a: list[float],
    channel_b: list[float],
) -> float:
    """
    SyncM (paper §3.3): reward for high short-term correlation between SM channels.
    Paper uses mutual information or Crutchfield's normalized information distance.
    Here: Pearson correlation as a proxy for synchronicity s(SM_j, SM_i).
    """
    n  = len(channel_a)
    if n < 2:
        return 0.0
    mean_a: float = sum(channel_a) / n
    mean_b: float = sum(channel_b) / n
    num:   float = sum((a - mean_a) * (b - mean_b) for a, b in zip(channel_a, channel_b))
    sq_a:  float = sum((a - mean_a) ** 2 for a in channel_a)
    sq_b:  float = sum((b - mean_b) ** 2 for b in channel_b)
    den_a  = sq_a ** 0.5
    den_b  = sq_b ** 0.5
    if den_a == 0.0 or den_b == 0.0:
        return 0.0
    return float(num / (den_a * den_b))  # ∈ [-1, 1]; 1 = perfect synchrony


def stability_motivation(
    sm_current: SensorimotorVector,
    sm_mean:    SensorimotorVector,
) -> float:
    """
    StabM (paper §3.3): reward for staying close to recent SM average.
    Negative of variance motivation; leads to tracking / fixed-point behavior.
    """
    return -prediction_error(sm_current, sm_mean)   # high reward = close to mean


def variance_motivation(
    sm_current: SensorimotorVector,
    sm_mean:    SensorimotorVector,
) -> float:
    """
    VarM (paper §3.3): reward for high variance in SM channels.
    Opposite of StabM; pushes agent away from equilibrium.
    """
    return prediction_error(sm_current, sm_mean)   # high reward = far from mean


# ── Multi-Reward Architecture ─────────────────────────────────────────────────
# Paper §2: multiple motivation systems can co-exist; reward is a "common currency"
# that lets the agent arbitrate between conflicting drives (McFarland & Bosser 1994).

RewardFn = Callable[[SensorimotorVector], float]

@dataclass
class MotivationSystem:
    """
    Composite reward module: weighted sum of intrinsic motivation components.
    Paper §2: each component generates a numerical reward; CRL algorithm maximizes
    expected cumulated sum; weights allow priority among competing drives.
    """
    components: list[tuple[float, RewardFn]]   # (weight, reward_fn) pairs

    def total_reward(self, sm: SensorimotorVector) -> float:
        return sum(w * fn(sm) for w, fn in self.components)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_uncertainty_motivation() -> None:
    # UM: rare events produce high reward; common events produce low reward
    dist = EventDistribution()
    for _ in range(100):
        dist.update("A")
    for _ in range(5):
        dist.update("B")
    reward_a = uncertainty_motivation(dist, "A")
    reward_b = uncertainty_motivation(dist, "B")
    assert reward_b > reward_a   # B is rarer, hence more novel / rewarding


def test_example_learning_progress_motivation() -> None:
    # LPM: reward is positive when prediction errors in a region are decreasing
    region = SensorimotorRegion(center=[0.0, 0.0], radius=1.0)
    region.recent_errors = [1.0, 0.9, 0.8, 0.7, 0.6,   # older window: mean ≈ 0.8
                            0.5, 0.4, 0.3, 0.2, 0.1,   # ...
                            0.09, 0.08, 0.07, 0.06, 0.05]  # recent window: mean ≈ 0.07
    reward = learning_progress_motivation(region, tau=5, theta=5)
    assert reward > 0.0   # errors decreased → positive learning progress reward


def test_example_flow_motivation() -> None:
    # CPM: reward competence *progress*, not absolute competence
    # getting better at a medium-difficulty task → high reward
    reward_improving   = competence_progress_motivation(prev_mean_achievement=0.4,
                                                        curr_mean_achievement=0.7)
    reward_stagnant    = competence_progress_motivation(prev_mean_achievement=0.95,
                                                        curr_mean_achievement=0.96)
    reward_regressing  = competence_progress_motivation(prev_mean_achievement=0.6,
                                                        curr_mean_achievement=0.4)
    assert reward_improving  > reward_stagnant
    assert reward_regressing < 0.0


def test_example_composite_architecture() -> None:
    # Multiple drives combined with weights (paper §2 "common currency")
    novelty_fn: RewardFn = lambda sm: 1.0 / (1.0 + sm[0])
    stability_fn: RewardFn = lambda sm: -abs(sm[0])
    system = MotivationSystem(components=[
        (0.7, novelty_fn),
        (0.3, stability_fn),
    ])
    reward = system.total_reward([0.5])
    _ = reward


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: predictive surprise motivation (SM) — requires a meta-predictor
#            MetaΠ that predicts the error of Π; two-level architecture adds
#            complexity without changing the concept from LPM
# uncovered: distributional familiarity motivation (DFM) and predictive familiarity (FM)
#            — these are sign-flipped variants of UM / NM; the inversion is trivial
#            to understand from prose; code would be identical except for negation
# uncovered: formal entropy derivations — mathematical proofs of convergence or
#            information-theoretic bounds; better read in the text
# uncovered: intermediate level of novelty motivation (ILNM) — threshold-based
#            extension of NM; structurally clear once NM is understood
# uncovered: region-splitting mechanism — adaptive construction of R_n regions
#            described in Oudeyer et al. (2007); a separate paper's contribution
# uncovered: non-intrinsic motivation examples (SocM, EnerM) — homeostatic drives
#            defined by fixed sensory channels; present in paper for contrast only
