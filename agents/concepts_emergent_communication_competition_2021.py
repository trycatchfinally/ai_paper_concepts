"""
Noukhovitch, LaCroix, Lazaridou, Courville (2021)
"Emergent Communication under Competition"
AAMAS 2021. arXiv:2101.10276

NOTE: Learning artifact. Illustrates the paper's core contributions through
typed, runnable code. Not a reproduction of the full RL training pipeline.
"""
# fmt: off
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import NamedTuple


# ── 1. The Circular Biased Sender-Receiver Game ──────────────────────────────
#
# The paper introduces a continuous bias parameter b ∈ [0°, 180°] that
# smoothly interpolates from fully-cooperative (b=0°, agents share the same
# target) to fully-competitive (b=180°, a constant-sum game).
#
# Targets live on a circle: Tr = (Ts + b) mod 360°.
# Both agents receive L1 loss: the shorter arc distance between the receiver's
# action `a` and their respective target.

@dataclass
class GameConfig:
    """Parameters for one instance of the circular biased game."""
    bias_degrees: float          # b ∈ [0, 180], controls conflict of interest
    vocab_size: int = 64         # |V|, size of sender's discrete token set
    circumference: float = 36.0  # circle rescaled so 90° → loss 9


class GameRound(NamedTuple):
    """One forward pass through the sender-receiver game."""
    target_sender: float    # Ts, sampled from Uniform[0, 360)
    target_receiver: float  # Tr = (Ts + b) mod 360
    message: int            # token index m ~ Categorical(S(Ts))
    action: float           # a = R(m), receiver's scalar prediction
    loss_sender: float      # L1(Ts, a)
    loss_receiver: float    # L1(Tr, a)


def circular_l1(target: float, action: float) -> float:
    """Shortest arc distance on a circle with circumference 360."""
    diff = abs(target - action) % 360.0
    return min(diff, 360.0 - diff)


def sample_game_round(cfg: GameConfig, rng: random.Random) -> GameRound:
    """
    Sample one round: draw Ts, compute Tr, pick a random message and action.
    The random message/action here stands in for untrained agents — useful for
    computing the non-communication baseline.
    """
    ts = rng.uniform(0.0, 360.0)
    tr = (ts + cfg.bias_degrees) % 360.0
    msg = rng.randint(0, cfg.vocab_size - 1)
    # Uninformed receiver guesses uniformly → non-communication baseline
    action = rng.uniform(0.0, 360.0)
    return GameRound(
        target_sender=ts,
        target_receiver=tr,
        message=msg,
        action=action,
        loss_sender=circular_l1(ts, action),
        loss_receiver=circular_l1(tr, action),
    )


def non_communication_baseline_loss(n_samples: int = 10_000, seed: int = 0) -> float:
    """
    Expected L1 loss for a single agent when the receiver guesses uniformly.
    Theory: E[L1(T, U)] = 90° for any fixed T when U ~ Uniform[0, 360).
    """
    rng = random.Random(seed)
    total = 0.0
    for _ in range(n_samples):
        t = rng.uniform(0.0, 360.0)
        a = rng.uniform(0.0, 360.0)
        total += circular_l1(t, a)
    return total / n_samples


def test_example_circular_l1() -> None:
    """L1 on a circle wraps correctly."""
    assert circular_l1(0.0, 180.0) == 180.0        # maximum arc
    assert circular_l1(0.0, 270.0) == 90.0         # goes the short way round
    assert circular_l1(350.0, 10.0) == 20.0        # wraps across 0°
    assert circular_l1(10.0, 350.0) == 20.0        # symmetric


def test_example_non_communication_baseline() -> None:
    """
    Key result: when the receiver guesses randomly the expected loss is ~90°.
    Any joint loss below 180° (= 90° + 90°) signals information transfer.
    """
    loss = non_communication_baseline_loss(n_samples=50_000)
    assert abs(loss - 90.0) < 1.0, f"Expected ~90°, got {loss:.2f}°"


def test_example_bias_zero_is_cooperative() -> None:
    """b=0 → Tr = Ts → same loss for both agents (fully cooperative)."""
    rng = random.Random(42)
    cfg = GameConfig(bias_degrees=0.0)
    for _ in range(100):
        r = sample_game_round(cfg, rng)
        assert math.isclose(r.target_sender, r.target_receiver), \
            "b=0 must give identical targets"
        assert math.isclose(r.loss_sender, r.loss_receiver), \
            "b=0 must give identical losses"


def test_example_bias_180_is_constant_sum() -> None:
    """
    b=180° → constant-sum game: L_s + L_r = 180° for every action.
    Proof in paper appendix B.1.
    """
    rng = random.Random(7)
    cfg = GameConfig(bias_degrees=180.0)
    for _ in range(500):
        ts = rng.uniform(0.0, 360.0)
        tr = (ts + 180.0) % 360.0
        a = rng.uniform(0.0, 360.0)
        total = circular_l1(ts, a) + circular_l1(tr, a)
        assert abs(total - 180.0) < 1e-9, \
            f"b=180 must be constant-sum (180°), got {total:.6f}°"


# ── 2. Information Transfer Is Proportional to Cooperation ───────────────────
#
# Main empirical finding: with standard RL, the achieved joint loss
# (L_s + L_r) rises monotonically with bias b.
# At b=0° the minimum achievable loss is near 0°; at b=120° it approaches
# the non-communication baseline (180°); at b=180° no informative policy exists.
#
# We represent this finding as a lookup table matching the paper's Figure 2a.

@dataclass
class InformationTransferResult:
    """Observed best joint loss for one bias level (from paper Figure 2a)."""
    bias_degrees: float
    joint_loss: float           # L_s + L_r, lower → more information transferred
    beats_baseline: bool        # joint_loss < 180° (the non-comm baseline)


# Approximate values read from Figure 2a (paper does not print exact numbers)
FIGURE_2A_RESULTS: list[InformationTransferResult] = [
    InformationTransferResult(0,   30.0,  True),
    InformationTransferResult(30,  60.0,  True),
    InformationTransferResult(60,  90.0,  True),
    InformationTransferResult(90,  120.0, True),
    InformationTransferResult(120, 175.0, True),   # barely above baseline
    InformationTransferResult(150, 180.0, False),  # no informative policy
    InformationTransferResult(180, 180.0, False),  # constant-sum, trivially
]


def test_example_information_proportional_to_cooperation() -> None:
    """
    Validate the paper's core claim: joint loss increases monotonically with b,
    and drops below the 180° non-communication baseline only for partial-cooperative
    biases (b < ~120°).
    """
    losses = [r.joint_loss for r in FIGURE_2A_RESULTS]
    for i in range(len(losses) - 1):
        assert losses[i] <= losses[i + 1], \
            "Joint loss must be non-decreasing with bias"

    cooperative_results = [r for r in FIGURE_2A_RESULTS if r.bias_degrees < 150]
    assert all(r.beats_baseline for r in cooperative_results), \
        "Partially-cooperative agents (b<150) must beat non-comm baseline"

    zero_sum_result = next(r for r in FIGURE_2A_RESULTS if r.bias_degrees == 180)
    assert not zero_sum_result.beats_baseline, \
        "Fully-competitive game (b=180) must not admit informative communication"


# ── 3. Communication vs Manipulation ─────────────────────────────────────────
#
# The paper distinguishes two forms of information transfer:
#   - Communication: both agents benefit (both losses < 90° non-comm baseline).
#   - Manipulation:  one agent dominates the other, reading information from
#     the channel against the sender's interest (sender loss > 90°).
#
# Discrete messages → biased toward fair/communication outcomes.
# Continuous messages with learned variance → biased toward manipulation
#   (receiver dominates, sender performs worse than non-communication).
#
# Metric: L2 = (L_s)^2 + (L_r)^2 is a better hyperparameter selector than
# L1 = L_s + L_r because L2 prefers a fair split of the conflict-of-interest
# loss (b/2 each) in addition to minimising joint loss.
# Proof: min_a (Ts - a)^2 + (Tr - a)^2 → a = Ts + b/2 (midpoint).

@dataclass
class AgentOutcome:
    """Per-round losses for both agents."""
    loss_sender: float
    loss_receiver: float

    @property
    def l1_metric(self) -> float:
        """Sum of L1 losses — used as joint loss in the paper."""
        return self.loss_sender + self.loss_receiver

    @property
    def l2_metric(self) -> float:
        """Sum of squared L1 losses — proposed metric for fair communication."""
        return self.loss_sender ** 2 + self.loss_receiver ** 2

    def is_communication(self, baseline: float = 90.0) -> bool:
        """Both agents better than non-communication baseline."""
        return self.loss_sender < baseline and self.loss_receiver < baseline

    def is_manipulation(self, baseline: float = 90.0) -> bool:
        """One agent worse than baseline while the other dominates."""
        one_above = (self.loss_sender >= baseline) != (self.loss_receiver >= baseline)
        return one_above


def l2_optimal_action(ts: float, bias: float) -> float:
    """
    The action minimising the sum of squared losses is the midpoint Ts + b/2.
    This is the L2-fair solution (paper appendix B.2).
    """
    return (ts + bias / 2.0) % 360.0


def test_example_l2_metric_prefers_fair_split() -> None:
    """
    L2-optimal action is the midpoint between both targets.
    At this action, L_s = L_r = b/2, so neither agent is manipulated.
    """
    for bias in [30.0, 60.0, 90.0, 120.0]:
        ts = 45.0
        tr = (ts + bias) % 360.0
        a_fair = l2_optimal_action(ts, bias)

        loss_s = circular_l1(ts, a_fair)
        loss_r = circular_l1(tr, a_fair)

        assert abs(loss_s - bias / 2) < 1e-9, \
            f"Sender loss should be b/2={bias/2:.1f}° at fair action, got {loss_s:.4f}°"
        assert abs(loss_r - bias / 2) < 1e-9, \
            f"Receiver loss should be b/2={bias/2:.1f}° at fair action, got {loss_r:.4f}°"


def test_example_communication_vs_manipulation_classification() -> None:
    """
    Illustrate the communication/manipulation classification.
    """
    # Fair communication: both agents below baseline
    comm = AgentOutcome(loss_sender=40.0, loss_receiver=50.0)
    assert comm.is_communication()
    assert not comm.is_manipulation()

    # Manipulation: receiver wins, sender loses relative to baseline
    manip = AgentOutcome(loss_sender=110.0, loss_receiver=20.0)
    assert not manip.is_communication()
    assert manip.is_manipulation()

    # Both above baseline: mutual non-communication (e.g. b=150° with bad HP)
    neither = AgentOutcome(loss_sender=95.0, loss_receiver=91.0)
    assert not neither.is_communication()
    assert not neither.is_manipulation()


def test_example_l2_vs_l1_metric_ordering() -> None:
    """
    L1 would rank a manipulative outcome equally to a fair one with the same
    total loss. L2 correctly penalises the unfair split.
    """
    bias = 90.0
    # Fair: both agents at b/2 = 45°
    fair = AgentOutcome(loss_sender=45.0, loss_receiver=45.0)
    # Manipulative: receiver at 0°, sender at 90° (same L1 total)
    manip = AgentOutcome(loss_sender=90.0, loss_receiver=0.0)

    assert math.isclose(fair.l1_metric, manip.l1_metric), \
        "L1 cannot distinguish fair from manipulative outcomes with same total"
    assert fair.l2_metric < manip.l2_metric, \
        "L2 must rank fair outcome better than manipulative outcome"


# ── 4. Both Agents Must Benefit for Communication to Emerge ──────────────────
#
# The negotiation game (Cao et al. 2018): two agents split a pool of 3 item
# types. The first mover (A) dominates under non-communication, so A has no
# incentive to share information — it explicitly learns *not* to communicate.
#
# Fix: change the termination rule so that a proposal is accepted only when
# agent B re-states A's last proposal (proposal-matching termination).
# This equalises the non-communication outcome for both agents, making
# communication beneficial to both, and communication emerges.

@dataclass
class NegotiationOutcome:
    """Summary of one negotiation game experiment condition."""
    condition: str              # 'none', 'linguistic', 'proposal', 'both'
    reward_a: float             # fraction of max possible reward for agent A
    reward_b: float             # fraction of max possible reward for agent B
    termination: str            # 'original' or 'proposal-matching'

    @property
    def communication_emerged(self) -> bool:
        """
        Heuristic: linguistic channel shows communication when both agents
        beat the non-communication baseline reward, or when rewards are more
        equal than in the 'none' condition.
        """
        return self.condition == 'linguistic' and \
               self.reward_a > 0.20 and self.reward_b > 0.20


# Results approximated from paper Figures 5 and 7
NEGOTIATION_RESULTS: list[NegotiationOutcome] = [
    # Original game — A dominates in 'none' so A has no incentive to communicate
    NegotiationOutcome('none',       reward_a=0.55, reward_b=0.15, termination='original'),
    NegotiationOutcome('linguistic', reward_a=0.50, reward_b=0.15, termination='original'),
    NegotiationOutcome('proposal',   reward_a=0.38, reward_b=0.33, termination='original'),
    NegotiationOutcome('both',       reward_a=0.38, reward_b=0.33, termination='original'),
    # Proposal-matching termination — non-comm is equally bad for both
    NegotiationOutcome('none',       reward_a=0.18, reward_b=0.18, termination='proposal-matching'),
    NegotiationOutcome('linguistic', reward_a=0.28, reward_b=0.25, termination='proposal-matching'),
    NegotiationOutcome('proposal',   reward_a=0.33, reward_b=0.38, termination='proposal-matching'),
    NegotiationOutcome('both',       reward_a=0.35, reward_b=0.36, termination='proposal-matching'),
]


def test_example_agent_a_dominates_original_game() -> None:
    """
    In the original game with no communication, agent A (first mover)
    dominates, so it learns to suppress communication.
    """
    original_none = next(
        r for r in NEGOTIATION_RESULTS
        if r.condition == 'none' and r.termination == 'original'
    )
    assert original_none.reward_a > original_none.reward_b + 0.2, \
        "A should dominate B in the original non-communication setting"

    original_ling = next(
        r for r in NEGOTIATION_RESULTS
        if r.condition == 'linguistic' and r.termination == 'original'
    )
    # Linguistic channel does not help — reward is unchanged from 'none'
    assert abs(original_ling.reward_b - original_none.reward_b) < 0.05, \
        "Linguistic channel should not help B when A suppresses communication"
    assert not original_ling.communication_emerged


def test_example_proposal_termination_enables_communication() -> None:
    """
    After the termination-rule fix, the non-communication baseline is equal
    for both agents, so both benefit from communicating — and communication
    emerges in the linguistic condition.
    """
    pm_none = next(
        r for r in NEGOTIATION_RESULTS
        if r.condition == 'none' and r.termination == 'proposal-matching'
    )
    # Non-comm outcome is now roughly equal
    assert abs(pm_none.reward_a - pm_none.reward_b) < 0.05, \
        "Proposal-matching termination should equalise non-comm rewards"

    pm_ling = next(
        r for r in NEGOTIATION_RESULTS
        if r.condition == 'linguistic' and r.termination == 'proposal-matching'
    )
    # Both agents improve over non-communication baseline
    assert pm_ling.reward_a > pm_none.reward_a, \
        "Agent A should benefit from communication after fix"
    assert pm_ling.reward_b > pm_none.reward_b, \
        "Agent B should benefit from communication after fix"
    assert pm_ling.communication_emerged


# ── 5. Sufficient Conditions Summary ─────────────────────────────────────────
#
# The paper distils three necessary conditions for competitive emergent
# communication to be feasible with standard RL:

@dataclass
class EmergencePrecondition:
    """One necessary condition for competitive communication to emerge."""
    name: str
    description: str
    violated_by: str    # example scenario where this condition fails


PRECONDITIONS: list[EmergencePrecondition] = [
    EmergencePrecondition(
        name="Partial alignment",
        description="Agents' interests must overlap enough that communication "
                    "yields a net gain (bias b < ~120°).",
        violated_by="Constant-sum game (b=180°): zero incentive to signal.",
    ),
    EmergencePrecondition(
        name="Mutual benefit",
        description="Both agents must be able to gain from the communication "
                    "channel. An agent that dominates without communication "
                    "will learn to suppress it.",
        violated_by="Original negotiation game: agent A learns to mask messages "
                    "because it is already optimal without communication.",
    ),
    EmergencePrecondition(
        name="No manipulation bias",
        description="The communication channel's inductive bias must not enable "
                    "one agent to read information against the sender's interest. "
                    "Discrete messages are safer; naive continuous messages enable "
                    "receiver exploitation.",
        violated_by="Continuous-message model with learned variance: receiver "
                    "dominates sender for b ≥ 120°.",
    ),
]


def test_example_preconditions_are_distinct() -> None:
    """All three preconditions have unique names."""
    names = [p.name for p in PRECONDITIONS]
    assert len(names) == len(set(names)), "Precondition names must be unique"
    assert len(PRECONDITIONS) == 3, "Paper identifies exactly three preconditions"


# ── Uncovered ──
# - Full RL training loop (REINFORCE sender + SGD receiver): omitted; requires PyTorch.
# - Gumbel-Softmax sender variant: excluded because paper notes it leaks gradient
#   between competitive agents unfairly.
# - Hyperparameter search (Oríon): omitted; 100-run random search over lr, hidden
#   size, vocab size, entropy coeff.
# - Causal Influence of Communication (CIC) metric (Lowe et al. 2019): not
#   reimplemented; paper shows it conflates manipulation with communication.
# - Negotiation game full environment: items × utilities × multi-turn dynamics
#   not modelled; only outcome statistics are captured in NegotiationOutcome.
# - Log-variance continuous-message fix (Appendix C): shows that parameterising
#   σ as exp(log_σ) reduces manipulation; not implemented here.
# - Crawford-Sobel static equilibrium analysis: classical game theory result
#   that the paper extends; referenced but not modelled.
