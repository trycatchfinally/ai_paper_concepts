"""
Cao, Lazaridou et al. (2018) — "Emergent Communication through Negotiation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
import numpy as np


# ── Core Question ─────────────────────────────────────────────────────────────
# What task structures enable emergent communication?
# Prior work studied cooperative Lewis signaling games (referential tasks).
# This paper studies a semi-cooperative negotiation game with private utilities,
# testing whether self-interested agents can develop language, and whether
# "cooperation is necessary for language to emerge" (Abstract).


# ── Negotiation Environment ───────────────────────────────────────────────────
# §2.1: two agents divide a pool of 3 item types (books, hats, balls).
# Item quantities: i ∈ {0,...,5}^3 (sampled uniformly each round).
# Utilities: u_j ∈ {0,...,10}^3 (sampled per agent; private/hidden).
# Constraint: at least one non-zero utility per agent.
# Max turns N sampled from truncated Poisson(mean=7, range=4-10) to prevent
# "first-mover advantage" in the ultimatum game structure (§2.1).

@dataclass
class NegotiationRound:
    """One negotiation episode (§2.1)."""
    item_pool:     np.ndarray   # i ∈ {0,...,5}^3; [books, hats, balls]
    utility_a:     np.ndarray   # u_A ∈ {0,...,10}^3; private to agent A
    utility_b:     np.ndarray   # u_B ∈ {0,...,10}^3; private to agent B
    max_turns:     int          # N; sampled from truncated Poisson(7) ∈ [4,10]


def compute_rewards(
    round_: NegotiationRound,
    proposal: np.ndarray,  # p ∈ {0,...,5}^3; items agent A gets
    agreeing_agent: int,   # which agent accepted (0=A, 1=B)
) -> tuple[float, float]:
    """
    §2.1: if agent B accepts A's last proposal p:
      R_A = u_A · p
      R_B = u_B · (i - p)
    If proposal is invalid (sum > pool), both get 0.
    If no agreement in N turns, both get 0.
    """
    items_b = round_.item_pool - proposal
    if np.any(items_b < 0):   # invalid: asked for more than exists
        return 0.0, 0.0
    r_a = float(np.dot(round_.utility_a, proposal))
    r_b = float(np.dot(round_.utility_b, items_b))
    return r_a, r_b


# ── Communication Channels ────────────────────────────────────────────────────
# §2.2: two distinct communication protocols studied independently and jointly.
#
# (1) Proposal channel (grounded):
#     - Direct transmission of proposed item division p_j
#     - Pre-grounded: inherent semantic link to action space
#     - Binding: commits sender to proposal
#     - Verifiable: opponent can check proposal against item pool
#
# (2) Linguistic channel (cheap talk):
#     - Sequences of arbitrary symbols; no pre-assigned meaning
#     - Non-binding: does not commit sender to any action
#     - Unverifiable: no link between utterance and private proposal
#
# Key finding: self-interested agents succeed with proposal channel but fail
# with cheap talk. Prosocial agents learn to use cheap talk effectively.

class ChannelType(str, Enum):
    PROPOSAL   = "proposal"    # grounded; binding; verifiable
    LINGUISTIC = "linguistic"  # cheap talk; non-binding; unverifiable
    BOTH       = "both"
    NONE       = "none"


@dataclass
class CommunicationConfiguration:
    """§2.2: which channels are active in an experiment."""
    channel:       ChannelType
    proposal_open: bool   # if closed, proposal still computed but NOT revealed
    linguistic_open: bool


# ── Reward Schemes and Agent Sociality ───────────────────────────────────────
# §2.3: varying degrees of prosociality via reward formula R = αR_A + βR_B.
#
# Selfish:   α=1, β=0  → maximize own reward only
# Prosocial: α=1, β=1  → maximize sum of both rewards
# Prosocial agents have incentive to communicate true utilities for optimal allocation.
# Selfish agents have no such incentive; cooperation is not needed for proposal channel.

@dataclass(frozen=True)
class RewardScheme:
    alpha: float   # weight on own reward
    beta:  float   # weight on partner's reward

    @classmethod
    def selfish(cls) -> RewardScheme:
        return cls(alpha=1.0, beta=0.0)   # §2.3: self-interested

    @classmethod
    def prosocial(cls) -> RewardScheme:
        return cls(alpha=1.0, beta=1.0)   # §2.3: social optimum

    def compute(self, r_a: float, r_b: float, agent_is_a: bool) -> float:
        """Reward from perspective of one agent."""
        if agent_is_a:
            return self.alpha * r_a + self.beta * r_b
        return self.alpha * r_b + self.beta * r_a


# ── Agent Architecture ────────────────────────────────────────────────────────
# §2.4: agent receives three inputs at each turn t:
#   (1) item context c_j = [i; u_j] — item pool + own utilities
#   (2) utterance m_{t-1} from other agent (previous turn)
#   (3) proposal p_{t-1} from other agent (previous turn)
# Two separate embedding tables: one for item/proposal (grounded semantics),
# one for utterances (ungrounded cheap talk semantics).
# Each input sequence encoded by a separate LSTM → h_t^c, h_t^m, h_t^p.
# Concatenated → feedforward + ReLU → hidden state h_t.

@dataclass
class AgentState:
    """Inputs to one agent at turn t (§2.4)."""
    item_context:      np.ndarray   # [i; u_j]; shape (6,) for 3 items + 3 utilities
    prev_utterance:    np.ndarray   # m_{t-1}; dummy if linguistic channel closed
    prev_proposal:     np.ndarray   # p_{t-1}; dummy if proposal channel closed


@dataclass
class AgentPolicies:
    """
    Three sub-policies produced from hidden state h_t (§2.4).
    All three are conditioned on the same h_t but parameterized separately.
    """
    # π_term: probability of terminating negotiation (accepting last opponent proposal)
    # implemented as single feedforward → sigmoid
    pi_term:  float   # ∈ [0,1]

    # π_utt: policy for linguistic utterance sequence (LSTM unrolled from h_t)
    # symbols emitted autoregressively
    pi_utt:   list[int]   # sequence of symbol indices

    # π_prop: 3 separate feedforward networks (one per item type) → distribution over {0,...,5}
    pi_prop:  np.ndarray   # shape (3,); item counts proposed


@dataclass
class NegotiationTrajectory:
    """Full episode (§2.4): sequence of agent action triples."""
    # (e_t, m_t, p_t) per turn; agents alternate (A on odd turns, B on even)
    turns: list[tuple[bool, list[int], np.ndarray]]   # (terminate, utterance, proposal)
    final_reward_a: float
    final_reward_b: float


# ── Key Empirical Findings ────────────────────────────────────────────────────
# §Experiments:
#   1. Selfish + proposal channel: agents learn fair division (~60% utility each)
#   2. Selfish + linguistic channel: agents fail; messages collapse to single symbol
#   3. Prosocial + linguistic channel: agents learn cheap talk → optimal allocation
#   4. Community experiment: agent identifiability aids negotiation with diverse partners

@dataclass
class ExperimentalFindings:
    """Summary of §3 empirical results."""
    selfish_proposal_success:    bool = True   # proposal channel works for selfish agents
    selfish_linguistic_success:  bool = False  # cheap talk fails for selfish agents
    prosocial_linguistic_success: bool = True  # cheap talk works for prosocial agents
    # Implication: cooperation is necessary for language to emerge (cheap talk case)
    cooperation_necessary_for_language: bool = True


# ── Agent Identifiability in Communities ─────────────────────────────────────
# §4: when agents interact with a community of agents having varying prosociality,
# knowing the identity of the opponent aids negotiation.
# Theory of Mind: inferring opponent's beliefs/sophistication from behavior.
# Identifiable agents: can modulate strategy based on opponent type.

@dataclass
class CommunityExperiment:
    """§4: one agent interacts with agents of varying prosociality levels."""
    prosociality_levels: list[float]   # β values for different community members
    use_identifiability: bool          # can the agent identify which partner it faces?
    # Identifiable agents achieve higher joint reward through opponent modeling.


# ── Training Objective ────────────────────────────────────────────────────────
# §2.4: maximize E[R_i(τ)] + H(π_i) (entropy regularization for exploration).
# REINFORCE update with exponentially smoothed mean baseline.
# Each agent has its own objective; coupled by shared trajectory.

@dataclass
class TrainingObjective:
    entropy_weight: float = 0.1   # H(π_i) regularizer; encourages exploration
    # At test time: argmax policy (no sampling)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_reward_computation() -> None:
    # §2.1: agent A proposes to take 3 books, 1 hat, 0 balls from pool [5,3,2]
    round_ = NegotiationRound(
        item_pool=np.array([5, 3, 2]),
        utility_a=np.array([3, 5, 1]),   # A values hats most
        utility_b=np.array([1, 2, 8]),   # B values balls most
        max_turns=7,
    )
    proposal = np.array([3, 1, 0])   # A takes 3 books, 1 hat, 0 balls
    r_a, r_b = compute_rewards(round_, proposal, agreeing_agent=1)
    _ = r_a, r_b   # r_A = 3*3 + 1*5 + 0*1 = 14; r_B = 2*1 + 2*2 + 2*8 = 22

def test_example_reward_scheme_contrast() -> None:
    # §2.3: selfish vs prosocial reward functions
    selfish  = RewardScheme.selfish()
    prosocial = RewardScheme.prosocial()
    r_a, r_b = 14.0, 22.0
    assert selfish.compute(r_a, r_b, agent_is_a=True) == 14.0     # own reward only
    assert prosocial.compute(r_a, r_b, agent_is_a=True) == 36.0   # sum of both

def test_example_channel_configuration() -> None:
    # §2.2: four communication configurations tested in paper
    configs = [
        CommunicationConfiguration(ChannelType.PROPOSAL,   proposal_open=True,  linguistic_open=False),
        CommunicationConfiguration(ChannelType.LINGUISTIC,  proposal_open=False, linguistic_open=True),
        CommunicationConfiguration(ChannelType.BOTH,        proposal_open=True,  linguistic_open=True),
        CommunicationConfiguration(ChannelType.NONE,        proposal_open=False, linguistic_open=False),
    ]
    _ = configs

def test_example_key_finding() -> None:
    # §3: core result — cooperation determines whether cheap talk is useful
    findings = ExperimentalFindings()
    assert findings.selfish_proposal_success is True
    assert findings.selfish_linguistic_success is False
    assert findings.cooperation_necessary_for_language is True


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: LSTM architecture details — standard recurrent model; not the paper's
#            conceptual contribution
# uncovered: symbol visualization / message analysis (Figures 4-7) — requires
#            trained model outputs; not expressible as static code
# uncovered: community prosociality dynamics / evolutionary analysis — simulation
#            results requiring multi-population training; conceptually clear from text
# uncovered: exact hyperparameters (learning rate, LSTM dims) — in appendix;
#            engineering detail, not conceptual
