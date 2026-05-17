"""
Zhu, Dastani & Wang (2022) — "A Survey of Multi-Agent Deep Reinforcement Learning with Communication"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence


# ── Survey Scope: Comm-MADRL ──────────────────────────────────────────────────
# §1 Introduction: the survey focuses on "learning tasks with communication" —
# agents use learnable, dynamic communication to accomplish domain-specific tasks.
# Explicitly EXCLUDES static/predefined protocols.
# Distinguishes from "emergent language" research (primary goal = symbolic language).
# Surveys 41 Comm-MADRL models across major AI venues.

@dataclass(frozen=True)
class SurveyScope:
    """§Introduction: what Comm-MADRL covers and excludes."""
    focus:          str = "learning tasks with communication in MADRL"
    excluded:       str = "predefined/static protocols; emergent-language-only work"
    intersection:   str = "emergent language studies that also optimize domain tasks"
    n_models:       int = 41   # surveyed Comm-MADRL models


# ── Multi-Agent Formalism: POSG-Comm ─────────────────────────────────────────
# §2.1: standard POSG extended with a message space M.
# POSG-Comm = <N, S, ρ⁰, {A_i}, P, {O_i}, O, {R_i}, M>
# Decentralized: agents condition policies on (o_i, messages_received).
# Dec-POMDP-Comm: POSG-Comm with shared reward (cooperative setting).

@dataclass(frozen=True)
class POSGComm:
    """Partially Observable Stochastic Game with Communication (§2.1)."""
    n_agents:        int         # |N|
    state_space:     str         # S (described symbolically)
    action_dims:     list[int]   # |A_i| per agent
    observation_dims: list[int]  # |O_i| per agent
    message_space:   str         # M; shared message vocabulary


class RewardStructure(str, Enum):
    COOPERATIVE  = "cooperative"    # Dec-POMDP-Comm: shared reward
    COMPETITIVE  = "competitive"    # zero-sum
    MIXED        = "mixed"          # POSG-Comm: individual rewards


# ── The 9 Dimensions of Comm-MADRL ───────────────────────────────────────────
# §3 (main contribution): taxonomy of 9 design dimensions.
# Groups into three categories: Problem Settings, Communication Processes, Training.
# These dimensions answer "when, how, and what to communicate."

class CommMADRLDimension(str, Enum):
    # Problem Settings
    CONTROLLED_GOALS     = "1. Controlled Goals"         # what learning objective? (cooperative/competitive/mixed)
    COMM_CONSTRAINTS     = "2. Communication Constraints"  # bandwidth? noise? topology?
    COMMUNICATEE_TYPE    = "3. Communicatee Type"         # broadcast vs. targeted vs. network
    # Communication Processes
    COMM_POLICY          = "4. Communication Policy"      # when/with whom to communicate
    COMMUNICATED_MESSAGES = "5. Communicated Messages"   # what info to share (obs? intent? features?)
    MESSAGE_COMBINATION  = "6. Message Combination"      # how to aggregate multiple received messages
    INNER_INTEGRATION    = "7. Inner Integration"        # how messages enter agent's model
    # Training Processes
    LEARNING_METHODS     = "8. Learning Methods"         # gradient-based, RL, supervised
    TRAINING_SCHEMES     = "9. Training Schemes"         # CTDE, decentralized, fully centralized


@dataclass
class CommMADRLSystem:
    """A Comm-MADRL system described along the 9 dimensions (§3 Procedure)."""
    goals:            RewardStructure         # Dim 1
    constraints:      list[str]              # Dim 2: e.g., bandwidth limit, noisy channel
    communicatees:    str                    # Dim 3: broadcast / targeted / network
    comm_policy:      str                    # Dim 4: always / conditional / learned gating
    messages:         str                    # Dim 5: raw obs / hidden features / intentions
    combination:      str                    # Dim 6: sum / mean / attention / graph
    integration:      str                    # Dim 7: concat to obs / modulate policy / value
    learning_method:  str                    # Dim 8: end-to-end / RL reward / supervised
    training_scheme:  str                    # Dim 9: CTDE / fully centralized / decentralized


# ── Dimension 1: Controlled Goals ────────────────────────────────────────────
# §3.1: reward structure determines whether communication is collaborative or strategic.
# Cooperative → agents share goal; communication is always mutually beneficial in theory.
# Competitive → agents may use communication deceptively.
# Mixed → partial alignment; key case for studying trust and honesty.

@dataclass
class ControlledGoals:
    reward_type:      RewardStructure
    shared_reward:    bool   # True if Dec-POMDP-Comm
    # Mixed-motive setting raises questions of deception in communication


# ── Dimension 2: Communication Constraints ────────────────────────────────────
# §3.2: realistic deployments have communication limits.
# Types of constraints that matter for system design:

class CommConstraint(str, Enum):
    BANDWIDTH    = "bandwidth"    # max bits per timestep
    NOISE        = "noise"        # channel corruption
    LATENCY      = "latency"      # delayed message arrival
    TOPOLOGY     = "topology"     # only certain pairs can communicate (network graph)


# ── Dimension 3: Communicatee Type ───────────────────────────────────────────
# §3.3 (Gronauer & Diepold 2022 taxonomy extended):
# Broadcasting: agent sends to ALL other agents
# Targeted: agent selects specific recipients (subset)
# Networked: communication over a fixed or learned topology

class CommunicateeType(str, Enum):
    BROADCASTING = "broadcasting"  # e.g., CommNet, DIAL
    TARGETED     = "targeted"      # e.g., attention-based selection (TarMAC)
    NETWORKED    = "networked"     # e.g., graph neural network topology


# ── Dimension 4: Communication Policy ────────────────────────────────────────
# §3.4: when and with whom to communicate.
# Always-on: every agent communicates every step
# Gated: learned binary gate deciding whether to send (saves bandwidth)
# Graph-structured: communication as edges in a learned graph

class CommPolicy(str, Enum):
    ALWAYS_ON     = "always_on"    # all agents communicate all timesteps
    LEARNED_GATE  = "learned_gate" # learned binary: communicate or not
    ATTENTION     = "attention"    # soft selection weights over potential recipients


# ── Dimension 5: Communicated Messages ───────────────────────────────────────
# §3.5: what information is shared.
# Raw observations, hidden layer features, intentions/goals, value estimates,
# or discrete symbolic tokens.

class MessageContent(str, Enum):
    RAW_OBS      = "raw_observation"    # share own observation directly
    HIDDEN_FEAT  = "hidden_features"    # intermediate NN representation
    INTENTION    = "intention"          # predicted future actions or goals
    VALUE        = "value_estimate"     # Q-value or advantage
    DISCRETE     = "discrete_symbol"    # emergent language token


# ── Dimension 6: Message Combination ─────────────────────────────────────────
# §3.6: aggregating multiple received messages into one.
# Sum/mean: simple pooling (CommNet uses mean)
# Attention: weighted aggregation by relevance (ATOC, TarMAC)
# GNN: graph neural network propagation over neighbor messages

class MessageCombination(str, Enum):
    SUM       = "sum"          # CommNet
    MEAN      = "mean"         # CommNet
    ATTENTION = "attention"    # TarMAC, ATOC
    GNN       = "graph_nn"     # graph-based aggregation
    CONCAT    = "concatenation" # simple concatenation


# ── Dimension 7: Inner Integration ───────────────────────────────────────────
# §3.7: how combined messages enter the agent's decision model.
# Observation augmentation: append to observation vector
# Policy modulation: condition policy network on messages
# Value modulation: condition value function on messages

class InnerIntegration(str, Enum):
    OBS_AUGMENT     = "observation_augmentation"   # concat to o_i
    POLICY_COND     = "policy_conditioning"        # messages modulate π
    VALUE_COND      = "value_conditioning"         # messages modulate Q/V
    HIDDEN_CONCAT   = "hidden_concatenation"       # inject into hidden layer


# ── Dimension 8: Learning Methods ────────────────────────────────────────────
# §3.8: how communication is trained alongside task learning.
# End-to-end: communication and task jointly optimized (requires differentiable channel)
# RL reward: communication rewarded separately for information quality
# Supervised: communication ground-truth labels available (rarely applicable)

class CommLearningMethod(str, Enum):
    END_TO_END   = "end_to_end"    # DIAL, CommNet
    RL_REWARD    = "rl_reward"     # separate communication reward signal
    SUPERVISED   = "supervised"    # off-policy imitation target


# ── Dimension 9: Training Schemes ────────────────────────────────────────────
# §3.9: centralization during training vs. execution.
# CTDE is most common: centralized critic during training, decentralized at test.
# Fully centralized: joint optimization of all agents (not scalable).
# Fully decentralized: each agent learns independently (limited by non-stationarity).

class TrainingScheme(str, Enum):
    CTDE               = "centralized_training_decentralized_execution"  # MADDPG, most Comm-MADRL
    FULLY_CENTRALIZED  = "fully_centralized"
    FULLY_DECENTRALIZED = "fully_decentralized"


# ── Seminal Models Positioned in Taxonomy ────────────────────────────────────
# §3 (throughout): how key papers map to the 9 dimensions.

DIAL = CommMADRLSystem(
    goals=RewardStructure.COOPERATIVE,
    constraints=["discrete message channel (binary in simple setting)"],
    communicatees="broadcasting",
    comm_policy="always_on",
    messages="discrete token gradient passed at train time",
    combination="concatenation",
    integration="observation_augmentation",
    learning_method="end_to_end (gradient through discrete via continuous relaxation at train)",
    training_scheme="CTDE",
)

COMMNET = CommMADRLSystem(
    goals=RewardStructure.COOPERATIVE,
    constraints=[],
    communicatees="broadcasting",
    comm_policy="always_on",
    messages="hidden_features (continuous mean field)",
    combination="mean",
    integration="hidden_concatenation",
    learning_method="end_to_end",
    training_scheme="CTDE",
)

MADDPG_COMM = CommMADRLSystem(
    goals=RewardStructure.MIXED,
    constraints=[],
    communicatees="targeted (per centralized critic)",
    comm_policy="always_on",
    messages="raw_observation + all actions (via centralized critic)",
    combination="concatenation",
    integration="value_conditioning (centralized Q)",
    learning_method="end_to_end",
    training_scheme="CTDE",
)


# ── Trends and Future Directions ─────────────────────────────────────────────
# §4: by projecting existing works into 9D space, the paper identifies trends:
#   - Most works assume cooperative settings (Dim 1)
#   - Attention-based communication policies are increasingly common (Dim 4)
#   - CTDE dominates training (Dim 9)
#   - Mixed-motive and competitive communication remain underexplored

@dataclass
class SurveyTrend:
    dimension:   CommMADRLDimension
    dominant_choice: str
    underexplored:   str


TRENDS: list[SurveyTrend] = [
    SurveyTrend(CommMADRLDimension.CONTROLLED_GOALS,     "cooperative",         "mixed-motive communication"),
    SurveyTrend(CommMADRLDimension.COMM_POLICY,          "attention-based",     "learned gating with hard constraints"),
    SurveyTrend(CommMADRLDimension.TRAINING_SCHEMES,     "CTDE",                "fully decentralized learning"),
    SurveyTrend(CommMADRLDimension.COMMUNICATED_MESSAGES, "hidden features",    "intention/goal communication"),
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_9_dimensions_coverage() -> None:
    # §3: verify all 9 dimensions are enumerated
    dims = list(CommMADRLDimension)
    assert len(dims) == 9
    assert CommMADRLDimension.CONTROLLED_GOALS in dims
    assert CommMADRLDimension.TRAINING_SCHEMES in dims

def test_example_dial_system_profile() -> None:
    # §3: DIAL maps to specific dimension choices
    assert DIAL.goals == RewardStructure.COOPERATIVE
    assert DIAL.combination == "concatenation"
    assert DIAL.training_scheme == "CTDE"

def test_example_communicatee_types() -> None:
    # §3.3: three types of communicatees
    types = list(CommunicateeType)
    assert CommunicateeType.BROADCASTING in types
    assert CommunicateeType.TARGETED     in types
    assert CommunicateeType.NETWORKED    in types

def test_example_constraint_types() -> None:
    # §3.2: bandwidth and topology constraints are common in realistic deployment
    real_world_constraints = [
        CommConstraint.BANDWIDTH,
        CommConstraint.TOPOLOGY,
        CommConstraint.LATENCY,
    ]
    _ = real_world_constraints


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: individual model descriptions (41 surveyed models) — engineering details
#            of each specific architecture; the taxonomy is the contribution
# uncovered: comprehensive comparison tables (Tables 2-4) — tabular survey data;
#            not expressible concisely as code
# uncovered: emergent language sub-literature (§2.2) — separate research program
#            (Lewis signaling games, compositionality); primary focus elsewhere
# uncovered: convergence proofs or theoretical guarantees — survey paper; does not
#            prove results, cites prior theoretical work
