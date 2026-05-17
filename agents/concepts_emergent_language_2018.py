"""
Mordatch & Abbeel (2018) — "Emergence of Grounded Compositional Language in Multi-Agent Populations"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Sequence
import numpy as np


# ── Core Thesis ───────────────────────────────────────────────────────────────
# Paper argues: grounded compositional language emerges from necessity when
# agents must coordinate on non-linguistic goals in a physical environment.
# "Language happens for purposes of successful coordination" (Introduction).
# Key: no pre-designed symbol meanings; no explicit language goals; no roles
# (speaker/listener) assigned a priori.


# ── Cooperative Partially Observable Markov Game ──────────────────────────────
# Problem Formulation §: N-agent cooperative POMDP.
# All agents share a common reward r: S × A → R.
# Goal: max E[Σ_{t=0}^T Σ_{i=0}^N r(s_t^i, a_t^i)]

@dataclass(frozen=True)
class CooperativeMarkovGame:
    n_agents:    int   # N
    n_landmarks: int   # M; static entities in the environment
    vocab_size:  int   # K; abstract symbol vocabulary |C|; discrete, no pre-assigned meaning
    episode_len: int   # T; finite horizon


# ── Physical Environment ───────────────────────────────────────────────────────
# Grounded Communication Environment §:
#   - Continuous 2D space; agents and M landmarks occupy physical positions p
#   - Entities have descriptive characteristics: color c, shape type
#   - Agents can move, direct gaze v, and push other agents (physical interaction)
#   - Full state: s = (x_{1,...,N+M}, c_{1,...,N}, m_{1,...,N}, g_{1,...,N})

@dataclass
class PhysicalEntity:
    position:   np.ndarray    # p ∈ R²; paper: continuous 2D environment
    color:      np.ndarray    # descriptive characteristic (used to form vocabulary)
    shape_type: str           # descriptive characteristic


@dataclass
class Agent(PhysicalEntity):
    gaze:       np.ndarray    # v; direction agent is looking
    memory:     np.ndarray    # m; private recurrent memory bank (no pre-designed behavior)
    goal:       np.ndarray    # g; goal vector (shared across agents via reward, not obs)


@dataclass
class Landmark(PhysicalEntity):
    pass   # static; no memory or goal


# ── Communication Channel ──────────────────────────────────────────────────────
# Agents utter discrete symbols c ∈ C at every timestep.
# |C| = K; paper explores K values to show compositionality emerges when |concepts| > K.
# Utterances observed by ALL other agents (broadcast).
# Cost to utter: loose representation of metabolic effort → incentivizes silence.

@dataclass
class UtteranceStep:
    """One communication token at a single timestep."""
    symbol:   int          # c ∈ {0,...,K-1}; one-hot in paper; no pre-assigned meaning
    agent_id: int
    timestep: int
    is_silent: bool = False  # agents may choose not to utter


# ── Observation Model ──────────────────────────────────────────────────────────
# Agent i's observation: o_i(s) = (⊕_i x_{1,...,N+M}, c_{1,...,N}, m_i, g_i)
# ⊕_i x_j = physical state of entity j in agent i's reference frame.
# Observations include ALL agents' utterances and physical states — but NOT goals.
# Memory m_i is private and not observed by others.

@dataclass
class AgentObservation:
    """Full observation available to agent i at one timestep."""
    physical_states:  np.ndarray  # all entity positions in agent i's reference frame
    utterances:       np.ndarray  # all agents' latest symbols; shape (N, K) one-hot
    own_memory:       np.ndarray  # m_i; private to agent i
    own_goal:         np.ndarray  # g_i; agent knows its own goal but not others'


# ── Shared Policy Architecture ────────────────────────────────────────────────
# All N agents use a SINGLE shared policy π (same parameters).
# Architecture: dynamically-instantiated recurrent modules.
# Allows decentralized execution with variable N and variable communication streams.
# Policy is trained end-to-end via backpropagation through time (BPTT).
# "The joint dynamics... are fully-differentiable" (Problem Formulation §).

@dataclass
class SharedPolicy:
    """Single policy parameterized by θ; instantiated for each agent (§ Policy)."""
    # Recurrent module per agent instance handles variable N and variable obs size.
    # Outputs: physical_action ∈ R^d (continuous) and utterance symbol ∈ {0,...,K-1}
    theta: np.ndarray  # shared parameters across all agent instantiations
    hidden_dim: int
    vocab_size: int    # K

    def forward(
        self,
        obs: AgentObservation,
        hidden: np.ndarray,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """
        One policy step: physical action + utterance symbol + updated hidden state.
        Paper: policy trained end-to-end with backprop through time.
        """
        ...
        return np.zeros(2), 0, np.zeros(self.hidden_dim)  # stub


# ── Compositionality ──────────────────────────────────────────────────────────
# §Introduction: compositionality = combining multiple words to create meaning
# (vs. holistic: unique word per concept).
# Paper shows compositionality emerges when:
#   (a) vocabulary size K < number of distinct concepts to express
#   (b) agents train on varied tasks/environments simultaneously
#   (c) utterance cost penalizes large vocabularies in practice
#
# Emergent structure: symbols separately refer to landmarks, action verbs, and agents.
# Order effects: "go" symbol uttered first because listener can begin moving
# before destination is heard — joint linguistic+physical optimization.

@dataclass
class EmergentLanguageProperties:
    """Properties observed in the emerged language (§Results)."""
    compositional:    bool = True   # combines words; not one symbol per concept
    vocabulary_types: list[str] = field(default_factory=lambda: [
        "landmark referent",   # e.g., symbol for red circle
        "action verb",         # e.g., symbol for "go"
        "agent referent",      # e.g., symbol for agent 2
    ])
    context_sensitive: bool = True  # words omitted when clear from context
    # e.g., when only one landmark exists, no landmark word forms
    order_effects:    bool = True   # early symbols allow physical pre-movement


# ── Non-Verbal Communication ───────────────────────────────────────────────────
# §Results: when language is unavailable, agents develop alternative strategies:
#   - Pointing: directing gaze toward relevant landmark
#   - Guiding: physically leading another agent via position changes
#   - Pushing: direct physical contact when no communication available
# Physical environment provides alternative communication modality.

class NonVerbalStrategy(str):
    POINTING = "pointing"   # gaze direction as spatial reference
    GUIDING  = "guiding"    # physical position trajectory as direction signal
    PUSHING  = "pushing"    # direct physical interaction (least information)


# ── Vocabulary Size and Compositionality Threshold ───────────────────────────
# Evolutionary linguistics result cited by paper (Nowak, Plotkin, Jansen 2000):
# Composition emerges only when number of concepts > agent's vocabulary capacity.
# Paper makes this empirically concrete by varying K and measuring composition.

def compositionality_threshold(n_concepts: int, vocab_size: int) -> bool:
    """
    Compositionality emerges when concept space exceeds vocabulary.
    §Introduction: consistent with evolutionary linguistics analysis.
    """
    return n_concepts > vocab_size


# ── Training Objective ────────────────────────────────────────────────────────
# Joint reward maximization with:
#   (1) task reward: shared across all agents for reaching goals
#   (2) utterance cost: penalizes non-silent utterances (encourages lexical economy)
# Trained with policy gradient + backpropagation through time.

@dataclass
class TrainingObjective:
    task_reward_weight:     float = 1.0
    utterance_cost:         float = 0.1   # soft penalty on vocabulary size
    # Utterance cost drives composition: agents learn to reuse symbols rather
    # than inventing unique symbols per concept combination.


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_environment_setup() -> None:
    # Problem Formulation §: 3 agents, 2 landmarks, vocab=4
    game = CooperativeMarkovGame(n_agents=3, n_landmarks=2, vocab_size=4, episode_len=25)
    agents = [
        Agent(
            position=np.random.randn(2),
            color=np.array([1.0, 0.0, 0.0]),   # red
            shape_type="circle",
            gaze=np.zeros(2),
            memory=np.zeros(16),
            goal=np.zeros(4),
        )
        for _ in range(game.n_agents)
    ]
    _ = agents

def test_example_compositionality_threshold() -> None:
    # §Introduction: composition emerges when concepts > vocabulary
    # With 2 landmarks × 3 actions × 3 agents = 18 concepts but K=4 symbols:
    assert compositionality_threshold(n_concepts=18, vocab_size=4) is True
    # With 2 concepts and K=4: no pressure to compose
    assert compositionality_threshold(n_concepts=2, vocab_size=4) is False

def test_example_utterance_sequence() -> None:
    # §Results: order effects — go symbol appears first (agent can start moving)
    # then destination symbol (agent adjusts direction)
    utterances: list[UtteranceStep] = [
        UtteranceStep(symbol=2, agent_id=0, timestep=0),   # "go" concept
        UtteranceStep(symbol=1, agent_id=0, timestep=1),   # "red circle" landmark concept
    ]
    _ = utterances   # listener can respond to symbol 2 before symbol 1 is heard

def test_example_context_sensitivity() -> None:
    # §Results: when only one landmark exists, landmark word doesn't form
    # (symbol is clear from context; agents learn to omit redundant info)
    props = EmergentLanguageProperties()
    assert props.context_sensitive is True
    assert "landmark referent" in props.vocabulary_types


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: recurrent module architecture details — dynamically instantiated;
#            paper describes function but not full network specification
# uncovered: BPTT gradient computation — standard differentiable simulator;
#            not the paper's conceptual contribution
# uncovered: Fisher information or transfer analysis — not used here (that is EWC/ProgNets)
# uncovered: exact policy gradient update rule — REINFORCE variant; standard RL;
#            paper describes training as "jointly formulated as RL problem"
