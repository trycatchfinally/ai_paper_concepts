"""
LeCun (2022) — "A Path Towards Autonomous Machine Intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Protocol
import numpy as np

# ── Cognitive architecture modules ────────────────────────────────────────────
# §3, Figure 2: The proposed architecture has six differentiable modules.
# The configurator primes all others for the current task.

@dataclass
class Percept:
    """Raw sensory input from the environment; paper §3."""
    data: np.ndarray   # e.g. image pixels, proprioception

@dataclass
class WorldState:
    """
    Current or predicted world state estimated by the perception module.
    Represented at multiple levels of abstraction; paper §3.
    """
    representation: np.ndarray   # latent state vector
    confidence:     float = 1.0  # model confidence in this estimate

@dataclass
class ActionSequence:
    """A proposed sequence of actions from the actor; paper §3."""
    actions: list[np.ndarray]    # list of action vectors
    horizon: int = 1             # planning horizon

# ── Module interfaces ─────────────────────────────────────────────────────────

class PerceptionModule(Protocol):
    """
    Estimates the current world state from sensory input.
    Configured by the configurator to extract task-relevant features; paper §3.
    """
    def encode(self, percept: Percept) -> WorldState: ...

class WorldModel(Protocol):
    """
    Predicts future world states as a function of current state and proposed actions.
    Must be differentiable for gradient-based planning; paper §3.
    """
    def predict(self, state: WorldState, action: np.ndarray) -> WorldState: ...

class CostModule(Protocol):
    """
    Computes a scalar 'energy' (discomfort) from a world state.
    Composed of intrinsic (immutable) cost and trainable critic; paper §3.
    """
    def energy(self, state: WorldState) -> float: ...

class ActorModule(Protocol):
    """
    Proposes action sequences; optimized to minimize predicted future cost; paper §3.
    """
    def propose(self, state: WorldState) -> ActionSequence: ...

@dataclass
class ShortTermMemory:
    """
    Keeps track of current and predicted world states and their associated costs.
    Paper §3; analogous to working memory in cognitive science.
    """
    states: list[WorldState] = field(default_factory=list)
    costs:  list[float]      = field(default_factory=list)

    def push(self, state: WorldState, cost: float) -> None:
        self.states.append(state)
        self.costs.append(cost)

@dataclass
class Configurator:
    """
    Executive control module; configures all other modules for the current task
    by modulating their parameters and attention circuits; paper §3.
    """
    current_task: str = ""

    def configure(self, task: str) -> None:
        """Prime all downstream modules for the task at hand; paper §3."""
        self.current_task = task


# ── JEPA: Joint Embedding Predictive Architecture ─────────────────────────────
# §4.4, Figure 12: JEPA avoids pixel-level prediction (generative) in favor of
# predicting in a learned latent space.  The predictor maps (s_x, z) → ŝ_y, where
# s_x = enc(x), s_y = enc(y), and z is optional latent variable for missing info.
# Non-contrastive training: VICReg or similar to prevent representation collapse.

@dataclass
class JEPAEncoder:
    """
    Shared encoder E mapping observations to representations; paper §4.4.
    Distinct from a generative decoder — JEPA never reconstructs pixels.
    """
    def encode(self, obs: np.ndarray) -> np.ndarray:
        """s_x = E(x); paper §4.4, Figure 12."""
        return obs  # stub

@dataclass
class JEPAPredictor:
    """
    Predicts the representation of y given representation of x and latent z.
    ŝ_y = P(s_x, z); paper §4.4 eq. — the key departure from VAE/GAN paradigm.
    """
    def predict(self, s_x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """ŝ_y = P(s_x, z); z captures missing information about the transition."""
        # stub: project z to s_x dim and add; in practice an MLP or transformer
        z_proj = np.zeros_like(s_x)
        z_proj[:len(z)] += z[:len(s_x)]
        return np.array(s_x + z_proj)

class JEPA:
    """
    Joint Embedding Predictive Architecture; paper §4.4, Figure 12.
    Training objective: minimize prediction error in latent space, not pixel space.
    L = ||ŝ_y - sg(s_y)||² + regularization to prevent collapse.
    """
    def __init__(self) -> None:
        self.encoder   = JEPAEncoder()
        self.predictor = JEPAPredictor()

    def embedding_prediction_loss(
        self, obs_x: np.ndarray, obs_y: np.ndarray, z: np.ndarray
    ) -> float:
        """
        Prediction error in embedding space; paper §4.4.
        Lower is better; trained jointly with anti-collapse regularization.
        """
        s_x  = self.encoder.encode(obs_x)
        s_y  = self.encoder.encode(obs_y)
        s_y_hat = self.predictor.predict(s_x, z)
        return float(np.mean((s_y_hat - s_y) ** 2))


# ── H-JEPA: Hierarchical JEPA ─────────────────────────────────────────────────
# §4.6, Figure 15: Multiple JEPA modules stacked — higher levels operate at longer
# time scales and predict at more abstract levels of representation.
# Enables multi-level abstraction and hierarchical planning.

@dataclass
class HJEPALevel:
    """One level of the H-JEPA hierarchy; paper §4.6."""
    time_scale:  int            # steps at which this level operates; higher = coarser
    encoder:     JEPAEncoder = field(default_factory=JEPAEncoder)
    predictor:   JEPAPredictor = field(default_factory=JEPAPredictor)

class HierarchicalJEPA:
    """
    Stack of JEPA modules at increasing temporal abstraction; paper §4.6, Figure 15.
    Higher levels plan on longer horizons; lower levels plan precise, short-horizon moves.
    """
    def __init__(self, levels: list[HJEPALevel]) -> None:
        self.levels = sorted(levels, key=lambda l: l.time_scale)

    def coarsest_level(self) -> HJEPALevel:
        return self.levels[-1]

    def finest_level(self) -> HJEPALevel:
        return self.levels[0]


# ── Intrinsic motivation ──────────────────────────────────────────────────────
# §4.2: Behavior is driven by intrinsic objectives rather than external rewards.
# The cost module combines a fixed intrinsic cost (pain/pleasure/hunger) with a
# trained critic that estimates future intrinsic costs.

class IntrinsicCostType(Enum):
    PAIN        = auto()   # paper: immediate discomfort signal
    HUNGER      = auto()
    CURIOSITY   = auto()   # incentive to reduce uncertainty in world model
    TASK_REWARD = auto()   # extrinsic reward treated as additional cost term

@dataclass
class IntrinsicCostModule:
    """
    Immutable (not trained) part of the cost module; paper §3, §4.2.
    Returns an energy scalar; minimizing it drives behavior.
    """
    weights: dict[IntrinsicCostType, float] = field(default_factory=lambda: {
        IntrinsicCostType.PAIN:        1.0,
        IntrinsicCostType.HUNGER:      0.5,
        IntrinsicCostType.CURIOSITY:  -0.1,  # negative = encourage exploration
        IntrinsicCostType.TASK_REWARD: 1.0,
    })

    def energy(self, cost_signals: dict[IntrinsicCostType, float]) -> float:
        """Weighted sum of cost signals; paper §3."""
        return sum(self.weights.get(k, 0.0) * v for k, v in cost_signals.items())


# ── Mode-0 and Mode-2 reasoning ───────────────────────────────────────────────
# §4.3: The architecture distinguishes two reasoning modes (after Kahneman):
# Mode 0 = reactive, no world model (fast reflex)
# Mode 1 = shallow model-based planning (paper name for mode with some lookahead)
# Mode 2 = deliberate reasoning using the world model over many steps (slow, expensive)

class ReasoningMode(Enum):
    MODE_0 = auto()   # paper: reactive / habitual; no model rollout
    MODE_1 = auto()   # paper: model-based with short horizon
    MODE_2 = auto()   # paper: deliberate planning; multiple optimization steps

@dataclass
class ActionOptimizer:
    """
    Finds action sequence that minimizes predicted future cost via gradient descent
    through the world model; paper §4.3, §3.
    Only engaged in Mode-2 reasoning.
    """
    world_model:  WorldModel
    cost_module:  CostModule
    max_iter:     int = 25   # paper: unroll steps for gradient-based planning

    def optimize(self, state: WorldState, horizon: int) -> ActionSequence:
        """
        Gradient-based trajectory optimization; paper §4.3.
        Back-propagate cost gradients through world model rollouts.
        """
        actions = [np.zeros(4)] * horizon  # stub; real impl uses gradient descent
        return ActionSequence(actions=actions, horizon=horizon)


# ── Non-contrastive self-supervised learning ──────────────────────────────────
# §4.5, Figure 13: JEPA is trained without negative samples (non-contrastive).
# VICReg / Barlow Twins style: variance, invariance, covariance regularization
# prevent the encoder from collapsing to a constant representation.

def vicreg_loss(
    z_x: np.ndarray,   # embeddings of augmented view x; (batch, dim)
    z_y: np.ndarray,   # embeddings of augmented view y; (batch, dim)
    lambda_v: float = 25.0,
    lambda_i: float = 25.0,
    lambda_c: float =  1.0,
) -> float:
    """
    VICReg objective used to prevent collapse in JEPA training; paper §4.5.
    Variance term: keeps each dimension's std ≥ 1.
    Invariance term: ||z_x - z_y||² pulls paired embeddings together.
    Covariance term: decorrelates dimensions of z.
    """
    batch, dim = z_x.shape
    # invariance
    inv = float(np.mean((z_x - z_y) ** 2))
    # variance
    std_x = np.sqrt(z_x.var(axis=0) + 1e-4)
    std_y = np.sqrt(z_y.var(axis=0) + 1e-4)
    var = float((np.maximum(0, 1 - std_x) + np.maximum(0, 1 - std_y)).mean())
    # covariance (simplified)
    z_x_c = z_x - z_x.mean(axis=0)
    cov   = (z_x_c.T @ z_x_c) / (batch - 1)
    cov_loss = float((cov ** 2).sum() - (np.diag(cov) ** 2).sum()) / dim
    return float(lambda_v * var + lambda_i * inv + lambda_c * cov_loss)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_jepa_prediction() -> None:
    # Illustrates the core JEPA idea: predict in embedding space, not pixel space
    jepa = JEPA()
    x = np.random.randn(64)
    y = np.random.randn(64)
    z = np.random.randn(8)   # latent capturing missing info about transition
    loss = jepa.embedding_prediction_loss(x, y, z)
    assert loss >= 0.0

def test_example_vicreg_loss() -> None:
    # Illustrates non-contrastive training that prevents embedding collapse
    batch, dim = 16, 32
    z_x = np.random.randn(batch, dim)
    z_y = np.random.randn(batch, dim)
    loss = vicreg_loss(z_x, z_y)
    assert isinstance(loss, float)

def test_example_intrinsic_cost() -> None:
    # Illustrates behavior driven by intrinsic objectives, not just external reward
    cost_module = IntrinsicCostModule()
    signals = {
        IntrinsicCostType.PAIN:    0.0,
        IntrinsicCostType.HUNGER:  0.3,
        IntrinsicCostType.CURIOSITY: 0.5,
    }
    energy = cost_module.energy(signals)
    assert isinstance(energy, float)

def test_example_hierarchical_jepa() -> None:
    # Illustrates H-JEPA: multiple abstraction levels at different time scales
    levels = [HJEPALevel(time_scale=1), HJEPALevel(time_scale=4), HJEPALevel(time_scale=16)]
    h_jepa = HierarchicalJEPA(levels)
    assert h_jepa.coarsest_level().time_scale == 16
    assert h_jepa.finest_level().time_scale == 1

def test_example_short_term_memory() -> None:
    # Illustrates the memory module tracking predicted state-cost pairs
    mem = ShortTermMemory()
    s = WorldState(representation=np.zeros(64))
    mem.push(s, cost=0.5)
    assert len(mem.states) == 1

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full cognitive architecture integration — paper is a position paper; no single algorithm to encode
# uncovered: latent variable inference for z in JEPA — complex VAE-style inference; not the paper's main contribution
# uncovered: hierarchical planning with H-JEPA and sub-goal decomposition — described conceptually; no runnable algorithm
# uncovered: energy-based model (EBM) formulation — closely related to JEPA but requires separate treatment
# uncovered: mathematical proofs or existence arguments — paper is a position paper without formal proofs
