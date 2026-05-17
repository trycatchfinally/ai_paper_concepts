"""
Mnih et al. (2015) — "Human-level control through deep reinforcement learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from collections import deque
from dataclasses import dataclass, field
from typing import Callable
import numpy as np


# ── Problem framing ────────────────────────────────────────────────────────────
# §Methods (Algorithm): the agent interacts with the Atari emulator —
# a partially observed, stochastic environment.
# paper: "at each time-step the agent selects an action aₜ from the set of
# legal game actions A = {1, …, K}."
# paper: "the task is partially observed … many emulator states are perceptually
# aliased." → agent uses sequences sₜ = x₁, a₁, x₂, …, aₜ₋₁, xₜ.
# Observation: raw Atari frame (210×160 pixels, 128-colour palette).

FRAME_HEIGHT = 84    # paper: preprocessed to 84×84 grayscale
FRAME_WIDTH  = 84
FRAME_STACK  = 4     # paper: m=4 frames stacked as input; "robust to different m"
N_CHANNELS   = FRAME_STACK   # paper: 84×84×4 input to Q-network


# ── Preprocessing ─────────────────────────────────────────────────────────────
# §Methods (Preprocessing): raw 210×160 colour frames are preprocessed.
# paper: "we take the maximum value for each pixel colour value over the frame
# being encoded and the previous frame" — removes flickering artifacts.
# paper: "we then extract the Y channel (luminance) from the RGB frame and
# rescale it to 84×84."
# paper: the function ψ applies this to the m=4 most recent frames and stacks them.

@dataclass
class FrameHistory:
    """
    §Methods Preprocessing: circular buffer of the last m raw frames.
    paper: ψ stacks the m=4 most recent preprocessed frames as Q-network input.
    """
    capacity: int = FRAME_STACK
    frames:   deque[np.ndarray] = field(default_factory=deque)

    def push(self, frame: np.ndarray) -> None:
        """Add a preprocessed 84×84 frame; evict oldest if at capacity."""
        if len(self.frames) >= self.capacity:
            self.frames.popleft()
        self.frames.append(frame)

    def get_stacked(self) -> np.ndarray:
        """
        §Methods Preprocessing: ψ(xₜ) — stack m frames into (H, W, m) array.
        paper: "produces the input to the Q-function, in which m=4."
        """
        while len(self.frames) < self.capacity:
            # pad with zeros for first m-1 steps
            self.frames.appendleft(np.zeros((FRAME_HEIGHT, FRAME_WIDTH)))
        arr = np.stack(list(self.frames), axis=-1)   # shape (84, 84, 4)
        return arr


def preprocess_frame(
    frame: np.ndarray,         # paper: raw 210×160×3 RGB frame
    prev_frame: np.ndarray,    # paper: previous frame for flicker removal
) -> np.ndarray:
    """
    §Methods Preprocessing: convert raw frame to 84×84 grayscale.
    paper: pixel-wise max to remove flickering; Y-channel extraction; 84×84 resize.
    """
    merged = np.maximum(frame, prev_frame)   # paper: max over consecutive frames
    # simplified: convert to luminance (Y = 0.299R + 0.587G + 0.114B)
    if merged.ndim == 3:
        gray = (0.299 * merged[:, :, 0] +
                0.587 * merged[:, :, 1] +
                0.114 * merged[:, :, 2])
    else:
        gray = merged   # already grayscale
    # resize to 84×84 via nearest-neighbor (paper uses bilinear; simplified here)
    indices_h = (np.arange(FRAME_HEIGHT) * gray.shape[0] / FRAME_HEIGHT).astype(int)
    indices_w = (np.arange(FRAME_WIDTH)  * gray.shape[1] / FRAME_WIDTH).astype(int)
    result: np.ndarray = gray[np.ix_(indices_h, indices_w)]   # shape (84, 84)
    return result


# ── Experience replay (replay memory) ─────────────────────────────────────────
# §Methods: "first, we used a biologically inspired mechanism termed experience
# replay that randomizes over the data, thereby removing correlations in the
# observation sequence and smoothing over changes in the data distribution."
#
# paper: "we store the agent's experiences eₜ = (sₜ, aₜ, rₜ, sₜ₊₁) at each
# time-step t in a dataset Dₜ = {e₁, …, eₜ}."
# paper: "During learning, we apply Q-learning updates on minibatches of
# experience (s, a, r, s') drawn uniformly at random from the pool."
#
# Replay memory capacity: 1 million frames (paper: Extended Data Table 1).

@dataclass
class ReplayMemory:
    """
    §Methods: experience replay buffer Dₜ.
    paper: "a replay memory of 1 million most recent frames" (1e6 transitions).
    Biological motivation: hippocampal replay during rest (§Discussion, refs 21-22).
    """
    capacity: int
    buffer:   deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = field(
        default_factory=deque
    )

    def push(
        self,
        state: np.ndarray,    # paper: sₜ — stacked frame input
        action: int,          # paper: aₜ
        reward: float,        # paper: rₜ (clipped; see below)
        next_state: np.ndarray,  # paper: sₜ₊₁
        done: bool,
    ) -> None:
        """§Methods: store transition tuple eₜ = (sₜ, aₜ, rₜ, sₜ₊₁)."""
        if len(self.buffer) >= self.capacity:
            self.buffer.popleft()
        self.buffer.append((state, action, reward, next_state, done))

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> list[tuple[np.ndarray, int, float, np.ndarray, bool]]:
        """
        §Methods: sample a minibatch uniformly from D.
        paper: "drawn uniformly at random from the pool of stored samples."
        """
        indices = rng.integers(len(self.buffer), size=batch_size)
        buf_list = list(self.buffer)
        return [buf_list[i] for i in indices]

    def __len__(self) -> int:
        return len(self.buffer)


# ── Reward clipping ───────────────────────────────────────────────────────────
# §Methods (Training details): "we clipped all positive rewards at 1 and all
# negative rewards at −1, leaving 0 rewards unchanged."
# paper reason: "limits the scale of the error derivatives and makes it easier
# to use the same learning rate across multiple games."
# Trade-off: clipping prevents distinguishing rewards of different magnitudes.

def clip_reward(r: float) -> float:
    """
    §Methods Training details: reward clipping to [−1, +1].
    paper: "all positive rewards at 1 and all negative rewards at −1"
    """
    return float(np.clip(r, -1.0, 1.0))


# ── Target network ────────────────────────────────────────────────────────────
# §Methods: "we used an iterative update that adjusts the action-values towards
# target values that are only periodically updated, thereby reducing correlations
# with the target."
#
# paper: target network parameters θᵢ⁻ are copied from the online network θᵢ
# every C steps (C = 10,000 in the paper).
# The DQN loss at iteration i:
#   Lᵢ(θᵢ) = E_{(s,a,r,s')~U(D)} [ (yᵢ − Q(s,a;θᵢ))² ]
# where yᵢ = r + γ max_{a'} Q(s', a'; θᵢ⁻)   (target uses frozen θᵢ⁻)
#
# Without a target network: target changes with every update → instability.

TARGET_UPDATE_FREQ = 10_000   # paper: every C=10,000 steps, copy θ → θ⁻

@dataclass
class DQNAgent:
    """
    §Methods: Deep Q-Network agent with experience replay and target network.
    paper: "a novel variant of Q-learning, which uses two key ideas:
    experience replay and a separate target network."
    """
    n_actions:       int
    online_q_fn:     Callable[[np.ndarray], np.ndarray]   # paper: Q(s,a;θᵢ)
    target_q_fn:     Callable[[np.ndarray], np.ndarray]   # paper: Q(s,a;θᵢ⁻)
    replay:          ReplayMemory
    gamma:           float = 0.99    # paper: γ = 0.99
    epsilon:         float = 1.0    # paper: ε starts at 1.0
    epsilon_min:     float = 0.1    # paper: annealed to 0.1 after 1M frames
    epsilon_frames:  int   = 1_000_000   # paper: 1 million frames of annealing
    step_count:      int   = 0


def compute_dqn_target(
    reward: float,
    next_state: np.ndarray,
    done: bool,
    target_q_fn: Callable[[np.ndarray], np.ndarray],
    gamma: float,
) -> float:
    """
    §Methods: compute the DQN target y = r + γ max_{a'} Q(s', a'; θ⁻).
    paper: "target network parameters θᵢ⁻ are only updated with the Q-network
    parameters every C steps and are held fixed between individual updates."
    """
    if done:
        return reward   # paper: terminal state → y = r
    q_next = target_q_fn(next_state)
    return reward + gamma * float(np.max(q_next))


def dqn_loss(
    batch: list[tuple[np.ndarray, int, float, np.ndarray, bool]],
    online_q_fn: Callable[[np.ndarray], np.ndarray],
    target_q_fn: Callable[[np.ndarray], np.ndarray],
    gamma: float,
) -> float:
    """
    §Methods: DQN loss Lᵢ(θᵢ) = E[(yᵢ − Q(s,a;θᵢ))²].
    paper: "we apply Q-learning updates on minibatches of experience."
    """
    total_loss = 0.0
    for (state, action, reward, next_state, done) in batch:
        y_target = compute_dqn_target(reward, next_state, done, target_q_fn, gamma)
        q_pred   = float(online_q_fn(state)[action])
        total_loss += (y_target - q_pred) ** 2
    return total_loss / len(batch)


# ── ε-greedy policy with annealing ───────────────────────────────────────────
# §Methods Training details: "the behaviour policy during training was ε-greedy
# with ε annealed linearly from 1.0 to 0.1 over the first million frames, and
# fixed at 0.1 thereafter."

def anneal_epsilon(
    step: int,
    epsilon_start: float = 1.0,
    epsilon_end:   float = 0.1,
    epsilon_frames: int  = 1_000_000,
) -> float:
    """
    §Methods Training details: linear annealing of ε over epsilon_frames steps.
    paper: "annealed linearly from 1.0 to 0.1 over the first million frames."
    """
    if step >= epsilon_frames:
        return epsilon_end
    frac = step / epsilon_frames
    return epsilon_start + frac * (epsilon_end - epsilon_start)


def select_action(
    state: np.ndarray,
    online_q_fn: Callable[[np.ndarray], np.ndarray],
    epsilon: float,
    n_actions: int,
    rng: np.random.Generator,
) -> int:
    """
    §Methods: ε-greedy action selection.
    paper: evaluation uses ε=0.05; training anneals from 1.0 to 0.1.
    """
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))   # random exploration
    return int(np.argmax(online_q_fn(state)))  # greedy


# ── Convolutional network architecture ───────────────────────────────────────
# §Methods (Model architecture): the Q-network maps 84×84×4 → Q-values per action.
# paper architecture:
#   Input: 84×84×4 image (preprocessed stack of 4 frames)
#   Conv1: 32 filters 8×8 stride 4 → ReLU
#   Conv2: 64 filters 4×4 stride 2 → ReLU
#   Conv3: 64 filters 3×3 stride 1 → ReLU
#   FC4: 512 units → ReLU
#   Output: n_actions linear units (one Q-value per valid action)
#
# Key architectural choice: one forward pass computes Q for ALL actions simultaneously.
# paper: "the main advantage … is the ability to compute Q-values for all possible
# actions in a given state with only a single forward pass through the network."

@dataclass(frozen=True)
class ConvLayerSpec:
    """§Methods Model architecture: specification for one convolutional layer."""
    n_filters: int
    kernel:    int    # square kernel size
    stride:    int


DQN_CONV_LAYERS = [
    ConvLayerSpec(n_filters=32, kernel=8, stride=4),   # paper: layer 1
    ConvLayerSpec(n_filters=64, kernel=4, stride=2),   # paper: layer 2
    ConvLayerSpec(n_filters=64, kernel=3, stride=1),   # paper: layer 3
]

DQN_FC_SIZE = 512   # paper: "fully-connected layer consisting of 512 rectifier units"


# ── Frame skip ────────────────────────────────────────────────────────────────
# §Methods Training details: the agent acts on every kth frame (k=4), repeating
# the last action on skipped frames.
# paper: "this technique allows the agent to play roughly k times more games
# without significantly increasing the runtime."

FRAME_SKIP = 4   # paper: k = 4


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_reward_clipping() -> None:
    # §Methods Training details: rewards are clipped to [-1, +1].
    assert clip_reward(100.0) == 1.0
    assert clip_reward(-50.0) == -1.0
    assert clip_reward(0.0)   == 0.0
    assert clip_reward(0.5)   == 0.5   # already in range


def test_example_replay_memory_capacity() -> None:
    # §Methods: replay memory discards oldest transitions at capacity.
    rng = np.random.default_rng(0)
    mem = ReplayMemory(capacity=3)
    dummy_s = np.zeros((84, 84, 4))
    for i in range(5):
        mem.push(dummy_s, i % 2, float(i), dummy_s, False)
    assert len(mem) == 3   # only 3 most recent


def test_example_epsilon_annealing() -> None:
    # §Methods Training details: ε linearly decays from 1.0 to 0.1.
    assert abs(anneal_epsilon(0) - 1.0)        < 1e-9
    assert abs(anneal_epsilon(1_000_000) - 0.1) < 1e-9
    assert 0.1 < anneal_epsilon(500_000) < 1.0  # midpoint


def test_example_dqn_architecture_shape() -> None:
    # §Methods Model architecture: verify layer specs match the paper.
    assert len(DQN_CONV_LAYERS) == 3                    # three conv layers
    assert DQN_CONV_LAYERS[0].n_filters == 32
    assert DQN_CONV_LAYERS[1].n_filters == 64
    assert DQN_CONV_LAYERS[2].n_filters == 64
    assert DQN_FC_SIZE == 512
    assert FRAME_STACK == 4                              # 84×84×4 input


def test_example_target_network_update_interval() -> None:
    # §Methods: target network copied every C=10,000 steps.
    assert TARGET_UPDATE_FREQ == 10_000
    # paper: held fixed between updates → stable targets for gradient computation


def test_example_frame_stack_input() -> None:
    # §Methods Preprocessing: stacking 4 frames gives (84, 84, 4) input.
    history = FrameHistory(capacity=4)
    for _ in range(4):
        history.push(np.zeros((FRAME_HEIGHT, FRAME_WIDTH)))
    stacked = history.get_stacked()
    assert stacked.shape == (FRAME_HEIGHT, FRAME_WIDTH, FRAME_STACK)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full neural network implementation — the three conv layers plus FC
#            layers require a deep learning framework (e.g., PyTorch or JAX);
#            the paper's parameters only map to training of this network
# uncovered: RMSProp optimizer details (§Methods Training) — the paper uses
#            RMSProp with specific hyperparameters (learning rate, momentum,
#            gradient clipping); these are standard optimizer mechanics
# uncovered: t-SNE visualization of representations (§Results Fig. 4) — the
#            paper uses t-SNE to show the Q-network clusters perceptually similar
#            states; requires running t-SNE on the last hidden layer activations
# uncovered: ablation study (Extended Data Tables 3–4) — the paper ablates
#            replay memory and target network separately; each ablation requires
#            a full training run across 49 games
# uncovered: frame-skip evaluation (§Methods Evaluation) — the random baseline
#            uses 10 Hz (every sixth frame); performance differences are analyzed
#            per-game in Extended Data Table 2
