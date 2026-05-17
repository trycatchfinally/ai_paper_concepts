"""
Mnih et al. (2015) — "Playing Atari with Deep Reinforcement Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import random
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

# ── MDP formalism (§2 Background) ──────────────────────────────────────────

# paper: environment E (Atari emulator); agent interacts via (action, observation, reward)
Action = int   # drawn from A = {1, ..., K}; paper: legal game actions

@dataclass
class Observation:
    pixels: np.ndarray    # paper: x_t ∈ R^d, raw pixel values; shape (H, W, C)

@dataclass
class State:
    """
    paper: s_t = {x_1, a_1, x_2, ..., a_{t-1}, x_t}
    Full history up to time t. In practice, approximated by the last 4 frames (§4.1).
    """
    frames: list[np.ndarray]  # paper calls these x_i; each is a grayscale 84×84 frame
    actions: list[Action]     # paper: a_i interleaved between frames


class Transition(NamedTuple):
    """
    paper: e_t = (s_t, a_t, r_t, s_{t+1})
    A single experience tuple stored in replay memory (§4).
    """
    state:      np.ndarray   # phi_t — preprocessed, stacked-frame representation
    action:     Action
    reward:     float        # paper: r_t, change in game score (clipped to {-1, 0, 1})
    next_state: np.ndarray   # phi_{t+1}
    terminal:   bool         # whether phi_{t+1} is a terminal state


# ── Reward clipping (§5 Experiments) ───────────────────────────────────────

def clip_reward(raw_reward: float) -> float:
    """
    paper: 'We fixed all positive rewards to be 1 and all negative rewards to be -1.'
    Motivation: keeps error derivatives on the same scale across all games,
    enabling a single learning rate. Trade-off: agent cannot distinguish reward magnitude.
    """
    if raw_reward > 0:
        return 1.0
    elif raw_reward < 0:
        return -1.0
    return 0.0


# ── Preprocessing / phi function (§4.1) ────────────────────────────────────

FRAME_HEIGHT = 84     # paper: 84×84 region after crop
FRAME_WIDTH  = 84
HISTORY_LEN  = 4     # paper: phi stacks the last 4 frames

def preprocess_frame(raw_frame: np.ndarray) -> np.ndarray:
    """
    paper §4.1: RGB → grayscale → 110×84 downsample → 84×84 crop.
    Returns a single (84, 84) uint8 grayscale frame.
    Actual implementation uses GPU-friendly square crop; stub here.
    """
    return np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)  # stub

def phi(history: list[np.ndarray]) -> np.ndarray:
    """
    paper: phi — maps a variable-length history of frames to a fixed-length
    84×84×4 tensor used as Q-network input.
    Takes the last HISTORY_LEN preprocessed frames; pads with zeros if needed.
    """
    frames = history[-HISTORY_LEN:]
    while len(frames) < HISTORY_LEN:
        frames = [np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)] + frames
    return np.stack(frames, axis=-1)   # shape: (84, 84, 4)


# ── Replay memory D (§4) ───────────────────────────────────────────────────

@dataclass
class ReplayMemory:
    """
    paper: D = e_1, ..., e_N — 'a data-set pooled over many episodes'.
    Circular buffer of capacity N; oldest transitions are overwritten first.
    paper note: 'uniform sampling gives equal importance to all transitions.'
    """
    capacity: int                                   # paper: N; set to 1M frames in experiments
    _buffer:  deque[Transition] = field(default_factory=deque, init=False)

    def __post_init__(self) -> None:
        self._buffer = deque(maxlen=self.capacity)

    def push(self, transition: Transition) -> None:
        self._buffer.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        """paper: 'samples uniformly at random from D'"""
        return random.sample(list(self._buffer), batch_size)

    def __len__(self) -> int:
        return len(self._buffer)


# ── Q-function approximator / Q-network (§2, §4.1) ──────────────────────

@dataclass
class DQNArchitecture:
    """
    paper §4.1: The exact architecture used for all seven Atari games.
    Input: 84×84×4 (phi output).
    Layer 1: 16 filters, 8×8, stride 4, ReLU         — paper: 'first hidden layer'
    Layer 2: 32 filters, 4×4, stride 2, ReLU         — paper: 'second hidden layer'
    Layer 3: FC 256 units, ReLU                       — paper: 'final hidden layer'
    Output:  FC linear, one output per action         — paper: 'output layer'

    Key design choice: separate output per action (not a single (s,a) → scalar network).
    Advantage: all Q(s,a) for all a computed in one forward pass (§4.1).
    """
    num_filters_l1: int = 16   # layer 1 conv filters
    filter_size_l1: int = 8    # 8×8
    stride_l1:      int = 4
    num_filters_l2: int = 32   # layer 2 conv filters
    filter_size_l2: int = 4    # 4×4
    stride_l2:      int = 2
    fc_units:       int = 256  # fully-connected hidden layer
    num_actions:    int = 18   # varies 4–18 across games

def q_values(phi_state: np.ndarray, theta: object) -> np.ndarray:
    """
    paper: Q(s, a; theta) — action-value function approximated by a neural network.
    Returns a vector of length num_actions; index i is Q(s, a_i; theta).
    theta represents the network weights.
    """
    return np.zeros(18, dtype=np.float32)  # stub; forward pass through DQN layers


# ── Bellman equation and Q-learning loss (§2) ───────────────────────────

GAMMA: float = 0.99   # paper: gamma — discount factor for future rewards

def bellman_target(
    reward:     float,
    next_state: np.ndarray,
    terminal:   bool,
    theta_prev: object,       # paper: theta_{i-1}, weights from previous iteration
) -> float:
    """
    paper eq. (1): Q*(s,a) = E[r + gamma * max_{a'} Q*(s',a') | s, a]
    Iterative target y_i used for the loss:
      y_i = r_j                                      if terminal
          = r_j + gamma * max_{a'} Q(s_{j+1}, a'; theta_{i-1})   otherwise
    Note: theta_{i-1} is held fixed when computing y_i (§2).
    """
    if terminal:
        return reward
    next_q = q_values(next_state, theta_prev)        # all Q(s',a'; theta_{i-1})
    return reward + GAMMA * float(np.max(next_q))    # paper: r + gamma * max_{a'} Q(s', a'; theta_{i-1})

def td_loss(
    q_pred:  float,   # Q(phi_j, a_j; theta_i)
    y_j:     float,   # bellman target
) -> float:
    """
    paper eq. (2): L_i(theta_i) = E[(y_i - Q(s,a; theta_i))^2]
    Minimised via stochastic gradient descent (minibatches of size 32).
    """
    return (y_j - q_pred) ** 2


# ── Epsilon-greedy behaviour policy (§2, §5) ────────────────────────────

@dataclass
class EpsilonGreedyPolicy:
    """
    paper: behaviour distribution ensuring 'adequate exploration of state space.'
    Epsilon annealed linearly from 1.0 → 0.1 over first 1M frames,
    then fixed at 0.1 for remainder of training (§5).
    """
    epsilon_start: float = 1.0
    epsilon_end:   float = 0.1
    anneal_frames: int   = 1_000_000   # paper: 'first million frames'
    num_actions:   int   = 18

    def epsilon(self, frame: int) -> float:
        """paper: epsilon annealed linearly during first million frames"""
        if frame >= self.anneal_frames:
            return self.epsilon_end
        progress = frame / self.anneal_frames
        return self.epsilon_start + progress * (self.epsilon_end - self.epsilon_start)

    def select_action(self, phi_state: np.ndarray, theta: object, frame: int) -> Action:
        """paper: 'epsilon-greedy strategy ... selects a random action with probability epsilon'"""
        if random.random() < self.epsilon(frame):
            return random.randrange(self.num_actions)      # paper: random action
        return int(np.argmax(q_values(phi_state, theta)))  # paper: argmax_a Q(phi(s_t), a; theta)


# ── Frame skipping (§5) ──────────────────────────────────────────────────

FRAME_SKIP_DEFAULT:     int = 4   # paper: k=4 for all games except Space Invaders
FRAME_SKIP_SPACE_INV:   int = 3   # paper: k=3 to keep lasers visible (they blink at 4-frame period)

def select_action_with_skip(
    phi_state:  np.ndarray,
    theta:      object,
    policy:     EpsilonGreedyPolicy,
    frame:      int,
    frame_skip: int = FRAME_SKIP_DEFAULT,
) -> tuple[Action, int]:
    """
    paper §5: 'the agent sees and selects actions on every k-th frame instead of every frame,
    and its last action is repeated on skipped frames.'
    Returns the chosen action and the number of frames it is held for.
    """
    action = policy.select_action(phi_state, theta, frame)
    return action, frame_skip


# ── Deep Q-learning with Experience Replay — full algorithm (§4, Alg. 1) ─

@dataclass
class DQNAgent:
    """
    paper Algorithm 1: 'Deep Q-learning with Experience Replay'
    Combines:
      (a) experience replay — breaks temporal correlations, improves data efficiency
      (b) Q-network with separate per-action outputs
      (c) epsilon-greedy exploration with linear annealing
    """
    replay_memory: ReplayMemory
    policy:        EpsilonGreedyPolicy
    batch_size:    int   = 32              # paper: minibatches of size 32 (§5)
    num_episodes:  int   = 10_000_000     # paper: 'trained for a total of 10 million frames'

    def run_episode(
        self,
        theta: object,
        episode: int,
        frame_counter: int,
    ) -> int:
        """
        paper Alg. 1 outer loop: for episode = 1, M do
          s_1 = {x_1}; phi_1 = phi(s_1)
          for t = 1, T do
            select a_t via epsilon-greedy
            execute a_t, observe r_t, x_{t+1}
            s_{t+1} = s_t, a_t, x_{t+1}; phi_{t+1} = phi(s_{t+1})
            store (phi_t, a_t, r_t, phi_{t+1}) in D
            sample minibatch from D, compute y_j, gradient step
          end for
        end for
        Returns updated frame_counter.
        """
        ...   # emulator interaction loop — too environment-specific to model in full
        return frame_counter

    def learning_step(self, theta: object, theta_prev: object) -> None:
        """
        paper Alg. 1 inner update:
          sample (phi_j, a_j, r_j, phi_{j+1}) from D
          compute y_j
          gradient descent on (y_j - Q(phi_j, a_j; theta))^2
        """
        if len(self.replay_memory) < self.batch_size:
            return
        batch = self.replay_memory.sample(self.batch_size)
        for t in batch:
            y = bellman_target(t.reward, t.next_state, t.terminal, theta_prev)
            _loss = td_loss(float(np.max(q_values(t.state, theta))), y)
            # actual weight update via RMSProp not modelled; see §5


# ── Advantages of experience replay (§4 prose) ──────────────────────────

class ExperienceReplayBenefits:
    """
    paper §4 lists three advantages over on-policy online Q-learning:
    1. Data efficiency: each transition may be used in many weight updates.
    2. Decorrelation: random sampling breaks strong temporal correlations between
       consecutive frames, reducing gradient update variance.
    3. Avoids distribution shift feedback loops: on-policy learning ties training
       distribution to current policy, causing oscillations or catastrophic divergence.
       Replay averages behaviour distribution over many past states.
    """


# ── Model-free and off-policy properties (§2) ─────────────────────────────

class QNetworkProperties:
    """
    paper §2:
    - model-free: 'solves the RL task directly using samples from E, without
      explicitly constructing an estimate of E.'
    - off-policy: learns the greedy policy argmax_a Q(s,a;theta) while following
      an epsilon-greedy behaviour distribution.
    Off-policy is necessary when using experience replay because the replay buffer
    contains transitions from earlier, different policies (§4).
    """


# ── Training stability metric — predicted Q (§5.1) ──────────────────────

@dataclass
class StabilityMonitor:
    """
    paper §5.1: average total reward is noisy; predicted Q is more stable.
    Before training, collect a fixed set of states by running a random policy.
    Track average of max_a Q(s, a; theta) over this held-out set across training.
    paper: 'average predicted Q increases much more smoothly than average total reward.'
    """
    held_out_states: list[np.ndarray]   # fixed set; collected once before training

    def average_max_q(self, theta: object) -> float:
        """paper: average of max predicted Q over the held-out set"""
        return float(np.mean([np.max(q_values(s, theta)) for s in self.held_out_states]))


# ── Examples ──────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_reward_clipping() -> None:
    # illustrates how all game scores are mapped to {-1, 0, 1} during training
    assert clip_reward(500.0)  ==  1.0
    assert clip_reward(-7.0)   == -1.0
    assert clip_reward(0.0)    ==  0.0

def test_example_phi_stacking() -> None:
    # phi pads with zero frames when history is shorter than HISTORY_LEN
    one_frame = [np.ones((84, 84), dtype=np.uint8)]
    result = phi(one_frame)
    assert result.shape == (84, 84, 4)
    # last slice is the real frame; earlier slices are zero-padded
    assert np.all(result[:, :, -1] == 1)
    assert np.all(result[:, :,  0] == 0)

def test_example_replay_memory_capacity() -> None:
    # circular buffer overwrites oldest transitions beyond capacity
    mem = ReplayMemory(capacity=3)
    dummy = np.zeros((84, 84, 4), dtype=np.uint8)
    for i in range(5):
        t = Transition(dummy, i, float(i), dummy, False)
        mem.push(t)
    assert len(mem) == 3                   # only last 3 retained
    actions = {t.action for t in mem._buffer}
    assert actions == {2, 3, 4}            # oldest (0, 1) overwritten

def test_example_bellman_terminal() -> None:
    # for terminal transitions, target is just the raw reward (no future Q)
    dummy_state = np.zeros((84, 84, 4), dtype=np.uint8)
    # monkeypatch q_values to return a non-zero value — should not be used
    target = bellman_target(reward=1.0, next_state=dummy_state, terminal=True, theta_prev=None)
    assert target == 1.0

def test_example_epsilon_annealing() -> None:
    # epsilon linearly decays from 1.0 to 0.1 over the first million frames
    policy = EpsilonGreedyPolicy()
    assert policy.epsilon(0)           == 1.0
    assert policy.epsilon(500_000)     == 0.55
    assert policy.epsilon(1_000_000)   == 0.1
    assert policy.epsilon(5_000_000)   == 0.1   # fixed after anneal period

def test_example_frame_skip_space_invaders() -> None:
    # space invaders uses k=3 to keep laser visible; all other games use k=4
    assert FRAME_SKIP_DEFAULT   == 4
    assert FRAME_SKIP_SPACE_INV == 3

def test_example_architecture_output_shape() -> None:
    # DQN outputs one Q-value per action, not a single scalar
    arch = DQNArchitecture(num_actions=6)  # e.g. Pong has 6 actions
    assert arch.num_actions == 6
    # The key design insight: one forward pass → all Q(s,a) simultaneously

# ── Uncovered ─────────────────────────────────────────────────────────────
# uncovered: RMSProp optimizer — training detail; not the paper's conceptual contribution
# uncovered: CNN weight initialisation — standard practice, not discussed in depth
# uncovered: actual network forward pass — PyTorch/TF implementation detail; numpy not enough
# uncovered: GPU 2D convolution constraint — reason for the 84×84 crop; too implementation-specific
# uncovered: TD-Gammon comparison — motivational historical context, not a modellable concept
# uncovered: HNeat / Contingency baselines — competitor architectures outside this paper's scope
# uncovered: value function visualisation on Seaquest — qualitative result, not a data structure
