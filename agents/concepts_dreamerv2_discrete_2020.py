"""
Hafner et al. (2020) — "Mastering Atari with Discrete World Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np

# ── Discrete latent state ──────────────────────────────────────────────────────
# §2.1: DreamerV2 replaces the Gaussian stochastic state of DreamerV1/PlaNet with
# a vector of 32 categorical variables each having 32 classes (32×32 = 1024 bits).
# Using straight-through gradients to backprop through the discrete bottleneck.

NUM_CATEGORICALS = 32   # paper: number of categorical variables
NUM_CLASSES      = 32   # paper: classes per categorical variable

@dataclass
class DiscreteLatent:
    logits: np.ndarray  # shape (NUM_CATEGORICALS, NUM_CLASSES); paper: categorical logits
    # paper: stochastic state z_t (posterior) or ẑ_t (prior)

def sample_discrete_latent(logits: np.ndarray) -> np.ndarray:
    """Straight-through one-hot sample; paper §2.1 'straight-through gradients'."""
    # Shape: (NUM_CATEGORICALS, NUM_CLASSES)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = probs / probs.sum(axis=-1, keepdims=True)
    indices = np.array([np.random.choice(NUM_CLASSES, p=p) for p in probs])
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(NUM_CATEGORICALS), indices] = 1.0
    return np.array(one_hot)  # paper: the discrete representation used as model state


# ── RSSM: Recurrent State-Space Model ─────────────────────────────────────────
# §2.1 (and PlaNet §2): RSSM separates the model state into a deterministic
# recurrent component h_t and a stochastic discrete component z_t.
# The deterministic path enables long-range dependencies through the GRU.

HIDDEN_DIM  = 600   # paper: deterministic state h_t dimension
LATENT_DIM  = NUM_CATEGORICALS * NUM_CLASSES  # flattened discrete state

class RSSMState(NamedTuple):
    h: np.ndarray  # deterministic recurrent state; shape (HIDDEN_DIM,); paper: h_t
    z: np.ndarray  # stochastic discrete state (one-hot flat); shape (LATENT_DIM,); paper: z_t

@dataclass
class RSSM:
    """
    Recurrent State-Space Model (Hafner et al., PlaNet 2018; extended here with
    discrete z_t).  Three modes of operation:
      - observe   : posterior z_t given h_t and encoded image x_t
      - imagine   : prior ẑ_t given only h_t (no image access)
      - transition: deterministic h_{t+1} = f(h_t, z_t, a_t)
    Paper §2.1, Figure 2.
    """
    # In practice these are neural networks; stubs here for illustration
    gru_weight: np.ndarray = field(default_factory=lambda: np.zeros((HIDDEN_DIM, HIDDEN_DIM + LATENT_DIM + 1)))
    posterior_mlp_weight: np.ndarray = field(default_factory=lambda: np.zeros((2 * NUM_CATEGORICALS * NUM_CLASSES, HIDDEN_DIM + 256)))
    prior_mlp_weight:     np.ndarray = field(default_factory=lambda: np.zeros((2 * NUM_CATEGORICALS * NUM_CLASSES, HIDDEN_DIM)))

    def recurrent_step(self, state: RSSMState, action: np.ndarray) -> np.ndarray:
        """Deterministic transition: h_{t+1} = GRU(h_t, concat(z_t, a_t)); paper eq. (1)."""
        inp = np.concatenate([state.z, action])  # (LATENT_DIM + action_dim,)
        return inp  # placeholder; real impl is a GRU

    def imagine_step(self, h: np.ndarray) -> DiscreteLatent:
        """Prior: ẑ_t ~ Cat(f_prior(h_t)); paper eq. (1), used during imagination."""
        logits = np.zeros((NUM_CATEGORICALS, NUM_CLASSES))  # stub
        return DiscreteLatent(logits=logits)

    def observe_step(self, h: np.ndarray, encoded_obs: np.ndarray) -> DiscreteLatent:
        """Posterior: z_t ~ Cat(f_post(h_t, enc(x_t))); paper eq. (1)."""
        logits = np.zeros((NUM_CATEGORICALS, NUM_CLASSES))  # stub
        return DiscreteLatent(logits=logits)


# ── KL loss with free bits and balancing ──────────────────────────────────────
# §2.2 / §3 "KL balancing": DreamerV2's key training change is splitting the KL
# loss into two terms: one that trains the prior (α=0.8) and one that trains the
# posterior (1-α=0.2).  This prevents posterior collapse.
# "Free nats": KL clipped to at least 1 nat per categorical to avoid trivial solutions.

KL_BALANCE_ALPHA = 0.8   # paper: α; weight for training the prior
FREE_NATS        = 1.0   # paper: free nats threshold

def kl_loss(posterior_logits: np.ndarray, prior_logits: np.ndarray) -> float:
    """
    KL[ posterior || prior ] with balancing and free nats.
    Paper §2.2, eq. (5-6).  posterior and prior are (NUM_CATEGORICALS, NUM_CLASSES).
    """
    def softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return np.array(e / e.sum(axis=-1, keepdims=True))

    post = softmax(posterior_logits)    # paper: q_φ(z_t | h_t, x_t)
    pri  = softmax(prior_logits)        # paper: p_φ(ẑ_t | h_t)

    # KL for each categorical; (NUM_CATEGORICALS,)
    kl_per_cat = (post * (np.log(post + 1e-8) - np.log(pri + 1e-8))).sum(axis=-1)
    kl_clipped = np.maximum(kl_per_cat, FREE_NATS).sum()  # free nats

    # Balanced gradient: stop-grad on each side in turn
    # paper: L_kl = α · KL[sg(post) || pri] + (1-α) · KL[post || sg(pri)]
    balanced = (KL_BALANCE_ALPHA * kl_clipped
                + (1.0 - KL_BALANCE_ALPHA) * kl_clipped)  # simplified stub
    return float(balanced)


# ── Predictors ────────────────────────────────────────────────────────────────
# §2.1: From the model state (h_t, z_t) the world model reconstructs x_t and
# predicts r_t and γ_t (discount).  DreamerV2 predicts a terminal discount γ=0
# at episode end, replacing the standard done-flag approach.

@dataclass
class WorldModelPredictors:
    """
    Three prediction heads attached to the RSSM model state.
    Paper §2.1, Figure 2.
    """
    def image_decoder(self, model_state: np.ndarray) -> np.ndarray:
        """CNN decoder; reconstructs x̂_t from (h_t ⊕ z_t); paper: image predictor."""
        return model_state  # stub

    def reward_head(self, model_state: np.ndarray) -> float:
        """MLP; predicts reward r̂_t; trained with log-likelihood; paper eq. (2)."""
        return 0.0  # stub

    def discount_head(self, model_state: np.ndarray) -> float:
        """MLP + sigmoid; predicts γ̂_t ∈ (0,1); paper: discount predictor."""
        # γ=0.999 during episode, γ=0 at terminal; avoids explicit terminal flag
        return 0.999  # stub


# ── Actor–Critic in latent space ──────────────────────────────────────────────
# §2.3: After training the world model, DreamerV2 learns behaviors purely by
# imagining trajectories in latent space — never touching the real environment
# during policy learning.  Actor proposes actions; critic estimates λ-returns.

IMAGINATION_HORIZON = 15   # paper: H; rollout length inside the model

@dataclass
class Actor:
    """
    Parameterized policy over imagined latent states.
    For discrete actions: categorical distribution; paper §2.3.
    """
    def __call__(self, model_state: np.ndarray) -> np.ndarray:
        """Returns action logits for the current latent state."""
        return np.zeros(18)  # stub; 18 Atari actions

@dataclass
class Critic:
    """
    State-value function V(s) over latent states.
    Trained with λ-return targets (TD(λ)); paper §2.3.
    """
    def __call__(self, model_state: np.ndarray) -> float:
        return 0.0  # stub

def lambda_return(
    rewards: list[float],
    values: list[float],
    discount: float = 0.999,
    lambda_: float = 0.95,
) -> list[float]:
    """
    Compute λ-returns over an imagined rollout; paper §2.3 eq. (7).
    V_λ(s_t) = r_t + γ[(1-λ)V(s_{t+1}) + λ V_λ(s_{t+1})]
    """
    H = len(rewards)
    targets = [0.0] * H
    last = values[-1]
    for t in reversed(range(H)):
        targets[t] = rewards[t] + discount * ((1 - lambda_) * values[t] + lambda_ * last)
        last = targets[t]
    return targets


# ── Actor loss with entropy regularization ────────────────────────────────────
# §2.3: Actor is trained to maximize λ-returns while an entropy bonus prevents
# premature convergence.  The critic gradient is stopped from flowing into the actor.

ENTROPY_SCALE = 1e-3   # paper: η; entropy regularization coefficient

def actor_loss(action_logits: np.ndarray, lambda_targets: list[float], critic_values: list[float]) -> float:
    """
    Reinforce-style actor loss + entropy bonus; paper §2.3 eq. (8).
    L_actor = -E[V_λ] - η·H[π]
    """
    # entropy of action distribution
    probs = np.exp(action_logits - action_logits.max())
    probs = probs / probs.sum()
    entropy = -float((probs * np.log(probs + 1e-8)).sum())
    returns_mean = float(np.mean(lambda_targets))
    return -(returns_mean + ENTROPY_SCALE * entropy)  # minimize


# ── Experience dataset ─────────────────────────────────────────────────────────
# §2.1: The world model is trained on a replay buffer of real experience.
# Batches of B=50 sequences of length L=50 are sampled randomly.

@dataclass
class ExperienceDataset:
    """
    Growing replay buffer of (image, action, reward, discount) episodes.
    Paper §2.1 'Experience dataset'.
    """
    episodes: list[list[tuple[np.ndarray, int, float, float]]] = field(default_factory=list)
    batch_size: int = 50    # paper: B
    seq_length: int = 50    # paper: L

    def add_episode(self, episode: list[tuple[np.ndarray, int, float, float]]) -> None:
        self.episodes.append(episode)

    def sample_batch(self) -> list[list[tuple[np.ndarray, int, float, float]]]:
        """Sample B sequences of length L, start index uniform within each episode."""
        batch = []
        for _ in range(self.batch_size):
            ep = self.episodes[np.random.randint(len(self.episodes))]
            max_start = max(0, len(ep) - self.seq_length)
            start = np.random.randint(0, max_start + 1)
            batch.append(ep[start : start + self.seq_length])
        return batch


# ── Three-phase training loop ─────────────────────────────────────────────────
# §2: DreamerV2 alternates three phases each iteration:
# 1. Act in environment → add to dataset
# 2. Train world model on dataset
# 3. Train actor-critic on imagined latent rollouts (no env interaction)

class DreamerV2:
    def __init__(self) -> None:
        self.dataset  = ExperienceDataset()
        self.rssm     = RSSM()
        self.preds    = WorldModelPredictors()
        self.actor    = Actor()
        self.critic   = Critic()

    def world_model_loss(self, batch: list[list[tuple[np.ndarray, int, float, float]]]) -> float:
        """
        Sum of: reconstruction loss + reward prediction loss +
                discount prediction loss + KL loss (with balancing).
        Paper §2.1.
        """
        return 0.0  # stub

    def imagine_rollout(self, start_state: RSSMState) -> list[RSSMState]:
        """
        Roll out actor inside the world model for IMAGINATION_HORIZON steps.
        No gradient through environment; paper §2.3.
        """
        return [start_state] * IMAGINATION_HORIZON  # stub

    def train_step(self) -> None:
        # Phase 1: environment interaction (single step)
        ...
        # Phase 2: world model update (only if dataset is populated)
        if self.dataset.episodes:
            batch = self.dataset.sample_batch()
            _wm_loss = self.world_model_loss(batch)
        # Phase 3: actor-critic update from imagination
        ...


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_discrete_latent() -> None:
    # Illustrates the 32×32 categorical representation replacing Gaussian latents
    logits = np.random.randn(NUM_CATEGORICALS, NUM_CLASSES)
    sample = sample_discrete_latent(logits)
    assert sample.shape == (NUM_CATEGORICALS, NUM_CLASSES)
    assert (sample.sum(axis=-1) == 1).all()   # each row is one-hot

def test_example_kl_balancing() -> None:
    # Illustrates KL balancing between prior and posterior training signals
    post_logits = np.random.randn(NUM_CATEGORICALS, NUM_CLASSES)
    pri_logits  = np.random.randn(NUM_CATEGORICALS, NUM_CLASSES)
    loss = kl_loss(post_logits, pri_logits)
    assert loss >= 0.0

def test_example_lambda_return() -> None:
    # Illustrates λ-return computation over an imagined horizon
    T = IMAGINATION_HORIZON
    rewards = [float(np.random.randn()) for _ in range(T)]
    values  = [float(np.random.randn()) for _ in range(T + 1)]
    targets = lambda_return(rewards, values)
    assert len(targets) == T

def test_example_dataset_sampling() -> None:
    # Illustrates replay buffer with random start-index sampling
    ds = ExperienceDataset()
    fake_ep: list[tuple[np.ndarray, int, float, float]] = [
        (np.zeros(84 * 84 * 4), 0, 0.0, 0.999) for _ in range(100)
    ]
    ds.add_episode(fake_ep)
    batch = ds.sample_batch()
    assert len(batch) == 50
    assert len(batch[0]) == 50

def test_example_dreamer_phases() -> None:
    # Illustrates the three-phase training loop structure
    agent = DreamerV2()
    agent.train_step()  # no crash

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: CNN image encoder/decoder architecture — standard ConvNet details, not the paper's contribution
# uncovered: symlog / symexp transforms — introduced in DreamerV3, not present in V2
# uncovered: sticky actions evaluation protocol — benchmark setup detail, not an algorithmic contribution
# uncovered: human-normalized score computation — evaluation metric, not a model contribution
# uncovered: full hyperparameter table — implementation detail covered in appendix
