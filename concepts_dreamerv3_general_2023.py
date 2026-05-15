"""
Hafner et al. (2023) — "Mastering Diverse Domains through World Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
import numpy as np

# ── RSSM: world model structure (same family as DreamerV2) ────────────────────
# §'World model learning', Figure 2: DreamerV3 retains the RSSM with discrete z_t.
# Six components: sequence model, encoder, dynamics predictor, reward predictor,
# continue predictor, decoder.  Paper equations (RSSM block).

@dataclass
class RSSMState:
    h: np.ndarray   # deterministic recurrent state; paper: h_t
    z: np.ndarray   # stochastic discrete state (one-hot flat); paper: z_t

    @property
    def model_state(self) -> np.ndarray:
        """Concatenation [h_t, z_t] used by all prediction heads; paper §'World model'."""
        return np.concatenate([self.h, self.z])

class WorldModelRSSM:
    """
    Recurrent State-Space Model; paper §'World model learning'.
    h_t = f_φ(h_{t-1}, z_{t-1}, a_{t-1})           # sequence model (GRU)
    z_t ~ q_φ(z_t | h_t, x_t)                       # encoder
    ẑ_t ~ p_φ(ẑ_t | h_t)                            # dynamics predictor (prior)
    r̂_t ~ p_φ(r̂_t | h_t, z_t)                      # reward predictor
    ĉ_t ~ p_φ(ĉ_t | h_t, z_t)                      # continue predictor
    x̂_t ~ p_φ(x̂_t | h_t, z_t)                      # decoder
    """
    def sequence_step(self, prev_state: RSSMState, action: np.ndarray) -> np.ndarray:
        """h_t = GRU(h_{t-1}, concat(z_{t-1}, a_{t-1})); paper eq. RSSM."""
        return prev_state.h  # stub

    def encode(self, h: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """z_t ~ q_φ(z_t | h_t, x_t); posterior; paper eq. RSSM."""
        return np.zeros_like(h)  # stub

    def imagine(self, h: np.ndarray) -> np.ndarray:
        """ẑ_t ~ p_φ(ẑ_t | h_t); prior for imagination rollouts; paper eq. RSSM."""
        return np.zeros_like(h)  # stub


# ── KL losses: dynamics loss and representation loss ─────────────────────────
# §'World model learning': DreamerV3 splits the KL into two asymmetric terms:
# - L_dyn: trains the dynamics predictor (prior) using sg(posterior) as target
# - L_rep: trains the encoder (posterior) to become more predictable, using sg(prior)
# Both clipped to at least 1 nat (free bits); combined with β_dyn=1, β_rep=0.1.
# Paper eq. (L_dyn, L_rep).

FREE_BITS = 1.0   # paper: 1 nat ≈ 1.44 bits; prevents trivial predictions

def kl_div(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    """KL[p || q] for categorical; shape (num_categoricals, num_classes)."""
    def softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return np.array(e / e.sum(axis=-1, keepdims=True))
    p = softmax(p_logits)
    q = softmax(q_logits)
    return float((p * (np.log(p + 1e-8) - np.log(q + 1e-8))).sum())

def dynamics_loss(posterior_logits: np.ndarray, prior_logits: np.ndarray) -> float:
    """
    L_dyn = max(1, KL[ sg(posterior) || prior ]); paper §'World model learning'.
    Trains the dynamics predictor; stop-gradient on posterior so encoder is unaffected.
    """
    return max(FREE_BITS, kl_div(posterior_logits, prior_logits))

def representation_loss(posterior_logits: np.ndarray, prior_logits: np.ndarray) -> float:
    """
    L_rep = max(1, KL[ posterior || sg(prior) ]); paper §'World model learning'.
    Trains the encoder to produce representations that are easy to predict.
    Weight β_rep=0.1 (weaker than L_dyn) to avoid over-regularizing.
    """
    return max(FREE_BITS, kl_div(posterior_logits, prior_logits))


# ── Uniform mixture for categorical stability ─────────────────────────────────
# §'World model learning': DreamerV3 mixes 1% uniform + 99% neural network output
# for both encoder and dynamics predictor to prevent KL spikes (deterministic collapse).

def categorical_mixture(logits: np.ndarray, uniform_weight: float = 0.01) -> np.ndarray:
    """
    1% uniform + 99% softmax(logits); paper §'World model learning'.
    Prevents categorical distributions from becoming deterministic → avoids KL spikes.
    """
    num_classes = logits.shape[-1]
    probs_nn = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs_nn = probs_nn / probs_nn.sum(axis=-1, keepdims=True)
    uniform  = np.ones_like(probs_nn) / num_classes
    return np.array((1.0 - uniform_weight) * probs_nn + uniform_weight * uniform)


# ── symlog and symexp transformations ─────────────────────────────────────────
# §'Robust predictions': symlog compresses large magnitudes while preserving sign
# and approximating identity near zero.  Enables predicting targets of unknown
# orders of magnitude across domains without target normalization.
# Paper eq. (symlog, symexp).

def symlog(x: float) -> float:
    """symlog(x) = sign(x) · ln(|x| + 1); paper §'Robust predictions' eq. (symlog)."""
    return float(np.sign(x) * np.log(np.abs(x) + 1.0))

def symexp(x: float) -> float:
    """symexp(x) = sign(x) · (exp(|x|) - 1); inverse of symlog; paper eq. (symexp)."""
    return float(np.sign(x) * (np.exp(np.abs(x)) - 1.0))

def symlog_loss(pred: float, target: float) -> float:
    """
    ½(f(x,θ) - symlog(y))²; paper §'Robust predictions' eq. (logpred).
    Applied to decoder targets and vector observations.
    """
    return 0.5 * (pred - symlog(target)) ** 2


# ── Two-hot encoding for distributional critic ────────────────────────────────
# §'Critic learning', §'Robust predictions': The critic predicts a distribution
# over exponentially spaced bins B = symexp([-20, ..., +20]) with 255 bins.
# Targets are soft two-hot encoded: only the two neighboring bins get nonzero weight.
# Paper eq. (twohot loss).

NUM_BINS = 255   # paper: |B|; number of bins in the return distribution
BIN_MIN  = -20.0
BIN_MAX  =  20.0

def make_bins() -> np.ndarray:
    """B = symexp(linspace(-20, 20, 255)); paper §'Robust predictions'."""
    return np.array([symexp(v) for v in np.linspace(BIN_MIN, BIN_MAX, NUM_BINS)])

def twohot_encode(value: float, bins: np.ndarray) -> np.ndarray:
    """
    Two-hot encoding: all zeros except the two bins bracketing `value`; paper §'Robust predictions'.
    Weights sum to 1 with linear interpolation between the neighboring bins.
    """
    encoding = np.zeros(len(bins))
    k = int(np.searchsorted(bins, value)) - 1
    k = np.clip(k, 0, len(bins) - 2)
    lo, hi = bins[k], bins[k + 1]
    w_hi = (value - lo) / (hi - lo + 1e-8)  # weight for upper bin
    w_lo = 1.0 - w_hi
    encoding[k]     = w_lo
    encoding[k + 1] = w_hi
    return encoding

def twohot_loss(logits: np.ndarray, target: float, bins: np.ndarray) -> float:
    """
    Cross-entropy loss with two-hot soft targets; paper §'Robust predictions' eq. (twohotloss).
    Gradients decouple from bin magnitudes → stable learning across return scales.
    """
    soft_target = twohot_encode(target, bins)
    log_probs   = logits - np.log(np.sum(np.exp(logits - logits.max())) + 1e-8) - logits.max()
    return float(-np.dot(soft_target, log_probs))


# ── λ-returns with bootstrapping ─────────────────────────────────────────────
# §'Critic learning': Bootstrapped λ-returns integrate predicted rewards over
# imagination horizon T=16 and bootstrap with critic values beyond T.
# Paper eq. (lambda): R^λ_t = r_t + γ·c_t·[(1-λ)v_t + λ·R^λ_{t+1}]

def lambda_return(
    rewards:    list[float],
    values:     list[float],
    continues:  list[float],   # paper: c_t ∈ {0,1}; episode continuation flag
    discount:   float = 0.997, # paper: γ; higher than V1/V2 to support long-horizon tasks
    lambda_:    float = 0.95,
) -> list[float]:
    """
    Bootstrapped λ-returns; paper §'Critic learning' eq. (lambda).
    R^λ_T = v_T  (bootstrap from critic at end of imagination)
    """
    T = len(rewards)
    targets = [0.0] * T
    last = values[-1]
    for t in reversed(range(T)):
        targets[t] = rewards[t] + discount * continues[t] * (
            (1.0 - lambda_) * values[t] + lambda_ * last
        )
        last = targets[t]
    return targets


# ── Return normalization for actor loss ───────────────────────────────────────
# §'Actor learning': Actor uses REINFORCE with entropy regularizer η=3e-4.
# Returns are normalized by percentile range (5th–95th) to handle unknown reward scales.
# Only scales DOWN large returns; leaves small returns (below L=1) unchanged.
# Paper eq. (actor loss, S definition).

ENTROPY_SCALE = 3e-4   # paper: η; fixed across all domains
RETURN_FLOOR  = 1.0    # paper: L; denominator floor to avoid amplifying sparse-reward noise

def return_scale(returns: np.ndarray, ema_state: float, ema_decay: float = 0.99) -> tuple[float, float]:
    """
    S = EMA(Per(R^λ, 95) - Per(R^λ, 5), 0.99); paper §'Actor learning'.
    Returns (S, new_ema_state).
    """
    p95 = float(np.percentile(returns, 95))
    p5  = float(np.percentile(returns, 5))
    raw = p95 - p5
    new_ema = ema_decay * ema_state + (1.0 - ema_decay) * raw
    return max(new_ema, RETURN_FLOOR), new_ema

def actor_loss(
    action_log_probs:  np.ndarray,   # log π_θ(a_t | s_t); (T,)
    lambda_returns:    np.ndarray,   # R^λ_t; (T,)
    values:            np.ndarray,   # v_ψ(s_t); (T,)
    entropies:         np.ndarray,   # H[π_θ(·|s_t)]; (T,)
    S:                 float,        # return normalization scale; paper: S
) -> float:
    """
    Actor loss; paper §'Actor learning' eq. (actor loss).
    L(θ) = -Σ_t sg((R^λ_t - v_ψ(s_t)) / max(1,S)) · log π_θ(a_t|s_t) - η · H[π_θ]
    """
    advantages = lambda_returns - values                      # paper: R^λ_t - v_ψ(s_t)
    normalized = advantages / max(1.0, S)                     # paper: /max(1,S)
    policy_term = -(normalized * action_log_probs).sum()
    entropy_term = -ENTROPY_SCALE * entropies.sum()
    return float(policy_term + entropy_term)


# ── Critic with EMA regularization ────────────────────────────────────────────
# §'Critic learning': The critic is regularized toward the output of an EMA of
# its own parameters (soft target), rather than a hard target network.
# Output weights are zero-initialized to avoid large predictions at training start.

@dataclass
class CriticEMARegularizer:
    """
    Soft target network for critic stabilization; paper §'Critic learning'.
    Unlike DQN's hard target copy, this uses a continuous EMA.
    """
    ema_decay: float = 0.98    # paper: exponential moving average coefficient

    def regularization_loss(
        self,
        critic_logits:      np.ndarray,   # current critic output (bin logits)
        ema_critic_logits:  np.ndarray,   # EMA critic output (target)
    ) -> float:
        """MSE toward EMA predictions; paper §'Critic learning'."""
        return float(np.mean((critic_logits - ema_critic_logits) ** 2))


# ── World model loss combined ─────────────────────────────────────────────────
# §'World model learning', paper eq. (wm): combined as β_pred·L_pred + β_dyn·L_dyn + β_rep·L_rep
# β_pred=1, β_dyn=1, β_rep=0.1

BETA_PRED = 1.0
BETA_DYN  = 1.0
BETA_REP  = 0.1

def world_model_loss(
    pred_nll:      float,   # -log p_φ(x_t, r_t, c_t | h_t, z_t); paper: L_pred
    posterior_logits: np.ndarray,
    prior_logits:     np.ndarray,
) -> float:
    """
    Total world model loss; paper §'World model learning' eq. (wm).
    L(φ) = β_pred·L_pred + β_dyn·L_dyn + β_rep·L_rep
    """
    l_dyn = dynamics_loss(posterior_logits, prior_logits)
    l_rep = representation_loss(posterior_logits, prior_logits)
    return BETA_PRED * pred_nll + BETA_DYN * l_dyn + BETA_REP * l_rep


# ── Three-network training loop ───────────────────────────────────────────────
# §'Learning algorithm': World model, critic, and actor train concurrently from
# replayed experience.  Actor/critic learn purely from imagined latent rollouts;
# they never see raw observations at training time.

class DreamerV3:
    """
    Third-generation Dreamer; paper §'Learning algorithm'.
    Single configuration that generalizes across 150+ tasks without hyperparameter tuning.
    """
    def __init__(self) -> None:
        self.rssm   = WorldModelRSSM()
        self.bins   = make_bins()
        self.return_ema_state: float = 1.0   # S EMA state for return normalization

    def world_model_step(
        self,
        obs_batch:     np.ndarray,
        action_batch:  np.ndarray,
    ) -> float:
        """Train world model on a sequence batch; paper §'World model learning'."""
        return 0.0  # stub

    def imagine_rollout(self, start_state: RSSMState, horizon: int = 16) -> list[RSSMState]:
        """
        Generate T=16 imagined model states using the prior (no real observations).
        Actor and critic learn purely from these; paper §'Critic/Actor learning'.
        """
        return [start_state] * horizon  # stub

    def train_step(self) -> None:
        """
        One training iteration (concurrent update of all three networks); paper §'Learning algorithm'.
        1. Sample from replay buffer
        2. Update world model
        3. Imagine rollout from random model state
        4. Update critic on imagined trajectory
        5. Update actor on imagined trajectory
        """
        ...


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_symlog_roundtrip() -> None:
    # Illustrates symlog/symexp as compression and its inverse for large targets
    for x in [-1000.0, -1.0, 0.0, 1.0, 1000.0]:
        recovered = symexp(symlog(x))
        assert abs(recovered - x) < 1e-3, f"roundtrip failed for {x}: got {recovered}"

def test_example_twohot_encode() -> None:
    # Illustrates the soft two-hot target for distributional value learning
    bins = make_bins()
    target = 5.0
    encoded = twohot_encode(target, bins)
    assert len(encoded) == NUM_BINS
    assert abs(encoded.sum() - 1.0) < 1e-6
    assert (encoded >= 0).all()
    assert (encoded > 0).sum() == 2   # exactly two non-zero entries

def test_example_lambda_return() -> None:
    # Illustrates bootstrapped λ-return with continue flags (handles episode boundaries)
    T = 16
    rewards   = [float(np.random.randn()) for _ in range(T)]
    values    = [float(np.random.randn()) for _ in range(T + 1)]
    continues = [1.0] * (T - 1) + [0.0]  # episode ends at last step
    targets   = lambda_return(rewards, values, continues)
    assert len(targets) == T

def test_example_return_normalization() -> None:
    # Illustrates robust return normalization using percentile range with EMA
    returns = np.random.randn(16) * 100  # large magnitude
    S, _ = return_scale(returns, ema_state=1.0)
    assert S >= RETURN_FLOOR   # denominator floor prevents amplification

def test_example_categorical_mixture() -> None:
    # Illustrates 1% uniform mixing to prevent KL spikes from deterministic categoricals
    logits = np.array([[10.0, -10.0, -10.0], [-10.0, 10.0, -10.0]])  # near-one-hot
    probs  = categorical_mixture(logits, uniform_weight=0.01)
    assert probs.min() >= 0.01 / 3 - 1e-8  # no probability below uniform floor
    assert abs(probs.sum(axis=-1).mean() - 1.0) < 1e-6

def test_example_dynamics_vs_representation_loss() -> None:
    # Illustrates how β_rep=0.1 makes representation loss softer than dynamics loss
    post = np.random.randn(32, 32)
    pri  = np.random.randn(32, 32)
    l_dyn = dynamics_loss(post, pri)
    l_rep = representation_loss(post, pri)
    total = world_model_loss(pred_nll=1.0, posterior_logits=post, prior_logits=pri)
    assert total == BETA_PRED * 1.0 + BETA_DYN * l_dyn + BETA_REP * l_rep

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: replay buffer with replay ratio scheduling — implementation detail; higher ratio trades compute for data
# uncovered: CNN vs MLP encoder selection based on input modality — architecture switch logic; same RSSM otherwise
# uncovered: Minecraft diamond achievement details — evaluation result; no new algorithmic concept
# uncovered: model scaling (12M–400M parameters) experiments — empirical finding; design is identical
# uncovered: cross-domain hyperparameter table — single configuration is the claim; full table in appendix
