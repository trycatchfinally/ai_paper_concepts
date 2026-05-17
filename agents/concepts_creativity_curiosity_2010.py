"""
Schmidhuber (2010) — "Formal Theory of Creativity, Fun, and Intrinsic Motivation (1990-2010)"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, Protocol


# ── Core Architecture: Four Components ───────────────────────────────────────
# Paper §I: the theory has four essential ingredients (listed in intro).
# 1. Adaptive world model / compressor p
# 2. Learning algorithm that improves p
# 3. Intrinsic rewards = first derivative of model quality (learning progress)
# 4. Separate RL controller s that maximizes future reward

# ── Agent Lifecycle ───────────────────────────────────────────────────────────
# Paper §II.A: discrete time steps t = 1, 2, …, T.
# At each t: receive input x(t), execute action y(t), receive reward r(t).
# h(≤t) = complete history of (x, y, r) triples.

@dataclass(frozen=True)
class HistoryEntry:
    t:      int    # time step
    x:      float  # observation x(t)
    y:      float  # action y(t)
    r_ext:  float  # external reward r_ext(t)
    r_int:  float  # intrinsic (creativity) reward r_int(t) (paper §II.A eq. 2)


History = list[HistoryEntry]   # h(≤t): ordered sequence of triples


# ── World Model / Compressor ──────────────────────────────────────────────────
# Paper §II.A: p(t) = current compressor/predictor; quality measure C(p, h(≤t)).
# Two natural quality measures (paper §II.B):
#   C_xry: sum of squared prediction errors over the full history (ignores description length)
#   C_l:   compression performance = bits needed to encode h(≤t) using p (MDL principle)
# Both should be evaluated on the *same* data before and after a learning update.

class Compressor(Protocol):
    """Protocol for a world model p that predicts / compresses history."""

    def quality(self, history: History) -> float:
        """C(p, h(≤t)): quality of this compressor on the given history.
        Higher = better model. Paper uses C_l = negative bit-length (§II.B)."""
        ...

    def predict(self, context: History) -> float:
        """pred(p, q): predict the next observation given history so far."""
        ...

    def update(self, new_entry: HistoryEntry) -> Compressor:
        """Return improved compressor p_new after seeing new data (§II.E step 3)."""
        ...


# ── Intrinsic Reward: Learning Progress ──────────────────────────────────────
# Paper §II.A eq. 2: r_int(t) = f(C(p_new, h(≤t+1)), C(p_old, h(≤t+1)))
# Most natural: f(a, b) = a - b  →  first derivative of model quality.
# "Both models must be tested on the SAME data" (paper §II.A emphasis).
# This is the core insight: creativity reward = measurable improvement in compression.

def intrinsic_reward(
    quality_old: float,   # C(p_old, h(≤t+1)) — old model on new data
    quality_new: float,   # C(p_new, h(≤t+1)) — improved model on same data
) -> float:
    """
    r_int(t+1): intrinsic creativity / fun / curiosity reward (paper §II.A eq. 2).
    Positive when model improved; zero for stochastic / unlearnable data.
    This formulation avoids the 'noisy TV' problem: noise cannot be compressed,
    so a compressor cannot improve on it, hence it generates no intrinsic reward.
    """
    return quality_new - quality_old   # f(a, b) = a - b (paper's primary choice)


# ── Total Reward Splitting ─────────────────────────────────────────────────────
# Paper §II.A: r(t) = g(r_ext(t), r_int(t)), typically g(a, b) = a + b.
# Pure curiosity agent: r_ext = 0 for all t.

def total_reward(r_ext: float, r_int: float) -> float:
    """r(t) = g(r_ext(t), r_int(t)): combined reward for RL controller (§II.A)."""
    return r_ext + r_int   # simplest g; paper allows other combinations


# ── Compression Performance Measures ──────────────────────────────────────────
# Paper §II.B: three progressively richer quality measures.

def c_xry(predictions: list[float], actuals: list[float]) -> float:
    """
    C_xry: sum of squared prediction errors over history (§II.B eq. 3).
    Ignores the description length of p itself (no MDL penalty).
    Larger → worse model; negate for 'quality'.
    """
    return -sum((pred - actual) ** 2 for pred, actual in zip(predictions, actuals))


def c_l_approx(error_count: int, history_length: int, model_size_bits: int) -> float:
    """
    C_l approximation (§II.B): MDL-based quality.
    Fewer bits to encode model + residuals → better compressor.
    C_l = -(bits for model) - (bits for uncompressed residuals).
    This stub ignores the full arithmetic coding; captures the trade-off shape.
    """
    residual_bits = error_count * 8          # each error costs ~8 bits (rough)
    return -(model_size_bits + residual_bits)


def c_l_tau(c_l: float, runtime: float) -> float:
    """
    C_lτ (§II.B eq. 4): runtime-penalized MDL.
    C_lτ = C_l + log(τ(p, h(≤t))): trading storage for speed.
    'Compression by one bit is worth as much as runtime reduction by factor 2' (§II.B).
    """
    import math
    return c_l + math.log2(runtime + 1.0)   # +1 avoids log(0)


# ── Asynchronous Framework ─────────────────────────────────────────────────────
# Paper §II.E: controller and compressor run asynchronously.
# The compressor improvement loop can take many timesteps; it fires an r_int
# whenever it finishes evaluating p_old and p_new on the same history snapshot.
# This causes temporal delays between actions and corresponding creativity rewards.

@dataclass
class AsyncCreativityLoop:
    """
    Conceptual model of the asynchronous controller + compressor pair (§II.E).
    In the real system, steps 1-5 of the compressor loop may span many physical
    timesteps; r_int arrives asynchronously at step 5.
    """
    history:      History      = field(default_factory=list)
    compressor:   Compressor | None = None  # p(t); replaced by p_new at each loop iteration

    def controller_step(self, action: float, observation: float, r_ext: float) -> None:
        """§II.E Controller step 1-4: act, observe, check for pending r_int, update RL."""
        entry = HistoryEntry(
            t     = len(self.history),
            x     = observation,
            y     = action,
            r_ext = r_ext,
            r_int = 0.0,  # real r_int arrives asynchronously from compressor loop
        )
        self.history.append(entry)

    def compressor_step(
        self,
        p_old: Compressor,
        p_new: Compressor,
    ) -> float:
        """
        §II.E Compressor steps 1-5: evaluate p_old, improve to p_new, evaluate p_new,
        emit creativity reward r_int = f(C(p_new, h), C(p_old, h)) on same snapshot.
        """
        snapshot = list(self.history)                    # 'hold' = h(≤t) at this moment
        q_old    = p_old.quality(snapshot)               # C(p_old, hold)
        q_new    = p_new.quality(snapshot)               # C(p_new, hold) — same data
        return intrinsic_reward(q_old, q_new)            # r_int(τ) returned to controller


# ── Continuous-Time Formulation ────────────────────────────────────────────────
# Paper §II.F: subjective beauty B(D, O(t)) and interestingness I(D, O(t)).
# B = negative bits needed to encode data D given observer O's current compressor.
# I = dB/dt = derivative of beauty = rate at which data becomes simpler to represent.
# "Fun = I > 0": things are interesting while they are becoming more compressible.

@dataclass
class SubjectiveObserver:
    """
    Observer O(t) with a time-varying compressor (§II.F).
    beauty(D) = B(D, O(t)) = -bits_to_encode(D).
    """
    bits_to_encode: Callable[[list[float]], float]   # current compression cost

    def beauty(self, data: list[float]) -> float:
        """B(D, O(t)): subjective simplicity / compressibility / beauty (§II.F)."""
        return -self.bits_to_encode(data)   # more compressible → less bits → higher beauty

    def interestingness(
        self,
        data:           list[float],
        future_observer: SubjectiveObserver,
    ) -> float:
        """
        I(D, O(t)): derivative of beauty (§II.F eq. 6).
        Positive = data is becoming subjectively simpler = observer is learning.
        'As O improves its compression algorithm, formerly random data becomes
        subjectively more regular and beautiful' (§II.F).
        """
        return future_observer.beauty(data) - self.beauty(data)


# ── Historical Implementations (A-D) ─────────────────────────────────────────
# Paper §I, §III: four concrete approximate implementations of the theory (1990-2002).
# Modeled here as type tags so the conceptual lineage is traceable.

class ImplementationVariant(str):
    """Tags for the four implementation variants described in paper §I."""
    A = "1990: RNN + raw prediction error as r_int (§III.A)"
    B = "1991: traditional RL + first-derivative of error as r_int (§III.B)"
    C = "1995: RL + KL divergence (relative entropy) between prior/posterior (§III.C)"
    D = "1997-2002: two-player zero-sum RL game (right-brain vs left-brain) (§III.D)"


# ── Kolmogorov Complexity as Theoretical Limit ────────────────────────────────
# Paper §II.B: K*(h(≤t)) = length of shortest program computing h(≤t).
# This is the theoretical lower bound on C_l; uncomputable in general.
# Practical compressors approximate it from above.

def kolmogorov_complexity_note() -> str:
    """
    K*(h) = theoretical lower bound on compression length (§II.B).
    Cannot be computed exactly; motivates use of practical approximations.
    The gap between K* and actual C_l(p, h) = headroom for curiosity rewards.
    """
    return (
        "K*(h(≤t)) is uncomputable; practical compressors approximate from above. "
        "Data that is already fully compressed generates zero intrinsic reward."
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_intrinsic_reward_positive() -> None:
    # Model improves → positive creativity reward
    reward = intrinsic_reward(quality_old=-100.0, quality_new=-80.0)
    assert reward > 0.0   # model compressed data 20 bits better


def test_example_intrinsic_reward_noise() -> None:
    # Stochastic / incompressible data → model cannot improve → zero reward
    # This is the core 'noisy TV' resistance: compression cannot improve on noise
    reward = intrinsic_reward(quality_old=-500.0, quality_new=-500.0)
    assert reward == 0.0


def test_example_total_reward_pure_curiosity() -> None:
    # Pure curiosity agent: r_ext = 0 always
    reward = total_reward(r_ext=0.0, r_int=1.5)
    assert reward == 1.5


def test_example_beauty_interestingness() -> None:
    # Observer improving its compressor → data becomes more beautiful → positive interestingness
    before = SubjectiveObserver(bits_to_encode=lambda d: 100.0)   # poor compressor
    after  = SubjectiveObserver(bits_to_encode=lambda d: 60.0)    # improved compressor
    data   = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]   # regular alternating pattern
    assert after.beauty(data) > before.beauty(data)
    assert before.interestingness(data, after) > 0.0   # still getting more compressible


def test_example_compression_quality_measures() -> None:
    # C_l penalizes both model size and residual errors; C_xry only penalizes errors
    q_xry  = c_xry([0.9, 0.8, 0.7], [1.0, 1.0, 1.0])
    q_l    = c_l_approx(error_count=3, history_length=10, model_size_bits=50)
    q_ltau = c_l_tau(c_l=q_l, runtime=1000.0)
    assert q_ltau > q_l   # C_lτ adds log(runtime) → more positive (less negative) = better MDL score


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: AIXI optimal RL algorithm (§II.G) — Hutter's theoretically optimal but
#            uncomputable RL; the key result is existence, not implementation
# uncovered: Speed Prior (§II.D) — Schmidhuber's prior assigning low probability
#            to environments hard to simulate; a theoretical refinement not needed
#            to understand the curiosity mechanism
# uncovered: right-brain / left-brain two-player game (variant D, §III.D) —
#            complex zero-sum architecture; the curiosity principle is unchanged
# uncovered: creativity in art, music, humor (§VI) — these sections apply the
#            formal theory qualitatively; no new computational structures introduced
# uncovered: Solomonoff induction / mixture prior (§II.D) — theoretically optimal
#            Bayesian prediction; relevant to AIXI but not to the practical curiosity reward
