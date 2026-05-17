"""
Bengio, Vinyals, Jaitly, Shazeer (2015) — "Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import numpy as np


# ── Core problem: training/inference discrepancy ──────────────────────────────

def teacher_forcing_step(
    h_prev: np.ndarray,
    y_true_prev: int,
    W_embed: np.ndarray,
    W_rnn: np.ndarray,
    b_rnn: np.ndarray,
) -> np.ndarray:
    """Teacher forcing: always feed the TRUE previous token y_{t-1} (§2.2).

    Standard training: model sees ground-truth y_{t-1} at every step.
    Problem: at inference the true y_{t-1} is unavailable — replaced by
    the model's own prediction. Errors compound along the sequence.
    """
    e = W_embed[y_true_prev]                           # embedding lookup
    combined = np.concatenate([h_prev, e])             # [h_{t-1}; y_{t-1}]
    return np.tanh(W_rnn @ combined + b_rnn)           # type: ignore[no-any-return]  # h_t


def model_token_step(
    h_prev: np.ndarray,
    logits_prev: np.ndarray,
    W_embed: np.ndarray,
    W_rnn: np.ndarray,
    b_rnn: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Inference step: use model's own argmax prediction (§2.3).

    ŷ_{t-1} = argmax P(y_{t-1} | h_{t-1}).
    The model is in 'free run' mode — its own mistakes feed back in.
    """
    y_hat: int = int(np.argmax(logits_prev))           # argmax over vocabulary
    e = W_embed[y_hat]
    combined = np.concatenate([h_prev, e])
    h_next: np.ndarray = np.tanh(W_rnn @ combined + b_rnn)
    return h_next, y_hat


# ── Scheduled sampling: the bridging mechanism ────────────────────────────────

def scheduled_sampling_step(
    h_prev: np.ndarray,
    y_true_prev: int,
    logits_prev: np.ndarray,
    epsilon_i: float,
    W_embed: np.ndarray,
    W_rnn: np.ndarray,
    b_rnn: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Per-token coin flip: use true or model token with prob epsilon_i (§2.4).

    With prob epsilon_i   → use y_{t-1}    (teacher forcing)
    With prob 1-epsilon_i → use ŷ_{t-1}   (model's own prediction)

    epsilon_i is annealed from 1 → 0 over training. As i → ∞, training
    increasingly matches the inference distribution.
    """
    use_true: bool = bool(rng.random() < epsilon_i)    # coin flip per token
    if use_true:
        token_idx = y_true_prev                        # ground truth
    else:
        token_idx = int(np.argmax(logits_prev))        # model prediction

    e = W_embed[token_idx]
    combined = np.concatenate([h_prev, e])
    return np.tanh(W_rnn @ combined + b_rnn)           # type: ignore[no-any-return]


# ── Decay schedules for epsilon_i ────────────────────────────────────────────

def linear_decay(i: int, k: float, c: float, eps_min: float) -> float:
    """Linear decay schedule: epsilon_i = max(eps_min, k - c*i) (§2.4).

    k: initial value (offset), c: slope, eps_min: floor.
    Reaches eps_min after (k - eps_min) / c steps.
    """
    return max(eps_min, k - c * i)


def exponential_decay(i: int, k: float) -> float:
    """Exponential decay: epsilon_i = k^i, where k < 1 (§2.4).

    Decays toward 0 multiplicatively each step.
    """
    assert 0.0 < k < 1.0, "k must be in (0, 1) for decay"
    return float(k ** i)


def inverse_sigmoid_decay(i: int, k: float) -> float:
    """Inverse sigmoid decay: epsilon_i = k / (k + exp(i/k)) (§2.4).

    k >= 1 controls the steepness of the transition.
    Smooth S-shaped curve from ~1 toward 0.
    """
    assert k >= 1.0, "k must be >= 1"
    return k / (k + math.exp(i / k))


def test_linear_decay_bounds() -> None:
    """Linear decay should start near k and respect the eps_min floor."""
    eps = linear_decay(0, k=1.0, c=0.001, eps_min=0.1)
    assert abs(eps - 1.0) < 1e-9, "at step 0 should equal k"
    eps_late = linear_decay(10000, k=1.0, c=0.001, eps_min=0.1)
    assert eps_late == 0.1, "should hit floor"


def test_exponential_decay_monotone() -> None:
    """Exponential schedule must be strictly decreasing."""
    k = 0.99
    vals = [exponential_decay(i, k) for i in range(0, 1000, 100)]
    for a, b in zip(vals, vals[1:]):
        assert a > b, "must be monotonically decreasing"


def test_inverse_sigmoid_decay_limits() -> None:
    """Inverse sigmoid starts near 1 and falls toward 0."""
    k = 10.0
    eps_early = inverse_sigmoid_decay(0, k)
    eps_late  = inverse_sigmoid_decay(1000, k)
    assert eps_early > 0.9, "should start close to 1"
    assert eps_late  < 0.1, "should approach 0 for large i"


# ── Curriculum learning interpretation ────────────────────────────────────────

def curriculum_schedule(n_steps: int, schedule: str = "inv_sigmoid") -> list[float]:
    """Generate the full epsilon schedule for a training run (§2.4).

    This implements the curriculum learning strategy: easy first (teacher
    forcing, epsilon≈1), then harder (model's own noisy predictions, epsilon→0).
    """
    k = 5.0
    result = []
    for i in range(n_steps):
        if schedule == "linear":
            result.append(linear_decay(i, k=1.0, c=1.0 / n_steps, eps_min=0.0))
        elif schedule == "exponential":
            result.append(exponential_decay(i, k=0.99))
        else:  # inv_sigmoid (used in image captioning and parsing experiments)
            result.append(inverse_sigmoid_decay(i, k=k))
    return result


def test_curriculum_always_sampling_vs_never() -> None:
    """Always sampling (epsilon=0) and teacher forcing (epsilon=1) are extremes.

    Paper finding: 'Always Sampling' performs poorly (§4.1) because the model
    cannot learn from a noisy teacher at the start of training.
    """
    always_teacher = [1.0] * 100                       # epsilon_i = 1 throughout
    always_model   = [0.0] * 100                       # epsilon_i = 0 throughout
    scheduled      = curriculum_schedule(100)

    # Scheduled starts near teacher-forcing and ends near model-sampling
    assert scheduled[0] > 0.8, "scheduled starts close to teacher forcing"
    assert scheduled[-1] < 0.5, "scheduled ends closer to model sampling"

    # The extremes are defined values
    assert all(e == 1.0 for e in always_teacher)
    assert all(e == 0.0 for e in always_model)


# ── Per-token vs per-sequence coin flip ──────────────────────────────────────

def per_token_sampling(
    seq_len: int,
    epsilon: float,
    rng: np.random.Generator,
) -> list[bool]:
    """Flip coin independently for EACH token (paper's chosen approach, §2.4 fn2).

    Paper tried flipping once per sequence but found much worse results,
    because consecutive errors amplify during early training rounds.
    Per-token sampling provides independent noise injection at each step.
    """
    return [bool(rng.random() < epsilon) for _ in range(seq_len)]


def per_sequence_sampling(
    seq_len: int,
    epsilon: float,
    rng: np.random.Generator,
) -> list[bool]:
    """Flip coin ONCE for the whole sequence (not recommended, §2.4 fn2).

    If False, the entire sequence uses the model's predictions — very
    noisy signal early in training, leads to poor convergence.
    """
    use_true = bool(rng.random() < epsilon)
    return [use_true] * seq_len


def test_per_token_more_variable() -> None:
    """Per-token sampling produces more mixed sequences than per-sequence."""
    rng = np.random.default_rng(42)
    epsilon = 0.5
    seq_len = 100

    per_tok = per_token_sampling(seq_len, epsilon, rng)
    per_seq = per_sequence_sampling(seq_len, epsilon, rng)

    # Per-token should have variance close to Bernoulli(0.5) — many mixed
    per_tok_var = float(np.var([float(b) for b in per_tok]))
    # Per-sequence is all-True or all-False — variance of the sequence is 0
    per_seq_var = float(np.var([float(b) for b in per_seq]))

    assert per_tok_var > 0.1, "per-token should have high internal variance"
    assert per_seq_var == 0.0, "per-sequence has uniform (all-same) sequence"


# ── Beam search at inference ──────────────────────────────────────────────────

def beam_search_step(
    candidates: list[tuple[list[int], float]],
    log_probs: np.ndarray,
    beam_size: int,
) -> list[tuple[list[int], float]]:
    """Expand beam candidates by one step and prune to beam_size (§2.3).

    candidates: list of (token_sequence, cumulative_log_prob).
    log_probs:  shape (vocab_size,) — log P(y_t | h_t) for next token.
    Returns top-beam_size extensions.
    """
    vocab_size = log_probs.shape[0]
    expanded: list[tuple[list[int], float]] = []
    for seq, score in candidates:
        for v in range(vocab_size):
            new_score = score + float(log_probs[v])
            expanded.append((seq + [v], new_score))

    # Keep only top beam_size by cumulative log probability
    expanded.sort(key=lambda x: x[1], reverse=True)
    return expanded[:beam_size]


def test_beam_search_prunes_correctly() -> None:
    """Beam search should retain only the best beam_size candidates."""
    candidates = [([0], 0.0)]                          # one initial candidate
    log_probs = np.log(np.array([0.1, 0.6, 0.3]))     # vocab_size=3
    result = beam_search_step(candidates, log_probs, beam_size=2)
    assert len(result) == 2, "should prune to beam_size=2"
    # Best candidate should extend with token 1 (highest prob 0.6)
    assert result[0][0] == [0, 1], "best token should be index 1"


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: LSTM recurrent cell details — standard LSTM; not the paper's contribution
# uncovered: attention mechanism (used in parsing §4.2) — orthogonal contribution
# uncovered: gradient flow through sampling decisions — noted as future work in §5
# uncovered: image captioning / MSCOCO evaluation metrics (BLEU, METEOR, CIDEr) —
#            evaluation infrastructure, not the scheduling mechanism itself
