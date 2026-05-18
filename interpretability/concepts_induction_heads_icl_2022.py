"""
Olsson et al. (2022) — "In-context Learning and Induction Heads"
Anthropic, published March 2022.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
import numpy as np
from dataclasses import dataclass
from typing import ClassVar

# ---------------------------------------------------------------------------
# Key Concepts section — In-context learning (ICL) measurement
# ---------------------------------------------------------------------------

def in_context_learning_score(
    loss_at_token_500: float,
    loss_at_token_50: float,
) -> float:
    """
    ICL score (Key Concepts section):
        loss(token 500) − loss(token 50)

    A more negative value means better ICL: later tokens are predicted
    much more easily than early ones because the model uses the context.
    Paper reports ~0.4 nats of ICL after the phase change, <0.15 before it.
    """
    return loss_at_token_500 - loss_at_token_50   # negative = good ICL


# ---------------------------------------------------------------------------
# Key Concepts section — Induction head: prefix matching + copying
# ---------------------------------------------------------------------------

@dataclass
class TokenSequence:
    """A sequence of token ids used to test for induction head behavior."""
    tokens: list[int]

    __test__: ClassVar[bool] = False  # not a pytest test suite


def prefix_matching_score(
    attn_weights: np.ndarray,  # (L,) — attention distribution for current position t
    token_seq: TokenSequence,
    current_pos: int,          # position t in the sequence
) -> float:
    """
    Prefix matching score (Key Concepts):
    Measures how much the head attends to position (t - period) where
    the same token appeared before, as defined on a repeated random sequence.

    On a repeated sequence [A][B][C][A][B][C]..., at position 4 (second B),
    the induction head should attend strongly to position 1 (first B's successor A).
    Formally: the head attends to positions j where token_seq[j] == token_seq[t-1].
    """
    tokens = token_seq.tokens
    prev_token = tokens[current_pos - 1] if current_pos > 0 else -1

    # Find positions where prev_token appeared (so the *next* token is predictable)
    target_positions = [
        j for j in range(current_pos - 1)
        if tokens[j] == prev_token
    ]
    if not target_positions:
        return 0.0

    # Score = total attention weight on positions that follow a match for prev_token
    attend_to = [j + 1 for j in target_positions if j + 1 < len(tokens)]
    return float(sum(attn_weights[j] for j in attend_to if j < len(attn_weights)))


def copying_score(
    logit_increases: dict[int, float],  # token_id → logit change from this head
    attended_token_id: int,
) -> float:
    """
    Copying score (Key Concepts):
    The head's output should increase the logit of the token it attends to.
    Returns the logit increase for the attended token (positive = copying).
    """
    return logit_increases.get(attended_token_id, 0.0)


# ---------------------------------------------------------------------------
# Key Concepts section — The two-head induction circuit
# ---------------------------------------------------------------------------

def previous_token_head(
    token_embeddings: np.ndarray,  # (L, d) — input embeddings
) -> np.ndarray:
    """
    'Previous token head' (Layer 1 of the circuit):
    Copies information from position t-1 into position t.

    Mechanistically: QK scores are highest for position t attending to t-1.
    Output at position t ≈ embedding of token at t-1.
    """
    L, d = token_embeddings.shape
    # Stub: in a real model this is a learned attention head
    # Here we shift the sequence by 1: output[t] ≈ input[t-1]
    shifted = np.zeros_like(token_embeddings)
    if L > 1:
        shifted[1:] = token_embeddings[:-1]
    return shifted   # (L, d) — each position now contains info from its predecessor


def induction_head_attend(
    query_embeddings: np.ndarray,   # (L, d) — current token representations
    key_embeddings: np.ndarray,     # (L, d) — keys enriched by prev-token head output
    value_embeddings: np.ndarray,   # (L, d) — values
) -> tuple[np.ndarray, np.ndarray]:
    """
    Induction head (Layer 2 of the circuit):

    After the previous-token head, key[j] ≈ embed(token[j-1]).
    So attending from token A finds positions j where token[j-1] == A,
    then copies value[j] (≈ embed(token[j])) to predict the next token.

    Algorithm: [A][B]...[A] → B
    The circuit works regardless of what A and B are — it's a lookup, not memorization.
    """
    d = query_embeddings.shape[-1]
    scores = query_embeddings @ key_embeddings.T / math.sqrt(d)  # (L, L)

    # Causal mask: can't attend to future positions
    L = scores.shape[0]
    mask = np.triu(np.ones((L, L)), k=1) * -1e9
    scores = scores + mask

    attn_weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn_weights /= attn_weights.sum(axis=-1, keepdims=True)   # softmax

    output = attn_weights @ value_embeddings   # (L, d)
    return output, attn_weights


# ---------------------------------------------------------------------------
# Argument 1 — Phase change: co-occurrence of induction heads + ICL
# ---------------------------------------------------------------------------

@dataclass
class TrainingSnapshot:
    """Model checkpoint at a given training step."""
    step: int
    icl_score: float          # loss(token_500) - loss(token_50)
    max_induction_score: float  # highest prefix-matching score across all heads

    __test__: ClassVar[bool] = False


def detect_phase_change(
    snapshots: list[TrainingSnapshot],
    icl_threshold: float = 0.25,  # nats — roughly halfway between 0.15 and 0.4
) -> int | None:
    """
    Argument 1 (Section 'Arguments that induction heads are the mechanism...'):
    The phase change is the first checkpoint where ICL score crosses the threshold.

    Paper reports this occurs between 2.5B and 5B tokens for large models,
    and corresponds to the *only* non-convex region of the training loss curve.
    """
    for snap in snapshots:
        if abs(snap.icl_score) >= icl_threshold:
            return snap.step
    return None


# ---------------------------------------------------------------------------
# Argument 2 — Smeared-key architecture intervention
# ---------------------------------------------------------------------------

def smeared_key(
    K_current: np.ndarray,   # (L, d_k) — normal key vectors
    K_prev: np.ndarray,      # (L, d_k) — key vectors shifted by 1 token
    alpha: float,            # trainable parameter per head
) -> np.ndarray:
    """
    'Smeared key' modification (Argument 2):
        K_smeared[t] = σ(α) * K_current[t] + (1 - σ(α)) * K_prev[t]

    This allows even 1-layer models to express induction head behavior because
    key vectors already contain information about the preceding token.
    Prediction: phase change (and ICL) should appear in 1-layer models with smearing.
    """
    sigma_alpha: float = 1.0 / (1.0 + math.exp(-alpha))   # sigmoid
    return sigma_alpha * K_current + (1.0 - sigma_alpha) * K_prev


# ---------------------------------------------------------------------------
# Argument 3 — Head ablation (knock-out test)
# ---------------------------------------------------------------------------

def ablate_head(
    model_output: np.ndarray,          # (L, d) — full model output
    head_contribution: np.ndarray,     # (L, d) — this head's contribution
) -> np.ndarray:
    """
    Argument 3: Direct ablation at test time.
    Remove one attention head's contribution by subtracting it.

    For small attention-only models, ablating induction heads nearly eliminates ICL,
    providing *causal* evidence that induction heads drive ICL (not just correlation).
    """
    return model_output - head_contribution  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Argument 4 — Fuzzy / generalized induction
# ---------------------------------------------------------------------------

def fuzzy_induction_matching(
    query_repr: np.ndarray,     # (d,) — representation of token A at position t
    past_reprs: np.ndarray,     # (L, d) — representations at earlier positions
    threshold: float = 0.7,
) -> list[int]:
    """
    Generalized induction head behavior (Argument 4):
    Instead of exact token match [A][B]...[A] → B, find positions j where
    past_reprs[j] is similar to query_repr (A* ≈ A in embedding space),
    then return the next token B* as a candidate completion.

    Examples from the 40-layer, 13B-param model:
    - Literal copying: A* = A exactly
    - Translation: A* = translation of A in another language
    - Pattern matching: A* = semantically similar token in an abstract pattern
    """
    similarities = past_reprs @ query_repr / (
        np.linalg.norm(past_reprs, axis=1) * np.linalg.norm(query_repr) + 1e-8
    )
    return [i for i, s in enumerate(similarities) if float(s) > threshold]


# ---------------------------------------------------------------------------
# Per-token loss analysis (Key Concepts section)
# ---------------------------------------------------------------------------

def per_token_loss_vector(
    model_log_likelihoods: np.ndarray,   # (n_tokens,) — log P(token_i | context)
) -> np.ndarray:
    """
    Per-token loss vector used for PCA trajectory analysis.
    Collecting these across training snapshots and applying PCA reveals that
    the phase change is the *primary* deviation in the training trajectory.
    """
    return -model_log_likelihoods   # loss = negative log-likelihood


# ---------------------------------------------------------------------------
# Examples / tests
# ---------------------------------------------------------------------------

def test_example_icl_score_sign() -> None:
    """Later tokens should have lower loss → ICL score is negative."""
    score = in_context_learning_score(loss_at_token_500=1.2, loss_at_token_50=1.6)
    assert score < 0, "ICL score should be negative (later tokens easier to predict)"


def test_example_prefix_matching_empty() -> None:
    """No prior occurrence → prefix matching score is 0."""
    seq = TokenSequence([1, 2, 3, 4])
    attn = np.array([0.1, 0.3, 0.4, 0.2])
    score = prefix_matching_score(attn, seq, current_pos=1)
    # Token at pos 0 is 1; looking for prior pos where token[j]==1: none before pos 0
    assert score == 0.0


def test_example_smeared_key_interpolation() -> None:
    """Sigmoid(0) = 0.5 → equal weighting."""
    K_cur = np.array([[1.0, 0.0]])
    K_prv = np.array([[0.0, 1.0]])
    result = smeared_key(K_cur, K_prv, alpha=0.0)
    assert abs(float(result[0, 0]) - 0.5) < 1e-6
    assert abs(float(result[0, 1]) - 0.5) < 1e-6


def test_example_previous_token_head_shift() -> None:
    """Previous-token head output at position t should reflect position t-1."""
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    shifted = previous_token_head(embeddings)
    # position 1 should carry embedding of position 0
    np.testing.assert_array_equal(shifted[1], embeddings[0])


def test_example_induction_head_output_shape() -> None:
    L, d = 10, 8
    rng = np.random.default_rng(42)
    Q = rng.standard_normal((L, d))
    K = rng.standard_normal((L, d))
    V = rng.standard_normal((L, d))
    out, weights = induction_head_attend(Q, K, V)
    assert out.shape == (L, d)
    assert weights.shape == (L, L)


def test_example_phase_change_detection() -> None:
    snaps = [
        TrainingSnapshot(step=1000, icl_score=-0.1, max_induction_score=0.1),
        TrainingSnapshot(step=2000, icl_score=-0.15, max_induction_score=0.15),
        TrainingSnapshot(step=3000, icl_score=-0.30, max_induction_score=0.65),  # phase change
        TrainingSnapshot(step=4000, icl_score=-0.40, max_induction_score=0.85),
    ]
    step = detect_phase_change(snaps, icl_threshold=0.25)
    assert step == 3000


# uncovered: PCA of per-token loss vectors across training — visualization method; no new algorithmic content
# uncovered: Model Analysis Table (50,000+ head ablations) — empirical survey; too large to model
# uncovered: Argument 6 continuity from small to large models — observational; no additional structure
# uncovered: mechanistic reverse-engineering of large models with MLPs — active open research; not reducible to code here
# uncovered: eigenvalue-based induction-head detection (from prior Anthropic paper) — referenced but not derived here
