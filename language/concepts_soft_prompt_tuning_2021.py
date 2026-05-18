"""
Lester, Al-Rfou, Constant (2021) — "The Power of Scale for Parameter-Efficient Prompt Tuning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np


# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------

@dataclass
class FrozenLanguageModel:
    """Represents a frozen pre-trained encoder-decoder (e.g., T5).

    In prompt tuning, all of theta is frozen; only the prompt parameters are
    updated during training.  (§2)
    """
    model_dim: int      # e ‒ embedding dimension (e.g., 512 for T5-Small)
    num_params: int     # |theta| ‒ total model parameter count
    __test__: ClassVar[bool] = False


@dataclass
class SoftPrompt:
    """Learnable soft prompt P_e ∈ R^{p × e}.  (§2)

    Unlike a hard (discrete) prompt drawn from the frozen vocabulary,
    soft-prompt tokens are free real-valued vectors updated via backprop.
    Only these parameters receive gradient updates; the model weights do not.
    """
    prompt_length: int   # p ‒ number of soft tokens
    model_dim: int       # e ‒ must match FrozenLanguageModel.model_dim

    # P_e: shape (p, e)
    embeddings: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        # Random uniform init (one of the ablated strategies; §3.2)
        self.embeddings = np.random.uniform(
            -0.5, 0.5, size=(self.prompt_length, self.model_dim)
        ).astype(np.float32)

    @property
    def num_trainable_params(self) -> int:
        # p × e   (Table 4 in paper)
        return self.prompt_length * self.model_dim


def init_from_class_labels(
    prompt: SoftPrompt,
    class_label_embeddings: np.ndarray,  # shape (num_classes, e)
) -> None:
    """Initialize prompt tokens from output class embeddings.  (§3.2)

    The paper's best-performing initialization strategy: embed each class
    label string and use those vectors to seed the prompt.  For multi-token
    class labels the token embeddings are averaged.  Remaining prompt slots
    fall back to sampled-vocabulary init.
    """
    num_classes = class_label_embeddings.shape[0]
    fill = min(num_classes, prompt.prompt_length)
    prompt.embeddings[:fill] = class_label_embeddings[:fill]
    # remaining tokens already carry random-uniform values


# ---------------------------------------------------------------------------
# Prompt tuning forward pass
# ---------------------------------------------------------------------------

def prepend_prompt(
    prompt: SoftPrompt,
    token_embeddings: np.ndarray,  # X_e: shape (n, e), input tokens
) -> np.ndarray:
    """Concatenate [P_e ; X_e] ∈ R^{(p+n) × e}.  (§2)

    This combined matrix is fed to the frozen encoder-decoder as normal.
    The prompt occupies the first p positions; the task input occupies the
    remaining n positions.
    """
    return np.concatenate([prompt.embeddings, token_embeddings], axis=0)


# ---------------------------------------------------------------------------
# Parameter efficiency
# ---------------------------------------------------------------------------

def prompt_param_fraction(prompt: SoftPrompt, model: FrozenLanguageModel) -> float:
    """Fraction of total parameters that are task-specific.  (Figure 4)

    Prompt tuning reaches < 0.01 % for models above 1 B parameters, making
    it the most parameter-efficient adaptation method surveyed.
    """
    return float(prompt.num_trainable_params) / float(model.num_params + prompt.num_trainable_params)


# ---------------------------------------------------------------------------
# Prompt ensembling
# ---------------------------------------------------------------------------

def majority_vote(predictions: list[int]) -> int:
    """Combine N prompt predictions via majority vote.  (§6)

    Train N soft prompts independently (same frozen model, same task).
    At inference, run all N prompts in a single batched forward pass and
    aggregate with majority vote.  Table 3 shows ensembles beat both the
    per-prompt average and the single best prompt on SuperGLUE.
    """
    counts: dict[int, int] = {}
    for p in predictions:
        counts[p] = counts.get(p, 0) + 1
    return max(counts, key=lambda k: counts[k])


# ---------------------------------------------------------------------------
# LM adaptation (§2.2)
# ---------------------------------------------------------------------------

def lm_adaptation_needed(pretraining_objective: str) -> bool:
    """Return True if the frozen model needs continued LM pretraining.

    T5 is pretrained on span-corruption: the decoder always expects a leading
    sentinel token.  This makes it hard to steer with prompts alone.
    Continued training on the standard LM objective (predict natural text
    continuation) for ~100 K steps ('LM adaptation') fixes this.  (§2.2, §3)

    The XXL model is robust even without adaptation; smaller sizes are not.
    """
    return pretraining_objective == "span_corruption"


# ---------------------------------------------------------------------------
# Nearest-neighbor interpretability probe (§7)
# ---------------------------------------------------------------------------

def nearest_vocab_token(
    prompt_token_vector: np.ndarray,    # shape (e,)
    vocab_embeddings: np.ndarray,       # shape (V, e) — frozen vocabulary table
    top_k: int = 5,
) -> list[int]:
    """Find the k vocabulary tokens closest (cosine distance) to a soft-prompt token.

    The paper observes that learned prompt tokens cluster semantically — e.g.,
    {Technology, technology, Technologies, technological, technologies} — even
    though the prompt was never restricted to the vocabulary space.
    """
    norms_vocab = np.linalg.norm(vocab_embeddings, axis=1, keepdims=True) + 1e-9  # (V, 1)
    norm_query  = float(np.linalg.norm(prompt_token_vector)) + 1e-9
    cosine_sims = (vocab_embeddings @ prompt_token_vector) / (norms_vocab[:, 0] * norm_query)
    return list(np.argsort(-cosine_sims)[:top_k])


# ---------------------------------------------------------------------------
# Examples / tests
# ---------------------------------------------------------------------------

def test_example_parameter_counts() -> None:
    """Reproduce the extreme parameter efficiency reported in Table 4."""
    # T5-XXL: 11 B params, embedding dim 4096
    model = FrozenLanguageModel(model_dim=4096, num_params=11_000_000_000)
    prompt = SoftPrompt(prompt_length=100, model_dim=4096)
    assert prompt.num_trainable_params == 409_600          # matches Table 4
    frac = prompt_param_fraction(prompt, model)
    assert frac < 0.0001, f"Expected < 0.01 %, got {frac:.6%}"


def test_example_prepend_shape() -> None:
    """Concatenated [P_e ; X_e] has the right shape."""
    e, p, n = 512, 20, 128
    prompt = SoftPrompt(prompt_length=p, model_dim=e)
    rng = np.random.default_rng(0)
    x_e: np.ndarray = rng.standard_normal((n, e)).astype(np.float32)
    combined = prepend_prompt(prompt, x_e)
    assert combined.shape == (p + n, e)


def test_example_majority_vote() -> None:
    """Ensemble of 5 prompts; class 1 wins."""
    preds = [1, 1, 0, 1, 0]
    assert majority_vote(preds) == 1


def test_example_nearest_vocab() -> None:
    """Nearest-neighbor probe returns top-k indices."""
    rng = np.random.default_rng(42)
    vocab: np.ndarray = rng.standard_normal((1000, 512)).astype(np.float32)
    token: np.ndarray = vocab[7] + rng.standard_normal(512).astype(np.float32) * 0.01
    neighbors = nearest_vocab_token(token, vocab, top_k=5)
    assert len(neighbors) == 5
    assert 7 in neighbors   # noisy copy of token 7 should rank it first or near-first


# uncovered: SuperGLUE benchmark evaluation — multi-task dataset loop; not central to method
# uncovered: Adafactor optimizer — standard training infrastructure, not novel
# uncovered: LM adaptation training loop — 100 K-step continued pretraining; infrastructure only
# uncovered: domain-shift experiments (Table 1, Table 2) — evaluation protocol, no new architecture
# uncovered: prefix tuning comparison — external method described but not implemented here
