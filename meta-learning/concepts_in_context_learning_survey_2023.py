"""
Dong et al. (2023) — "A Survey on In-context Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import numpy as np
from typing import NamedTuple


# ── ICL formal definition ─────────────────────────────────────────────────────

class Demonstration(NamedTuple):
    """A single (input, output) example in the ICL context (§2).

    Written in natural language according to a template s(x_i, y_i).
    """
    x: str    # input text
    y: str    # label or output text


class ICLContext(NamedTuple):
    """The full ICL prompt context C = {I, (x1,y1), ..., (xk,yk)} (§2).

    instruction: optional task instruction I
    demos:       k demonstration examples
    query:       the test input x for which we want a prediction
    """
    instruction: str
    demos:       list[Demonstration]
    query:       str


def format_icl_prompt(ctx: ICLContext) -> str:
    """Render an ICL context as a flat prompt string (§2, Fig. 1).

    Concatenates instruction + k demonstrations + query.
    The LM then produces the most likely completion (the predicted label).
    """
    parts: list[str] = []
    if ctx.instruction:
        parts.append(ctx.instruction)
    for d in ctx.demos:
        parts.append(f"Input: {d.x}  Output: {d.y}")
    parts.append(f"Input: {ctx.query}  Output:")
    return "\n".join(parts)


def test_format_icl_prompt_contains_all_parts() -> None:
    ctx = ICLContext(
        instruction="Classify the sentiment.",
        demos=[
            Demonstration("great movie", "positive"),
            Demonstration("terrible film", "negative"),
        ],
        query="decent watch",
    )
    result = format_icl_prompt(ctx)
    assert "Classify the sentiment." in result
    assert "great movie" in result
    assert "decent watch" in result
    assert result.endswith("Output:")


# ── Scoring functions ─────────────────────────────────────────────────────────

def direct_score(candidate_log_prob: float) -> float:
    """Direct scoring: P(y_j | C, x) via token probability of answer (§4.3).

    Simplest and most efficient. Constraint: answer tokens must appear at
    the end of the sequence (to be auto-regressively generated).
    """
    return candidate_log_prob                          # log P(y_j | C, x)


def ppl_score(sequence_log_prob: float, n_tokens: int) -> float:
    """Perplexity scoring: PPL of full sequence S_j = {C, s(x, y_j, I)} (§4.3).

    PPL = exp(-1/N * sum log P(token_i)). Lower PPL → more likely sequence.
    Pros: uses all token positions; no placement constraint.
    Cons: slower — must score the entire sequence including demonstration tokens.
    """
    if n_tokens == 0:
        return float("inf")
    avg_nll = -sequence_log_prob / n_tokens
    return math.exp(avg_nll)


def channel_score(input_given_label_log_prob: float) -> float:
    """Channel model scoring: P(x | C, y_j) — likelihood of input given label (§4.3).

    Min et al. (2022) 'channel models': reverse the conditional.
    Advantage: robust to imbalanced label distributions in training data.
    """
    return input_given_label_log_prob                  # log P(x | C, y_j)


def test_ppl_score_lower_is_better() -> None:
    """Lower perplexity means the sequence is more probable."""
    good_log_prob  = -2.0
    poor_log_prob  = -8.0
    n = 4
    assert ppl_score(good_log_prob, n) < ppl_score(poor_log_prob, n)


def test_ppl_score_perfect_prediction() -> None:
    """Log prob = 0 means every token has probability 1 → PPL = 1."""
    assert abs(ppl_score(0.0, 10) - 1.0) < 1e-9


# ── Demonstration selection: unsupervised kNN ─────────────────────────────────

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two embedding vectors.

    Used by KATE (Liu et al. 2022): select k nearest neighbors of the query
    as demonstration examples (§4.1.1).
    """
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b)) / (norm_a * norm_b)


def knn_select_demos(
    query_embedding: np.ndarray,
    candidate_embeddings: list[np.ndarray],
    candidates: list[Demonstration],
    k: int,
) -> list[Demonstration]:
    """Select top-k most similar demonstrations to the query (§4.1.1, KATE).

    Distance metric: cosine similarity over sentence embeddings.
    Closest examples to the query tend to yield better ICL performance
    than random selection (Liu et al. 2022).
    """
    if k > len(candidates):
        raise ValueError("k cannot exceed number of candidates")
    scored = [
        (cosine_similarity(query_embedding, emb), demo)
        for emb, demo in zip(candidate_embeddings, candidates)
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [demo for _, demo in scored[:k]]


def test_knn_selects_most_similar() -> None:
    """The most similar demonstration should be selected first."""
    query = np.array([1.0, 0.0])
    embeddings = [
        np.array([0.9, 0.1]),   # very similar
        np.array([0.0, 1.0]),   # orthogonal
        np.array([-1.0, 0.0]),  # opposite
    ]
    demos = [
        Demonstration("similar", "A"),
        Demonstration("orthogonal", "B"),
        Demonstration("opposite", "C"),
    ]
    selected = knn_select_demos(query, embeddings, demos, k=1)
    assert selected[0].x == "similar"


# ── Demonstration ordering: entropy-based ────────────────────────────────────

def local_entropy_score(
    demo: Demonstration,
    label_distribution: dict[str, float],
) -> float:
    """Score a demonstration's ordering position via label entropy (§4.1.3).

    Lu et al. (2022): demonstrations with higher entropy near the query
    correlate with better ICL performance. The intuition: placing diverse
    examples close to the query helps the model generalize.
    """
    prob = label_distribution.get(demo.y, 1e-10)
    return -prob * math.log2(prob)                     # contribution to entropy


def test_rare_label_has_higher_entropy_contribution() -> None:
    """A rare label contributes more entropy than a common one."""
    dist = {"positive": 0.8, "negative": 0.2}
    common = Demonstration("great", "positive")
    rare   = Demonstration("meh",   "negative")
    assert local_entropy_score(rare, dist) > local_entropy_score(common, dist)


# ── ICL learning mechanisms: Bayesian and gradient views ─────────────────────

def bayesian_icl_interpretation(
    prior_log_probs: dict[str, float],
    likelihood_log_probs: dict[str, float],
) -> dict[str, float]:
    """ICL as implicit Bayesian inference over latent task concepts (§5.2.2).

    Xie et al. (2022): ICL identifies a shared latent concept among examples.
    Posterior ∝ prior × likelihood. Here we compute log posterior and normalise.

    This is an interpretive model, not a training algorithm.
    """
    candidates = list(prior_log_probs.keys())
    log_posterior = {
        c: prior_log_probs[c] + likelihood_log_probs.get(c, -1e9)
        for c in candidates
    }
    # Log-sum-exp normalisation
    max_lp = max(log_posterior.values())
    log_sum = max_lp + math.log(
        sum(math.exp(lp - max_lp) for lp in log_posterior.values())
    )
    return {c: log_posterior[c] - log_sum for c in candidates}


def test_bayesian_posterior_sums_to_one() -> None:
    """Normalised log posterior should sum to 1 in probability space."""
    prior = {"task_A": -0.5, "task_B": -1.0, "task_C": -2.0}
    likelihood = {"task_A": -0.3, "task_B": -0.8, "task_C": -3.0}
    log_post = bayesian_icl_interpretation(prior, likelihood)
    total = sum(math.exp(lp) for lp in log_post.values())
    assert abs(total - 1.0) < 1e-9


def gradient_descent_analogy(
    attention_weights: np.ndarray,
    key_value_pairs: list[tuple[np.ndarray, np.ndarray]],
    query: np.ndarray,
) -> np.ndarray:
    """Attention as implicit gradient descent (§5.2.2, Dai et al. 2023).

    Dai et al. (2023) showed a dual form between Transformer attention and
    gradient descent: GPT-based ICL behaves similarly to explicit fine-tuning
    from multiple perspectives. This is a simplified linear illustration.

    W_QK acts as a 'meta-gradient'; attention weights modulate value aggregation.
    """
    # Weighted sum of values — analogous to parameter update step
    output = np.zeros_like(query)
    for w, (k, v) in zip(attention_weights, key_value_pairs):
        output = output + w * v
    return output


def test_gradient_analogy_weights_sum_one() -> None:
    """Attention weights should be normalised (come from softmax)."""
    weights = np.array([0.5, 0.3, 0.2])
    assert abs(float(np.sum(weights)) - 1.0) < 1e-9
    kv = [(np.zeros(4), np.ones(4)) for _ in range(3)]
    result = gradient_descent_analogy(weights, kv, np.zeros(4))
    assert result.shape == (4,)


# ── Influencing factors: input-label mapping matters ─────────────────────────

def simulate_label_mapping_effect(
    correct_pairs: list[tuple[str, str]],
    flipped_pairs: list[tuple[str, str]],
    model_accuracy_correct: float,
    model_accuracy_flipped: float,
) -> dict[str, float]:
    """Quantify impact of correct vs flipped label mapping (§5.1.2).

    Min et al. (2022c): input-label mapping matters to ICL performance.
    Later work (Yoo et al. 2022, Pan et al. 2023) confirmed accurate mapping
    significantly influences performance even when Wei et al. disputed it.
    """
    return {
        "correct_mapping_accuracy": model_accuracy_correct,
        "flipped_mapping_accuracy": model_accuracy_flipped,
        "delta": model_accuracy_correct - model_accuracy_flipped,
    }


def test_correct_mapping_better() -> None:
    """Correct label mapping should produce higher accuracy than flipped."""
    result = simulate_label_mapping_effect(
        [("great", "positive"), ("awful", "negative")],
        [("great", "negative"), ("awful", "positive")],
        model_accuracy_correct=0.82,
        model_accuracy_flipped=0.61,
    )
    assert result["delta"] > 0.0, "correct mapping should outperform flipped"


# ── Model warmup: bridging pretraining and ICL ────────────────────────────────

class WarmupStrategy(NamedTuple):
    """A continual training strategy applied between pretraining and ICL (§3.2).

    Warmup is optional but can significantly boost ICL capability.
    """
    name:        str
    description: str
    uses_labels: bool    # whether real or symbolic labels are used


WARMUP_STRATEGIES: list[WarmupStrategy] = [
    WarmupStrategy(
        "MetaICL",
        "Finetune on many tasks with k-shot demonstrations",
        uses_labels=True,
    ),
    WarmupStrategy(
        "Symbol Tuning",
        "Replace natural language labels with arbitrary symbols (foo/bar) to force "
        "learning from context rather than label semantics",
        uses_labels=False,                             # Wei et al. 2023
    ),
    WarmupStrategy(
        "Self-Supervised Alignment",
        "Align raw text with ICL formats via self-supervised pretraining objective",
        uses_labels=False,                             # Chen et al. 2022
    ),
    WarmupStrategy(
        "Instruction Tuning (FLAN)",
        "Finetune on 60+ tasks with natural language instruction templates",
        uses_labels=True,                              # Wei et al. 2022a
    ),
]


def test_symbol_tuning_uses_no_natural_labels() -> None:
    """Symbol tuning replaces labels with arbitrary symbols (§3.2)."""
    st = next(w for w in WARMUP_STRATEGIES if w.name == "Symbol Tuning")
    assert not st.uses_labels


def test_flan_uses_natural_language_labels() -> None:
    """FLAN uses natural language instruction templates with real labels (§3.2)."""
    flan = next(w for w in WARMUP_STRATEGIES if "FLAN" in w.name)
    assert flan.uses_labels


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: cross-task ICL vs task-specific ICL distinction (§2) — formalism
#            noted in definition; same mechanism, different k composition
# uncovered: structured prompting with rescaled attention (Hao et al. 2022b, §4.1.2)
#            — architectural extension requiring transformer internals
# uncovered: application scenarios: data engineering, knowledge updating (§6) —
#            downstream uses; no new ICL mechanism
# uncovered: multi-modal ICL (vision, speech, §6 and Appendix D) — beyond text scope
# uncovered: induction heads as functional module for ICL (§5.2.1, Olsson 2022) —
#            mechanistic interpretability; requires full transformer attention analysis
