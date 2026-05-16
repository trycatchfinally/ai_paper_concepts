"""
Elhage et al. (2021) — "A Mathematical Framework for Transformer Circuits"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, cast
import numpy as np


# ── Model Simplifications (§Model Simplifications) ────────────────────────────

@dataclass
class AttentionOnlyTransformerSpec:
    """The "toy transformer" studied in the paper — attention layers only, no MLP.

    Paper motivation: attention heads present new interpretability challenges;
    isolating them gives an especially clean analysis.  MLP layers are explicitly
    acknowledged as a "major weakness" not yet resolved.
    """
    n_layers:    int    # paper: attention-only; typically 0, 1, or 2 in experiments
    n_heads:     int    # H — number of heads per layer
    d_model:     int    # dimension of the residual stream
    d_head:      int    # per-head dimension (d_model // n_heads typical)
    n_vocab:     int    # vocabulary size (≈50,000 in experiments)
    has_bias:    bool = False    # paper ignores biases for clarity
    has_ln:      bool = False    # paper ignores layer norm for simplicity


# ── Residual Stream as Communication Channel (§Residual Comms) ────────────────

@dataclass
class ResidualStream:
    """The deeply linear vector space through which all components communicate.

    Paper: "The residual stream is simply the sum of the output of all previous layers
    and the original embedding."  All components read and write via linear projections.

    Key property: no privileged basis — could rotate without changing behaviour.
    """
    d_model: int    # dimensionality; "bandwidth" available to all layers
    # Conceptual subspaces (not explicit dimensions in practice):
    token_subspace:    str = "token embedding directions"
    unembedding_subspace: str = "logit-relevant directions"
    free_subspace:     str = "dimensions available for inter-layer communication"


# ── Virtual Weights (§Virtual Weights) ────────────────────────────────────────

def virtual_weight(w_out_layer1: np.ndarray, w_in_layer2: np.ndarray) -> np.ndarray:
    """W_I^2 · W_O^1 — the product connecting two non-adjacent layers via residual stream.

    Paper: "one can think of implicit 'virtual weights' directly connecting any pair
    of layers by multiplying out their interactions through the residual stream."
    """
    return cast(np.ndarray, w_in_layer2 @ w_out_layer1)   # shape: (d_out2, d_in1)


# ── Attention Head as Information Movement (§Attention Heads as Information Movement) ──

@dataclass
class AttentionHeadWeights:
    """The four weight matrices of a single attention head.

    Paper reformulation: W_OV = W_O W_V and W_QK = W_Q^T W_K are the *true*
    degrees of freedom.  W_Q, W_K, W_V are intermediate; can be reparametrised
    without changing behaviour.
    """
    W_Q: np.ndarray    # (d_model, d_head)
    W_K: np.ndarray    # (d_model, d_head)
    W_V: np.ndarray    # (d_head, d_model)  — maps residual stream to per-head output space
    W_O: np.ndarray    # (d_model, d_head)  — maps per-head result back to residual stream

    @property
    def W_OV(self) -> np.ndarray:
        """Output-Value circuit: governs *what* information is read and written.

        Paper §Observations: W_OV = W_O W_V.
        """
        return cast(np.ndarray, self.W_O @ self.W_V)      # (d_model, d_head) @ (d_head, d_model) → (d_model, d_model)

    @property
    def W_QK(self) -> np.ndarray:
        """Query-Key circuit: governs *which* token is attended to.

        Paper §Observations: W_QK = W_Q W_K^T — a (d_model, d_model) bilinear form
        on residual-stream vectors; attention score = x_dest^T W_QK x_src.
        """
        return cast(np.ndarray, self.W_Q @ self.W_K.T)    # (d_model, d_head) @ (d_head, d_model) → (d_model, d_model)


def attention_head_output(
    x: np.ndarray,             # (n_ctx, d_model) — residual stream
    head: AttentionHeadWeights,
    mask: np.ndarray | None = None,   # (n_ctx, n_ctx) causal mask
) -> np.ndarray:
    """h(x) = (A ⊗ W_OV) · x  — paper's tensor-product formulation (§Attention as Information Movement).

    A mixes across token positions; W_OV acts on each token's vector independently.
    The softmax is the only non-linear part; fixing A makes the head fully linear.
    """
    # attention scores: x^T W_Q^T W_K x  (paper §Observations)
    scores = x @ head.W_QK @ x.T        # (n_ctx, n_ctx)
    if mask is not None:
        scores = scores + mask
    A = _softmax(scores, axis=-1)       # (n_ctx, n_ctx) — attention pattern
    # output: A mixes tokens, W_OV transforms each
    return cast(np.ndarray, A @ x @ head.W_OV.T)          # (n_ctx, d_model)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return cast(np.ndarray, e / e.sum(axis=axis, keepdims=True))


# ── QK and OV Circuits (§Splitting Attention Head Terms) ─────────────────────

@dataclass
class QKCircuit:
    """W_E^T W_QK^h W_E — determines attention score for every (query, key) token pair.

    Paper: "each entry describes how much a given query token 'wants' to attend
    to a given key token."  Shape: (n_vocab, n_vocab).
    """
    W_E:   np.ndarray   # (d_model, n_vocab) — token embedding
    W_QK:  np.ndarray   # (d_model, d_model) — combined query-key matrix

    def matrix(self) -> np.ndarray:
        """Expanded QK circuit.  Entry [q, k] = attention score for query q, key k.

        W_E^T W_QK W_E: (n_vocab, d_model) @ (d_model, d_model) @ (d_model, n_vocab) = (n_vocab, n_vocab)
        """
        return cast(np.ndarray, self.W_E.T @ self.W_QK @ self.W_E)   # (n_vocab, n_vocab)


@dataclass
class OVCircuit:
    """W_U W_OV^h W_E — describes how attending to a token changes the logits.

    Paper: "if attended to, [a token] will affect the output logits" in this way.
    Shape: (n_vocab, n_vocab).
    """
    W_E:   np.ndarray   # (d_model, n_vocab) — token embedding
    W_OV:  np.ndarray   # (d_model, d_model) — output-value matrix
    W_U:   np.ndarray   # (n_vocab, d_model) — unembedding

    def matrix(self) -> np.ndarray:
        """Expanded OV circuit.  Entry [src, out] = logit change on 'out' when 'src' attended.

        W_U W_OV W_E: (n_vocab, d_model) @ (d_model, d_model) @ (d_model, n_vocab) = (n_vocab, n_vocab)
        """
        return cast(np.ndarray, self.W_U @ self.W_OV @ self.W_E)   # (n_vocab, n_vocab)


# ── Zero-Layer Transformer (§Zero-Layer Transformers) ─────────────────────────

@dataclass
class ZeroLayerTransformer:
    """T = W_U W_E — a pure bigram model.

    Paper: "Because the model cannot move information from other tokens, we are simply
    predicting the next token from the present token."  Optimal behaviour is to
    approximate bigram log-likelihoods.
    """
    W_E: np.ndarray   # (d_model, n_vocab)  — embedding matrix
    W_U: np.ndarray   # (n_vocab, d_model)  — unembedding matrix

    def logit_matrix(self) -> np.ndarray:
        """The full (n_vocab, n_vocab) bigram logit table read directly from weights.

        (n_vocab, d_model) @ (d_model, n_vocab) = (n_vocab, n_vocab)
        """
        return cast(np.ndarray, self.W_U @ self.W_E)   # paper: T = W_U W_E


# ── Skip-Trigrams (§Interpretation as Skip-Trigrams) ──────────────────────────

@dataclass
class SkipTrigram:
    """A sequence pattern of the form [source] … [destination][out] (§Skip-Trigrams).

    One-layer attention-only models implement an ensemble of bigram +
    skip-trigram prediction tables (paper §One-Layer Attention-Only Transformers).

    Example: "lambda … $ → \\lambda"  (LaTeX token prediction)
    """
    source:      str   # paper: the token attended back to
    destination: str   # paper: the present token issuing the query
    out:         str   # paper: the token whose probability is boosted


# ── Three Kinds of Composition (§Three Kinds of Composition) ──────────────────

class CompositionType(Enum):
    """How second-layer heads can compose with first-layer heads (§Two-Layer Transformers).

    Q- and K-Composition affect the *attention pattern* (which token is attended to).
    V-Composition affects *what information* is moved — creates "virtual attention heads."
    """
    Q_COMPOSITION = auto()   # W_Q of head2 reads subspace written by head1
    K_COMPOSITION = auto()   # W_K of head2 reads subspace written by head1
    V_COMPOSITION = auto()   # W_V of head2 reads subspace written by head1


def composition_score(
    W_OV_h1: np.ndarray,   # first layer head's OV matrix
    W_proj_h2: np.ndarray, # second layer's Q, K, or V projection matrix
) -> float:
    """Frobenius-norm ratio measuring how much head2 reads from head1.

    Paper §Analyzing a Two-Layer Model:
        ||W_{proj}^{h2} W_{OV}^{h1}||_F / (||W_{proj}^{h2}||_F · ||W_{OV}^{h1}||_F)
    """
    product = W_proj_h2 @ W_OV_h1
    num     = float(np.linalg.norm(product, "fro"))
    denom   = float(np.linalg.norm(W_proj_h2, "fro") * np.linalg.norm(W_OV_h1, "fro"))
    return num / max(denom, 1e-12)


# ── Induction Heads (§Induction Heads) ────────────────────────────────────────

@dataclass
class InductionHeadBehavior:
    """The in-context learning mechanism found in two-layer attention-only models (§Induction Heads).

    Induction heads implement "sequence continuation":
        [A][B] … [A] → [B]

    Mechanism (K-composition):
      1. Layer 0 head: attends to previous token (prev-token head)
      2. Layer 1 head: K-composed with layer 0, attends back to [A] when current is [A],
         then copies [B] via its OV circuit.

    Paper: "a much more powerful mechanism for achieving in-context learning" than
    simple copying heads in one-layer models.
    """
    prev_token_head_layer: int = 0   # the layer-0 head that writes "previous token" info
    induction_head_layer:  int = 1   # the layer-1 K-composed head
    composition_type: CompositionType = CompositionType.K_COMPOSITION


# ── Copying Behavior Detection (§Detecting Copying Behavior) ──────────────────

def ov_eigenvalue_copying_score(W_OV_expanded: np.ndarray) -> float:
    """Summarise copying behaviour of an OV circuit via positive eigenvalue fraction.

    Paper §Summarizing OV/QK Matrices: positive eigenvalues in W_U W_OV^h W_E
    are evidence that attending to a token increases the probability of that same token.
    Paper finds ~10 of 12 heads are significantly copying in one-layer models.
    """
    eigenvalues = np.linalg.eigvals(W_OV_expanded)
    positive    = np.sum(eigenvalues.real > 0)
    return float(positive) / len(eigenvalues)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_W_OV_and_W_QK_construction() -> None:
    # illustrates that W_OV and W_QK are the fundamental matrices (not W_Q/W_K/W_V/W_O)
    # W_V: (d_head, d_model), W_O: (d_model, d_head) → W_OV = W_O @ W_V: (d_model, d_model)
    # W_Q: (d_model, d_head), W_K: (d_model, d_head) → W_QK = W_Q^T @ W_K: (d_model, d_model)
    rng    = np.random.default_rng(0)
    d_m, d_h = 8, 4
    head = AttentionHeadWeights(
        W_Q=rng.normal(size=(d_m, d_h)),
        W_K=rng.normal(size=(d_m, d_h)),
        W_V=rng.normal(size=(d_h, d_m)),   # (d_head, d_model)
        W_O=rng.normal(size=(d_m, d_h)),   # (d_model, d_head)
    )
    assert head.W_OV.shape == (d_m, d_m)
    assert head.W_QK.shape == (d_m, d_m)


def test_example_zero_layer_bigram() -> None:
    # zero-layer transformer directly exposes bigram statistics in W_U W_E
    # W_E: (d_model, n_vocab), W_U: (n_vocab, d_model) → T = W_U @ W_E: (n_vocab, n_vocab)
    rng  = np.random.default_rng(1)
    n_vocab, d_m = 50, 8
    W_E  = rng.normal(size=(d_m, n_vocab))   # (d_model, n_vocab)
    W_U  = rng.normal(size=(n_vocab, d_m))   # (n_vocab, d_model)
    model = ZeroLayerTransformer(W_E=W_E, W_U=W_U)
    T     = model.logit_matrix()
    assert T.shape == (n_vocab, n_vocab)   # paper: T approximates bigram log-likelihoods


def test_example_qk_ov_circuits_shape() -> None:
    # expanded QK and OV circuits are (n_vocab, n_vocab)
    rng    = np.random.default_rng(2)
    n_vocab, d_m, d_h = 20, 8, 4
    W_E  = rng.normal(size=(d_m, n_vocab))   # (d_model, n_vocab)
    W_U  = rng.normal(size=(n_vocab, d_m))   # (n_vocab, d_model)
    head = AttentionHeadWeights(
        W_Q=rng.normal(size=(d_m, d_h)),
        W_K=rng.normal(size=(d_m, d_h)),
        W_V=rng.normal(size=(d_h, d_m)),   # (d_head, d_model)
        W_O=rng.normal(size=(d_m, d_h)),   # (d_model, d_head)
    )
    qk = QKCircuit(W_E=W_E, W_QK=head.W_QK).matrix()
    ov = OVCircuit(W_E=W_E, W_OV=head.W_OV, W_U=W_U).matrix()
    assert qk.shape == (n_vocab, n_vocab)
    assert ov.shape == (n_vocab, n_vocab)


def test_example_composition_score() -> None:
    # composition_score is in [0, 1]; random matrices have low score
    rng  = np.random.default_rng(3)
    d    = 8
    W_OV = rng.normal(size=(d, d))
    W_QK = rng.normal(size=(d, d))
    score = composition_score(W_OV, W_QK)
    assert 0.0 <= score <= 1.0 + 1e-9


def test_example_induction_head() -> None:
    # induction heads use K-composition between layer 0 and layer 1
    ih = InductionHeadBehavior(
        prev_token_head_layer=0,
        induction_head_layer=1,
        composition_type=CompositionType.K_COMPOSITION,
    )
    assert ih.composition_type == CompositionType.K_COMPOSITION


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: tensor product notation formalism — mathematical; code version shown inline without full tensor algebra
# uncovered: path expansion of two-layer QK circuit — 6-dimensional tensor; handwaved in composition_score
# uncovered: virtual attention heads (V-composition) — discussed but minor role in small models
# uncovered: layer normalization folding — implementation detail; not core to framework
# uncovered: positional embedding interaction with QK — separate mechanism; mention only
# uncovered: MLP layers — explicitly out of scope in paper ("major weakness")
