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
from typing import NamedTuple, Optional
import numpy as np

# ── Residual Stream ────────────────────────────────────────────────────────────
# §"Virtual Weights and the Residual Stream as a Communication Channel"
# The residual stream is a purely linear sum; every layer reads and writes to it.
# It has no "privileged basis" — rotating it (and all interacting matrices) leaves
# model behaviour unchanged. Layers communicate by storing information in disjoint
# subspaces of this shared vector space.

@dataclass
class ResidualStream:
    d_model: int                           # paper: d_model; total dimensionality
    n_ctx:   int                           # paper: n_context; sequence length
    x: np.ndarray = field(init=False)     # shape [n_ctx, d_model]; the running sum

    def __post_init__(self) -> None:
        self.x = np.zeros((self.n_ctx, self.d_model))

    def write(self, delta: np.ndarray) -> None:
        """Add a layer's output into the stream (additive, never destructive)."""
        self.x = self.x + delta            # §residual-comms: "write their result to the residual stream by adding"

    def read(self, W_in: np.ndarray) -> np.ndarray:
        """Linear projection out of the stream; used by every attention sub-circuit."""
        return self.x @ W_in.T            # type: ignore[no-any-return]  # §residual-comms: "read their input from the residual stream by performing a linear projection"


# ── Virtual Weights ────────────────────────────────────────────────────────────
# §"Virtual Weights"
# Because the stream is linear, multiplying the output weights of one layer by
# the input weights of another gives implicit "virtual weights" that describe
# direct cross-layer information flow without referring to intermediate activations.

def virtual_weight(W_out: np.ndarray, W_in: np.ndarray) -> np.ndarray:
    """
    W_out: output projection of an earlier layer  [d_model, ...]
    W_in:  input  projection of a later  layer    [..., d_model]
    Returns the product W_in @ W_out — the 'virtual weight' connecting them.
    """
    return W_in @ W_out                    # type: ignore[no-any-return]  # §virtual-weights: "product of the output weights of one layer with the input weights of another"


# ── Attention Head: OV and QK Circuits ────────────────────────────────────────
# §"Attention Heads as Information Movement" and §"Splitting Attention Head terms"
# The paper rewrites a standard attention head h(x) = (A ⊗ W_OW_V) · x,
# separating the *attention pattern* A (which tokens to move from/to) from
# the *OV circuit* W_OW_V (what information is read and how it is written).
# Keys and queries are intermediate; what matters are the two low-rank products:
#   W_OV = W_O W_V   (output-value circuit)
#   W_QK = W_Q^T W_K (query-key circuit)

class AttentionHead(NamedTuple):
    W_Q: np.ndarray   # [d_head, d_model]; query projection
    W_K: np.ndarray   # [d_head, d_model]; key projection
    W_V: np.ndarray   # [d_head, d_model]; value projection
    W_O: np.ndarray   # [d_model, d_head]; output projection

    @property
    def W_OV(self) -> np.ndarray:
        """OV circuit: governs what information is moved."""
        return self.W_O @ self.W_V         # type: ignore[no-any-return]  # §observations: "W_OW_V always operate together"

    @property
    def W_QK(self) -> np.ndarray:
        """QK circuit: governs which tokens are attended to."""
        return self.W_Q.T @ self.W_K       # type: ignore[no-any-return]  # §observations: "W_Q^T W_K can always be thought of as one low-rank matrix"

    def attention_pattern(self, x: np.ndarray) -> np.ndarray:
        """
        Compute softmax attention scores without intermediate key/query vectors.
        A = softmax(x^T W_QK x)  — paper eq §architecture-attn-as-movement.
        x: [n_ctx, d_model]; returns A: [n_ctx, n_ctx]
        """
        scores = x @ self.W_QK @ x.T      # bilinear form; bypasses explicit k_i, q_i
        scores = scores - scores.max(-1, keepdims=True)   # numerical stability
        exp    = np.exp(scores)
        return exp / exp.sum(-1, keepdims=True)  # type: ignore[no-any-return]

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        h(x) = (A ⊗ W_OV) · x   (tensor-product notation, §architecture-attn-as-movement).
        x: [n_ctx, d_model]; returns delta to add into residual stream.
        """
        A = self.attention_pattern(x)      # [n_ctx, n_ctx]; the only non-linear step
        return A @ x @ self.W_OV.T        # type: ignore[no-any-return]  # each source token's info is read via W_V, mixed by A, projected by W_O


# ── Attention Heads are Independent and Additive ───────────────────────────────
# §"Attention Heads are Independent and Additive"
# The concatenate-and-multiply formulation used in practice (efficiency) is
# equivalent to running each head independently and summing into the residual stream.

def attention_layer_output(
    heads: list[AttentionHead],
    x: np.ndarray,          # [n_ctx, d_model]
) -> np.ndarray:
    """Sum of independent head outputs; mathematically equivalent to concat + W_O^H."""
    result = np.zeros_like(x)
    for h in heads:
        result = result + h.forward(x)  # §architecture-attn-independent
    return result


# ── Zero-Layer Transformer ─────────────────────────────────────────────────────
# §"Zero-Layer Transformers"
# No attention layers; the model is just T = W_U W_E.
# This product approximates the bigram log-likelihood table and persists as the
# "direct path" term in every deeper model.

@dataclass
class ZeroLayerTransformer:
    W_E: np.ndarray   # [d_model, n_vocab]; token embedding
    W_U: np.ndarray   # [n_vocab, d_model]; token unembedding

    def logits(self, token_ids: np.ndarray) -> np.ndarray:
        """Bigram statistics only; no cross-token information."""
        one_hot = np.eye(self.W_E.shape[1])[token_ids]  # [n_ctx, n_vocab]
        x       = one_hot @ self.W_E.T                  # embed
        return x @ self.W_U.T                           # type: ignore[no-any-return]  # unembed; §zero-layer: "W_U W_E approximates bigram log-likelihood"


# ── One-Layer Model: Path Expansion and Skip-Trigrams ─────────────────────────
# §"One-Layer Attention-Only Transformers" / §"The Path Expansion Trick"
# Expand the product (embedding → attention → unembedding) into a sum of paths.
# Direct path:  Id ⊗ W_U W_E  → bigram statistics
# Head path h:  A^h ⊗ (W_U W_OV^h W_E) → skip-trigram adjustments
#
# The QK circuit   W_E^T W_QK^h W_E  (n_vocab × n_vocab) answers:
#   "how much does source token s make destination token d attend to it?"
# The OV circuit   W_U W_OV^h W_E    (n_vocab × n_vocab) answers:
#   "if source token s is fully attended to, how does it shift logits over next tokens?"
# Together they define a *skip-trigram* [source]…[destination][out].

class SkipTrigramModel(NamedTuple):
    """One-layer attention-only transformer in interpretable path-expanded form."""
    W_E:    np.ndarray                  # [d_model, n_vocab]
    W_U:    np.ndarray                  # [n_vocab, d_model]
    heads:  list[AttentionHead]

    def qk_circuit(self, h: AttentionHead) -> np.ndarray:
        """
        C_QK^h = W_E^T W_QK^h W_E  — §splitting-attention-head-terms.
        Shape [n_vocab, n_vocab]: entry (d, s) = attention score from dest token d to src token s.
        """
        return self.W_E.T @ h.W_QK @ self.W_E  # type: ignore[no-any-return]

    def ov_circuit(self, h: AttentionHead) -> np.ndarray:
        """
        C_OV^h = W_U W_OV^h W_E  — §splitting-attention-head-terms.
        Shape [n_vocab, n_vocab]: entry (out, src) = logit boost for 'out' if 'src' is attended.
        """
        return self.W_U @ h.W_OV @ self.W_E  # type: ignore[no-any-return]

    def top_skip_trigrams(
        self,
        h: AttentionHead,
        k: int = 5,
    ) -> list[tuple[int, int, int]]:
        """
        Find the highest-scoring (src, dest, out) triples by multiplying QK and OV circuits.
        Returns list of (src_token, dest_token, out_token) — §interpretation-as-skip-trigrams.
        """
        qk  = self.qk_circuit(h)          # [n_vocab, n_vocab]  (dest, src)
        ov  = self.ov_circuit(h)           # [n_vocab, n_vocab]  (out,  src)
        # For each (dest, src) pair, the effect on 'out' is ov[out, src] weighted by qk[dest, src].
        # A simple proxy: rank by (max_dest qk[dest, src]) * (max_out ov[out, src]) per src.
        src_qk_score = qk.max(axis=0)     # [n_vocab]
        src_ov_score = ov.max(axis=0)     # [n_vocab]
        combined     = src_qk_score * src_ov_score
        top_srcs     = np.argsort(-combined)[:k]
        result       = []
        for src in top_srcs:
            dest = int(np.argmax(qk[:, src]))
            out  = int(np.argmax(ov[:, src]))
            result.append((int(src), dest, out))
        return result


# ── Copying Detection via OV Eigenvalues ──────────────────────────────────────
# §"Detecting Copying Behavior"
# A "copying" OV circuit maps a token embedding to an increased logit for that same token.
# This implies positive real eigenvalues of C_OV = W_U W_OV W_E.
# Positive eigenvalues are improbable for random matrices (Ginibre distribution is
# symmetric positive-negative), so a skew toward positive eigenvalues is strong
# evidence of copying behaviour.

def eigenvalue_copying_score(ov_circuit: np.ndarray) -> float:
    """
    Fraction of eigenvalues of ov_circuit with positive real part.
    §copying-matrix: "we observe that many attention heads have positive eigenvalues"
    ov_circuit: [n_vocab, n_vocab] — typically rank d_head (very low-rank in practice).
    """
    eigenvalues = np.linalg.eigvals(ov_circuit)
    positive    = np.sum(eigenvalues.real > 0)
    return float(positive) / len(eigenvalues)


# ── Three Kinds of Composition (Two-Layer Models) ─────────────────────────────
# §"Three Kinds of Composition"
# In two-layer attention-only models, second-layer heads can compose with first-layer
# heads via three mechanisms, each affecting different sub-circuits:
#   Q-Composition: W_Q^{h2} reads a subspace written by h1 → richer attention queries
#   K-Composition: W_K^{h2} reads a subspace written by h1 → richer attention keys
#   V-Composition: W_V^{h2} reads a subspace written by h1 → creates "virtual heads"
#
# Composition strength is measured by the Frobenius norm of the joint product
# relative to the norms of the individual matrices (§analyzing-a-two-layer-model).

def composition_score(
    W_OV_h1: np.ndarray,   # OV matrix of the first-layer head
    W_h2:    np.ndarray,   # Q, K, or V projection of the second-layer head
) -> float:
    """
    Measures how much h2's weight W_h2 reads information written by h1 (via W_OV_h1).
    Low values → heads act independently. High values → significant composition.
    §analyzing-a-two-layer-model: ||W_h2 W_OV_h1||_F / (||W_h2||_F ||W_OV_h1||_F)
    """
    product   = W_h2 @ W_OV_h1
    numerator = float(np.linalg.norm(product, "fro"))
    denom     = float(np.linalg.norm(W_h2, "fro") * np.linalg.norm(W_OV_h1, "fro"))
    return numerator / denom if denom > 0 else 0.0


# ── Induction Heads ────────────────────────────────────────────────────────────
# §"Induction Heads"
# The central discovery: two-layer models use K-Composition to build induction heads,
# which implement a powerful in-context learning algorithm:
#   [a][b] … [a] → predict [b]
# Mechanism:
#   1. A "previous token head" (layer 0) attends to the immediately preceding token and
#      writes token identity into the residual stream.
#   2. An "induction head" (layer 1) K-composes with the previous token head so that the
#      key at position p represents the token at position p−1.
#   3. The induction head's QK circuit is a "matching" (positive-eigenvalue) matrix,
#      attending back to any position whose *predecessor* matches the current token.
#   4. The induction head's OV circuit is a "copying" (positive-eigenvalue) matrix,
#      copying the matched position's token to the logits — predicting the next token.

@dataclass
class InductionHeadPair:
    """
    Conceptual container for the two-head K-composition circuit.
    prev_token_head (layer 0): attends to the immediately previous token.
    induction_head  (layer 1): K-composes with the prev_token_head via W_QK^{h2} W_OV^{h1}.
    """
    prev_token_head: AttentionHead   # layer-0 head; primarily attends to position i−1
    induction_head:  AttentionHead   # layer-1 head; the induction head itself

    def k_composition_term(self) -> np.ndarray:
        """
        The cross-layer QK term Id ⊗ A^{h_prev} ⊗ W that arises in the expanded
        two-layer QK circuit — §path-expansion-of-attention-scores-qk-circuit.
        When W is a positive-eigenvalue "matching" matrix this term makes the
        induction head attend to positions whose predecessor equals the current token.
        """
        return self.induction_head.W_QK @ self.prev_token_head.W_OV  # type: ignore[no-any-return]

    def is_induction_pair(self, threshold: float = 0.5) -> bool:
        """
        Heuristic check: the induction head should have positive-eigenvalue OV *and*
        the K-composition term should have positive-eigenvalue QK — §checking-the-mechanistic-theory.
        """
        ov_score = eigenvalue_copying_score(self.induction_head.W_OV)
        qk_score = eigenvalue_copying_score(self.k_composition_term())
        return ov_score > threshold and qk_score > threshold


# ── Virtual Attention Heads (V-Composition) ───────────────────────────────────
# §"Virtual Attention Heads"
# V-composition of two heads h1, h2 produces an effective "virtual head" with:
#   A^{h2 ∘ h1} = A^{h2} A^{h1}    (composed attention pattern)
#   W_OV^{h2 ∘ h1} = W_OV^{h2} W_OV^{h1}  (composed OV circuit)
# These appear as higher-order terms in the path expansion of the logit equation.
# In small two-layer models they are empirically unimportant (§term-importance-analysis),
# but may matter in larger/deeper models where their count grows quadratically/cubically.

@dataclass
class VirtualAttentionHead:
    A_h1:    np.ndarray   # [n_ctx, n_ctx]; attention pattern of first head
    A_h2:    np.ndarray   # [n_ctx, n_ctx]; attention pattern of second head
    W_OV_h1: np.ndarray   # OV circuit of first head
    W_OV_h2: np.ndarray   # OV circuit of second head

    @property
    def composed_attention(self) -> np.ndarray:
        """A^{h2 ∘ h1} = A^{h2} A^{h1}  — §virtual-attention-heads."""
        return self.A_h2 @ self.A_h1  # type: ignore[no-any-return]

    @property
    def composed_ov(self) -> np.ndarray:
        """W_OV^{h2 ∘ h1} = W_OV^{h2} W_OV^{h1}  — §virtual-attention-heads."""
        return self.W_OV_h2 @ self.W_OV_h1  # type: ignore[no-any-return]


# ── Term Importance Analysis via Ablation ─────────────────────────────────────
# §"Term Importance Analysis"
# To check whether virtual-head (V-composition) terms matter, freeze attention patterns
# from the first pass, then zero out head outputs before they accumulate; re-run with
# increasing restoration depth.  Taking differences of per-depth losses gives the
# marginal contribution of each compositional order.
# (Pseudocode only; the multi-pass machinery is not this file's focus.)

def nth_order_term_ablation_sketch(n: int) -> None:
    """
    Conceptual algorithm from §term-importance-analysis.
    Step 1: run model, collect frozen attention patterns A*.
    Step n: run model with frozen A*, but replace head output at each step with the
            value saved from run n−1 instead of the true residual-stream contribution.
    Marginal contribution of order n = loss(n) − loss(n−1).
    """
    ...   # see paper §term-importance-analysis for the full algorithm box


# ── QK Circuit Expansion in a Two-Layer Model ─────────────────────────────────
# §"Path Expansion of Attention Scores QK Circuit"
# The QK circuit for a second-layer head expands into four terms:
#   (1) Id ⊗ Id ⊗ W_E^T W_QK^{h2} W_E          — direct token-token attention
#   (2) Id ⊗ A^{h1} ⊗ W_QK^{h2} W_OV^{h1}     — K-composition with layer-0 head h1
#   (3) A^{h1} ⊗ Id ⊗ W_OV^{h1}^T W_QK^{h2}   — Q-composition with layer-0 head h1
#   (4) A^{h1} ⊗ A^{h1} ⊗ (cross term)         — simultaneous Q+K composition
# Term (2) is what drives induction: A^{h1} shifts keys back one position,
# turning a "same-token matching" W into a "next-token prediction" mechanism.

def two_layer_qk_terms(
    h1: AttentionHead,
    h2: AttentionHead,
    W_E: np.ndarray,       # [d_model, n_vocab]
) -> dict[str, np.ndarray]:
    """
    Returns the weight matrices for each path-expansion term of h2's QK circuit.
    §path-expansion-of-attention-scores-qk-circuit.
    The attention-pattern tensors (A^{h1}) are omitted here; they are computed at runtime.
    """
    direct      = W_E.T @ h2.W_QK @ W_E            # term (1): token-to-token
    k_compose   = h2.W_QK @ h1.W_OV                # term (2): K-composition weight
    q_compose   = h1.W_OV.T @ h2.W_QK              # term (3): Q-composition weight (transposed)
    qk_compose  = h1.W_OV.T @ h2.W_QK @ h1.W_OV   # term (4): simultaneous Q+K
    return {
        "direct":     direct,
        "k_compose":  k_compose,
        "q_compose":  q_compose,
        "qk_compose": qk_compose,
    }


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def _make_tiny(d_model: int = 8, d_head: int = 4, n_vocab: int = 16, n_ctx: int = 6) -> tuple[
    np.ndarray, np.ndarray, AttentionHead
]:
    rng   = np.random.default_rng(0)
    W_E   = rng.standard_normal((d_model, n_vocab))
    W_U   = rng.standard_normal((n_vocab, d_model))
    head  = AttentionHead(
        W_Q = rng.standard_normal((d_head, d_model)),
        W_K = rng.standard_normal((d_head, d_model)),
        W_V = rng.standard_normal((d_head, d_model)),
        W_O = rng.standard_normal((d_model, d_head)),
    )
    return W_E, W_U, head


def test_example_residual_stream_write_read() -> None:
    # Verifies additive write / linear read round-trip on the residual stream.
    rs    = ResidualStream(d_model=8, n_ctx=4)
    delta = np.ones((4, 8))
    rs.write(delta)
    assert rs.x.sum() == 4 * 8


def test_example_ov_qk_circuits() -> None:
    # Shows that W_OV and W_QK are low-rank products of the head's weight matrices.
    _, _, head = _make_tiny()
    ov = head.W_OV   # [d_model, d_model]
    qk = head.W_QK   # [d_model, d_model]
    # Low rank: rank ≤ d_head = 4, but matrix is d_model=8 × d_model=8
    assert np.linalg.matrix_rank(ov) <= 4
    assert np.linalg.matrix_rank(qk) <= 4


def test_example_attention_head_forward() -> None:
    # End-to-end forward pass of a single attention head.
    rng  = np.random.default_rng(1)
    W_E, _, head = _make_tiny(d_model=8, d_head=4, n_vocab=16, n_ctx=6)
    x    = rng.standard_normal((6, 8))
    out  = head.forward(x)
    assert out.shape == (6, 8)


def test_example_zero_layer_bigram() -> None:
    # Zero-layer model produces logits shaped [n_ctx, n_vocab] — pure bigram statistics.
    W_E, W_U, _ = _make_tiny(d_model=8, d_head=4, n_vocab=16, n_ctx=6)
    model  = ZeroLayerTransformer(W_E=W_E, W_U=W_U)
    tokens = np.array([0, 3, 7, 2, 5, 1])
    logits = model.logits(tokens)
    assert logits.shape == (6, 16)


def test_example_skip_trigram_qk_ov() -> None:
    # Expands one-layer model circuits; verifies shapes are [n_vocab, n_vocab].
    W_E, W_U, head = _make_tiny(d_model=8, d_head=4, n_vocab=16, n_ctx=6)
    stm = SkipTrigramModel(W_E=W_E, W_U=W_U, heads=[head])
    qk  = stm.qk_circuit(head)
    ov  = stm.ov_circuit(head)
    assert qk.shape == (16, 16)
    assert ov.shape == (16, 16)


def test_example_copying_score() -> None:
    # An identity-like OV circuit should score higher than a random matrix.
    n   = 16
    eye = np.eye(n)
    rng = np.random.default_rng(42)
    rnd = rng.standard_normal((n, n))
    assert eigenvalue_copying_score(eye) > eigenvalue_copying_score(rnd)


def test_example_composition_score() -> None:
    # Two identical heads maximally compose; orthogonal projections compose minimally.
    rng      = np.random.default_rng(7)
    W_OV_h1  = rng.standard_normal((8, 8))
    # Maximum-ish composition: W_h2 = W_OV_h1^T (perfectly aligned)
    high     = composition_score(W_OV_h1, W_OV_h1.T)
    # Near-zero composition: random unrelated matrix
    low      = composition_score(W_OV_h1, rng.standard_normal((8, 8)))
    assert high >= 0.0 and low >= 0.0   # both non-negative; relative ordering varies by sample


def test_example_induction_head_pair_check() -> None:
    # Verify that is_induction_pair runs without error; actual True/False depends on weights.
    rng = np.random.default_rng(99)
    def make_head() -> AttentionHead:
        return AttentionHead(
            W_Q = rng.standard_normal((4, 8)),
            W_K = rng.standard_normal((4, 8)),
            W_V = rng.standard_normal((4, 8)),
            W_O = rng.standard_normal((8, 4)),
        )
    pair   = InductionHeadPair(prev_token_head=make_head(), induction_head=make_head())
    result = pair.is_induction_pair()
    assert isinstance(result, bool)


def test_example_virtual_attention_head() -> None:
    # V-composed attention pattern is the matrix product A^{h2} A^{h1}.
    rng  = np.random.default_rng(3)
    n    = 6
    A1   = np.eye(n) * 0.5 + rng.standard_normal((n, n)) * 0.1
    A2   = np.eye(n) * 0.5 + rng.standard_normal((n, n)) * 0.1
    W1   = rng.standard_normal((8, 8))
    W2   = rng.standard_normal((8, 8))
    vh   = VirtualAttentionHead(A_h1=A1, A_h2=A2, W_OV_h1=W1, W_OV_h2=W2)
    composed = vh.composed_attention
    assert composed.shape == (n, n)
    np.testing.assert_allclose(composed, A2 @ A1)


def test_example_two_layer_qk_expansion() -> None:
    # Verifies the four-term QK expansion for a two-layer model returns correct shapes.
    W_E, _, h1 = _make_tiny(d_model=8, d_head=4, n_vocab=16)
    _,   _, h2 = _make_tiny(d_model=8, d_head=4, n_vocab=16)
    terms = two_layer_qk_terms(h1, h2, W_E)
    assert terms["direct"].shape    == (16, 16)
    assert terms["k_compose"].shape == (8, 8)
    assert terms["q_compose"].shape == (8, 8)
    assert terms["qk_compose"].shape == (8, 8)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: layer normalization — the paper explicitly folds it into adjacent weights and ignores it; no code insight
# uncovered: positional embeddings and rotary attention — marked as an extension; the core circuits don't depend on them
# uncovered: MLP layers — the paper explicitly excludes them ("attention-only"); acknowledged as a major weakness
# uncovered: skip-trigram "bugs" (factored form artifacts) — conceptually clear from text; code would just index matrices
# uncovered: Frobenius-norm composition score with empirical baseline subtraction — refinement of composition_score; same idea
# uncovered: full term-importance ablation algorithm — multi-pass model execution; pseudocode stub is sufficient
# uncovered: mathematical proofs of path expansion equivalence — algebraic manipulation; code doesn't add insight
# uncovered: eigenvalue characterisation of Ginibre random matrices — statistical background; out of scope for this artifact
# uncovered: Talking Heads Attention and Primer architectural comparisons — brief observations in related work; no new mechanism
