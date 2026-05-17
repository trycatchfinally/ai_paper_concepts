"""
Bahdanau, Cho, Bengio (2015) — "Neural Machine Translation by Jointly Learning to Align and Translate"
ICLR 2015 (arXiv 2014).

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ── Core problem framing ───────────────────────────────────────────────────────

# Translation as conditional probability maximization (§2):
#   ŷ = argmax_y  p(y | x)
# A parameterized model is fit to maximize this over parallel training pairs.

# ── Fixed-length bottleneck: the baseline RNN Encoder–Decoder ─────────────────

# The paper's foil is the Cho (2014) / Sutskever (2014) "RNN Encoder–Decoder".
# It compresses the entire source into a single fixed-length context vector c,
# then the decoder uses the *same* c for every output step.

@dataclass
class BaselineEncoder:
    """Encodes source sequence x into a single fixed-length summary vector c. (§2)"""
    hidden_size: int = 1000  # paper uses 1000-unit gated hidden units (§4)

    def encode(self, x: list[np.ndarray]) -> np.ndarray:
        # h_t = f(x_t, h_{t-1})   — Eq. (1)
        # c   = q({h_1, …, h_Tx}) — Eq. after (1); Sutskever used c = h_T
        h = np.zeros(self.hidden_size)
        for x_t in x:
            h = self._step(x_t, h)      # nonlinear RNN step f(·)
        c = h                            # q({h_1,…,h_T}) = h_T in the baseline
        return c

    def _step(self, x_t: np.ndarray, h_prev: np.ndarray) -> np.ndarray:
        # paper: gated hidden unit (GRU-like); see Appendix A
        result: np.ndarray = np.tanh(x_t + h_prev)  # simplified; real version uses gates
        return result


@dataclass
class BaselineDecoder:
    """Generates y_t conditioning on a *fixed* c at every step. (§2, Eq. 3)"""
    hidden_size: int = 1000

    def decode_step(
        self,
        y_prev: np.ndarray,
        s: np.ndarray,
        c: np.ndarray,          # same c for every target position
    ) -> tuple[np.ndarray, np.ndarray]:
        # p(y_t | {y_1,…,y_{t-1}}, c) = g(y_{t-1}, s_t, c)  — Eq. (3)
        s_next = np.tanh(y_prev + s + c)
        logits = s_next                 # g(·): multilayer + maxout in full model
        return logits, s_next


# ── The paper's fix: per-step context via soft attention ─────────────────────

# Key insight: instead of one fixed c, compute a *distinct* context vector c_i
# for each target position i as a weighted sum over all source annotations.
# This frees the encoder from squashing everything into a single vector.

@dataclass
class Annotation:
    """
    h_j — bidirectional RNN annotation for source position j. (§3.2)

    Concatenation of forward hidden state (reading left→right) and
    backward hidden state (reading right→left), giving each annotation
    information about both preceding and following words.
    """
    forward:  np.ndarray   # h̄_j  — forward RNN state at position j
    backward: np.ndarray   # h←_j — backward RNN state at position j

    @property
    def vector(self) -> np.ndarray:
        # h_j = [h̄_j⊤ ; h←_j⊤]⊤   — §3.2, annotation concatenation
        return np.concatenate([self.forward, self.backward])


def compute_annotations(
    x: list[np.ndarray],
    hidden_size: int = 1000,
) -> list[Annotation]:
    """
    Run forward and backward RNNs over source x, then zip their hidden states. (§3.2)

    BiRNN = bidirectional RNN (Schuster 1997), applied here to give each
    annotation a summary of the *entire* sentence with local focus.
    """
    T = len(x)
    fwd_hidden = np.zeros(hidden_size)
    bwd_hidden = np.zeros(hidden_size)

    forward_states:  list[np.ndarray] = []
    backward_states: list[np.ndarray] = [np.zeros(hidden_size)] * T

    for t in range(T):                          # forward pass: x_1 → x_T
        fwd_hidden = np.tanh(x[t] + fwd_hidden)
        forward_states.append(fwd_hidden.copy())

    for t in range(T - 1, -1, -1):             # backward pass: x_T → x_1
        bwd_hidden = np.tanh(x[t] + bwd_hidden)
        backward_states[t] = bwd_hidden.copy()

    return [
        Annotation(forward=forward_states[j], backward=backward_states[j])
        for j in range(T)
    ]


# ── Alignment model (energy function) ────────────────────────────────────────

def alignment_energy(
    s_prev: np.ndarray,     # s_{i-1}: decoder hidden state just before emitting y_i
    h_j: np.ndarray,        # annotation for source position j
    W_a: np.ndarray,        # learned weight matrix
    U_a: np.ndarray,        # learned weight matrix
    v_a: np.ndarray,        # learned weight vector
) -> float:
    """
    e_{ij} = a(s_{i-1}, h_j)  — alignment model, §3.1

    Scores how well source position j matches target position i.
    Parametrized as a single-layer feedforward network jointly trained
    with the rest of the system (not a latent variable, unlike IBM models).

      a(s, h) = v_a⊤ tanh(W_a s + U_a h)
    """
    hidden = np.tanh(W_a @ s_prev + U_a @ h_j)  # alignment hidden layer
    return float(v_a @ hidden)                    # scalar energy e_{ij}


def softmax(scores: list[float]) -> list[float]:
    """Normalize energies into attention weights α_{ij} — Eq. (6)."""
    exps = [math.exp(e) for e in scores]
    total = sum(exps)
    return [e / total for e in exps]


# ── Context vector computation ─────────────────────────────────────────────────

def compute_context_vector(
    s_prev: np.ndarray,
    annotations: list[Annotation],
    W_a: np.ndarray,
    U_a: np.ndarray,
    v_a: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """
    c_i = Σ_j  α_{ij} h_j   — Eq. (5)

    α_{ij} = softmax(e_{ij})  — Eq. (6)

    The weighted sum is an *expected annotation* under the soft alignment
    distribution α_{i·}. Each target step i gets its own c_i. (§3.1)
    """
    h_vecs = [ann.vector for ann in annotations]

    # compute raw energies e_{ij} for all source positions j
    energies = [
        alignment_energy(s_prev, h_j, W_a, U_a, v_a)
        for h_j in h_vecs
    ]

    # α_{ij}: soft alignment weights — attention probabilities (§3.1)
    alphas: list[float] = softmax(energies)

    # c_i: weighted sum of annotations
    dim = h_vecs[0].shape[0]
    context = np.zeros(dim)
    for alpha_j, h_j in zip(alphas, h_vecs):
        context += alpha_j * h_j

    return context, alphas       # alphas are inspectable as alignment matrix


# ── Attention decoder step ────────────────────────────────────────────────────

@dataclass
class AttentionDecoderState:
    """Running state for the RNNsearch decoder. (§3.1)"""
    hidden: np.ndarray           # s_i: current decoder hidden state
    last_output: np.ndarray      # y_{i-1}: previously emitted token embedding


def attention_decoder_step(
    state: AttentionDecoderState,
    annotations: list[Annotation],
    W_a: np.ndarray,
    U_a: np.ndarray,
    v_a: np.ndarray,
) -> tuple[np.ndarray, AttentionDecoderState, list[float]]:
    """
    One step of the attention decoder — generates y_i. (§3.1, Eq. 4)

      s_i = f(s_{i-1}, y_{i-1}, c_i)          — decoder RNN update
      p(y_i | …) = g(y_{i-1}, s_i, c_i)       — output probability
    """
    # 1. compute per-step context vector using alignment model
    c_i, alphas = compute_context_vector(
        state.hidden, annotations, W_a, U_a, v_a
    )

    # 2. update decoder hidden state — s_i = f(s_{i-1}, y_{i-1}, c_i)
    s_next = np.tanh(state.hidden + state.last_output + c_i)  # simplified GRU

    # 3. compute output distribution over target vocabulary
    logits = s_next     # g(·): in full model, single-maxout hidden layer (§4)

    next_state = AttentionDecoderState(hidden=s_next, last_output=logits)
    return logits, next_state, alphas


# ── Soft vs. hard alignment ────────────────────────────────────────────────────

@dataclass
class AlignmentMatrix:
    """
    The full T_y × T_x matrix of attention weights α_{ij}. (§4.2.1, Fig. 3)

    Each row i gives the source distribution when generating target word y_i.
    Visualized as a grayscale image: white = high weight, black = low weight.

    "Soft" alignment: each target word attends to a *distribution* over source
    words, not a single hard assignment. This handles reordering naturally
    (e.g. French adjective–noun vs. English noun–adjective order) and avoids
    NULL alignment tokens required by IBM-style hard aligners. (§4.2.1)
    """
    weights: np.ndarray          # shape: (T_y, T_x), rows sum to 1.0
    source_tokens: list[str]
    target_tokens: list[str]


# ── Full RNNsearch generation loop ────────────────────────────────────────────

def translate(
    source: list[np.ndarray],    # embedded source tokens x_1 … x_Tx
    max_target_len: int,
    initial_decoder_hidden: np.ndarray,
    W_a: np.ndarray,
    U_a: np.ndarray,
    v_a: np.ndarray,
    eos_id: int = 0,
) -> tuple[list[np.ndarray], AlignmentMatrix]:
    """
    Full encode → attend → decode loop for RNNsearch. (§3)

    Unlike the baseline, c_i is recomputed at each step from a fresh
    weighted sum over the entire annotation sequence.
    """
    annotations = compute_annotations(source)  # BiRNN: O(T_x) bidirectional pass

    state = AttentionDecoderState(
        hidden=initial_decoder_hidden,
        last_output=np.zeros_like(initial_decoder_hidden),
    )

    outputs: list[np.ndarray] = []
    all_alphas: list[list[float]] = []

    for _ in range(max_target_len):
        logits, state, alphas = attention_decoder_step(
            state, annotations, W_a, U_a, v_a
        )
        outputs.append(logits)
        all_alphas.append(alphas)
        if int(np.argmax(logits)) == eos_id:
            break

    alignment = AlignmentMatrix(
        weights=np.array(all_alphas),
        source_tokens=[],   # tokens not modeled here
        target_tokens=[],
    )
    return outputs, alignment


# ── Beam search decoding ───────────────────────────────────────────────────────

@dataclass
class BeamHypothesis:
    """
    One partial translation hypothesis in beam search. (§4, "beam search")

    Beam search is used at inference time to approximately find the sequence y
    that maximizes p(y | x). Beam width used in paper: not specified exactly;
    standard practice is 10–12 for NMT systems of this era.
    """
    tokens: list[int] = field(default_factory=list)
    log_prob: float   = 0.0
    state: AttentionDecoderState | None = None


def beam_search_step(
    hypotheses: list[BeamHypothesis],
    annotations: list[Annotation],
    vocab_size: int,
    beam_width: int,
    W_a: np.ndarray,
    U_a: np.ndarray,
    v_a: np.ndarray,
) -> list[BeamHypothesis]:
    """Expand each live hypothesis by one step and keep the top beam_width."""
    candidates: list[BeamHypothesis] = []

    for hyp in hypotheses:
        assert hyp.state is not None
        logits, next_state, _ = attention_decoder_step(
            hyp.state, annotations, W_a, U_a, v_a
        )
        # in the full model, softmax(logits) gives token probabilities
        log_probs = logits - np.log(np.sum(np.exp(logits)))  # log-softmax stub
        for tok_id in range(vocab_size):
            candidates.append(BeamHypothesis(
                tokens   = hyp.tokens + [tok_id],
                log_prob = hyp.log_prob + float(log_probs[tok_id]),
                state    = next_state,
            ))

    # keep top-k by log-probability
    candidates.sort(key=lambda h: h.log_prob, reverse=True)
    return candidates[:beam_width]


# ── Training objective ─────────────────────────────────────────────────────────

def log_likelihood(
    source: list[np.ndarray],
    target_ids: list[int],
    predict_fn: Callable[[list[Annotation], AttentionDecoderState], tuple[np.ndarray, AttentionDecoderState, list[float]]],
    initial_state: AttentionDecoderState,
) -> float:
    """
    Training maximizes log p(y | x) = Σ_i log p(y_i | y_<i, x). (§2)

    All components — encoder BiRNN, alignment model, decoder RNN — are trained
    jointly via backpropagation through the soft attention weights (§3.1).
    No separate alignment phase; gradient flows through Σ_j α_{ij} h_j.
    """
    annotations = compute_annotations(source)
    state = initial_state
    total_log_prob = 0.0
    for gold_id in target_ids:
        logits, state, _ = predict_fn(annotations, state)
        log_probs = logits - math.log(float(np.sum(np.exp(logits))))
        total_log_prob += float(log_probs[gold_id])
    return total_log_prob


# ── Model configuration ────────────────────────────────────────────────────────

@dataclass
class RNNsearchConfig:
    """
    Hyperparameters for RNNsearch-50 as reported in §4.

    RNNsearch-30 / RNNsearch-50: trained on sentences up to 30 / 50 words.
    RNNencdec-30 / RNNencdec-50: baseline trained on same data without attention.
    """
    encoder_hidden_size: int  = 1000   # forward + backward RNN each have 1000 units
    decoder_hidden_size: int  = 1000
    vocab_size:          int  = 30_000  # shortlist; OOV mapped to [UNK]
    max_train_length:    int  = 50      # sentences longer than this are excluded during training
    batch_size:          int  = 80      # minibatch SGD (§4)
    optimizer:           str  = "adadelta"  # Zeiler (2012); no manual LR schedule needed
    output_activation:   str  = "maxout"    # single maxout hidden layer before softmax (§4)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_annotation_concatenation() -> None:
    # Illustrates BiRNN annotation: forward and backward states are concatenated
    # to give each source position a 2000-dim representation (§3.2).
    fwd = np.array([0.1, 0.9, -0.3])
    bwd = np.array([-0.2, 0.4, 0.8])
    ann = Annotation(forward=fwd, backward=bwd)
    assert ann.vector.shape == (6,)
    assert np.allclose(ann.vector, [0.1, 0.9, -0.3, -0.2, 0.4, 0.8])


def test_example_alignment_weights_sum_to_one() -> None:
    # α_{i·} is a proper probability distribution over source positions (§3.1, Eq. 6).
    energies = [1.0, 2.0, 0.5, -1.0]
    alphas = softmax(energies)
    assert abs(sum(alphas) - 1.0) < 1e-9
    # highest energy → highest weight
    assert alphas[1] == max(alphas)


def test_example_context_vector_shape() -> None:
    # c_i has the same dimensionality as a single annotation h_j.
    # With BiRNN of size n, each annotation is 2n-dimensional. (§3.2)
    n = 4
    annotations = [
        Annotation(forward=np.random.randn(n), backward=np.random.randn(n))
        for _ in range(5)    # source length Tx = 5
    ]
    s_prev = np.zeros(n)
    W_a = np.random.randn(n, n)
    U_a = np.random.randn(n, 2 * n)
    v_a = np.random.randn(n)
    c_i, alphas = compute_context_vector(s_prev, annotations, W_a, U_a, v_a)
    assert c_i.shape == (2 * n,)
    assert len(alphas) == 5
    assert abs(sum(alphas) - 1.0) < 1e-9


def test_example_soft_vs_hard_alignment() -> None:
    # Hard alignment maps each target word to exactly one source word.
    # Soft alignment distributes probability mass; handles one-to-many and
    # many-to-one mappings (e.g. "the" → "l'" requires context "man"). (§4.2.1)
    hard_alignment: dict[int, int] = {0: 2, 1: 3}          # target_idx → source_idx
    soft_alignment: dict[int, list[float]] = {
        0: [0.05, 0.10, 0.70, 0.10, 0.05],                 # target 0 mostly aligns to src 2
        1: [0.02, 0.08, 0.20, 0.65, 0.05],                 # target 1 mostly aligns to src 3
    }
    # soft alignment for target 0 still has mass on adjacent source positions
    assert soft_alignment[0][2] > 0.5
    assert sum(soft_alignment[0]) - 1.0 < 1e-9


def test_example_bleu_degradation_with_length() -> None:
    # Table 1 from the paper: RNNencdec degrades sharply on long sentences;
    # RNNsearch-50 stays robust even beyond 50 words. (§5.1)
    bleu_scores: dict[str, dict[str, float]] = {
        "RNNencdec-50": {"all": 17.82, "no_unk": 26.71},
        "RNNsearch-50": {"all": 26.75, "no_unk": 34.16},
        "RNNsearch-50_long_train": {"all": 28.45, "no_unk": 36.15},
        "Moses_phrase_based": {"all": 33.30, "no_unk": 35.63},
    }
    # RNNsearch beats RNNencdec by ~9 BLEU on "all" sentences
    gap = bleu_scores["RNNsearch-50"]["all"] - bleu_scores["RNNencdec-50"]["all"]
    assert gap > 8.0
    # RNNsearch (no UNK) is within 1.5 BLEU of Moses phrase-based
    unk_gap = bleu_scores["Moses_phrase_based"]["no_unk"] - bleu_scores["RNNsearch-50"]["no_unk"]
    assert unk_gap < 2.0


def test_example_alignment_matrix_visualization() -> None:
    # The α_{ij} matrix (T_y × T_x) is the paper's key qualitative result. (§4.2.1, Fig. 3)
    # It shows monotonic alignment along the diagonal for EN→FR, with non-monotonic
    # jumps where adjective/noun order differs between languages.
    T_y, T_x = 6, 7
    weights = np.random.dirichlet(np.ones(T_x), size=T_y)  # each row sums to 1
    matrix = AlignmentMatrix(
        weights=weights,
        source_tokens=["European", "Economic", "Area", "EOS"],
        target_tokens=["zone", "économique", "européenne", "EOS"],
    )
    assert matrix.weights.shape == (T_y, T_x)
    assert np.allclose(matrix.weights.sum(axis=1), 1.0)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GRU gating equations — the paper uses gated hidden units throughout;
#   the reset and update gate formulas are in Appendix A but not in the extracted
#   TeX; simplified tanh steps are used above instead
# uncovered: Adadelta optimizer details — referenced as Zeiler (2012); standard
#   optimizer, not novel to this paper
# uncovered: maxout output layer — referenced as Goodfellow (2013); used to compute
#   output probabilities but not the paper's primary contribution
# uncovered: WMT '14 data selection procedure — Axelrod (2011) method reducing
#   850M to 348M words; corpus engineering not the conceptual focus
# uncovered: Graves (2013) monotonic attention comparison — related work (§6.1);
#   the key contrast (monotonic vs. unrestricted) is noted in the alignment section
# uncovered: mathematical proof of gradient flow through attention — the paper
#   asserts backpropagation works through Σ α_{ij} h_j; code does not add insight here
