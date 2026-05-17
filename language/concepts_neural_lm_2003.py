"""
Bengio, Ducharme, Vincent, Jauvin (2003) — "A Neural Probabilistic Language Model"
JMLR 3, pp. 1137–1155.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

# ── Vocabulary and word indices ───────────────────────────────────────────────

WordIndex = int   # integer index into vocabulary V; the paper's wt ∈ V

@dataclass
class Vocabulary:
    """Finite set V.  Paper §2: "vocabulary V is a large but finite set"."""
    tokens: list[str]

    def __len__(self) -> int:
        return len(self.tokens)

    def index(self, word: str) -> WordIndex:
        return self.tokens.index(word)

    def word(self, idx: WordIndex) -> str:
        return self.tokens[idx]

# ── Embedding matrix C ────────────────────────────────────────────────────────
# §2: "A mapping C from any element i of V to a real vector C(i) ∈ R^m.
#      In practice, C is represented by a |V| × m matrix of free parameters."

@dataclass
class EmbeddingMatrix:
    """Distributed feature vectors for every word in the vocabulary.

    C[i] is the feature vector for word i.  This is the |V| × m weight table
    whose rows are learned end-to-end along with the rest of the network (§2).
    This is the core novelty: words that play similar semantic/syntactic roles
    end up near each other in R^m, enabling generalisation to unseen n-grams.
    """
    C: npt.NDArray[np.float64]   # shape (|V|, m); paper: matrix C

    @property
    def vocab_size(self) -> int:
        return int(self.C.shape[0])   # |V|

    @property
    def embed_dim(self) -> int:
        return int(self.C.shape[1])   # m; paper uses m = 30, 60, or 100

    def lookup(self, idx: WordIndex) -> npt.NDArray[np.float64]:
        """Return the feature vector for a single word.  Paper: C(wt)."""
        result: npt.NDArray[np.float64] = self.C[idx]   # shape (m,)
        return result

    def context_vector(self, context: list[WordIndex]) -> npt.NDArray[np.float64]:
        """Concatenate feature vectors for n-1 context words.

        Paper §2 eq. for x:
            x = (C(w_{t-1}), C(w_{t-2}), ..., C(w_{t-n+1}))
        shape: ((n-1)*m,)
        """
        result: npt.NDArray[np.float64] = np.concatenate([self.C[w] for w in context])
        return result   # paper: x

# ── Neural network parameters ─────────────────────────────────────────────────
# §2 eq. (1):  y = b + W·x + U·tanh(d + H·x)
#
#   θ = (b, d, W, U, H, C)   — the full parameter set
#
#   b : output biases,     shape (|V|,)
#   d : hidden biases,     shape (h,)
#   W : word-features→output direct connections,  shape (|V|, (n-1)*m)  [optional]
#   U : hidden→output weights,                   shape (|V|, h)
#   H : word-features→hidden weights,            shape (h,   (n-1)*m)

@dataclass
class NLMWeights:
    """All learnable parameters of the neural language model (§2)."""
    b:  npt.NDArray[np.float64]   # output biases,   (|V|,)
    d:  npt.NDArray[np.float64]   # hidden biases,   (h,)
    W:  npt.NDArray[np.float64]   # direct connections (|V|, (n-1)*m); zero if unused
    U:  npt.NDArray[np.float64]   # hidden-to-output  (|V|, h)
    H:  npt.NDArray[np.float64]   # features-to-hidden (h, (n-1)*m)
    C:  EmbeddingMatrix           # embedding table

    @property
    def vocab_size(self) -> int:
        return int(self.b.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.d.shape[0])   # h

# ── Forward pass ──────────────────────────────────────────────────────────────

def forward(
    context: list[WordIndex],
    weights: NLMWeights,
    direct_connections: bool = True,
) -> npt.NDArray[np.float64]:
    """Compute P̂(w_t | context) for every word in the vocabulary.

    Implements §2 eq. (1):
        x = (C(w_{t-1}), ..., C(w_{t-n+1}))   # concatenated features
        y = b + W·x + U·tanh(d + H·x)          # unnormalized log-probs
        P̂(w_t = i | context) = exp(y_i) / Σ_j exp(y_j)   # softmax

    Returns a probability vector of shape (|V|,).
    """
    x = weights.C.context_vector(context)                 # (n-1)*m,    paper: x

    hidden_pre = weights.d + weights.H @ x                # h,          paper: d + Hx
    a          = np.tanh(hidden_pre)                      # h,          paper: tanh(d + Hx)

    y = weights.b + weights.U @ a                         # |V|,        paper: b + Ua
    if direct_connections:
        y = y + weights.W @ x                             # paper: +Wx  (optional)

    # numerically stable softmax (paper §3: subtract max before exp)
    y_shifted = y - y.max()
    exp_y     = np.exp(y_shifted)
    result: npt.NDArray[np.float64] = exp_y / exp_y.sum()
    return result                                         # paper: softmax output = P̂

# ── Perplexity ────────────────────────────────────────────────────────────────
# §2: "geometric average of 1/P̂(w_t | w_{t-1}_1), also known as perplexity,
#      which is also the exponential of the average negative log-likelihood."

def perplexity(log_probs: list[float]) -> float:
    """PP = exp( -1/T · Σ log P̂(w_t | context) ).

    Lower perplexity = better language model.  The paper reports ~24% reduction
    vs. best n-gram on Brown, ~8% on AP News (§4.2, Tables 1 & 2).
    """
    avg_nll = -sum(log_probs) / len(log_probs)
    return math.exp(avg_nll)

# ── Penalised log-likelihood (training objective) ─────────────────────────────
# §2: L = 1/T · Σ_t log f(w_t, ..., w_{t-n+1}; θ) + R(θ)
# R(θ) is weight-decay on W, H, and C (not biases b, d).

def penalised_log_likelihood(
    per_token_log_probs: list[float],
    weight_norms_sq:     float,
    weight_decay:        float,   # λ; paper uses 10^-4 (Brown), 10^-5 (AP News)
) -> float:
    """Training objective.  Maximised by stochastic gradient ascent (§2)."""
    avg_ll = sum(per_token_log_probs) / len(per_token_log_probs)
    return avg_ll - weight_decay * weight_norms_sq   # paper: L + R(θ)

# ── Stochastic gradient ascent update ────────────────────────────────────────
# §2: θ ← θ + ε · ∂ log P̂(w_t | ...) / ∂θ
# Note: only C(j) for words j in the current context window are updated
# per step — a key efficiency property.

@dataclass
class SGAConfig:
    """Hyper-parameters for stochastic gradient ascent (§2, §4)."""
    lr_init:       float   # ε_0; paper uses 10^-3
    lr_decay:      float   # r;   paper uses 10^-8 (AP News)
    weight_decay:  float   # λ;   paper uses 10^-4 (Brown)

    def learning_rate(self, step: int) -> float:
        """Schedule: ε_t = ε_0 / (1 + r·t).  §4 text."""
        return self.lr_init / (1.0 + self.lr_decay * step)

# ── Parameter count ───────────────────────────────────────────────────────────
# §2: "|V|(1 + nm + h) + h(1 + (n-1)m)"
# Scales *linearly* with |V| and n — contrast with n-gram tables that grow
# exponentially with context length.

class ParamCount(NamedTuple):
    vocab_size:  int   # |V|
    order:       int   # n (includes target word; context window = n-1)
    embed_dim:   int   # m
    hidden_size: int   # h

    def total(self) -> int:
        """Total number of free parameters.  Paper §2 formula."""
        V, n, m, h = self.vocab_size, self.order, self.embed_dim, self.hidden_size
        return V * (1 + n * m + h) + h * (1 + (n - 1) * m)

    def output_fraction(self) -> float:
        """Fraction of computation in output layer (paper §3, ~99.7% for AP News config)."""
        V, n, m, h = self.vocab_size, self.order, self.embed_dim, self.hidden_size
        numerator   = V * (1 + (n - 1) * m + h)
        denominator = numerator + h * (1 + (n - 1) * m) + (n - 1) * m
        return numerator / denominator

# ── Interpolated n-gram baseline ──────────────────────────────────────────────
# §4.1: smoothed trigram baseline used for comparison and mixture.
# P̂(w_t | w_{t-1}, w_{t-2}) = Σ_i α_i(q_t) · p_i
# where q_t = context frequency bin.

@dataclass
class InterpolatedNgram:
    """Deleted-interpolation trigram (Jelinek & Mercer, 1980; paper §4.1).

    Mixes unigram, bigram, and trigram with context-frequency-conditioned
    weights α_i(q_t) estimated by EM on a validation set.
    """
    weights_by_bin: dict[int, tuple[float, float, float, float]]
    # maps context-frequency bin → (α0, α1, α2, α3); must sum to 1

    def predict(
        self,
        unigram:  float,   # p1(w_t)
        bigram:   float,   # p2(w_t | w_{t-1})
        trigram:  float,   # p3(w_t | w_{t-1}, w_{t-2})
        freq_bin: int,
    ) -> float:
        """Weighted mixture.  §4.1 eq.:
        P̂(w_t|...) = α0·(1/|V|) + α1·p1 + α2·p2 + α3·p3
        """
        a0, a1, a2, a3 = self.weights_by_bin[freq_bin]
        uniform = 1.0   # relative to |V|; placeholder — caller must normalise
        return a0 * uniform + a1 * unigram + a2 * bigram + a3 * trigram

# ── Model mixture ─────────────────────────────────────────────────────────────
# §2 / §4.2: combining neural LM with interpolated trigram always reduced
# perplexity.  The paper tried fixed 0.5/0.5, learned weight, and
# frequency-conditional weighting.

def mixture_prob(
    p_neural: float,
    p_ngram:  float,
    lam:      float = 0.5,   # paper: "simple fixed weight of 0.5" as first attempt
) -> float:
    """Linear interpolation of neural and n-gram probabilities (§2, §4.2)."""
    return lam * p_neural + (1.0 - lam) * p_ngram

# ── Energy-minimisation variant ───────────────────────────────────────────────
# §5.1: an extension where *both* input and output words are represented
# as feature vectors.  The output word w_t also enters through C(w_t).
#
# E(w_{t-n+1}, ..., w_t) = v · tanh(d + H·x) + b_{w_t}
#   x = (C(w_t), C(w_{t-1}), ..., C(w_{t-n+1}))   # includes output word
#
# Conditional probability:
#   P̂(w_t | context) ∝ exp(-E(w_{t-n+1}, ..., w_t))
#
# Advantage: can handle out-of-vocabulary words by initialising their feature
# vector as a weighted combination of in-vocabulary vectors (§5.1).

@dataclass
class EnergyModel:
    """Products-of-experts variant (§5.1).

    Hidden units are the "experts"; each contributes v_j · tanh(d_j + H_j·x)
    to the joint log-probability of the full n-gram.
    """
    H: npt.NDArray[np.float64]   # (h, n*m); includes output word slot
    d: npt.NDArray[np.float64]   # (h,)
    v: npt.NDArray[np.float64]   # (h,); output weight vector (shared across words)
    b: npt.NDArray[np.float64]   # (|V|,); per-word bias (unconditional log-prob)
    C: EmbeddingMatrix           # shared embedding table

    def energy(
        self,
        ngram: list[WordIndex],   # full n-gram including target word at position 0
    ) -> float:
        """Unnormalized negative log-probability.  Lower E → more likely.  §5.1."""
        x = self.C.context_vector(ngram)           # concatenated including target
        hidden_sum = float(self.v @ np.tanh(self.d + self.H @ x))
        return hidden_sum + float(self.b[ngram[0]])  # b_{w_t}

    def oov_feature_vector(
        self,
        context_probs: npt.NDArray[np.float64],   # P̂(i | context) for all i ∈ V
    ) -> npt.NDArray[np.float64]:
        """Initialise a feature vector for an out-of-vocabulary word.

        §5.1: C(j) ← Σ_{i∈V} C(i) · P̂(i | context)
        A convex combination of in-vocabulary embeddings, weighted by
        conditional probability under the current context.
        """
        return self.C.C.T @ context_probs   # (m,)  — weighted sum of rows

# ── Parameter-parallel training sketch ───────────────────────────────────────
# §3.2: the output layer dominates computation (~99.7% of FLOPs for AP News).
# Each CPU owns a contiguous block of output units (start_i … start_i + block).
# After the forward pass each CPU shares: (1) its partial softmax sum,
# (2) the gradient w.r.t. the hidden layer activations a and word features x.
# MPI Allreduce is used for both aggregations.
#
# This is pseudocode — not meant to run.

class CPUBlock(NamedTuple):
    cpu_id:  int
    start:   int   # first output index owned by this CPU
    length:  int   # number of output units

def assign_blocks(vocab_size: int, n_cpus: int) -> list[CPUBlock]:
    """Partition output units across M CPUs.  §3.2."""
    block = math.ceil(vocab_size / n_cpus)
    blocks: list[CPUBlock] = []
    for i in range(n_cpus):
        start  = i * block
        length = min(block, vocab_size - start)
        if length > 0:
            blocks.append(CPUBlock(cpu_id=i, start=start, length=length))
    return blocks

# ── Experimental configurations ───────────────────────────────────────────────
# §4: key model configurations from Tables 1 & 2.

@dataclass
class ExperimentConfig:
    """Named parameters for a single MLP experiment (§4, Tables 1 & 2)."""
    name:              str
    order:             int    # n; context size including target
    hidden_units:      int    # h; 0 means no hidden layer (MLP3/MLP4)
    embed_dim:         int    # m; word feature dimensionality
    direct_connections: bool  # W non-zero?
    mix_with_trigram:  bool   # mixture with interpolated trigram?

BROWN_CONFIGS: list[ExperimentConfig] = [
    ExperimentConfig("MLP1", order=5, hidden_units=50, embed_dim=60,  direct_connections=True,  mix_with_trigram=False),
    ExperimentConfig("MLP2", order=5, hidden_units=50, embed_dim=60,  direct_connections=True,  mix_with_trigram=True),
    ExperimentConfig("MLP3", order=5, hidden_units=0,  embed_dim=60,  direct_connections=True,  mix_with_trigram=False),
    ExperimentConfig("MLP9", order=5, hidden_units=100, embed_dim=30, direct_connections=False, mix_with_trigram=False),
]

AP_NEWS_CONFIG = ExperimentConfig(
    "MLP10", order=6, hidden_units=60, embed_dim=100, direct_connections=True, mix_with_trigram=True
)
# AP News: |V| = 17 964, trained for ~3 weeks on 40 CPUs, test perplexity 109

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_embedding_lookup() -> None:
    # illustrates how the embedding matrix C maps word indices to feature vectors
    vocab   = Vocabulary(["the", "cat", "dog", "a", "room", "bedroom"])
    C_data  = np.random.default_rng(0).standard_normal((len(vocab), 30))
    emb     = EmbeddingMatrix(C_data)
    cat_vec = emb.lookup(vocab.index("cat"))
    dog_vec = emb.lookup(vocab.index("dog"))
    assert cat_vec.shape == (30,)
    assert dog_vec.shape == (30,)
    # after training, ||cat_vec - dog_vec|| should be small (similar words cluster)

def test_example_context_vector_concat() -> None:
    # context vector x = (C(w_{t-1}), ..., C(w_{t-n+1})) for n=3 (bigram context)
    V, m, n = 50, 10, 3
    C_data  = np.random.default_rng(1).standard_normal((V, m))
    emb     = EmbeddingMatrix(C_data)
    context = [2, 7]            # two context words for n=3 model
    x       = emb.context_vector(context)
    assert x.shape == ((n - 1) * m,)   # (n-1)*m = 20

def test_example_forward_pass() -> None:
    # full forward pass: context → probability distribution over vocabulary
    rng  = np.random.default_rng(42)
    V, m, h, n = 100, 10, 20, 4
    emb  = EmbeddingMatrix(rng.standard_normal((V, m)))
    ctx_len = n - 1                    # 3 context words
    W4  = NLMWeights(
        b = rng.standard_normal(V),
        d = rng.standard_normal(h),
        W = rng.standard_normal((V, ctx_len * m)),
        U = rng.standard_normal((V, h)),
        H = rng.standard_normal((h, ctx_len * m)),
        C = emb,
    )
    context = [0, 1, 2]               # w_{t-3}, w_{t-2}, w_{t-1}
    probs   = forward(context, W4, direct_connections=True)
    assert probs.shape == (V,)
    assert abs(probs.sum() - 1.0) < 1e-9

def test_example_perplexity() -> None:
    # lower perplexity = better model; uniform baseline gives PP = |V|
    V        = 16383   # Brown corpus vocabulary (§4)
    log_probs = [math.log(1.0 / V)] * 100   # uniform baseline
    pp        = perplexity(log_probs)
    assert abs(pp - V) < 1.0   # uniform model perplexity ≈ |V|

def test_example_param_count() -> None:
    # verify scaling formula; AP News config from §3.2
    pc = ParamCount(vocab_size=17964, order=6, embed_dim=100, hidden_size=60)
    total = pc.total()
    assert total > 0
    # output layer dominates
    assert pc.output_fraction() > 0.99   # paper claims ~99.7%

def test_example_sga_lr_schedule() -> None:
    # learning rate decay schedule from §4
    cfg = SGAConfig(lr_init=1e-3, lr_decay=1e-8, weight_decay=1e-4)
    assert cfg.learning_rate(0)          == 1e-3
    assert cfg.learning_rate(10_000_000) < cfg.learning_rate(0)

def test_example_assign_blocks() -> None:
    # parameter-parallel: output units split across M CPUs
    blocks = assign_blocks(vocab_size=17964, n_cpus=32)
    assert sum(b.length for b in blocks) == 17964
    assert all(b.length > 0 for b in blocks)

def test_example_energy_oov() -> None:
    # energy model: OOV initialisation as convex combination of in-vocab embeddings
    rng       = np.random.default_rng(7)
    V, m, h, n = 50, 8, 10, 3
    emb   = EmbeddingMatrix(rng.standard_normal((V, m)))
    model = EnergyModel(
        H = rng.standard_normal((h, n * m)),
        d = rng.standard_normal(h),
        v = rng.standard_normal(h),
        b = rng.standard_normal(V),
        C = emb,
    )
    context_probs = np.ones(V) / V   # uniform; placeholder for P̂(i|context)
    oov_vec = model.oov_feature_vector(context_probs)
    assert oov_vec.shape == (m,)

def test_example_mixture() -> None:
    # linear interpolation between neural and trigram probability estimates
    p = mixture_prob(p_neural=0.04, p_ngram=0.02, lam=0.5)
    assert abs(p - 0.03) < 1e-12

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: back-off n-gram (Kneser-Ney, class-based) baselines — tabular models with no neural parameters; code would add no insight beyond the paper's Table 1
# uncovered: EM estimation of interpolation weights α_i(q_t) — standard EM; the insight is in the mixture structure, already modelled above
# uncovered: MPI Allreduce communication protocol — parallelisation infrastructure, not the model's intellectual contribution
# uncovered: mini-batch gradient accumulation (§3.2 slow-network variant) — engineering detail; the single-example update is already modelled via SGAConfig
# uncovered: importance-sampling speed-up (Bengio & Senécal 2003) — a follow-up paper, not part of this paper's contribution
# uncovered: word-clustering / class-based n-grams (Brown et al. 1992) — baseline method referenced but not proposed here
# uncovered: polysemy / multiple senses extension (§5.2) — future work sketch only; no equations given
