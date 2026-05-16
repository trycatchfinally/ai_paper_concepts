"""
Nanda et al. (2023) — "Progress measures for grokking via mechanistic interpretability"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

import numpy as np

# ── Task: modular addition ─────────────────────────────────────────────────────

@dataclass
class ModularAdditionTask:
    """The grokking benchmark task. §3 Setup and Background.

    Input: two numbers a, b ∈ {0, ..., P−1} encoded as one-hot vectors.
    Target: predict c = (a + b) mod P.
    Input format: "a b =" — three tokens; prediction is read at the "=" token.

    paper's mainline: P = 113 (prime), one-layer ReLU transformer,
    d=128 token embeddings, 4 attention heads of dim d/4=32, n=512 MLP units.
    Training: 30% of 113×113 = 3,843 pairs; AdamW, weight_decay=1.0, 40,000 epochs.
    """
    prime:   int = 113   # paper: P — prime modulus; prime ensures all pairs are useful
    d_model: int = 128   # paper: d — embedding dimension
    n_heads: int = 4     # number of attention heads
    d_head:  int = 32    # d / n_heads
    n_mlp:   int = 512   # paper: n — MLP hidden units

    def encode(self, value: int) -> np.ndarray:
        """One-hot encode a value in {0, ..., P−1}."""
        vec = np.zeros(self.prime)
        vec[value] = 1.0
        return vec

    def target(self, a: int, b: int) -> int:
        """Ground truth: (a + b) mod P."""
        return (a + b) % self.prime

# ── Fourier multiplication algorithm (the learned circuit) ────────────────────

@dataclass
class FourierMultiplicationAlgorithm:
    """The algorithm reverse-engineered from the trained transformer. §3.1 / Fig 1.

    Four steps the model implements:
    1. Embedding: map a, b → sin(w_k * a), cos(w_k * a), sin(w_k * b), cos(w_k * b)
       for a sparse set of key frequencies w_k = 2kπ/P.
    2. Attention + MLP: compute cos(w_k(a+b)) and sin(w_k(a+b)) via trig identities:
         cos(α+β) = cos(α)cos(β) − sin(α)sin(β)
         sin(α+β) = sin(α)cos(β) + cos(α)sin(β)
    3. Logit computation: for each output c, compute cos(w_k(a+b−c)) via:
         cos(w_k(a+b−c)) = cos(w_k(a+b))cos(w_k c) + sin(w_k(a+b))sin(w_k c)
         This is a linear function of cos(w_k(a+b)) and sin(w_k(a+b)) — done by W_L.
    4. Interference: sum over key frequencies k → constructive at c* = (a+b) mod P,
       destructive everywhere else.
    """
    prime:          int
    key_frequencies: list[int]   # paper: k ∈ {14, 35, 41, 42, 52} for P=113

    def angular_frequency(self, k: int) -> float:
        """w_k = 2kπ/P.  paper: key frequencies of the model."""
        return 2 * math.pi * k / self.prime

    def embedding_components(self, a: int, k: int) -> tuple[float, float]:
        """(sin(w_k * a), cos(w_k * a)) — trig embedding of token a at frequency k."""
        w = self.angular_frequency(k)
        return math.sin(w * a), math.cos(w * a)

    def trig_sum(self, a: int, b: int, k: int) -> tuple[float, float]:
        """cos(w_k(a+b)), sin(w_k(a+b)) — computed via trig product-to-sum. §3.1 Eq."""
        w = self.angular_frequency(k)
        sin_a, cos_a = math.sin(w * a), math.cos(w * a)
        sin_b, cos_b = math.sin(w * b), math.cos(w * b)
        # trig identities as used by the model's attention + MLP
        cos_ab = cos_a * cos_b - sin_a * sin_b   # paper: cos(w_k(a+b))
        sin_ab = sin_a * cos_b + cos_a * sin_b   # paper: sin(w_k(a+b))
        return cos_ab, sin_ab

    def logit_for_output(self, a: int, b: int, c: int) -> float:
        """Sum of cos(w_k(a+b−c)) over key frequencies. §3.1 Eq 1.

        Maximised when c ≡ (a+b) mod P because all cosines equal 1 there.
        """
        total = 0.0
        for k in self.key_frequencies:
            cos_ab, sin_ab = self.trig_sum(a, b, k)
            w  = self.angular_frequency(k)
            cos_c = math.cos(w * c)
            sin_c = math.sin(w * c)
            # cos(α − β) = cos(α)cos(β) + sin(α)sin(β)
            total += cos_ab * cos_c + sin_ab * sin_c
        return total

# ── Model weight matrices ─────────────────────────────────────────────────────

class ModelWeights(NamedTuple):
    """Key weight matrices studied for mechanistic analysis. §3 notation.

    W_E:   embedding matrix — shape (d, P); maps input tokens to d-dim vectors
    W_out: MLP output matrix — shape (d, n); maps MLP hidden to residual stream
    W_U:   unembedding matrix — shape (P, d); maps residual stream to logits
    W_L:   neuron-logit map — W_L = W_U @ W_out, shape (P, n)

    paper empirical finding: Logits(a,b) ≈ W_U @ W_out @ MLP(a,b)
    (skip connection around MLP is negligible in trained models — Appendix A.1)
    """
    W_E:   np.ndarray   # (d, P) — token embedding
    W_out: np.ndarray   # (d, n) — MLP output
    W_U:   np.ndarray   # (P, d) — unembedding
    W_L:   np.ndarray   # (P, n) — neuron-logit map; rank ≈ 10 (5 key freqs × 2 trig functions)

# ── Evidence lines ────────────────────────────────────────────────────────────

class EvidenceLine(Enum):
    """Four lines of evidence confirming the Fourier multiplication algorithm. §4.

    PERIODICITY:     weights and activations show consistent periodic structure in inputs (§4.1)
    WEIGHT_ANALYSIS: W_L is approx rank-10; MLP projections reproduce trig identities (§4.2)
    NEURON_APPROX:   each neuron ≈ degree-2 polynomial of trig functions of one frequency (§4.3)
    ABLATIONS:       ablating key frequencies → chance performance; ablating others → improves (§4.4)
    """
    PERIODICITY      = "surprising_periodicity"
    WEIGHT_ANALYSIS  = "weight_structure_analysis"
    NEURON_APPROX    = "degree2_neuron_approximation"
    ABLATIONS        = "fourier_space_ablations"

# ── Grokking phases and progress measures ─────────────────────────────────────

class GrokkingPhase(Enum):
    """Three continuous training phases revealed by progress measures. §5 / Fig 5.

    MEMORIZATION:     network memorizes training data; high train acc, low test acc.
    CIRCUIT_FORMATION: Fourier multiplication circuit forms in weights; restricted_loss falls.
    CLEANUP:          weight decay removes memorization components; excluded_loss falls,
                      test accuracy suddenly jumps to 100% (this is the visible "grokking").

    Key insight: the sudden test accuracy jump happens during CLEANUP, *after* the
    generalizing algorithm is already in place. Grokking is not a sudden shift —
    it's the delayed emergence of a pre-formed mechanism.
    """
    MEMORIZATION      = "memorization"
    CIRCUIT_FORMATION = "circuit_formation"
    CLEANUP           = "cleanup"

@dataclass
class ProgressMeasure:
    """A metric that varies continuously even when test accuracy is flat. §5.

    Two measures constructed from knowledge of the Fourier multiplication algorithm:
    - restricted_loss:  evaluate on inputs using only key frequencies (ablate all others)
                        → falls during CIRCUIT_FORMATION
    - excluded_loss:    evaluate with key frequencies ablated (rely on memorization only)
                        → rises during CIRCUIT_FORMATION, falls during CLEANUP

    The sudden grokking transition coincides with excluded_loss collapsing to zero,
    indicating that memorization components are removed by weight decay.
    """
    name:            str
    epoch_history:   list[float] = field(default_factory=list)   # value at each training epoch

    def add_epoch(self, value: float) -> None:
        self.epoch_history.append(value)

    def is_improving(self) -> bool:
        if len(self.epoch_history) < 2:
            return False
        return self.epoch_history[-1] < self.epoch_history[-2]  # lower loss = better

@dataclass
class TrainingDynamics:
    """Continuous phases beneath the discontinuous grokking transition. §5.

    restricted_loss: tracks circuit formation (falls before test accuracy jumps)
    excluded_loss:   tracks cleanup (falls simultaneously with test accuracy jump)

    Role of weight decay: essential for grokking — §5.3 shows grokking does not occur
    without regularization. Weight decay penalizes memorization weights more than
    structured Fourier mechanism weights, eventually removing the former.
    """
    restricted_loss: ProgressMeasure = field(
        default_factory=lambda: ProgressMeasure("restricted_loss"))
    excluded_loss:   ProgressMeasure = field(
        default_factory=lambda: ProgressMeasure("excluded_loss"))

    def current_phase(self) -> GrokkingPhase:
        """Infer training phase from the two progress measures. Schematic."""
        r = self.restricted_loss.epoch_history
        e = self.excluded_loss.epoch_history
        if len(r) < 2:
            return GrokkingPhase.MEMORIZATION
        if self.restricted_loss.is_improving() and not self.excluded_loss.is_improving():
            return GrokkingPhase.CIRCUIT_FORMATION
        if self.excluded_loss.is_improving():
            return GrokkingPhase.CLEANUP
        return GrokkingPhase.MEMORIZATION

# ── Fourier basis analysis ─────────────────────────────────────────────────────

def fourier_transform_embedding(W_E: np.ndarray, prime: int) -> np.ndarray:
    """Fourier transform along the input dimension of W_E. §4.1.

    Returns norms of each frequency component. If sparse in Fourier basis,
    only a few key frequencies have significant norm — evidence for algorithm.
    """
    P = prime
    # Apply DFT over the token (input) dimension of W_E  shape: (d, P)
    W_E_fft = np.fft.rfft(W_E, n=P, axis=1)    # shape: (d, P//2+1)
    freq_norms: np.ndarray = np.linalg.norm(np.abs(W_E_fft), axis=0)
    return freq_norms

def key_frequencies_from_embedding(W_E: np.ndarray, prime: int, top_k: int = 6) -> list[int]:
    """Identify key frequencies as those with largest norms in Fourier space. §4.1."""
    freq_norms = fourier_transform_embedding(W_E, prime)
    top_indices = np.argsort(freq_norms)[::-1][:top_k]
    return sorted(int(i) for i in top_indices)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_modular_addition() -> None:
    # illustrates the basic task structure
    task = ModularAdditionTask(prime=113)
    assert task.target(50, 70) == (50 + 70) % 113  # = 7

def test_example_trig_sum_identity() -> None:
    # shows that the model uses trig product-to-sum rather than lookup tables
    algo = FourierMultiplicationAlgorithm(prime=113, key_frequencies=[14, 35, 41, 42, 52])
    cos_ab, sin_ab = algo.trig_sum(50, 70, k=14)
    w = algo.angular_frequency(14)
    expected_cos = math.cos(w * (50 + 70))
    assert abs(cos_ab - expected_cos) < 1e-10   # trig identity holds exactly

def test_example_logit_maximum_at_correct_answer() -> None:
    # shows constructive interference at c* = (a+b) mod P
    algo = FourierMultiplicationAlgorithm(prime=113, key_frequencies=[14, 35, 41, 42, 52])
    a, b = 30, 50
    correct_c = (a + b) % 113   # = 80
    logit_correct = algo.logit_for_output(a, b, correct_c)
    logit_wrong   = algo.logit_for_output(a, b, (correct_c + 1) % 113)
    assert logit_correct > logit_wrong   # constructive vs destructive interference

def test_example_grokking_phases() -> None:
    # illustrates the three-phase story: memorization → circuit formation → cleanup
    dyn = TrainingDynamics()
    # early: restricted_loss not yet improving → memorization
    dyn.restricted_loss.add_epoch(2.5)
    assert dyn.current_phase() == GrokkingPhase.MEMORIZATION
    # mid: restricted_loss improving, excluded_loss not → circuit formation
    dyn.restricted_loss.add_epoch(2.0)
    dyn.excluded_loss.add_epoch(2.5)
    dyn.excluded_loss.add_epoch(2.6)   # excluded loss rises (memorization components still present)
    assert dyn.current_phase() == GrokkingPhase.CIRCUIT_FORMATION

def test_example_key_frequency_sparsity() -> None:
    # illustrates that W_E is sparse in Fourier basis — only a few key frequencies matter
    rng = np.random.default_rng(7)
    prime = 113
    d = 128
    # synthetic W_E that concentrates energy on a few frequencies (as paper finds)
    W_E = np.zeros((d, prime))
    for k in [14, 35, 41, 42, 52]:
        w = 2 * math.pi * k / prime
        tokens = np.arange(prime)
        W_E += rng.normal(size=(d, 1)) * np.cos(w * tokens)[None, :]
    freq_norms = fourier_transform_embedding(W_E, prime)
    assert freq_norms.max() > freq_norms.mean() * 5   # sparse: a few dominant frequencies

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: degree-2 neuron approximation — individual neurons ≈ degree-2 polynomial of
#            sin/cos at one key frequency; detailed regression analysis, not conceptual core
# uncovered: Fourier ablation experiments — ablating non-key 95% of frequencies slightly
#            *improves* performance; counterintuitive result, requires running the model
# uncovered: W_L rank-10 approximation — W_L ≈ sum of rank-2 components (sin, cos pairs)
#            for each of 5 key frequencies; numerical linear algebra, not load-bearing here
# uncovered: multi-layer generalization — paper shows algorithm is robust across 1-2 layer
#            models and different primes (Appendix C.2); tables, not concepts
# uncovered: slingshot mechanism (Thilak et al.) — alternative grokking explanation;
#            referenced but not the focus of this paper
