"""
Bricken, Templeton et al. (2023) — "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple

import numpy as np


# ── The superposition hypothesis ──────────────────────────────────────────────

@dataclass
class SuperpositionHypothesis:
    """Summary of the theoretical motivation (§Problem Setup, §Superposition Hypothesis).

    paper: a neural network represents more independent "features" than it has
    neurons by assigning each feature its own linear combination of neurons,
    forming an overcomplete basis. This is possible because features are sparse
    in the training data (cf. compressed sensing).
    """
    n_neurons:  int    # model dimension d_MLP (paper uses 512 for the toy model)
    n_features: int    # number of true latent features; >> n_neurons under superposition

    @property
    def is_overcomplete(self) -> bool:
        """paper: "more features than neurons" — the defining property of superposition."""
        return self.n_features > self.n_neurons


class PolysemantitySource(Enum):
    """Two reasons neurons are polysemantic (§Problem Setup).

    paper distinguishes superposition (representational) from the cross-entropy
    loss preference for polysemantic neurons even without superposition.
    """
    SUPERPOSITION            = "superposition"           # overcomplete encoding
    LOSS_PREFERS_POLYSEMANTIC = "loss_prefers_polysemantic"  # §Why not architectures?


# ── Feature decomposition ─────────────────────────────────────────────────────

@dataclass
class FeatureDecomposition:
    """The key equation: x ≈ b + Σ_i f_i(x) d_i  (Equation 1, §Problem Setup).

    paper: activation vector x^j of length d_MLP is approximated as a sparse
    weighted sum of feature directions d_i scaled by feature activations f_i.
    """
    bias:      np.ndarray          # shape (d_mlp,);  paper: b (bias term)
    directions: np.ndarray         # shape (n_features, d_mlp); paper: d_i (unit vectors)

    def reconstruct(self, activations: np.ndarray) -> np.ndarray:
        """Reconstruct an MLP activation vector from feature activations.

        paper: x^j ≈ b + Σ_i f_i(x^j) d_i  — the decoder step.
        activations shape: (n_features,) — the f_i(x^j) values.
        """
        result: np.ndarray = self.bias + activations @ self.directions
        return result


# ── Sparse autoencoder architecture ───────────────────────────────────────────

@dataclass
class SparseAutoencoderConfig:
    """Training configuration for the SAE (§Sparse Autoencoder Setup, Appendix).

    paper: trained on 8 billion MLP activation samples; expansion factors from
    1× (512 features) up to 256× (131 072 features). Focus run is A/1: 4 096 features.
    """
    d_mlp:          int    = 512          # hidden layer width of the one-layer transformer
    expansion:      int    = 8            # paper: 8× is the "primary focus" expansion
    l1_coefficient: float  = 1e-3        # paper: L1 penalty on hidden activations
    # derived
    n_features:     int    = field(init=False)

    def __post_init__(self) -> None:
        self.n_features = self.d_mlp * self.expansion


@dataclass
class SparseAutoencoder:
    """The SAE model (§Sparse Autoencoder Setup).

    Architecture:
        encoder: ReLU( W_e (x - b_d) + b_e )
        decoder: W_d h + b_d

    paper: W_e ∈ R^{F×d_mlp}, W_d ∈ R^{d_mlp×F}.
    Feature directions are the columns of W_d (unit-normalised).
    """
    W_enc:  np.ndarray   # shape (n_features, d_mlp);  paper: W_e
    b_enc:  np.ndarray   # shape (n_features,);         paper: b_e
    W_dec:  np.ndarray   # shape (d_mlp, n_features);   paper: W_d
    b_dec:  np.ndarray   # shape (d_mlp,);               paper: b_d (pre-encoder bias, tied)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Encoder: f_i(x) = ReLU( W_e (x - b_d) + b_e )_i  (§Sparse Autoencoder Setup).

        The subtraction of b_d before encoding is the "tied bias" trick noted in
        the paper as "quite important to the autoencoder's performance."
        """
        pre = (x - self.b_dec) @ self.W_enc.T + self.b_enc
        result: np.ndarray = np.maximum(0.0, pre)   # ReLU — sparse feature activations
        return result

    def decode(self, h: np.ndarray) -> np.ndarray:
        """Decoder: x̂ = W_d h + b_d  (§Sparse Autoencoder Setup)."""
        result: np.ndarray = h @ self.W_dec.T + self.b_dec
        return result

    def loss(self, x: np.ndarray, lambda_l1: float) -> float:
        """SAE loss = MSE reconstruction + L1 sparsity (§Sparse Autoencoder Setup).

        paper: "Adam optimizer to reconstruct MLP activations … MSE loss plus an
        L1 penalty to encourage sparsity."
        """
        h      = self.encode(x)
        x_hat  = self.decode(h)
        mse    = float(np.mean((x - x_hat) ** 2))
        l1     = float(np.sum(np.abs(h)))
        return mse + lambda_l1 * l1


# ── Feature properties and phenomenology ──────────────────────────────────────

class FeatureMotif(Enum):
    """High-level types of features found in the A/1 run (§Phenomenology).

    paper: "Feature Motifs" section describes recurrent structural patterns
    across learned features.
    """
    TOKEN_IDENTITY    = "token_identity"
    LINGUISTIC_ROLE   = "linguistic_role"
    SCRIPT            = "script"         # e.g. Arabic, Hebrew, base64
    SEMANTIC          = "semantic"
    POSITIONAL        = "positional"


@dataclass
class Feature:
    """A single learned SAE feature (§Detailed Investigations, §Global Analysis).

    paper: characterised by (1) when it activates, (2) downstream logit effects,
    (3) whether it's interpretable by humans and automated methods.
    """
    index:        int
    motif:        FeatureMotif
    description:  str              # human-assigned label (e.g. "Arabic script")
    max_act:      float            # peak activation value on the dataset
    is_interpretable: bool = True  # paper: most features pass the interpretability rubric


@dataclass
class FeatureSplitting:
    """The feature-splitting phenomenon (§Phenomenology — Feature Splitting).

    paper: as autoencoder width increases from 512 → 131 072 features, coarse
    features split into families of more specific features. The paper illustrates
    one base64 feature splitting into three at higher expansion.
    """
    coarse_feature: Feature
    fine_features:  list[Feature]    # features that emerge at higher expansion

    @property
    def split_count(self) -> int:
        return len(self.fine_features)


# ── Interpretability evidence framework ───────────────────────────────────────

class EvidenceType(Enum):
    """Four lines of evidence that features are genuinely interpretable (§Summary of Results).

    paper: detailed case studies + manual human rating + automated activation
    interpretability + automated logit-weight interpretability.
    """
    DETAILED_CASE_STUDY        = "detailed_case_study"
    HUMAN_MANUAL               = "human_manual"
    AUTOMATED_ACTIVATIONS      = "automated_activations"
    AUTOMATED_LOGIT_WEIGHTS    = "automated_logit_weights"


@dataclass
class InterpretabilityScore:
    """Comparison of feature vs. neuron interpretability (§Global Analysis).

    paper: §Global Analysis shows features score higher than neurons on a
    consistent rubric applied to both. See also Appendix: Feature Interpretability Rubric.
    """
    subject:       str            # "feature" | "neuron"
    evidence_type: EvidenceType
    score:         float          # 0–1; higher = more interpretable


# ── Finite-state automata analogy ─────────────────────────────────────────────

@dataclass
class FeatureFSA:
    """Features that act like finite-state automata (§Phenomenology — "Finite State Automata").

    paper: certain groups of features interact to implement sequential rules,
    e.g. features that fire in concert to generate valid HTML tags. The paper
    uses "finite state automata" as an analogy, not a formal claim.
    """
    states:      list[Feature]    # each feature represents a quasi-state
    transitions: dict[int, list[int]]  # feature_index -> list of successor feature indices

    def reachable_from(self, start: int) -> set[int]:
        """BFS over the feature transition graph."""
        visited: set[int] = set()
        queue = [start]
        while queue:
            cur = queue.pop()
            if cur in visited:
                continue
            visited.add(cur)
            queue.extend(self.transitions.get(cur, []))
        return visited


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_superposition_overcomplete() -> None:
    # 512 neurons, 4096 features → overcomplete basis
    hyp = SuperpositionHypothesis(n_neurons=512, n_features=4096)
    assert hyp.is_overcomplete


def test_example_sae_config_expansion() -> None:
    # Default 8× expansion → 4 096 features (A/1 run)
    cfg = SparseAutoencoderConfig(d_mlp=512, expansion=8)
    assert cfg.n_features == 4096


def test_example_sae_encode_decode_shape() -> None:
    rng = np.random.default_rng(0)
    d, f = 4, 16
    sae = SparseAutoencoder(
        W_enc = rng.standard_normal((f, d)).astype(np.float32),
        b_enc = np.zeros(f, dtype=np.float32),
        W_dec = rng.standard_normal((d, f)).astype(np.float32),
        b_dec = np.zeros(d, dtype=np.float32),
    )
    x = rng.standard_normal(d).astype(np.float32)
    h = sae.encode(x)
    assert h.shape == (f,)
    assert (h >= 0).all()        # ReLU sparsity
    x_hat = sae.decode(h)
    assert x_hat.shape == (d,)


def test_example_feature_splitting() -> None:
    coarse = Feature(0, FeatureMotif.SCRIPT, "base64", max_act=3.2)
    fine   = [
        Feature(1, FeatureMotif.SCRIPT, "base64 padding",     max_act=2.1),
        Feature(2, FeatureMotif.SCRIPT, "base64 data chars",  max_act=2.8),
        Feature(3, FeatureMotif.SCRIPT, "base64 line breaks", max_act=1.9),
    ]
    splitting = FeatureSplitting(coarse_feature=coarse, fine_features=fine)
    assert splitting.split_count == 3


def test_example_fsa_reachable() -> None:
    # Simulate a two-state HTML-tag feature automaton
    f_open  = Feature(0, FeatureMotif.LINGUISTIC_ROLE, "<tag open>",  max_act=1.0)
    f_close = Feature(1, FeatureMotif.LINGUISTIC_ROLE, "</tag close>", max_act=1.0)
    fsa = FeatureFSA(
        states=[f_open, f_close],
        transitions={0: [1], 1: []},
    )
    assert fsa.reachable_from(0) == {0, 1}


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: automated interpretability pipeline — uses a separate LLM to score
#   feature descriptions; the pipeline is a tool, not the paper's core contribution
# uncovered: UMAP co-embedding of features — visualisation; no new algorithm
# uncovered: logit-weight interpretability scoring — Appendix; extensions of
#   the basic feature framework modelled above
# uncovered: universality experiments — comparing features across different
#   transformer models; the comparison methodology is described but not algorithmic
# uncovered: polysemanticity loss proof (§Why not architectures?) — mathematical
#   argument; code wouldn't add insight beyond the prose explanation
