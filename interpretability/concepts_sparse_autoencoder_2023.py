"""
Cunningham et al. (2023) — "Sparse Autoencoders Find Highly Interpretable Features
in Language Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

# ── Problem setup: polysemanticity and superposition ──────────────────────────

class SuperpositionHypothesis:
    """Why neurons are polysemantic. §1 Introduction / §2.

    Polysemanticity: a single neuron activates in multiple, semantically distinct contexts.
    Superposition hypothesis (Elhage et al. 2022): polysemanticity arises because models
    store more features than they have neurons by assigning features to an overcomplete
    set of directions in activation space — not to individual neurons.

    Implication: to find the true features, we need to find those directions,
    not just look at individual neurons.
    Condition for superposition to be beneficial: features must be *sparsely* activating
    (high sparsity → low interference → net benefit from packing more features).
    """
    overcomplete_basis: bool = True   # more features than dimensions
    sparsity_required:  bool = True   # sparse activations make superposition profitable

# ── Sparse dictionary learning formulation ────────────────────────────────────

@dataclass
class FeatureDictionary:
    """The ground-truth features we want to recover. §2.

    Each activation vector x_i ∈ R^{d_in} is assumed to be a sparse linear combination
    of unknown ground-truth features {g_j} ⊂ R^{d_in}:
        x_i = Σ_j a_{i,j} g_j   (a_i is sparse)

    We want to learn a dictionary {f_k} ⊂ R^{d_in} with d_hid >> d_in (overcomplete)
    such that g_j ≈ f_k for each ground-truth feature g_j.

    This is the well-known sparse dictionary learning problem (Olshausen & Field 1997).
    """
    d_in:    int   # input dimension (e.g. 512 for Pythia-70M residual stream)
    d_hid:   int   # dictionary size = R * d_in, where R is expansion ratio
    R:       float # paper: R — ratio of dictionary features to model dimension

    @property
    def n_features(self) -> int:
        """Number of dictionary features learned."""
        return self.d_hid

# ── Sparse autoencoder architecture ───────────────────────────────────────────

@dataclass
class SparseAutoencoder:
    """Single-hidden-layer autoencoder with sparsity penalty. §2 / Fig 1.

    Architecture:
        c = ReLU(M x + b)          — encoder; c ∈ R^{d_hid} are feature coefficients
        x_hat = M^T c              — decoder (tied weights); reconstruction of x

    Tied weights: encoder = M (d_hid × d_in), decoder = M^T (d_in × d_hid).
    M is normalised row-wise so ||f_k|| = 1 for each dictionary feature f_k.
    Normalisation prevents the model from reducing sparsity loss by scaling up M.

    Loss: L(x) = ||x − x_hat||_2^2 + α ||c||_1
    Reconstruction loss (ℓ2) + sparsity penalty (ℓ1 on coefficients).
    """
    d_in:  int        # input dimension (residual stream, MLP, or attention sublayer)
    d_hid: int        # number of dictionary features (d_hid = R * d_in)
    alpha: float      # paper: α — sparsity hyperparameter; higher = sparser features

    M: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))  # shape: (d_hid, d_in)
    b: np.ndarray = field(default_factory=lambda: np.zeros(1))       # shape: (d_hid,)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """c = ReLU(M x + b).  Feature coefficients for input x. §2 Eq 1."""
        return np.maximum(0.0, self.M @ x + self.b)  # type: ignore[no-any-return]

    def decode(self, c: np.ndarray) -> np.ndarray:
        """x_hat = M^T c = Σ_k c_k f_k.  Reconstruction as weighted sum of features. §2 Eq 2."""
        return self.M.T @ c   # type: ignore[no-any-return]  # each row f_k of M is a dictionary feature

    def loss(self, x: np.ndarray) -> float:
        """L(x) = ||x − x_hat||_2^2 + α ||c||_1. §2 Eq 4."""
        c     = self.encode(x)
        x_hat = self.decode(c)
        recon = float(np.sum((x - x_hat) ** 2))
        sparse = float(np.sum(np.abs(c)))
        return recon + self.alpha * sparse

    def feature_vectors(self) -> np.ndarray:
        """The d_hid learned dictionary features. Shape: (d_hid, d_in)."""
        return self.M  # each row is one feature direction

# ── Interpretability measurement ───────────────────────────────────────────────

@dataclass
class AutointerpretabilityScore:
    """Automated measure of how interpretable a feature is. §3.1 / Bills et al. 2023.

    Procedure:
    1. Collect text samples where the feature (or neuron) has high activation.
    2. Ask a language model to write a description of what the feature detects.
    3. Ask the language model to predict the feature's activation on new samples
       using only that description.
    4. Score = correlation between predicted and actual activations.

    Higher score → the feature can be described in a concise natural-language hypothesis.
    paper: SAE features score higher than raw neurons, PCA, ICA, or random directions.
    """
    feature_id:         str
    description:        str    # GPT-4-generated natural language description
    top_and_random_score: float  # correlation between predicted and actual activations

    def is_monosemantic(self, threshold: float = 0.3) -> bool:
        """Heuristic: score > threshold suggests a single coherent semantic meaning."""
        return self.top_and_random_score > threshold

# ── Example features from paper ───────────────────────────────────────────────

class ExampleDictionaryFeature(NamedTuple):
    """A concrete learned feature from layer 1 residual stream. §3.1 Table 1.

    paper shows 5 example features with their GPT-4 descriptions and interpretability scores.
    """
    feature_id:         str   # e.g. "1-0000" (layer 1, feature 0)
    description:        str   # e.g. "parts of individual names, especially last names"
    interp_score:       float # correlation score; e.g. 0.33 for feature 1-0000

EXAMPLE_FEATURES: list[ExampleDictionaryFeature] = [
    ExampleDictionaryFeature("1-0000", "parts of individual names, especially last names", 0.33),
    ExampleDictionaryFeature("1-0001", "actions performed by a subject or object",         -0.11),
    ExampleDictionaryFeature("1-0002", "instances of the letter W and words beginning with w", 0.55),
    ExampleDictionaryFeature("1-0003", "the number 5 and moderate activation for names",    0.57),
    ExampleDictionaryFeature("1-0004", "legal terms and court case references",             0.19),
]

# ── Comparison to baselines ────────────────────────────────────────────────────

class DecompositionMethod(NamedTuple):
    """A method for finding feature directions to compare against SAE. §3.2.

    paper compares: default basis (neurons), random directions, PCA, ICA.
    SAE outperforms all baselines by autointerpretability score in early layers.
    """
    name:               str
    mean_interp_score:  float  # average top-and-random autointerpretability score

# ── Causal localisation via activation patching ───────────────────────────────

@dataclass
class ActivationPatch:
    """Causal mediation analysis using SAE features. §4 / adapted from Wang et al. 2022.

    Goal: find the features causally responsible for a specific model behaviour
    (here: indirect object identification, IOI).

    Procedure:
    1. Run model on target sentence (IO changed), save encoded features c_bar_i.
    2. Run model on base sentence up to intervention layer, compute features c_i.
    3. Replace residual stream at each token position i:
         x'_i = x_i + Σ_{j ∈ F} (c_bar_{i,j} − c_{i,j}) f_j
    4. Measure KL divergence between patched output and target output.

    Feature subset F is selected by ACDC (Automated Circuit Discovery, Conmy et al. 2023).
    SAE features require fewer patches to reach a given KL divergence than PCA components.
    """
    base_sentence:   str   # original IOI sentence
    target_sentence: str   # counterfactual (e.g., IO name changed)
    layer:           int   # layer of the residual stream to intervene on

    def patch(
        self,
        x_i: np.ndarray,
        c_bar_i: np.ndarray,
        c_i: np.ndarray,
        feature_subset: set[int],
        feature_dict: np.ndarray,   # shape: (d_hid, d_in)
    ) -> np.ndarray:
        """x'_i = x_i + Σ_{j ∈ F} (c_bar_{i,j} − c_{i,j}) f_j. §4.1."""
        delta = np.zeros_like(x_i)
        for j in feature_subset:
            delta += (c_bar_i[j] - c_i[j]) * feature_dict[j]
        return x_i + delta  # type: ignore[no-any-return]

# ── Case study: feature-level causal effect ───────────────────────────────────

@dataclass
class FeatureCausalEffect:
    """Direct measurement of a feature's effect on output logits. §5.

    paper: for individual SAE features, one can compute the change in output logits
    caused by activating or suppressing that feature (steering experiments).
    This gives fine-grained mechanistic insight beyond what neuron-level analysis provides.
    """
    feature_id: int
    logit_diff: np.ndarray   # shape: (vocab_size,); positive = feature promotes that token

    def top_promoted_tokens(self, k: int = 5) -> list[int]:
        """Indices of the k tokens most promoted by this feature."""
        return list(np.argsort(self.logit_diff)[::-1][:k])

    def top_suppressed_tokens(self, k: int = 5) -> list[int]:
        """Indices of the k tokens most suppressed by this feature."""
        return list(np.argsort(self.logit_diff)[:k])

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sae_encode_decode() -> None:
    # illustrates the tied-weight autoencoder: encode → sparse coefficients → decode → reconstruction
    rng = np.random.default_rng(42)
    d_in, d_hid = 8, 32   # small toy dimensions; paper uses d_in=512, d_hid=1024 (R=2)
    M = rng.normal(size=(d_hid, d_in))
    # normalise rows (as in paper)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    sae = SparseAutoencoder(d_in=d_in, d_hid=d_hid, alpha=0.00086, M=M, b=np.zeros(d_hid))
    x = rng.normal(size=d_in)
    c = sae.encode(x)
    x_hat = sae.decode(c)
    assert x_hat.shape == x.shape
    assert np.all(c >= 0)   # ReLU ensures non-negative coefficients

def test_example_sparsity_penalty() -> None:
    # shows the ℓ1 penalty makes coefficients sparse: few non-zero features per input
    rng = np.random.default_rng(1)
    d_in, d_hid = 16, 64
    M = rng.normal(size=(d_hid, d_in))
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    high_alpha = SparseAutoencoder(d_in=d_in, d_hid=d_hid, alpha=1.0,   M=M, b=np.zeros(d_hid))
    low_alpha  = SparseAutoencoder(d_in=d_in, d_hid=d_hid, alpha=0.001, M=M, b=np.zeros(d_hid))
    x = rng.normal(size=d_in)
    c_sparse = high_alpha.encode(x)
    c_dense  = low_alpha.encode(x)
    # higher alpha → fewer active features (more zeros after ReLU)
    assert (c_sparse > 0).sum() <= (c_dense > 0).sum()

def test_example_autointerpretability_score() -> None:
    # illustrates feature-level interpretability measurement
    feat = AutointerpretabilityScore(
        feature_id="1-0002",
        description="instances of the letter W and words beginning with w",
        top_and_random_score=0.55,
    )
    assert feat.is_monosemantic()   # score > 0.3 → likely monosemantic

def test_example_example_features() -> None:
    # shows the concrete features from Table 1 of the paper
    interpretable = [f for f in EXAMPLE_FEATURES if f.interp_score > 0.3]
    uninterpretable = [f for f in EXAMPLE_FEATURES if f.interp_score <= 0.0]
    assert len(interpretable) >= 3   # features 1-0002, 1-0003, 1-0000 are interpretable
    assert len(uninterpretable) >= 1  # feature 1-0001 has negative score (-0.11)

def test_example_activation_patching() -> None:
    # illustrates patching SAE features for causal circuit analysis
    rng = np.random.default_rng(5)
    d_in, d_hid = 8, 32
    M = rng.normal(size=(d_hid, d_in))
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    patch = ActivationPatch(
        base_sentence="Alice and Bob went to the store. Alice gave a snack to",
        target_sentence="Alice and Vanessa went to the store. Alice gave a snack to",
        layer=11,
    )
    x_i    = rng.normal(size=d_in)
    c_base = rng.uniform(size=d_hid)
    c_tgt  = rng.uniform(size=d_hid)
    F = {0, 3, 7}   # small feature subset
    patched = patch.patch(x_i, c_tgt, c_base, F, M)
    assert patched.shape == x_i.shape
    assert not np.allclose(patched, x_i)   # patching changes the residual stream

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: ACDC algorithm (Conmy et al. 2023) — used to select feature subset F;
#            treats features as a flat causal graph; not developed in this paper
# uncovered: autointerpretability comparison across layers — effect weakens in later layers;
#            quantitative tables in §3.2 / Appendix C
# uncovered: online PCA estimation — used for baseline comparison; implementation detail
# uncovered: Pythia model architecture — Pythia-70M (d=512) and Pythia-410M (d=1024)
#            are the models studied; architectural details not the paper's focus
# uncovered: closing parenthesis case study — §5 shows a late-layer feature with
#            interpretable causal effect on output; interesting but requires full model to show
