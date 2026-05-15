"""
Templeton, Conerly et al. (2024) — "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet"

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


# ── SAE architecture (scaled to Claude 3 Sonnet) ──────────────────────────────

@dataclass
class SAEConfig:
    """Configuration for one SAE run on Claude 3 Sonnet (§Scaling Dictionary Learning).

    paper: three SAEs trained at ~1M, ~4M, and ~34M features applied to residual
    stream activations at the middle layer of Claude 3 Sonnet.
    """
    n_features:       int    # 1_048_576 | 4_194_304 | 33_554_432
    l1_coefficient:   float  = 5.0        # paper: "L1 coefficient of 5" (§Our SAE experiments)
    layer:            str    = "middle"   # paper: residual stream halfway through the model


@dataclass
class ScaledSAE:
    """Sparse autoencoder with the scaling paper's notation (§Scaling Sparse Autoencoders).

    Decomposition: x̂ = b_dec + Σ_i f_i(x) W_dec[:,i]

    paper uses normalized activations: average squared L2 norm = residual stream dim D.
    Feature activations: f_i(x) = ReLU( W_enc[i,:] · x + b_enc[i] ).
    The L1 penalty is on f_i(x) * ||W_dec[:,i]||_2 so the unit-normalized decoder
    vectors can be interpreted as "feature directions" (§Scaling Sparse Autoencoders).
    """
    W_enc:  np.ndarray    # shape (n_features, D);  paper: W^enc
    b_enc:  np.ndarray    # shape (n_features,);     paper: b^enc
    W_dec:  np.ndarray    # shape (D, n_features);   paper: W^dec
    b_dec:  np.ndarray    # shape (D,);               paper: b^dec

    def encode(self, x: np.ndarray) -> np.ndarray:
        """f_i(x) = ReLU( W^enc_{i,·} · x + b^enc_i )  (§Scaling Sparse Autoencoders)."""
        result: np.ndarray = np.maximum(0.0, x @ self.W_enc.T + self.b_enc)
        return result

    def decode(self, f: np.ndarray) -> np.ndarray:
        """x̂ = b^dec + Σ_i f_i · W^dec_{·,i}  (§Scaling Sparse Autoencoders)."""
        result: np.ndarray = self.b_dec + f @ self.W_dec.T
        return result

    def feature_directions(self) -> np.ndarray:
        """Unit-normalized decoder vectors are the interpretable "feature directions".

        paper: "unit-normalized decoder vectors W^dec_{·,i} / ||W^dec_{·,i}||_2
        as 'feature vectors' or 'feature directions'."
        """
        norms = np.linalg.norm(self.W_dec, axis=0, keepdims=True)
        result: np.ndarray = self.W_dec / np.where(norms > 0, norms, 1.0)
        return result

    def effective_feature_activation(self, x: np.ndarray) -> np.ndarray:
        """f_i(x) * ||W^dec_{·,i}||_2 — the quantity used in the L1 penalty.

        paper: "we use 'feature activation' to refer to this quantity" (§Scaling
        Sparse Autoencoders). This normalization prevents cheating the L1 penalty.
        """
        f: np.ndarray = self.encode(x)
        norms: np.ndarray = np.linalg.norm(self.W_dec, axis=0)
        result: np.ndarray = f * norms
        return result


# ── Scaling laws for SAE training ─────────────────────────────────────────────

class ScalingObservation(Enum):
    """Empirical scaling-law findings from the hyperparameter sweep (§Scaling Laws).

    paper: two key observations from varying compute budget C = training_steps × n_features.
    """
    LOSS_POWER_LAW_IN_COMPUTE    = "loss ~ C^{-α}"          # §Scaling Laws obs. 1
    OPTIMAL_FEATURES_AND_STEPS   = "both scale as power laws"  # §Scaling Laws obs. 2


@dataclass
class ScalingLawFit:
    """Power-law fit relating compute budget to optimal SAE loss (§Scaling Laws).

    paper: "given the compute-optimal choice of training steps and number of features,
    loss decreases approximately according to a power law with respect to compute."
    """
    alpha: float   # exponent: loss ∝ compute^{-alpha}
    c:     float   # coefficient

    def predict_loss(self, compute: float) -> float:
        """Extrapolate SAE loss for a given compute budget."""
        return float(self.c * (compute ** (-self.alpha)))


@dataclass
class OptimalAllocation:
    """How to split a compute budget between features and training steps (§Scaling Laws).

    paper: "optimal number of features appears to scale somewhat more quickly than
    the optimal number of training steps at the compute budgets we tested."
    """
    n_features_exponent: float    # paper: features ∝ compute^β_features
    n_steps_exponent:    float    # paper: steps ∝ compute^β_steps; β_features > β_steps


# ── Feature properties at scale ───────────────────────────────────────────────

class AbstractionLevel(Enum):
    """How abstract a feature is (§Assessing Feature Interpretability).

    paper: Claude 3 Sonnet features are "highly abstract: multilingual,
    multimodal, and generalizing between concrete and abstract references."
    """
    SURFACE        = "surface"       # specific token / character pattern
    SYNTACTIC      = "syntactic"     # grammatical role
    SEMANTIC       = "semantic"      # conceptual meaning
    CROSS_MODAL    = "cross_modal"   # fires on text and image tokens for same concept
    MULTILINGUAL   = "multilingual"  # same concept across languages


@dataclass
class InterpretableFeature:
    """A feature identified in Claude 3 Sonnet with its properties (§Assessing Feature Interpretability).

    paper examples: Golden Gate Bridge (34M/31164353), Brain sciences (34M/9493533),
    Transit infrastructure (1M/3).
    """
    feature_id:    str               # paper: "34M/31164353" notation (run/index)
    description:   str               # human-assigned label
    abstraction:   AbstractionLevel
    is_multilingual: bool = False
    is_multimodal:   bool = False


# ── Feature density and completeness ─────────────────────────────────────────

@dataclass
class FeatureCompleteness:
    """Relationship between concept frequency and dictionary size needed (§Feature Survey).

    paper: "there appears to be a systematic relationship between the frequency
    of concepts and the dictionary size needed to resolve features for them" —
    rare concepts require larger dictionaries to develop dedicated features.
    """
    concept:        str
    corpus_frequency: float    # estimated fraction of tokens where concept is relevant
    min_dict_size:  int        # approximate SAE n_features needed to find dedicated feature


# ── Safety-relevant features ──────────────────────────────────────────────────

class SafetyCategory(Enum):
    """Taxonomy of potentially safety-relevant features found (§Safety-Relevant Features).

    paper caution: "there's a difference between knowing about lies, being capable
    of lying, and actually lying" — presence of these features does not prove harm.
    """
    SECURITY_VULNERABILITIES = "security_vulnerabilities"
    BIAS                     = "bias"
    SYCOPHANCY               = "sycophancy"
    DECEPTION_POWER_SEEKING  = "deception_power_seeking"   # includes treacherous turns
    DANGEROUS_CONTENT        = "dangerous_content"
    SELF_REPRESENTATION      = "self_representation"       # model's sense of self


@dataclass
class SafetyFeature:
    """A feature flagged as potentially safety-relevant (§Safety-Relevant Features).

    paper: found with the 34M-feature SAE; browsable via the feature viewer.
    """
    feature: InterpretableFeature
    category: SafetyCategory
    caution:  str = ""   # paper's specific caveat for this category


# ── Computational intermediates ───────────────────────────────────────────────

@dataclass
class FeatureCausalChain:
    """A multi-step inference chain mediated by features (§Features as Computational Intermediates).

    paper: features are not just correlational — activating or suppressing them
    can steer model behavior. Example: emotional inference chain from a sad event
    description through an intermediate emotional-state feature to sad-word predictions.
    """
    steps: list[InterpretableFeature]   # ordered from trigger context to output effect

    def depth(self) -> int:
        """Number of intermediate feature steps."""
        return len(self.steps)


# ── Dead features ─────────────────────────────────────────────────────────────

@dataclass
class DeadFeatureStats:
    """Fraction of features that never activate after training (§Our SAE experiments).

    paper: "dead features — those which were not active over a sample of 10^7 tokens."
    1M SAE: ~2% dead; 4M: ~35% dead; 34M: ~65% dead.
    Training improvements expected to reduce this in future work.
    """
    n_features:    int
    dead_fraction: float   # 0.0–1.0

    @property
    def live_features(self) -> int:
        return int(self.n_features * (1.0 - self.dead_fraction))


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sae_encode_sparse() -> None:
    # Verify ReLU zeros produce sparse hidden layer
    rng = np.random.default_rng(1)
    D, F = 8, 32
    sae = ScaledSAE(
        W_enc = rng.standard_normal((F, D)).astype(np.float32),
        b_enc = np.full(F, -5.0, dtype=np.float32),   # large negative bias → many zeros
        W_dec = rng.standard_normal((D, F)).astype(np.float32),
        b_dec = np.zeros(D, dtype=np.float32),
    )
    x = rng.standard_normal(D).astype(np.float32)
    f = sae.encode(x)
    assert f.shape == (F,)
    assert (f >= 0).all()


def test_example_feature_directions_unit_norm() -> None:
    rng = np.random.default_rng(2)
    D, F = 4, 8
    sae = ScaledSAE(
        W_enc = rng.standard_normal((F, D)).astype(np.float32),
        b_enc = np.zeros(F, dtype=np.float32),
        W_dec = rng.standard_normal((D, F)).astype(np.float32),
        b_dec = np.zeros(D, dtype=np.float32),
    )
    dirs = sae.feature_directions()   # (D, F)
    norms = np.linalg.norm(dirs, axis=0)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_example_scaling_law_prediction() -> None:
    fit = ScalingLawFit(alpha=0.5, c=10.0)
    loss_at_100 = fit.predict_loss(100.0)
    assert 0.0 < loss_at_100 < 10.0


def test_example_dead_features() -> None:
    stats_34m = DeadFeatureStats(n_features=33_554_432, dead_fraction=0.65)
    assert stats_34m.live_features < stats_34m.n_features


def test_example_safety_feature_construction() -> None:
    golden_gate = InterpretableFeature(
        feature_id  = "34M/31164353",
        description = "Golden Gate Bridge",
        abstraction = AbstractionLevel.SEMANTIC,
    )
    deception_feat = InterpretableFeature(
        feature_id  = "34M/unknown",
        description = "treacherous turn scenario",
        abstraction = AbstractionLevel.SEMANTIC,
    )
    sf = SafetyFeature(
        feature  = deception_feat,
        category = SafetyCategory.DECEPTION_POWER_SEEKING,
        caution  = "knowing about deception != being deceptive",
    )
    assert sf.category == SafetyCategory.DECEPTION_POWER_SEEKING


def test_example_causal_chain_depth() -> None:
    sad_event = InterpretableFeature("x", "sad event context", AbstractionLevel.SEMANTIC)
    sad_state = InterpretableFeature("y", "emotional state: sad", AbstractionLevel.SEMANTIC)
    sad_words = InterpretableFeature("z", "sad-word logit booster", AbstractionLevel.SURFACE)
    chain = FeatureCausalChain(steps=[sad_event, sad_state, sad_words])
    assert chain.depth() == 3


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: cross-layer superposition — discussed in §Limitations; theoretical
#   concern that residual stream mixes features from different layers; no algorithm
# uncovered: automated interpretability scoring at scale — uses a separate Claude
#   model; infrastructure, not the paper's contribution
# uncovered: feature steering experiments — clamping f_i to specific values;
#   requires live model access, not modelable in stdlib
# uncovered: feature neighborhood exploration via cosine similarity — exploratory
#   analysis; no new algorithm beyond cosine distance
# uncovered: scaling law hyperparameter sweep details — empirical curve-fitting;
#   the ScalingLawFit dataclass captures the functional form
